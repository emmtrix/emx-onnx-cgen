"""Kernels that opt in take rank-0 tensors as C scalars."""

from __future__ import annotations

from pathlib import Path

import onnx
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.state import StatePair


def _rank0_model() -> onnx.ModelProto:
    float_type = TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["a", "s"], ["m"]),
            helper.make_node("Sqrt", ["m"], ["r"]),
            helper.make_node("Add", ["x", "r"], ["y"]),
            helper.make_node("Greater", ["x", "r"], ["g"]),
            helper.make_node("Where", ["g", "x", "s"], ["w"]),
            helper.make_node("Neg", ["r"], ["n"]),
        ],
        "rank0",
        [
            helper.make_tensor_value_info("a", float_type, []),
            helper.make_tensor_value_info("x", float_type, [3]),
        ],
        [
            helper.make_tensor_value_info("y", float_type, [3]),
            helper.make_tensor_value_info("w", float_type, [3]),
            helper.make_tensor_value_info("n", float_type, []),
        ],
        initializer=[helper.make_tensor("s", float_type, [], [2.0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_rank0_inputs_by_value_and_outputs_through_pointers(tmp_path: Path) -> None:
    model = _rank0_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert (
        "void node0_mul(const float input0, const float input1, "
        "float *restrict output) {\n"
        "    *output = ref_scalar_f32_mul(input0, input1);\n"
    ) in generated
    assert "output[i0] = ref_scalar_f32_add(input0[i0], input1);" in generated
    assert "output[i0] = condition[i0] ? input_x[i0] : input_y;" in generated
    # The buffers stay one-element arrays: the call passes the value of an input
    # and the array of an output.
    assert "node0_mul(a[0], weight1_s[0], tmp0_m);" in generated
    assert "node5_neg(tmp1_r[0], n);" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_rank0_output_pointer_without_restrict() -> None:
    generated = Compiler(CompilerOptions(restrict_arrays=False)).compile(_rank0_model())
    assert "void node1_sqrt(const float input0, float * output) {" in generated


def test_rank0_state_updated_in_place_stays_an_array() -> None:
    """After state aliasing the op reads and writes one buffer: no copy by value."""
    float_type = TensorProto.FLOAT
    graph = helper.make_graph(
        [helper.make_node("Add", ["count_in", "one"], ["count_out"])],
        "rank0_state",
        [helper.make_tensor_value_info("count_in", float_type, [])],
        [helper.make_tensor_value_info("count_out", float_type, [])],
        initializer=[helper.make_tensor("one", float_type, [], [1.0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    options = CompilerOptions(state_pairs=(StatePair("count_in", "count_out"),))
    generated = Compiler(options).compile(model)
    assert (
        "void node0_add(const float input0[1], const float input1, float output[1]) {"
        in generated
    )
    assert "node0_add(model_state_count_in, weight1_one[0], model_state_count_in);" in (
        generated
    )
