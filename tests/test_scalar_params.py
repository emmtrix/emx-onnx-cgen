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


def _rank0_inputs_model() -> onnx.ModelProto:
    """Gather, DequantizeLinear, MatMulInteger and Range with rank-0 tensors."""
    float_type, int64_type = TensorProto.FLOAT, TensorProto.INT64
    uint8_type, int8_type = TensorProto.UINT8, TensorProto.INT8
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["table", "index"], ["row"], axis=0),
            helper.make_node("Gather", ["vector", "index"], ["element"], axis=0),
            helper.make_node("DequantizeLinear", ["q", "q_scale", "q_zero"], ["dq"]),
            helper.make_node("DequantizeLinear", ["q0", "q_scale", "q_zero"], ["dq0"]),
            helper.make_node("MatMulInteger", ["a", "b", "a_zero", "b_zero"], ["ab"]),
            helper.make_node("MatMulInteger", ["u", "v", "a_zero"], ["uv"]),
            helper.make_node("Add", ["start", "five"], ["limit"]),
            helper.make_node("Range", ["start", "limit", "one"], ["steps"]),
        ],
        "rank0_inputs",
        [
            helper.make_tensor_value_info("table", float_type, [4, 3]),
            helper.make_tensor_value_info("vector", float_type, [4]),
            helper.make_tensor_value_info("index", int64_type, []),
            helper.make_tensor_value_info("q", int8_type, [3]),
            helper.make_tensor_value_info("q0", int8_type, []),
            helper.make_tensor_value_info("a", uint8_type, [2, 3]),
            helper.make_tensor_value_info("a_zero", uint8_type, []),
            helper.make_tensor_value_info("u", uint8_type, [3]),
            helper.make_tensor_value_info("v", uint8_type, [3]),
            helper.make_tensor_value_info("start", int64_type, []),
        ],
        [
            helper.make_tensor_value_info("row", float_type, [3]),
            helper.make_tensor_value_info("element", float_type, []),
            helper.make_tensor_value_info("dq", float_type, [3]),
            helper.make_tensor_value_info("dq0", float_type, []),
            helper.make_tensor_value_info("ab", TensorProto.INT32, [2, 2]),
            helper.make_tensor_value_info("uv", TensorProto.INT32, []),
            helper.make_tensor_value_info("steps", int64_type, [5]),
        ],
        initializer=[
            helper.make_tensor("q_scale", float_type, [], [0.5]),
            helper.make_tensor("q_zero", int8_type, [], [3]),
            helper.make_tensor("b", uint8_type, [3, 2], [1, 2, 3, 4, 5, 6]),
            helper.make_tensor("b_zero", uint8_type, [1], [2]),
            helper.make_tensor("five", int64_type, [], [5]),
            helper.make_tensor("one", int64_type, [], [1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_rank0_indices_quantization_params_and_range_bounds(tmp_path: Path) -> None:
    model = _rank0_inputs_model()
    generated = Compiler(CompilerOptions()).compile(model)
    # Gather: a rank-0 index by value, a rank-0 output through a pointer.
    assert "const int64_t indices, float output[restrict 3]) {" in generated
    assert "idx_t gather_index = indices;" in generated
    assert "*output = data[gather_index];" in generated
    # DequantizeLinear: per-tensor scale and zero point by value.
    assert "const float scale, const int8_t zero_point" in generated
    assert "*output = (float)dequantized;" in generated
    # MatMulInteger: a scalar zero point by value, one of shape [1] as array.
    assert (
        "const uint8_t input0_zero_point, const uint8_t input1_zero_point[restrict 1]"
        in (generated)
    )
    assert "const int32_t input1_zero = (int32_t)input1_zero_point[0];" in generated
    assert "*output = (int32_t)acc;" in generated
    # Range: the bounds by value; the limit is a temporary.
    assert "const int64_t start, const int64_t limit, const int64_t delta" in (
        generated
    )
    verify_for_dims(model, tmp_path, [{}])
