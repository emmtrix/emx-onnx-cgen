"""Tensor views: Transpose folded into the kernels that read its output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.ops import TransposeOp
from emx_onnx_cgen.ir.state import StatePair
from emx_onnx_cgen.ir.tensor_view import INPUT_VIEWS_KEY, TensorView, ViewAxis

FLOAT = TensorProto.FLOAT


def _model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: tuple[onnx.TensorProto, ...] = (),
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "views", inputs, outputs, initializer=list(initializers)
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return onnx.shape_inference.infer_shapes(model)


def _has_transpose_kernel(generated: str) -> bool:
    return "_transpose(" in generated


def _transpose_add_model() -> onnx.ModelProto:
    return _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Add", ["t", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, 2]),
        ],
        [helper.make_tensor_value_info("z", FLOAT, [3, 2])],
    )


def test_transpose_folds_into_add(tmp_path: Path) -> None:
    model = _transpose_add_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    # The parameter has the source shape and is read in its axis order.
    assert "const float input0[restrict 2][3]" in generated
    assert "ref_scalar_f32_add(input0[i1][i0], input1[i0][i1])" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_viewed_input_is_not_computed_in_place(tmp_path: Path) -> None:
    # r dies at the Add and has the output's shape, so without the view the
    # Add could write into r's buffer while it still reads r transposed.
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Transpose", ["r"], ["t"], perm=[1, 0]),
            helper.make_node("Add", ["t", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [3, 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, 3]),
        ],
        [helper.make_tensor_value_info("z", FLOAT, [3, 3])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{}])


def test_shared_folded_consumers_note_the_view_per_call() -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t1"], perm=[1, 0]),
            helper.make_node("Mul", ["t1", "y"], ["z1"]),
            helper.make_node("Transpose", ["z1"], ["t2"], perm=[1, 0]),
            helper.make_node("Mul", ["t2", "x"], ["z2"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 2]),
            helper.make_tensor_value_info("y", FLOAT, [2, 2]),
        ],
        [helper.make_tensor_value_info("z2", FLOAT, [2, 2])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "Shared by nodes 0, 1" in generated
    assert (
        "/* Node 1: Mul (t2, x -> z2); Reads t2 as z1 with the axes permuted "
        "[1, 0] (Transpose folded into this node) */"
    ) in generated


def test_folded_consumer_has_no_origin_and_a_view() -> None:
    lowered = Compiler(CompilerOptions()).lower(_transpose_add_model()).lowered
    assert not any(isinstance(op, TransposeOp) for op in lowered.ops)
    (add,) = lowered.ops
    assert add.input0 == "x"
    views = lowered.op_context.maybe_derived(add, INPUT_VIEWS_KEY)
    assert views == {"input0": TensorView.permutation((1, 0))}
    assert lowered.node_infos[0].origin is None


def test_transpose_of_a_constant_folds_into_matmul(
    tmp_path: Path,
) -> None:
    weight = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    model = _model(
        [
            helper.make_node("Transpose", ["w"], ["wt"], perm=[1, 0]),
            helper.make_node("MatMul", ["a", "wt"], ["y"]),
        ],
        [helper.make_tensor_value_info("a", FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", FLOAT, [1, 3])],
        (numpy_helper.from_array(weight, "w"),),
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    assert "input1[i1][k]" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_transpose_folds_into_both_matmul_inputs(tmp_path: Path) -> None:
    # The fold does not depend on how often the MatMul reads an input.
    model = _model(
        [
            helper.make_node("Transpose", ["a"], ["at"], perm=[1, 0]),
            helper.make_node("Transpose", ["b"], ["bt"], perm=[1, 0]),
            helper.make_node("MatMul", ["at", "bt"], ["y"]),
        ],
        [
            helper.make_tensor_value_info("a", FLOAT, [4, 16]),
            helper.make_tensor_value_info("b", FLOAT, [3, 4]),
        ],
        [helper.make_tensor_value_info("y", FLOAT, [16, 3])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    assert "input0[k][i0] * input1[i1][k]" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_transpose_folds_into_matmul_with_dynamic_rows(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["a"], ["at"], perm=[1, 0]),
            helper.make_node("MatMul", ["at", "b"], ["y"]),
        ],
        [
            helper.make_tensor_value_info("a", FLOAT, [4, "N"]),
            helper.make_tensor_value_info("b", FLOAT, [4, 3]),
        ],
        [helper.make_tensor_value_info("y", FLOAT, ["N", 3])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


def test_transpose_with_a_consumer_without_view_stays() -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Add", ["t", "y"], ["z"]),
            helper.make_node("Relu", ["t"], ["r"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, 2]),
        ],
        [
            helper.make_tensor_value_info("z", FLOAT, [3, 2]),
            helper.make_tensor_value_info("r", FLOAT, [3, 2]),
        ],
    )
    assert _has_transpose_kernel(Compiler(CompilerOptions()).compile(model))


def test_transpose_that_is_a_graph_output_stays() -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Add", ["t", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, 2]),
        ],
        [
            helper.make_tensor_value_info("z", FLOAT, [3, 2]),
            helper.make_tensor_value_info("t", FLOAT, [3, 2]),
        ],
    )
    assert _has_transpose_kernel(Compiler(CompilerOptions()).compile(model))


def test_transpose_chain_composes(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t1"], perm=[1, 2, 0]),
            helper.make_node("Transpose", ["t1"], ["t2"], perm=[0, 2, 1]),
            helper.make_node("Mul", ["t2", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 3, 4]),
            helper.make_tensor_value_info("y", FLOAT, [3, 2, 4]),
        ],
        [helper.make_tensor_value_info("z", FLOAT, [3, 2, 4])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    # z[i0][i1][i2] = x[i1][i0][i2] * y[i0][i1][i2]
    assert "input0[i1][i0][i2]" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_where_reads_a_view_with_broadcasting(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[2, 0, 1]),
            helper.make_node("Greater", ["t", "y"], ["c"]),
            helper.make_node("Where", ["c", "t", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 1, 4]),
            helper.make_tensor_value_info("y", FLOAT, [2, 3]),
        ],
        [helper.make_tensor_value_info("z", FLOAT, [4, 2, 3])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    # t = [4, 2, 1]: its axis 2 (x axis 1) has extent 1 and is broadcast.
    assert "input_x[i1][0][i0]" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_matmul_integer_reads_a_view(tmp_path: Path) -> None:
    weight = np.arange(12, dtype=np.uint8).reshape(3, 4)
    model = _model(
        [
            helper.make_node("Transpose", ["w"], ["wt"], perm=[1, 0]),
            helper.make_node("MatMulInteger", ["a", "wt", "a_zero"], ["y"]),
        ],
        [
            helper.make_tensor_value_info("a", TensorProto.UINT8, [1, 4]),
            helper.make_tensor_value_info("a_zero", TensorProto.UINT8, []),
        ],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [1, 3])],
        (numpy_helper.from_array(weight, "w"),),
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    assert "const uint8_t input1[restrict 3][4]" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_view_of_a_tensor_with_a_dynamic_dim(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Sub", ["t", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, ["N", 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, "N"]),
        ],
        [helper.make_tensor_value_info("z", FLOAT, [3, "N"])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


def test_transpose_of_a_state_input_stays() -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["past"], ["t"], perm=[1, 0]),
            helper.make_node("Add", ["t", "y"], ["present"]),
        ],
        [
            helper.make_tensor_value_info("past", FLOAT, [2, 2]),
            helper.make_tensor_value_info("y", FLOAT, [2, 2]),
        ],
        [helper.make_tensor_value_info("present", FLOAT, [2, 2])],
    )
    options = CompilerOptions(state_pairs=(StatePair("past", "present"),))
    assert _has_transpose_kernel(Compiler(options).compile(model))


def test_tensor_views_off_keeps_the_transpose() -> None:
    generated = Compiler(CompilerOptions(tensor_views="off")).compile(
        _transpose_add_model()
    )
    assert _has_transpose_kernel(generated)
    assert "tensor_views" in generated


def test_permutation_view() -> None:
    view = TensorView.permutation((2, 0, 1))
    assert view.shape((2, 3, 4)) == (4, 2, 3)
    assert view.source_subscripts(("i0", "i1", "i2")) == ("i1", "i2", "i0")
    assert view.dim_names({0: "N"}) == {1: "N"}


def test_view_with_offsets_and_steps() -> None:
    # x[2:5, ::-1] of x[6, 8]
    view = TensorView((ViewAxis(0, 2), ViewAxis(1, 7, -1)), (3, 8))
    assert view.shape((6, 8)) == (3, 8)
    assert view.source_subscripts(("i0", "i1")) == ("2 + i0", "7 - i1")
    assert view.source_subscripts(("0", "i1")) == ("2", "7 - i1")


def test_view_with_fixed_and_broadcast_axes() -> None:
    # Squeeze of x[1, 5] to [5]
    squeeze = TensorView((ViewAxis(None), ViewAxis(0)), (None,))
    assert squeeze.shape((1, 5)) == (5,)
    assert squeeze.source_subscripts(("i0",)) == ("0", "i0")
    # Expand of x[5] to [4, 5]
    expand = TensorView((ViewAxis(1),), (4, None))
    assert expand.shape((5,)) == (4, 5)
    assert expand.source_subscripts(("i0", "i1")) == ("i1",)


def test_views_compose() -> None:
    # Transpose(x[4, 6]) is [6, 4]; its rows 2..4 are x[:, 2:5] transposed.
    rows = TensorView((ViewAxis(0, 2), ViewAxis(1)), (3, None))
    composed = TensorView.permutation((1, 0)).then(rows)
    assert composed == TensorView((ViewAxis(1), ViewAxis(0, 2)), (3, None))
    assert composed.shape((4, 6)) == (3, 4)
    assert composed.source_subscripts(("i0", "i1")) == ("i1", "2 + i0")


def test_view_axis_without_extent_needs_a_whole_source_axis() -> None:
    with pytest.raises(ValueError):
        TensorView((ViewAxis(0, 1),), (None,))
