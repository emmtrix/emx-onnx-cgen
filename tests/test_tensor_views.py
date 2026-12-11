"""Tensor views: Transpose folded into the kernels that read its output."""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import pkgutil
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen import cli
from emx_onnx_cgen.binding_manifest import FoldedNode
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
import emx_onnx_cgen.ir.ops as ops_package
from emx_onnx_cgen.ir.op_base import OpBase
from emx_onnx_cgen.ir.ops import TransposeOp
from emx_onnx_cgen.ir.state import StatePair
from emx_onnx_cgen.ir.tensor_view import (
    INPUT_VIEWS_KEY,
    DimOf,
    TensorView,
    ViewAxis,
    input_views,
)
from emx_onnx_cgen.testbench import decode_testbench_array
from emx_onnx_cgen.view_folding import fold_views

FLOAT = TensorProto.FLOAT
INT64 = TensorProto.INT64


def _model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: tuple[onnx.TensorProto, ...] = (),
    opset: int = 13,
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "views", inputs, outputs, initializer=list(initializers)
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", opset)]
    )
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


def test_folded_consumer_keeps_its_origin_and_gets_a_view() -> None:
    lowered = Compiler(CompilerOptions()).lower(_transpose_add_model()).lowered
    assert not any(isinstance(op, TransposeOp) for op in lowered.ops)
    (add,) = lowered.ops
    assert add.input0 == "x"
    views = lowered.op_context.maybe_derived(add, INPUT_VIEWS_KEY)
    assert views == {"input0": TensorView.permutation((1, 0))}
    (info,) = lowered.node_infos
    assert info.origin == "Add#1"
    assert info.read_inputs() == ("x", "y")
    assert info.folded_nodes(0) == (FoldedNode("Transpose#0", 0, 0),)


def test_folded_op_without_onnx_node_drops_the_consumer_origin() -> None:
    lowered = (
        Compiler(CompilerOptions(tensor_views="off"))
        .lower(_transpose_add_model())
        .lowered
    )
    transpose_info, add_info = lowered.node_infos
    infos = [dataclasses.replace(transpose_info, origin=None), add_info]
    ops, folded_infos = fold_views(
        lowered.ops, infos, lowered.op_context, kept_names=frozenset({"z"})
    )
    (info,) = folded_infos
    assert info.origin is None
    assert info.notes
    assert info.read_inputs() == ("x", "y")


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
    # Reshape reads its input flat (ONNX defines it on the row-major order).
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Add", ["t", "y"], ["z"]),
            helper.make_node("Reshape", ["t", "shape"], ["r"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, [2, 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, 2]),
        ],
        [
            helper.make_tensor_value_info("z", FLOAT, [3, 2]),
            helper.make_tensor_value_info("r", FLOAT, [6]),
        ],
        (numpy_helper.from_array(np.array([6], dtype=np.int64), "shape"),),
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


def test_conv_reads_an_nhwc_input_with_a_dynamic_height(tmp_path: Path) -> None:
    # The dynamic height is axis 1 of the NHWC source and axis 2 of the view.
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[0, 3, 1, 2]),
            helper.make_node("Conv", ["t", "w"], ["y"], pads=[1, 1, 1, 1]),
        ],
        [helper.make_tensor_value_info("x", FLOAT, [1, "H", 5, 2])],
        [helper.make_tensor_value_info("y", FLOAT, [1, 3, "H", 5])],
        (_const("w", _ramp((3, 2, 3, 3), np.float32)),),
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"H": 1}, {"H": 4}])


def test_einsum_sums_over_a_dynamic_axis_of_a_view(tmp_path: Path) -> None:
    # The summed label `j` is axis 0 of the source and axis 1 of the view.
    model = _model(
        [
            helper.make_node("Transpose", ["a"], ["at"], perm=[1, 0]),
            helper.make_node("Einsum", ["at", "b"], ["y"], equation="ij,jk->ik"),
        ],
        [
            helper.make_tensor_value_info("a", FLOAT, ["N", 2]),
            helper.make_tensor_value_info("b", FLOAT, ["N", 3]),
        ],
        [helper.make_tensor_value_info("y", FLOAT, [2, 3])],
    )
    model.opset_import[0].version = 13
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


def test_dynamic_quantize_linear_loops_over_the_axes_of_the_view(
    tmp_path: Path,
) -> None:
    # The dynamic dim N is axis 0 of the source and axis 1 of the view.
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node(
                "DynamicQuantizeLinear", ["t"], ["y", "y_scale", "y_zero_point"]
            ),
        ],
        [helper.make_tensor_value_info("x", FLOAT, ["N", 3])],
        [
            helper.make_tensor_value_info("y", TensorProto.UINT8, [3, "N"]),
            helper.make_tensor_value_info("y_scale", FLOAT, []),
            helper.make_tensor_value_info("y_zero_point", TensorProto.UINT8, []),
        ],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


@pytest.mark.parametrize(
    "op_type", ["RMSNormalization", "SkipSimplifiedLayerNormalization"]
)
def test_normalization_reads_a_view_with_a_dynamic_dim(
    op_type: str, tmp_path: Path
) -> None:
    # x[4][N] is read as t[N][4], normalized over the last axis; N is axis 1 of
    # the source and axis 0 of the view.
    if op_type == "RMSNormalization":
        node = helper.make_node(op_type, ["t", "gamma"], ["y"], axis=-1)
        inputs = [helper.make_tensor_value_info("x", FLOAT, [4, "N"])]
        opsets = {"": 23}
    else:
        node = helper.make_node(
            op_type, ["t", "skip", "gamma"], ["y"], domain=MS_DOMAIN
        )
        inputs = [
            helper.make_tensor_value_info("x", FLOAT, [4, "N"]),
            helper.make_tensor_value_info("skip", FLOAT, ["N", 4]),
        ]
        opsets = {"": 13, MS_DOMAIN: 1}
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]), node],
        "views",
        inputs,
        [helper.make_tensor_value_info("y", FLOAT, ["N", 4])],
        initializer=[
            _const("gamma", np.array([0.5, 1.0, 2.0, -1.0], dtype=np.float32))
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid(d, v) for d, v in opsets.items()],
    )
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


@pytest.mark.parametrize("op_type", ["CausalConvWithState", "NhwcMaxPool"])
def test_windowed_contrib_kernel_reads_a_view_with_a_dynamic_batch(
    op_type: str, tmp_path: Path
) -> None:
    # The dynamic batch is the last axis of the source and the first of the view.
    if op_type == "CausalConvWithState":
        node = helper.make_node(
            "CausalConvWithState", ["t", "w"], ["y", "present"], domain=MS_DOMAIN
        )
        source, seen = [5, 3, "B"], [2, 1, 0]
        outputs = [
            helper.make_tensor_value_info("y", FLOAT, ["B", 3, 5]),
            helper.make_tensor_value_info("present", FLOAT, ["B", 3, 2]),
        ]
        initializers = (_const("w", _ramp((3, 1, 3), np.float32)),)
    else:
        node = helper.make_node(
            "NhwcMaxPool", ["t"], ["y"], domain=MS_DOMAIN, kernel_shape=[2, 2]
        )
        source, seen = [4, 5, 2, "B"], [3, 0, 1, 2]
        outputs = [helper.make_tensor_value_info("y", TensorProto.INT8, ["B", 3, 4, 2])]
        initializers = ()
    dtype = FLOAT if op_type == "CausalConvWithState" else TensorProto.INT8
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["x"], ["t"], perm=seen), node],
        "views",
        [helper.make_tensor_value_info("x", dtype, source)],
        outputs,
        initializer=list(initializers),
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid(MS_DOMAIN, 1),
        ],
    )
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"B": 1}, {"B": 3}])


@pytest.mark.parametrize("start", [None, 1])
def test_shape_of_a_view_gives_the_dims_the_view_sees(
    start: int | None, tmp_path: Path
) -> None:
    # Shape(Transpose(x)) of x[N][3] is [3, N]; the Transpose folds away, since
    # Shape reads no element. Add keeps x alive as a second reader.
    attrs = {} if start is None else {"start": start}
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Shape", ["t"], ["s"], **attrs),
            helper.make_node("Add", ["t", "y"], ["z"]),
        ],
        [
            helper.make_tensor_value_info("x", FLOAT, ["N", 3]),
            helper.make_tensor_value_info("y", FLOAT, [3, "N"]),
        ],
        [
            helper.make_tensor_value_info("s", INT64, [2 if start is None else 1]),
            helper.make_tensor_value_info("z", FLOAT, [3, "N"]),
        ],
        opset=15,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    assert "_shape(" in generated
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


MS_DOMAIN = "com.microsoft"


def _info(name: str, elem_type: int, shape: list[int]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, elem_type, shape)


def _const(name: str, array: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(array, name)


def _ramp(shape: tuple[int, ...], dtype: type) -> np.ndarray:
    """Distinct small values, so that a wrong subscript changes the result."""
    return (np.arange(np.prod(shape)) % 11 - 5).astype(dtype).reshape(shape) / 4


def _scales(prefix: str, scale: float, zero_point: int, dtype: type) -> list:
    return [
        _const(f"{prefix}_scale", np.array(scale, dtype=np.float32)),
        _const(f"{prefix}_zero_point", np.array(zero_point, dtype=dtype)),
    ]


# Every case reads `t`, the transpose of a graph input or constant, with an op
# that takes a view: (nodes, inputs, outputs, initializers, opsets).
_VIEW_CASES = {
    "unary": (
        [helper.make_node("Relu", ["t"], ["y"])],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [3, 2])],
        [],
        {"": 13},
    ),
    "cast": (
        [helper.make_node("Cast", ["t"], ["y"], to=TensorProto.DOUBLE)],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", TensorProto.DOUBLE, [3, 2])],
        [],
        {"": 13},
    ),
    "clip": (
        [helper.make_node("Clip", ["t", "lo", "hi"], ["y"])],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [3, 2])],
        [
            _const("lo", np.array(-0.5, dtype=np.float32)),
            _const("hi", np.array(0.5, dtype=np.float32)),
        ],
        {"": 13},
    ),
    # x is read twice, once through the view: one view per element of `inputs`.
    "variadic": (
        [
            helper.make_node("Sum", ["x", "t", "z"], ["s"]),
            helper.make_node("Max", ["t", "s", "t"], ["y"]),
        ],
        [_info("x", FLOAT, [3, 3]), _info("z", FLOAT, [3])],
        [_info("y", FLOAT, [3, 3])],
        [],
        {"": 13},
    ),
    "prelu_per_channel": (
        [helper.make_node("PRelu", ["t", "slope"], ["y"])],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [_const("slope", np.array([0.1, -0.2, 0.3], dtype=np.float32))],
        {"": 13},
    ),
    "string_concat": (
        [helper.make_node("StringConcat", ["t", "b"], ["y"])],
        [
            _info("x", TensorProto.STRING, [2, 3]),
            _info("b", TensorProto.STRING, [3, 1]),
        ],
        [_info("y", TensorProto.STRING, [3, 2])],
        [],
        {"": 20},
    ),
    "swiglu": (
        [helper.make_node("SwiGLU", ["t", "b"], ["y"])],
        [_info("x", FLOAT, [2, 3]), _info("b", FLOAT, [3, 2])],
        [_info("y", FLOAT, [3, 2])],
        [],
        {"": 28},
    ),
    "quantize_per_axis": (
        [helper.make_node("QuantizeLinear", ["t", "q_scale", "q_zp"], ["y"], axis=1)],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", TensorProto.INT8, [3, 2])],
        [
            _const("q_scale", np.array([0.02, 0.05], dtype=np.float32)),
            _const("q_zp", np.array([1, -2], dtype=np.int8)),
        ],
        {"": 13},
    ),
    "dequantize_per_axis": (
        [
            helper.make_node(
                "QuantizeLinear", ["x0", "q_scale", "q_zero_point"], ["x"]
            ),
            helper.make_node(
                "DequantizeLinear", ["t", "d_scale", "d_zp"], ["y"], axis=1
            ),
        ],
        [_info("x0", FLOAT, [2, 3])],
        [_info("y", FLOAT, [3, 2])],
        [
            *_scales("q", 0.02, 3, np.int8),
            _const("d_scale", np.array([0.5, 2.0], dtype=np.float32)),
            _const("d_zp", np.array([-1, 4], dtype=np.int8)),
        ],
        {"": 13},
    ),
    # Data and blockwise scale both read through a view.
    "dequantize_blockwise": (
        [
            helper.make_node(
                "QuantizeLinear", ["x0", "q_scale", "q_zero_point"], ["x"]
            ),
            helper.make_node("Transpose", ["s"], ["s_t"], perm=[1, 0]),
            helper.make_node(
                "DequantizeLinear", ["t", "s_t"], ["y"], axis=0, block_size=2
            ),
        ],
        [_info("x0", FLOAT, [4, 6])],
        [_info("y", FLOAT, [6, 4])],
        [
            *_scales("q", 0.02, 0, np.int8),
            _const(
                "s",
                np.arange(1, 13, dtype=np.float32).reshape(4, 3) / 8,
            ),
        ],
        {"": 21},
    ),
    "qlinear_add": (
        [
            helper.make_node(
                "QLinearAdd",
                ["t", "a_scale", "a_zero_point", "b", "b_scale", "b_zero_point"]
                + ["y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 3]), _info("b", TensorProto.UINT8, [3, 1])],
        [_info("y", TensorProto.UINT8, [3, 2])],
        [
            *_scales("a", 0.25, 10, np.uint8),
            *_scales("b", 0.5, 3, np.uint8),
            *_scales("y", 0.75, 20, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qlinear_mul": (
        [
            helper.make_node(
                "QLinearMul",
                ["t", "a_scale", "a_zero_point", "b", "b_scale", "b_zero_point"]
                + ["y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 3]), _info("b", TensorProto.UINT8, [3, 2])],
        [_info("y", TensorProto.UINT8, [3, 2])],
        [
            *_scales("a", 0.25, 10, np.uint8),
            *_scales("b", 0.5, 3, np.uint8),
            *_scales("y", 8.0, 20, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qlinear_sigmoid": (
        [
            helper.make_node(
                "QLinearSigmoid",
                ["t", "a_scale", "a_zero_point", "y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 3])],
        [_info("y", TensorProto.UINT8, [3, 2])],
        [*_scales("a", 0.05, 128, np.uint8), *_scales("y", 1 / 256, 0, np.uint8)],
        {"": 13, MS_DOMAIN: 1},
    ),
    "softmax": (
        [helper.make_node("Softmax", ["t"], ["y"], axis=1)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 13},
    ),
    # Opset < 13 reduces over all axes from `axis` on.
    "softmax_legacy": (
        [helper.make_node("Softmax", ["t"], ["y"], axis=1)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 11},
    ),
    "log_softmax": (
        [helper.make_node("LogSoftmax", ["t"], ["y"], axis=0)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 13},
    ),
    "hardmax": (
        [helper.make_node("Hardmax", ["t"], ["y"], axis=2)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 13},
    ),
    "lp_normalization": (
        [helper.make_node("LpNormalization", ["t"], ["y"], axis=1, p=2)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 13},
    ),
    "qlinear_softmax": (
        [
            helper.make_node(
                "QLinearSoftmax",
                ["t", "a_scale", "a_zero_point", "y_scale", "y_zero_point"],
                ["y"],
                axis=1,
                opset=13,
                domain=MS_DOMAIN,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 3, 4])],
        [_info("y", TensorProto.UINT8, [4, 3, 2])],
        [*_scales("a", 0.05, 128, np.uint8), *_scales("y", 1 / 256, 0, np.uint8)],
        {"": 13, MS_DOMAIN: 1},
    ),
    "reduce_sum_keepdims": (
        [helper.make_node("ReduceSum", ["t", "axes"], ["y"], keepdims=1)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [1, 3, 2])],
        [_const("axes", np.array([0], dtype=np.int64))],
        {"": 13},
    ),
    "reduce_max": (
        [helper.make_node("ReduceMax", ["t"], ["y"], axes=[0, 2], keepdims=0)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [3])],
        [],
        {"": 13},
    ),
    "argmax_last_index": (
        [
            helper.make_node(
                "ArgMax", ["t"], ["y"], axis=2, keepdims=0, select_last_index=1
            )
        ],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", TensorProto.INT64, [4, 3])],
        [],
        {"": 13},
    ),
    "expand": (
        [helper.make_node("Expand", ["t", "shape"], ["y"])],
        [_info("x", FLOAT, [1, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [_const("shape", np.array([2, 3, 4], dtype=np.int64))],
        {"": 13},
    ),
    "tile": (
        [helper.make_node("Tile", ["t", "repeats"], ["y"])],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [6, 4])],
        [_const("repeats", np.array([2, 2], dtype=np.int64))],
        {"": 13},
    ),
    # Data and indices both read through a view.
    "gather": (
        [
            helper.make_node("Transpose", ["idx"], ["idx_t"], perm=[1, 0]),
            helper.make_node("Gather", ["t", "idx_t"], ["y"], axis=1),
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 2, 3, 2])],
        [_const("idx", np.array([[0, -1], [2, 1]], dtype=np.int64))],
        {"": 13},
    ),
    # x is read twice, once through the view: one view per element of `inputs`.
    "concat": (
        [helper.make_node("Concat", ["x", "t", "x"], ["y"], axis=1)],
        [_info("x", FLOAT, [3, 3])],
        [_info("y", FLOAT, [3, 9])],
        [],
        {"": 13},
    ),
    "split": (
        [helper.make_node("Split", ["t", "split"], ["y0", "y1"], axis=0)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y0", FLOAT, [1, 3, 2]), _info("y1", FLOAT, [3, 3, 2])],
        [_const("split", np.array([1, 3], dtype=np.int64))],
        {"": 13},
    ),
    "slice_with_steps": (
        [helper.make_node("Slice", ["t", "starts", "ends", "axes", "steps"], ["y"])],
        [_info("x", FLOAT, [2, 3, 5])],
        [_info("y", FLOAT, [2, 2, 2])],
        [
            _const("starts", np.array([1, 0], dtype=np.int64)),
            _const("ends", np.array([5, 3], dtype=np.int64)),
            _const("axes", np.array([0, 1], dtype=np.int64)),
            _const("steps", np.array([2, 2], dtype=np.int64)),
        ],
        {"": 13},
    ),
    # Data and indices both read through a view.
    "gather_elements": (
        [
            helper.make_node("Transpose", ["idx"], ["idx_t"], perm=[1, 0]),
            helper.make_node("GatherElements", ["t", "idx_t"], ["y"], axis=1),
        ],
        [_info("x", FLOAT, [3, 4])],
        [_info("y", FLOAT, [4, 2])],
        [_const("idx", np.array([[0, 2, -1, 1], [1, -3, 0, 2]], dtype=np.int64))],
        {"": 13},
    ),
    "gather_nd": (
        [
            helper.make_node("Transpose", ["idx"], ["idx_t"], perm=[1, 0]),
            helper.make_node("GatherND", ["t", "idx_t"], ["y"]),
        ],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [2, 2])],
        [_const("idx", np.array([[1, 2], [0, -1]], dtype=np.int64))],
        {"": 13},
    ),
    # Data and updates both read through a view.
    "scatter_nd": (
        [
            helper.make_node("Transpose", ["u"], ["u_t"], perm=[1, 0]),
            helper.make_node("ScatterND", ["t", "idx", "u_t"], ["y"]),
        ],
        [_info("x", FLOAT, [2, 3]), _info("u", FLOAT, [2, 2])],
        [_info("y", FLOAT, [3, 2])],
        [_const("idx", np.array([[2], [0]], dtype=np.int64))],
        {"": 13},
    ),
    "scatter_elements": (
        [helper.make_node("ScatterElements", ["t", "idx", "u"], ["y"], axis=1)],
        [_info("x", FLOAT, [3, 4]), _info("u", FLOAT, [1, 3])],
        [_info("y", FLOAT, [4, 3])],
        [_const("idx", np.array([[0, 2, -2]], dtype=np.int64))],
        {"": 13},
    ),
    "pad_constant": (
        [helper.make_node("Pad", ["t", "pads", "value"], ["y"])],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [4, 4])],
        [
            _const("pads", np.array([1, 0, 0, 2], dtype=np.int64)),
            _const("value", np.array(0.5, dtype=np.float32)),
        ],
        {"": 13},
    ),
    "pad_reflect": (
        [helper.make_node("Pad", ["t", "pads"], ["y"], mode="reflect")],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [5, 3])],
        [_const("pads", np.array([1, 1, 1, 0], dtype=np.int64))],
        {"": 13},
    ),
    "qlinear_concat": (
        [
            helper.make_node(
                "QLinearConcat",
                ["y_scale", "y_zero_point", "t", "a_scale", "a_zero_point"]
                + ["b", "b_scale", "b_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
                axis=1,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 3]), _info("b", TensorProto.UINT8, [3, 2])],
        [_info("y", TensorProto.UINT8, [3, 4])],
        [
            *_scales("a", 0.25, 10, np.uint8),
            *_scales("b", 0.5, 3, np.uint8),
            *_scales("y", 0.5, 20, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "gemm": (
        [helper.make_node("Gemm", ["t", "b", "c"], ["y"], alpha=0.5, beta=2.0)],
        [_info("x", FLOAT, [4, 3]), _info("b", FLOAT, [4, 2])],
        [_info("y", FLOAT, [3, 2])],
        [_const("c", np.arange(6, dtype=np.float32).reshape(3, 2))],
        {"": 13},
    ),
    # A transposed twice (view and transA); the bias is a row vector.
    "gemm_trans_a": (
        [helper.make_node("Gemm", ["t", "b", "c"], ["y"], transA=1)],
        [_info("x", FLOAT, [4, 3]), _info("b", FLOAT, [3, 2])],
        [_info("y", FLOAT, [4, 2])],
        [_const("c", np.array([1.0, -1.0], dtype=np.float32))],
        {"": 13},
    ),
    # The bias C reads through the view.
    "gemm_bias_view": (
        [helper.make_node("Gemm", ["a", "b", "t"], ["y"])],
        [
            _info("x", FLOAT, [2, 3]),
            _info("a", FLOAT, [3, 4]),
            _info("b", FLOAT, [4, 2]),
        ],
        [_info("y", FLOAT, [3, 2])],
        [],
        {"": 13},
    ),
    "fused_matmul": (
        [
            helper.make_node(
                "FusedMatMul",
                ["t", "b"],
                ["y"],
                domain=MS_DOMAIN,
                alpha=0.5,
                transA=1,
            )
        ],
        [_info("x", FLOAT, [2, 3, 4]), _info("b", FLOAT, [3, 5])],
        [_info("y", FLOAT, [4, 2, 5])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qlinear_matmul": (
        [
            helper.make_node(
                "QLinearMatMul",
                ["t", "a_scale", "a_zero_point", "b", "b_scale", "b_zero_point"]
                + ["y_scale", "y_zero_point"],
                ["y"],
            )
        ],
        [_info("x", TensorProto.UINT8, [3, 4]), _info("b", TensorProto.UINT8, [3, 2])],
        [_info("y", TensorProto.UINT8, [4, 2])],
        [
            *_scales("a", 0.25, 10, np.uint8),
            *_scales("b", 0.5, 3, np.uint8),
            *_scales("y", 64.0, 20, np.uint8),
        ],
        {"": 13},
    ),
    "matmul_integer16": (
        [helper.make_node("MatMulInteger16", ["t", "b"], ["y"], domain=MS_DOMAIN)],
        [_info("x", TensorProto.INT16, [3, 4]), _info("b", TensorProto.INT16, [3, 2])],
        [_info("y", TensorProto.INT32, [4, 2])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # The weights come in HWIO layout and are transposed to OIHW (a TF export).
    "conv": (
        [
            helper.make_node("Transpose", ["w_hwio"], ["w"], perm=[3, 2, 0, 1]),
            helper.make_node("Conv", ["t", "w", "bias"], ["y"], pads=[1, 1, 1, 1]),
        ],
        [_info("x", FLOAT, [5, 4, 2, 1])],
        [_info("y", FLOAT, [1, 3, 4, 5])],
        [
            _const("w_hwio", _ramp((3, 3, 2, 3), np.float32)),
            _const("bias", np.array([0.5, -1.0, 2.0], dtype=np.float32)),
        ],
        {"": 13},
    ),
    "conv_transpose": (
        [helper.make_node("ConvTranspose", ["t", "w"], ["y"], strides=[2, 2])],
        [_info("x", FLOAT, [4, 3, 2, 1])],
        [_info("y", FLOAT, [1, 3, 6, 8])],
        [_const("w", _ramp((2, 3, 2, 2), np.float32))],
        {"": 13},
    ),
    "conv_integer": (
        [helper.make_node("ConvInteger", ["t", "w", "x_zero_point"], ["y"])],
        [_info("x", TensorProto.UINT8, [5, 4, 2, 1])],
        [_info("y", TensorProto.INT32, [1, 3, 2, 3])],
        [
            _const("w", (np.arange(54) % 7).astype(np.uint8).reshape(3, 2, 3, 3)),
            _const("x_zero_point", np.array(5, dtype=np.uint8)),
        ],
        {"": 13},
    ),
    "qlinear_conv": (
        [
            helper.make_node(
                "QLinearConv",
                ["t", "a_scale", "a_zero_point", "w", "w_scale", "w_zero_point"]
                + ["y_scale", "y_zero_point"],
                ["y"],
            )
        ],
        [_info("x", TensorProto.UINT8, [5, 4, 2, 1])],
        [_info("y", TensorProto.UINT8, [1, 3, 2, 3])],
        [
            _const("w", (np.arange(54) % 7).astype(np.uint8).reshape(3, 2, 3, 3)),
            *_scales("a", 0.05, 10, np.uint8),
            *_scales("w", 0.1, 3, np.uint8),
            *_scales("y", 2.0, 20, np.uint8),
        ],
        {"": 13},
    ),
    "fused_conv": (
        [
            helper.make_node(
                "FusedConv", ["t", "w"], ["y"], domain=MS_DOMAIN, activation="Relu"
            )
        ],
        [_info("x", FLOAT, [5, 4, 2, 1])],
        [_info("y", FLOAT, [1, 3, 2, 3])],
        [_const("w", _ramp((3, 2, 3, 3), np.float32))],
        {"": 13, MS_DOMAIN: 1},
    ),
    "average_pool": (
        [helper.make_node("AveragePool", ["t"], ["y"], kernel_shape=[2, 2])],
        [_info("x", FLOAT, [5, 4, 2, 1])],
        [_info("y", FLOAT, [1, 2, 3, 4])],
        [],
        {"": 13},
    ),
    "max_pool_with_indices": (
        [helper.make_node("MaxPool", ["t"], ["y", "i"], kernel_shape=[2, 2])],
        [_info("x", FLOAT, [5, 4, 2, 1])],
        [_info("y", FLOAT, [1, 2, 3, 4]), _info("i", INT64, [1, 2, 3, 4])],
        [],
        {"": 13},
    ),
    "lp_pool": (
        [helper.make_node("LpPool", ["t"], ["y"], kernel_shape=[2, 2], p=2)],
        [_info("x", FLOAT, [5, 4, 2, 1])],
        [_info("y", FLOAT, [1, 2, 3, 4])],
        [],
        {"": 13},
    ),
    "qlinear_average_pool": (
        [
            helper.make_node(
                "QLinearAveragePool",
                ["t", "a_scale", "a_zero_point", "y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
                kernel_shape=[2, 2],
            )
        ],
        [_info("x", TensorProto.UINT8, [5, 4, 2, 1])],
        [_info("y", TensorProto.UINT8, [1, 2, 3, 4])],
        [*_scales("a", 0.25, 10, np.uint8), *_scales("y", 0.25, 12, np.uint8)],
        {"": 13, MS_DOMAIN: 1},
    ),
    "matmul_nbits": (
        [
            helper.make_node(
                "MatMulNBits",
                ["t", "b", "scales"],
                ["y"],
                domain=MS_DOMAIN,
                K=17,
                N=3,
                bits=4,
                block_size=16,
            )
        ],
        [_info("x", FLOAT, [17, 2, 2])],
        [_info("y", FLOAT, [2, 2, 3])],
        [
            _const("b", (np.arange(48) * 37 % 256).astype(np.uint8).reshape(3, 2, 8)),
            _const("scales", np.linspace(0.25, 1.0, 6, dtype=np.float32).reshape(3, 2)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # accuracy_level 4 with float16 activations quantizes A to int8 per block.
    "matmul_nbits_int8": (
        [
            helper.make_node(
                "MatMulNBits",
                ["t", "b", "scales"],
                ["y"],
                domain=MS_DOMAIN,
                K=16,
                N=3,
                bits=4,
                block_size=16,
                accuracy_level=4,
            )
        ],
        [_info("x", TensorProto.FLOAT16, [16, 2])],
        [_info("y", TensorProto.FLOAT16, [2, 3])],
        [
            _const("b", (np.arange(24) * 37 % 256).astype(np.uint8).reshape(3, 1, 8)),
            _const("scales", np.array([0.25, 0.5, 0.125], dtype=np.float16)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "matmul_bnb4": (
        [
            helper.make_node(
                "MatMulBnb4",
                ["t", "b", "absmax"],
                ["y"],
                domain=MS_DOMAIN,
                K=16,
                N=3,
                block_size=16,
                quant_type=1,
            )
        ],
        [_info("x", FLOAT, [16, 2])],
        [_info("y", FLOAT, [2, 3])],
        [
            _const("b", (np.arange(24) * 37 % 256).astype(np.uint8)),
            _const("absmax", np.array([0.5, 1.0, 2.0], dtype=np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # B is stored as [K, N] and transposed to the [N, K] that transB expects.
    "qgemm": (
        [
            helper.make_node("Transpose", ["b_kn"], ["b"], perm=[1, 0]),
            helper.make_node(
                "QGemm",
                ["t", "a_scale", "a_zero_point", "b", "b_scale", "b_zero_point"]
                + ["", "y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
                transB=1,
            ),
        ],
        [_info("x", TensorProto.UINT8, [4, 2])],
        [_info("y", TensorProto.UINT8, [2, 3])],
        [
            _const("b_kn", (np.arange(12) * 7 % 13).astype(np.uint8).reshape(4, 3)),
            *_scales("a", 0.05, 10, np.uint8),
            *_scales("b", 0.1, 3, np.uint8),
            *_scales("y", 0.5, 20, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qgemm_trans_a": (
        [
            helper.make_node(
                "QGemm",
                ["t", "a_scale", "a_zero_point", "b", "b_scale", "b_zero_point"]
                + ["", "", ""],
                ["y"],
                domain=MS_DOMAIN,
                transA=1,
                alpha=0.5,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 4])],
        [_info("y", FLOAT, [2, 3])],
        [
            _const("b", (np.arange(12) * 7 % 13).astype(np.uint8).reshape(4, 3)),
            *_scales("a", 0.05, 10, np.uint8),
            *_scales("b", 0.1, 3, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "einsum": (
        [helper.make_node("Einsum", ["t", "w"], ["y"], equation="bij,bjk->bik")],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 5])],
        [_const("w", _ramp((2, 4, 5), np.float32))],
        {"": 13},
    ),
    "dynamic_quantize_linear": (
        [
            helper.make_node(
                "DynamicQuantizeLinear", ["t"], ["y", "y_scale", "y_zero_point"]
            )
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [
            _info("y", TensorProto.UINT8, [2, 3, 4]),
            _info("y_scale", FLOAT, []),
            _info("y_zero_point", TensorProto.UINT8, []),
        ],
        [],
        {"": 13},
    ),
    "bitcast": (
        [helper.make_node("BitCast", ["t"], ["y"], to=TensorProto.INT32)],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", TensorProto.INT32, [2, 3, 4])],
        [],
        {"": 26},
    ),
    # The weights come in as [K, 1, C] and are transposed to [C, 1, K].
    "causal_conv_with_state": (
        [
            helper.make_node("Transpose", ["w_k1c"], ["w"], perm=[2, 1, 0]),
            helper.make_node(
                "CausalConvWithState",
                ["t", "w", "bias", "past"],
                ["y", "present"],
                domain=MS_DOMAIN,
                ndim=1,
            ),
        ],
        [_info("x", FLOAT, [5, 3, 2]), _info("past", FLOAT, [2, 3, 2])],
        [_info("y", FLOAT, [2, 3, 5]), _info("present", FLOAT, [2, 3, 2])],
        [
            _const("w_k1c", _ramp((3, 1, 3), np.float32)),
            _const("bias", np.array([0.5, -1.0, 2.0], dtype=np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "col2im": (
        [helper.make_node("Col2Im", ["t", "image_shape", "block_shape"], ["y"])],
        [_info("x", FLOAT, [4, 8, 1])],
        [_info("y", FLOAT, [1, 2, 3, 3])],
        [
            _const("image_shape", np.array([3, 3], dtype=np.int64)),
            _const("block_shape", np.array([2, 2], dtype=np.int64)),
        ],
        {"": 18},
    ),
    # Weights, offsets and mask come in other layouts and are transposed too.
    "deform_conv": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "Transpose", ["offset_src"], ["offset"], perm=[3, 2, 0, 1]
            ),
            helper.make_node("Transpose", ["mask_src"], ["mask"], perm=[3, 2, 0, 1]),
            helper.make_node("DeformConv", ["t", "w", "offset", "bias", "mask"], ["y"]),
        ],
        [
            _info("x", FLOAT, [4, 4, 2, 1]),
            _info("offset_src", FLOAT, [3, 3, 8, 1]),
            _info("mask_src", FLOAT, [3, 3, 4, 1]),
        ],
        [_info("y", FLOAT, [1, 3, 3, 3])],
        [
            _const("w_src", _ramp((2, 2, 2, 3), np.float32)),
            _const("bias", np.array([0.5, -1.0, 2.0], dtype=np.float32)),
        ],
        {"": 19},
    ),
    "nhwc_max_pool": (
        [
            helper.make_node(
                "NhwcMaxPool", ["t"], ["y"], domain=MS_DOMAIN, kernel_shape=[2, 2]
            )
        ],
        [_info("x", TensorProto.INT8, [2, 5, 4, 1])],
        [_info("y", TensorProto.INT8, [1, 3, 4, 2])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qlinear_global_average_pool": (
        [
            helper.make_node(
                "QLinearGlobalAveragePool",
                ["t", "x_scale", "x_zero_point", "y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
                channels_last=0,
            )
        ],
        [_info("x", TensorProto.UINT8, [4, 3, 2, 1])],
        [_info("y", TensorProto.UINT8, [1, 2, 1, 1])],
        [*_scales("x", 0.25, 10, np.uint8), *_scales("y", 0.25, 12, np.uint8)],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qlinear_global_average_pool_channels_last": (
        [
            helper.make_node(
                "QLinearGlobalAveragePool",
                ["t", "x_scale", "x_zero_point", "y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
                channels_last=1,
            )
        ],
        [_info("x", TensorProto.UINT8, [2, 4, 3, 1])],
        [_info("y", TensorProto.UINT8, [1, 1, 1, 2])],
        [*_scales("x", 0.25, 10, np.uint8), *_scales("y", 0.25, 12, np.uint8)],
        {"": 13, MS_DOMAIN: 1},
    ),
    "conv_transpose_with_dynamic_pads": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "ConvTransposeWithDynamicPads",
                ["t", "w", "pads"],
                ["y"],
                domain=MS_DOMAIN,
                kernel_shape=[3, 3],
                strides=[2, 2],
                output_padding=[1, 1],
            ),
        ],
        [_info("x", FLOAT, [3, 3, 2, 1])],
        [_info("y", FLOAT, [1, 1, 6, 6])],
        [
            _const("w_src", _ramp((3, 3, 1, 2), np.float32)),
            _const("pads", np.array([1, 1, 1, 1], dtype=np.int64)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "batch_normalization": (
        [
            helper.make_node(
                "BatchNormalization", ["t", "scale", "bias", "mean", "var"], ["y"]
            )
        ],
        [_info("x", FLOAT, [5, 3, 2])],
        [_info("y", FLOAT, [2, 3, 5])],
        [
            _const("scale", np.array([0.5, 1.0, 2.0], dtype=np.float32)),
            _const("bias", np.array([0.25, -0.5, 1.0], dtype=np.float32)),
            _const("mean", np.array([0.1, -0.2, 0.3], dtype=np.float32)),
            _const("var", np.array([1.0, 2.0, 0.5], dtype=np.float32)),
        ],
        {"": 15},
    ),
    "instance_normalization": (
        [helper.make_node("InstanceNormalization", ["t", "scale", "bias"], ["y"])],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [
            _const("scale", np.array([0.5, 1.0, 2.0], dtype=np.float32)),
            _const("bias", np.array([0.25, -0.5, 1.0], dtype=np.float32)),
        ],
        {"": 13},
    ),
    "group_normalization": (
        [
            helper.make_node(
                "GroupNormalization", ["t", "scale", "bias"], ["y"], num_groups=2
            )
        ],
        [_info("x", FLOAT, [3, 4, 2])],
        [_info("y", FLOAT, [2, 4, 3])],
        [
            _const("scale", np.array([0.5, 1.0, 2.0, -1.0], dtype=np.float32)),
            _const("bias", np.array([0.25, -0.5, 1.0, 0.0], dtype=np.float32)),
        ],
        {"": 21},
    ),
    # The scale is a graph input, transposed as well.
    "layer_normalization": (
        [
            helper.make_node("Transpose", ["s_src"], ["s"], perm=[1, 0]),
            helper.make_node("LayerNormalization", ["t", "s", "bias"], ["y"], axis=1),
        ],
        [_info("x", FLOAT, [4, 3, 2]), _info("s_src", FLOAT, [4, 3])],
        [_info("y", FLOAT, [2, 3, 4])],
        [_const("bias", _ramp((3, 4), np.float32))],
        {"": 17},
    ),
    "rms_normalization": (
        [
            helper.make_node("Transpose", ["s_src"], ["s"], perm=[1, 0]),
            helper.make_node("RMSNormalization", ["t", "s"], ["y"], axis=1),
        ],
        [_info("x", FLOAT, [4, 3, 2]), _info("s_src", FLOAT, [4, 3])],
        [_info("y", FLOAT, [2, 3, 4])],
        [],
        {"": 23},
    ),
    "mean_variance_normalization": (
        [helper.make_node("MeanVarianceNormalization", ["t"], ["y"], axes=[0, 2])],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [],
        {"": 13},
    ),
    "lrn": (
        [helper.make_node("LRN", ["t"], ["y"], size=3)],
        [_info("x", FLOAT, [3, 2, 4, 1])],
        [_info("y", FLOAT, [1, 4, 2, 3])],
        [],
        {"": 13},
    ),
    # The skip is a graph input, transposed as well.
    "skip_layer_normalization": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[2, 1, 0]),
            helper.make_node(
                "SkipLayerNormalization",
                ["t", "k", "gamma", "beta"],
                ["y"],
                domain=MS_DOMAIN,
            ),
        ],
        [_info("x", FLOAT, [4, 3, 2]), _info("k_src", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [
            _const("gamma", np.array([0.5, 1.0, 2.0, -1.0], dtype=np.float32)),
            _const("beta", np.array([0.25, -0.5, 1.0, 0.0], dtype=np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # input_ids [batch=3, seq=2] and segment_ids are both transposed; the
    # segment table has three rows.
    "embed_layer_normalization": (
        [
            helper.make_node("Transpose", ["g_src"], ["g"], perm=[1, 0]),
            helper.make_node(
                "EmbedLayerNormalization",
                ["t", "g", "word", "pos", "seg", "gamma", "beta"],
                ["y", "mask_index"],
                domain=MS_DOMAIN,
            ),
        ],
        [
            _info("x", TensorProto.INT32, [2, 3]),
            _info("g_src", TensorProto.INT32, [2, 3]),
        ],
        [_info("y", FLOAT, [3, 2, 4]), _info("mask_index", TensorProto.INT32, [3])],
        [
            _const("word", _ramp((6, 4), np.float32)),
            _const("pos", _ramp((3, 4), np.float32)[::-1].copy()),
            _const(
                "seg", np.array([[0.5] * 4, [-0.5] * 4, [0.25] * 4], dtype=np.float32)
            ),
            _const("gamma", np.array([0.5, 1.0, 2.0, -1.0], dtype=np.float32)),
            _const("beta", np.array([0.25, -0.5, 1.0, 0.0], dtype=np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "qembed_layer_normalization": (
        [
            helper.make_node("Transpose", ["g_src"], ["g"], perm=[1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node(
                "QEmbedLayerNormalization",
                [
                    "t",
                    "g",
                    "word",
                    "pos",
                    "seg",
                    "gamma",
                    "beta",
                    "m",
                    "word_scale",
                    "pos_scale",
                    "seg_scale",
                    "gamma_scale",
                    "beta_scale",
                    "word_zero_point",
                    "pos_zero_point",
                    "seg_zero_point",
                    "gamma_zero_point",
                    "beta_zero_point",
                ],
                ["y", "mask_index"],
                domain=MS_DOMAIN,
            ),
        ],
        [
            _info("x", TensorProto.INT32, [2, 3]),
            _info("g_src", TensorProto.INT32, [2, 3]),
            _info("m_src", TensorProto.INT32, [2, 3]),
        ],
        [_info("y", FLOAT, [3, 2, 4]), _info("mask_index", TensorProto.INT32, [3])],
        [
            _const("word", (np.arange(24) * 7 % 256).astype(np.uint8).reshape(6, 4)),
            _const("pos", (np.arange(12) * 13 % 256).astype(np.uint8).reshape(3, 4)),
            _const("seg", np.array([[100] * 4, [200] * 4, [50] * 4], dtype=np.uint8)),
            _const("gamma", np.array([130, 140, 150, 160], dtype=np.uint8)),
            _const("beta", np.array([120, 128, 136, 144], dtype=np.uint8)),
            *_scales("word", 0.02, 128, np.uint8),
            *_scales("pos", 0.03, 120, np.uint8),
            *_scales("seg", 0.01, 150, np.uint8),
            *_scales("gamma", 0.05, 128, np.uint8),
            *_scales("beta", 0.04, 128, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Relu keeps the transposed tensor alive next to the ops that read no element.
    "size": (
        [
            helper.make_node("Size", ["t"], ["s"]),
            helper.make_node("Relu", ["t"], ["y"]),
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("s", INT64, []), _info("y", FLOAT, [2, 3, 4])],
        [],
        {"": 13},
    ),
    "shape": (
        [
            helper.make_node("Shape", ["t"], ["s"], start=1),
            helper.make_node("Relu", ["t"], ["y"]),
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("s", INT64, [2]), _info("y", FLOAT, [2, 3, 4])],
        [],
        {"": 15},
    ),
    # `axes`, `starts` and `ends` are graph inputs: the kernels for runtime
    # parameters (values in _FIXED_INPUTS).
    "reduce_runtime_axes": (
        [helper.make_node("ReduceSum", ["t", "axes"], ["y"], keepdims=0)],
        [_info("x", FLOAT, [2, 3, 4]), _info("axes", INT64, [2])],
        [_info("y", FLOAT, [3])],
        [],
        {"": 18},
    ),
    "slice_runtime_starts": (
        [helper.make_node("Slice", ["t", "starts", "ends", "axes", "steps"], ["y"])],
        [
            _info("x", FLOAT, [2, 3, 5]),
            _info("starts", INT64, [2]),
            _info("ends", INT64, [2]),
        ],
        [_info("y", FLOAT, [2, 3, 2])],
        [
            _const("axes", np.array([0, 1], dtype=np.int64)),
            _const("steps", np.array([2, -1], dtype=np.int64)),
        ],
        {"": 13},
    ),
    # scan
    "cumsum": (
        [helper.make_node("CumSum", ["t", "axis"], ["y"])],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [4, 3, 2])],
        [_const("axis", np.array(1, dtype=np.int64))],
        {"": 14},
    ),
    # A runtime axis (value in _FIXED_INPUTS).
    "cumprod_runtime_axis": (
        [helper.make_node("CumProd", ["t", "axis"], ["y"], exclusive=1, reverse=1)],
        [_info("x", FLOAT, [2, 3, 4]), _info("axis", INT64, [])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 26},
    ),
    "topk": (
        [helper.make_node("TopK", ["t", "k"], ["values", "indices"], axis=1)],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("values", FLOAT, [4, 2, 2]), _info("indices", INT64, [4, 2, 2])],
        [_const("k", np.array([2], dtype=np.int64))],
        {"": 11},
    ),
    # A runtime diagonal offset k.
    "trilu": (
        [helper.make_node("Trilu", ["t", "k"], ["y"], upper=0)],
        [_info("x", FLOAT, [2, 3, 4]), _info("k", INT64, [])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 14},
    ),
    # The lengths go through a Transpose of rank 1 (values in _FIXED_INPUTS).
    "reverse_sequence": (
        [
            helper.make_node("Transpose", ["lens"], ["lens_t"], perm=[0]),
            helper.make_node(
                "ReverseSequence",
                ["t", "lens_t"],
                ["y"],
                time_axis=0,
                batch_axis=1,
            ),
        ],
        [_info("x", FLOAT, [2, 3, 4]), _info("lens", INT64, [3])],
        [_info("y", FLOAT, [4, 3, 2])],
        [],
        {"": 13},
    ),
    # The zeros in x (_FIXED_INPUTS) make the order of the indices depend on
    # the axes the op sees.
    "nonzero": (
        [helper.make_node("NonZero", ["t"], ["y"])],
        [_info("x", FLOAT, [2, 3, 4])],
        [_info("y", INT64, [3, 8])],
        [],
        {"": 13},
    ),
    "one_hot": (
        [
            helper.make_node("Transpose", ["values"], ["values_t"], perm=[0]),
            helper.make_node("OneHot", ["t", "depth", "values_t"], ["y"], axis=1),
        ],
        [_info("x", INT64, [2, 3])],
        [_info("y", FLOAT, [3, 5, 2])],
        [
            _const("depth", np.array(5, dtype=np.int64)),
            _const("values", np.array([-1.5, 2.5], dtype=np.float32)),
        ],
        {"": 11},
    ),
    "ngram_repeat_block": (
        [
            helper.make_node("Transpose", ["s"], ["s_t"], perm=[1, 0]),
            helper.make_node(
                "NGramRepeatBlock", ["t", "s_t"], ["y"], ngram_size=2, domain=MS_DOMAIN
            ),
        ],
        [_info("x", INT64, [6, 2]), _info("s", FLOAT, [4, 2])],
        [_info("y", FLOAT, [2, 4])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Boxes and scores in _FIXED_INPUTS: the number of selected boxes is the
    # output shape.
    "non_max_suppression": (
        [
            helper.make_node("Transpose", ["s"], ["s_t"], perm=[2, 1, 0]),
            helper.make_node(
                "NonMaxSuppression", ["t", "s_t", "max", "iou", "score"], ["y"]
            ),
        ],
        [_info("x", FLOAT, [4, 6, 1]), _info("s", FLOAT, [6, 2, 1])],
        [_info("y", INT64, [6, 3])],
        [
            _const("max", np.array(3, dtype=np.int64)),
            _const("iou", np.array([0.5], dtype=np.float32)),
            _const("score", np.array(0.0, dtype=np.float32)),
        ],
        {"": 13},
    ),
    # rnn
    # Every input of the recurrent ops is a transpose: X (`t`), the weights, the
    # bias, the peepholes and the initial states, with the layout of X and of
    # the states the attribute `layout` selects.
    "gru": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["r_src"], ["r"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[1, 0]),
            helper.make_node("Transpose", ["h_src"], ["h0"], perm=[1, 0, 2]),
            helper.make_node(
                "GRU",
                ["t", "w", "r", "b", "", "h0"],
                ["y", "y_h"],
                direction="bidirectional",
                hidden_size=3,
                linear_before_reset=1,
            ),
        ],
        [_info("x", FLOAT, [5, 4, 3]), _info("h_src", FLOAT, [4, 2, 3])],
        [_info("y", FLOAT, [3, 2, 4, 3]), _info("y_h", FLOAT, [2, 4, 3])],
        [
            _const("w_src", _ramp((5, 9, 2), np.float32)),
            _const("r_src", _ramp((2, 3, 9), np.float32)[::-1].copy()),
            _const("b_src", _ramp((18, 2), np.float32)),
        ],
        {"": 14},
    ),
    "rnn_batchwise": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["r_src"], ["r"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[1, 0]),
            helper.make_node("Transpose", ["h_src"], ["h0"], perm=[2, 1, 0]),
            helper.make_node(
                "RNN",
                ["t", "w", "r", "b", "", "h0"],
                ["y", "y_h"],
                hidden_size=3,
                layout=1,
            ),
        ],
        [_info("x", FLOAT, [5, 3, 4]), _info("h_src", FLOAT, [3, 1, 4])],
        [_info("y", FLOAT, [4, 3, 1, 3]), _info("y_h", FLOAT, [4, 1, 3])],
        [
            _const("w_src", _ramp((5, 3, 1), np.float32)),
            _const("r_src", _ramp((1, 3, 3), np.float32)),
            _const("b_src", _ramp((6, 1), np.float32)),
        ],
        {"": 14},
    ),
    "lstm": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["r_src"], ["r"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[1, 0]),
            helper.make_node("Transpose", ["h_src"], ["h0"], perm=[1, 0, 2]),
            helper.make_node("Transpose", ["c_src"], ["c0"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["p_src"], ["p"], perm=[1, 0]),
            helper.make_node(
                "LSTM",
                ["t", "w", "r", "b", "", "h0", "c0", "p"],
                ["y", "y_h", "y_c"],
                direction="bidirectional",
                hidden_size=3,
            ),
        ],
        [
            _info("x", FLOAT, [5, 4, 3]),
            _info("h_src", FLOAT, [4, 2, 3]),
            _info("c_src", FLOAT, [3, 4, 2]),
        ],
        [
            _info("y", FLOAT, [3, 2, 4, 3]),
            _info("y_h", FLOAT, [2, 4, 3]),
            _info("y_c", FLOAT, [2, 4, 3]),
        ],
        [
            _const("w_src", _ramp((5, 12, 2), np.float32)),
            _const("r_src", _ramp((2, 3, 12), np.float32)[::-1].copy()),
            _const("b_src", _ramp((24, 2), np.float32)),
            _const("p_src", _ramp((9, 2), np.float32)[::-1].copy()),
        ],
        {"": 14},
    ),
    "lstm_batchwise": (
        [
            helper.make_node("Transpose", ["h_src"], ["h0"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["c_src"], ["c0"], perm=[2, 1, 0]),
            helper.make_node(
                "LSTM",
                ["t", "w", "r", "", "", "h0", "c0"],
                ["y", "y_h", "y_c"],
                hidden_size=3,
                layout=1,
            ),
        ],
        [
            _info("x", FLOAT, [5, 3, 4]),
            _info("h_src", FLOAT, [3, 1, 4]),
            _info("c_src", FLOAT, [3, 1, 4]),
        ],
        [
            _info("y", FLOAT, [4, 3, 1, 3]),
            _info("y_h", FLOAT, [4, 1, 3]),
            _info("y_c", FLOAT, [4, 1, 3]),
        ],
        [
            _const("w", _ramp((1, 12, 5), np.float32)),
            _const("r", _ramp((1, 12, 3), np.float32)),
        ],
        {"": 14},
    ),
    # Per-column scales and zero points, transposed as well. onnxruntime wants
    # one value in all columns of a zero point. One time step: the kernel
    # quantizes X per step, onnxruntime the whole sequence at once.
    "dynamic_quantize_lstm": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["r_src"], ["r"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["ws_src"], ["w_scale"], perm=[1, 0]),
            helper.make_node("Transpose", ["wz_src"], ["w_zero_point"], perm=[1, 0]),
            helper.make_node("Transpose", ["rs_src"], ["r_scale"], perm=[1, 0]),
            helper.make_node("Transpose", ["rz_src"], ["r_zero_point"], perm=[1, 0]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[1, 0]),
            helper.make_node("Transpose", ["h_src"], ["h0"], perm=[1, 0, 2]),
            helper.make_node("Transpose", ["c_src"], ["c0"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["p_src"], ["p"], perm=[1, 0]),
            helper.make_node(
                "DynamicQuantizeLSTM",
                ["t", "w", "r", "b", "", "h0", "c0", "p"]
                + ["w_scale", "w_zero_point", "r_scale", "r_zero_point"],
                ["y", "y_h", "y_c"],
                domain=MS_DOMAIN,
                hidden_size=3,
            ),
        ],
        [
            _info("x", FLOAT, [5, 4, 1]),
            _info("h_src", FLOAT, [4, 1, 3]),
            _info("c_src", FLOAT, [3, 4, 1]),
        ],
        [
            _info("y", FLOAT, [1, 1, 4, 3]),
            _info("y_h", FLOAT, [1, 4, 3]),
            _info("y_c", FLOAT, [1, 4, 3]),
        ],
        [
            _const(
                "w_src",
                (np.arange(60) * 7 % 23 + 120).astype(np.uint8).reshape(12, 5, 1),
            ),
            _const(
                "r_src",
                (np.arange(36) * 5 % 19 + 120).astype(np.uint8).reshape(1, 12, 3),
            ),
            _const(
                "ws_src", (np.arange(12) % 5 + 1).astype(np.float32).reshape(12, 1) / 64
            ),
            _const("wz_src", np.full((12, 1), 128, dtype=np.uint8)),
            _const(
                "rs_src", (np.arange(12) % 4 + 1).astype(np.float32).reshape(12, 1) / 32
            ),
            _const("rz_src", np.full((12, 1), 126, dtype=np.uint8)),
            _const("b_src", _ramp((24, 1), np.float32)),
            _const("p_src", _ramp((9, 1), np.float32)[::-1].copy()),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # The attention memory M, its weights and the initial states are transposes.
    "attn_lstm": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["r_src"], ["r"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[1, 0]),
            helper.make_node("Transpose", ["h_src"], ["h0"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["c_src"], ["c0"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["qw_src"], ["qw"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["mw_src"], ["mw"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["aw_src"], ["aw"], perm=[0, 2, 1]),
            helper.make_node(
                "AttnLSTM",
                ["t", "w", "r", "b", "", "h0", "c0", ""]
                + ["qw", "mw", "v", "m", "", "aw"],
                ["y", "y_h", "y_c"],
                domain=MS_DOMAIN,
                hidden_size=3,
            ),
        ],
        [
            _info("x", FLOAT, [3, 2, 4]),
            _info("h_src", FLOAT, [3, 2, 1]),
            _info("c_src", FLOAT, [3, 2, 1]),
            _info("m_src", FLOAT, [5, 6, 2]),
        ],
        [
            _info("y", FLOAT, [4, 1, 2, 3]),
            _info("y_h", FLOAT, [1, 2, 3]),
            _info("y_c", FLOAT, [1, 2, 3]),
        ],
        [
            _const("w_src", _ramp((5, 12, 1), np.float32)),
            _const("r_src", _ramp((1, 3, 12), np.float32)[::-1].copy()),
            _const("b_src", _ramp((24, 1), np.float32)),
            _const("qw_src", _ramp((1, 4, 3), np.float32)),
            _const("mw_src", _ramp((4, 5, 1), np.float32)[::-1].copy()),
            _const("v_src", _ramp((4, 1), np.float32)),
            _const("aw_src", _ramp((1, 2, 8), np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # cmatmul
    # B is stored as [N, K]; the per-column scale, zero point and bias are read
    # through the view of a 1-D transpose.
    "dynamic_quantize_matmul": (
        [
            helper.make_node("Transpose", ["b_nk"], ["b"], perm=[1, 0]),
            *(
                helper.make_node("Transpose", [f"{name}_src"], [name], perm=[0])
                for name in ("b_scale", "b_zero_point", "bias")
            ),
            helper.make_node(
                "DynamicQuantizeMatMul",
                ["t", "b", "b_scale", "b_zero_point", "bias"],
                ["y"],
                domain=MS_DOMAIN,
            ),
        ],
        [_info("x", FLOAT, [5, 3])],
        [_info("y", FLOAT, [3, 4])],
        [
            _const("b_nk", (np.arange(20) * 7 % 23 - 11).astype(np.int8).reshape(4, 5)),
            _const("b_scale_src", np.array([0.5, 0.25, 1.0, 0.125], dtype=np.float32)),
            _const("b_zero_point_src", np.array([1, -2, 0, 3], dtype=np.int8)),
            _const("bias_src", np.array([0.5, -1.0, 0.25, 2.0], dtype=np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Scalar a_scale and a_zero_point next to per-column ones for B.
    "matmul_integer_to_float": (
        [
            helper.make_node("Transpose", ["b_nk"], ["b"], perm=[1, 0]),
            *(
                helper.make_node("Transpose", [f"{name}_src"], [name], perm=[0])
                for name in ("b_scale", "b_zero_point", "bias")
            ),
            helper.make_node(
                "MatMulIntegerToFloat",
                ["t", "b", "a_scale", "b_scale", "a_zero_point", "b_zero_point"]
                + ["bias"],
                ["y"],
                domain=MS_DOMAIN,
            ),
        ],
        [_info("x", TensorProto.UINT8, [5, 3])],
        [_info("y", FLOAT, [3, 4])],
        [
            _const("b_nk", (np.arange(20) * 7 % 13).astype(np.uint8).reshape(4, 5)),
            *_scales("a", 0.05, 10, np.uint8),
            _const("b_scale_src", np.array([0.5, 0.25, 1.0, 0.125], dtype=np.float32)),
            _const("b_zero_point_src", np.array([1, 2, 0, 3], dtype=np.uint8)),
            _const("bias_src", np.array([0.5, -1.0, 0.25, 2.0], dtype=np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Expert weights declared [E, out, in]; every input is transposed.
    "moe": (
        [
            *(
                helper.make_node("Transpose", [f"{name}_src"], [name], perm=perm)
                for name, perm in (
                    ("router", [1, 0]),
                    ("fc1_w", [2, 1, 0]),
                    ("fc1_b", [1, 0]),
                    ("fc2_w", [2, 1, 0]),
                    ("fc2_b", [1, 0]),
                )
            ),
            helper.make_node(
                "MoE",
                ["t", "router", "fc1_w", "fc1_b", "fc2_w", "fc2_b"],
                ["y"],
                domain=MS_DOMAIN,
                activation_type="relu",
                k=2,
                normalize_routing_weights=1,
            ),
        ],
        [_info("x", FLOAT, [4, 2])],
        [_info("y", FLOAT, [2, 4])],
        [
            _const("router_src", _ramp((3, 2), np.float32)),
            _const("fc1_w_src", _ramp((4, 5, 3), np.float32)),
            _const("fc1_b_src", _ramp((5, 3), np.float32)[::-1].copy()),
            _const("fc2_w_src", _ramp((5, 4, 3), np.float32)[::-1].copy()),
            _const("fc2_b_src", _ramp((4, 3), np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # 4-bit values packed along the last axis of the view, with packed zero
    # points; ids [1, 2] index the rows.
    "gather_block_quantized_packed": (
        [
            *(
                helper.make_node("Transpose", [f"{name}_src"], [name], perm=[1, 0])
                for name in ("ids", "scales", "zero_points")
            ),
            helper.make_node(
                "GatherBlockQuantized",
                ["t", "ids", "scales", "zero_points"],
                ["y"],
                domain=MS_DOMAIN,
                bits=4,
                block_size=16,
                gather_axis=0,
                quantize_axis=1,
            ),
        ],
        [_info("x", TensorProto.UINT8, [4, 3])],
        [_info("y", FLOAT, [1, 2, 8])],
        [
            _const("ids_src", np.array([[2], [0]], dtype=np.int32)),
            _const("scales_src", np.array([[0.5, 0.25, 2.0]], dtype=np.float32)),
            _const("zero_points_src", np.array([[0x03, 0x0A, 0x07]], dtype=np.uint8)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # One value per byte (uint8 quantizes along the last axis); a scalar index.
    "gather_block_quantized_8bit": (
        [
            *(
                helper.make_node("Transpose", [f"{name}_src"], [name], perm=[2, 1, 0])
                for name in ("scales", "zero_points")
            ),
            helper.make_node(
                "GatherBlockQuantized",
                ["t", "ids", "scales", "zero_points"],
                ["y"],
                domain=MS_DOMAIN,
                bits=8,
                block_size=16,
                gather_axis=0,
                quantize_axis=2,
            ),
        ],
        [_info("x", TensorProto.UINT8, [5, 3, 2])],
        [_info("y", FLOAT, [3, 5])],
        [
            _const("ids", np.array(1, dtype=np.int64)),
            _const("scales_src", _ramp((1, 3, 2), np.float32) + 2.0),
            _const(
                "zero_points_src",
                (np.arange(6) * 29 % 256).astype(np.uint8).reshape(1, 3, 2),
            ),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    "fast_gelu": (
        [
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[0]),
            helper.make_node("FastGelu", ["t", "b"], ["y"], domain=MS_DOMAIN),
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [_const("b_src", np.array([0.5, -1.0, 0.25, 2.0], dtype=np.float32))],
        {"": 13, MS_DOMAIN: 1},
    ),
    "bias_gelu": (
        [
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[0]),
            helper.make_node("BiasGelu", ["t", "b"], ["y"], domain=MS_DOMAIN),
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4])],
        [_const("b_src", np.array([0.5, -1.0, 0.25, 2.0], dtype=np.float32))],
        {"": 13, MS_DOMAIN: 1},
    ),
    # numrest
    # Indices and updates are read through views too (indices in _FIXED_INPUTS,
    # without duplicates per row).
    "scatter": (
        [
            helper.make_node("Transpose", ["i_src"], ["i"], perm=[1, 0]),
            helper.make_node("Transpose", ["u_src"], ["u"], perm=[1, 0]),
            helper.make_node("Scatter", ["t", "i", "u"], ["y"], axis=1),
        ],
        [
            _info("x", FLOAT, [3, 4]),
            _info("i_src", INT64, [2, 4]),
            _info("u_src", FLOAT, [2, 4]),
        ],
        [_info("y", FLOAT, [4, 3])],
        [],
        {"": 10},
    ),
    # The cache [batch 2, sequence 5, 4] and the update [2, 3, 4] are views.
    "tensor_scatter": (
        [
            helper.make_node("Transpose", ["u_src"], ["u"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[0]),
            helper.make_node("TensorScatter", ["t", "u", "w"], ["y"]),
        ],
        [
            _info("x", FLOAT, [4, 5, 2]),
            _info("u_src", FLOAT, [4, 3, 2]),
            _info("w_src", INT64, [2]),
        ],
        [_info("y", FLOAT, [2, 5, 4])],
        [],
        {"": 24},
    ),
    # The scalars are read through (identity) views too.
    "dropout": (
        [
            helper.make_node("Transpose", ["r_src"], ["r"]),
            helper.make_node("Transpose", ["m_src"], ["m"]),
            helper.make_node("Dropout", ["t", "r", "m"], ["y", "mask"]),
        ],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [3, 2]), _info("mask", TensorProto.BOOL, [3, 2])],
        [
            _const("r_src", np.array(0.25, dtype=np.float32)),
            _const("m_src", np.array(False)),
        ],
        {"": 13},
    ),
    "image_scaler": (
        [helper.make_node("ImageScaler", ["t"], ["y"], scale=2.0, bias=[1.0, -0.5])],
        [_info("x", FLOAT, [4, 3, 2, 1])],
        [_info("y", FLOAT, [1, 2, 3, 4])],
        [],
        {"": 7},
    ),
    # A batch of 2 real signals of length 16; the other inputs are read through
    # (identity) views too.
    "stft": (
        [
            helper.make_node("Transpose", ["s_src"], ["s"]),
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[0]),
            helper.make_node("Transpose", ["n_src"], ["n"]),
            helper.make_node("STFT", ["t", "s", "w", "n"], ["y"]),
        ],
        [_info("x", FLOAT, [1, 16, 2])],
        [_info("y", FLOAT, [2, 3, 5, 2])],
        [
            _const("s_src", np.array(4, dtype=np.int64)),
            _const("w_src", np.hanning(8).astype(np.float32)),
            _const("n_src", np.array(8, dtype=np.int64)),
        ],
        {"": 17},
    ),
    # 3 complex signals of length 5; the axis is a graph input (_FIXED_INPUTS).
    "dft_runtime_axis": (
        [
            helper.make_node("Transpose", ["axis"], ["a"]),
            helper.make_node("DFT", ["t", "", "a"], ["y"]),
        ],
        [_info("x", FLOAT, [2, 5, 3]), _info("axis", INT64, [])],
        [_info("y", FLOAT, [3, 5, 2])],
        [],
        {"": 20},
    ),
    "det": (
        [helper.make_node("Det", ["t"], ["y"])],
        [_info("x", FLOAT, [3, 3, 2])],
        [_info("y", FLOAT, [2])],
        [],
        {"": 11},
    ),
    "inverse": (
        [helper.make_node("Inverse", ["t"], ["y"], domain=MS_DOMAIN)],
        [_info("x", FLOAT, [3, 3, 2])],
        [_info("y", FLOAT, [2, 3, 3])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    "cdist": (
        [
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[1, 0]),
            helper.make_node(
                "CDist", ["t", "b"], ["y"], domain=MS_DOMAIN, metric="euclidean"
            ),
        ],
        [_info("x", FLOAT, [3, 4]), _info("b_src", FLOAT, [3, 2])],
        [_info("y", FLOAT, [4, 2])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # The cost matrix is fixed (_FIXED_INPUTS): the path length is its shape.
    "dynamic_time_warping": (
        [helper.make_node("DynamicTimeWarping", ["t"], ["y"], domain=MS_DOMAIN)],
        [_info("x", FLOAT, [5, 4])],
        [_info("y", TensorProto.INT32, [2, 6])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Scores [N 2, C 4, d1 3] and targets [2, 3] are views.
    "negative_log_likelihood_loss": (
        [
            helper.make_node("Transpose", ["c_src"], ["c"], perm=[1, 0]),
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[0]),
            helper.make_node(
                "NegativeLogLikelihoodLoss", ["t", "c", "w"], ["y"], reduction="none"
            ),
        ],
        [_info("x", FLOAT, [3, 4, 2]), _info("c_src", INT64, [3, 2])],
        [_info("y", FLOAT, [2, 3])],
        [_const("w_src", np.array([0.5, 1.0, 2.0, -1.0], dtype=np.float32))],
        {"": 13},
    ),
    "softmax_cross_entropy_loss": (
        [
            helper.make_node("Transpose", ["c_src"], ["c"], perm=[1, 0]),
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[0]),
            helper.make_node(
                "SoftmaxCrossEntropyLoss", ["t", "c", "w"], ["y", "log_prob"]
            ),
        ],
        [_info("x", FLOAT, [3, 4, 2]), _info("c_src", INT64, [3, 2])],
        [_info("y", FLOAT, []), _info("log_prob", FLOAT, [2, 4, 3])],
        [_const("w_src", np.array([0.5, 1.0, 2.0, -1.0], dtype=np.float32))],
        {"": 13},
    ),
    # resample
    "resize_cubic_scales": (
        [helper.make_node("Resize", ["t", "", "scales"], ["y"], mode="cubic")],
        [_info("x", FLOAT, [6, 4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 6, 3])],
        [_const("scales", np.array([1.0, 1.0, 1.5, 0.5], dtype=np.float32))],
        {"": 13},
    ),
    # A Transpose with perm [0] gives a 1-D input a view: the roi here, `size`,
    # `shape`, the batch indices and `box_ind` below.
    "resize_crop_sizes": (
        [
            helper.make_node("Transpose", ["roi_src"], ["roi"], perm=[0]),
            helper.make_node(
                "Resize",
                ["t", "roi", "", "sizes"],
                ["y"],
                mode="linear",
                coordinate_transformation_mode="tf_crop_and_resize",
            ),
        ],
        [_info("x", FLOAT, [6, 4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 3, 5])],
        [
            _const(
                "roi_src",
                np.array([0, 0, 0.1, 0.2, 1, 1, 0.9, 0.8], dtype=np.float32),
            ),
            _const("sizes", np.array([2, 3, 3, 5], dtype=np.int64)),
        ],
        {"": 13},
    ),
    # The grid [2, 3, 4, 2] is a transpose too.
    "grid_sample": (
        [
            helper.make_node("Transpose", ["g_src"], ["g"], perm=[3, 2, 1, 0]),
            helper.make_node("GridSample", ["t", "g"], ["y"]),
        ],
        [_info("x", FLOAT, [5, 4, 3, 2]), _info("g_src", FLOAT, [2, 4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 3, 4])],
        [],
        {"": 16},
    ),
    "affine_grid_3d": (
        [
            helper.make_node("Transpose", ["size_src"], ["size"], perm=[0]),
            helper.make_node("AffineGrid", ["t", "size"], ["y"]),
        ],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4, 5, 3])],
        [_const("size_src", np.array([2, 1, 3, 4, 5], dtype=np.int64))],
        {"": 20},
    ),
    # Pads axes 0 and 2, crops axis 1.
    "center_crop_pad": (
        [
            helper.make_node("Transpose", ["shape_src"], ["shape"], perm=[0]),
            helper.make_node("CenterCropPad", ["t", "shape"], ["y"]),
        ],
        [_info("x", FLOAT, [4, 5, 2])],
        [_info("y", FLOAT, [3, 3, 6])],
        [_const("shape_src", np.array([3, 3, 6], dtype=np.int64))],
        {"": 18},
    ),
    "depth_to_space": (
        [helper.make_node("DepthToSpace", ["t"], ["y"], blocksize=2, mode="CRD")],
        [_info("x", FLOAT, [3, 2, 8, 1])],
        [_info("y", FLOAT, [1, 2, 4, 6])],
        [],
        {"": 13},
    ),
    "space_to_depth": (
        [helper.make_node("SpaceToDepth", ["t"], ["y"], blocksize=2)],
        [_info("x", FLOAT, [6, 4, 2, 1])],
        [_info("y", FLOAT, [1, 8, 2, 3])],
        [],
        {"": 13},
    ),
    "unfold_tensor": (
        [
            helper.make_node(
                "UnfoldTensor", ["t"], ["y"], dim=1, size=2, step=2, domain=MS_DOMAIN
            )
        ],
        [_info("x", FLOAT, [3, 5, 2])],
        [_info("y", FLOAT, [2, 2, 3, 2])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # The mask is a transpose too.
    "maxpool_with_mask": (
        [
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "MaxpoolWithMask",
                ["t", "m"],
                ["y"],
                kernel_shape=[2, 2],
                strides=[1, 1],
                domain=MS_DOMAIN,
            ),
        ],
        [
            _info("x", FLOAT, [5, 4, 2, 1]),
            _info("m_src", TensorProto.INT32, [5, 4, 2, 1]),
        ],
        [_info("y", FLOAT, [1, 2, 3, 4])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # The indices (values in _FIXED_INPUTS) are a transpose too.
    "max_unpool": (
        [
            helper.make_node("Transpose", ["i_src"], ["i"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "MaxUnpool", ["t", "i"], ["y"], kernel_shape=[2, 2], strides=[2, 2]
            ),
        ],
        [_info("x", FLOAT, [3, 2, 2, 1]), _info("i_src", INT64, [3, 2, 2, 1])],
        [_info("y", FLOAT, [1, 2, 4, 6])],
        [],
        {"": 13},
    ),
    # The rois and batch indices (values in _FIXED_INPUTS) are transposes too.
    "roi_align": (
        [
            helper.make_node("Transpose", ["rois_src"], ["rois"], perm=[1, 0]),
            helper.make_node("Transpose", ["bi_src"], ["batch_indices"], perm=[0]),
            helper.make_node(
                "RoiAlign",
                ["t", "rois", "batch_indices"],
                ["y"],
                output_height=2,
                output_width=3,
                sampling_ratio=2,
            ),
        ],
        [
            _info("x", FLOAT, [6, 5, 3, 2]),
            _info("rois_src", FLOAT, [4, 3]),
            _info("bi_src", INT64, [3]),
        ],
        [_info("y", FLOAT, [3, 3, 2, 3])],
        [],
        {"": 16},
    ),
    "crop_and_resize": (
        [
            helper.make_node("Transpose", ["rois_src"], ["rois"], perm=[1, 0]),
            helper.make_node("Transpose", ["box_src"], ["box_ind"], perm=[0]),
            helper.make_node(
                "CropAndResize",
                ["t", "rois", "box_ind", "crop_size"],
                ["y"],
                domain=MS_DOMAIN,
            ),
        ],
        [
            _info("x", FLOAT, [5, 4, 3, 2]),
            _info("rois_src", FLOAT, [4, 2]),
            _info("box_src", TensorProto.INT32, [2]),
        ],
        [_info("y", FLOAT, [2, 3, 3, 4])],
        [_const("crop_size", np.array([3, 4], dtype=np.int32))],
        {"": 13, MS_DOMAIN: 1},
    ),
    # mlrest
    # The optimizers read `t` as several tensors; x is positive
    # (_FIXED_INPUTS), since the accumulators go into a square root.
    "adam": (
        [
            helper.make_node(
                "Adam",
                ["rate", "step", "t", "g", "v", "t"],
                ["x_new", "v_new", "h_new"],
                domain="ai.onnx.preview.training",
                alpha=0.9,
                beta=0.8,
                norm_coefficient=0.1,
                norm_coefficient_post=0.05,
            )
        ],
        [
            _info("x", FLOAT, [2, 3, 4]),
            _info("g", FLOAT, [4, 3, 2]),
            _info("v", FLOAT, [4, 3, 2]),
        ],
        [_info(name, FLOAT, [4, 3, 2]) for name in ("x_new", "v_new", "h_new")],
        [
            _const("rate", np.array(0.1, dtype=np.float32)),
            _const("step", np.array(3, dtype=np.int64)),
        ],
        {"": 13, "ai.onnx.preview.training": 1},
    ),
    "adagrad": (
        [
            helper.make_node(
                "Adagrad",
                ["rate", "step", "a", "t", "t"],
                ["a_new", "h_new"],
                domain="ai.onnx.preview.training",
                decay_factor=0.1,
                norm_coefficient=0.01,
            )
        ],
        [_info("x", FLOAT, [2, 3, 4]), _info("a", FLOAT, [4, 3, 2])],
        [_info(name, FLOAT, [4, 3, 2]) for name in ("a_new", "h_new")],
        [
            _const("rate", np.array(0.1, dtype=np.float32)),
            _const("step", np.array(3, dtype=np.int64)),
        ],
        {"": 13, "ai.onnx.preview.training": 1},
    ),
    "momentum": (
        [
            helper.make_node(
                "Momentum",
                ["rate", "step", "t", "g", "t"],
                ["x_new", "v_new"],
                domain="ai.onnx.preview.training",
                alpha=0.9,
                beta=0.1,
                mode="nesterov",
                norm_coefficient=0.01,
            )
        ],
        [_info("x", FLOAT, [2, 3, 4]), _info("g", FLOAT, [4, 3, 2])],
        [_info(name, FLOAT, [4, 3, 2]) for name in ("x_new", "v_new")],
        [
            _const("rate", np.array(0.1, dtype=np.float32)),
            _const("step", np.array(3, dtype=np.int64)),
        ],
        {"": 13, "ai.onnx.preview.training": 1},
    ),
    # Three rows of four features; the splits test features 2 and 3.
    "tree_ensemble_classifier": (
        [
            helper.make_node(
                "TreeEnsembleClassifier",
                ["t"],
                ["label", "probabilities"],
                domain="ai.onnx.ml",
                classlabels_int64s=[10, 20, 30],
                nodes_treeids=[0, 0, 0, 0, 0],
                nodes_nodeids=[0, 1, 2, 3, 4],
                nodes_featureids=[2, 0, 3, 0, 0],
                nodes_modes=["BRANCH_LEQ", "LEAF", "BRANCH_GT", "LEAF", "LEAF"],
                nodes_values=[0.0, 0.0, 0.25, 0.0, 0.0],
                nodes_truenodeids=[1, 0, 3, 0, 0],
                nodes_falsenodeids=[2, 0, 4, 0, 0],
                class_treeids=[0, 0, 0],
                class_nodeids=[1, 3, 4],
                class_ids=[0, 1, 2],
                class_weights=[1.0, 2.0, 3.0],
            )
        ],
        [_info("x", FLOAT, [4, 3])],
        [_info("label", INT64, [3]), _info("probabilities", FLOAT, [3, 3])],
        [],
        {"": 13, "ai.onnx.ml": 3},
    ),
    "tree_ensemble": (
        [
            helper.make_node(
                "TreeEnsemble",
                ["t"],
                ["y"],
                domain="ai.onnx.ml",
                aggregate_function=1,
                post_transform=0,
                n_targets=2,
                tree_roots=[0],
                nodes_featureids=[2, 3],
                nodes_modes=numpy_helper.from_array(
                    np.array([0, 3], dtype=np.uint8), "nodes_modes"
                ),
                nodes_splits=numpy_helper.from_array(
                    np.array([0.0, 0.25], dtype=np.float32), "nodes_splits"
                ),
                nodes_truenodeids=[0, 1],
                nodes_trueleafs=[1, 1],
                nodes_falsenodeids=[1, 2],
                nodes_falseleafs=[0, 1],
                leaf_targetids=[0, 1, 0],
                leaf_weights=numpy_helper.from_array(
                    np.array([1.5, 2.5, -3.5], dtype=np.float32), "leaf_weights"
                ),
            )
        ],
        [_info("x", FLOAT, [4, 3])],
        [_info("y", FLOAT, [3, 2])],
        [],
        {"": 13, "ai.onnx.ml": 5},
    ),
    "label_encoder": (
        [
            helper.make_node(
                "LabelEncoder",
                ["t"],
                ["y"],
                domain="ai.onnx.ml",
                keys_int64s=[0, 1, 2, 3],
                values_floats=[0.5, 1.5, 2.5, 3.5],
                default_float=-1.0,
            )
        ],
        [_info("x", INT64, [2, 3])],
        [_info("y", FLOAT, [3, 2])],
        [],
        {"": 13, "ai.onnx.ml": 2},
    ),
    "array_feature_extractor": (
        [
            helper.make_node(
                "ArrayFeatureExtractor", ["t", "indices"], ["y"], domain="ai.onnx.ml"
            )
        ],
        [_info("x", FLOAT, [4, 3])],
        [_info("y", FLOAT, [3, 2])],
        [_const("indices", np.array([3, 1], dtype=np.int64))],
        {"": 13, "ai.onnx.ml": 1},
    ),
    "array_feature_extractor_indices": (
        [
            helper.make_node(
                "ArrayFeatureExtractor", ["data", "t"], ["y"], domain="ai.onnx.ml"
            )
        ],
        [_info("x", INT64, [3, 2])],
        [_info("y", FLOAT, [2, 6])],
        [_const("data", _ramp((2, 4), np.float32))],
        {"": 13, "ai.onnx.ml": 1},
    ),
    "tfidf_vectorizer": (
        [
            helper.make_node(
                "TfIdfVectorizer",
                ["t"],
                ["y"],
                mode="TFIDF",
                min_gram_length=1,
                max_gram_length=2,
                max_skip_count=1,
                ngram_counts=[0, 3],
                ngram_indexes=[0, 1, 2, 3, 4],
                pool_int64s=[1, 2, 3, 1, 2, 2, 3],
                weights=[0.5, 1.0, 1.5, 2.0, 2.5],
            )
        ],
        [_info("x", INT64, [6, 2])],
        [_info("y", FLOAT, [2, 5])],
        [],
        {"": 13},
    ),
    "eye_like": (
        [
            helper.make_node("EyeLike", ["t"], ["e"], k=1),
            helper.make_node("Relu", ["t"], ["y"]),
        ],
        [_info("x", FLOAT, [2, 3])],
        [_info("e", FLOAT, [3, 2]), _info("y", FLOAT, [3, 2])],
        [],
        {"": 13},
    ),
    "murmur_hash3": (
        [
            helper.make_node(
                "MurmurHash3", ["t"], ["y"], domain=MS_DOMAIN, seed=7, positive=0
            )
        ],
        [_info("x", TensorProto.INT32, [2, 3])],
        [_info("y", TensorProto.INT32, [3, 2])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    "sample_op": (
        [helper.make_node("SampleOp", ["t"], ["y"], domain=MS_DOMAIN)],
        [_info("x", FLOAT, [2, 3])],
        [_info("y", FLOAT, [3, 2])],
        [],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Words of five characters 1..5 (_FIXED_INPUTS): the kernel does not treat
    # character 0 as padding the way ORT does.
    "word_conv_embedding": (
        [
            helper.make_node(
                "WordConvEmbedding", ["t", "w", "b", "c"], ["y"], domain=MS_DOMAIN
            )
        ],
        [_info("x", TensorProto.INT32, [5, 2])],
        [_info("y", FLOAT, [2, 3])],
        [
            _const("w", _ramp((3, 1, 2, 4), np.float32)),
            _const("b", np.array([0.1, -0.2, 0.3], dtype=np.float32)),
            _const("c", _ramp((6, 4), np.float32)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # The token inputs are vectors: `t` is a rank-1 Transpose.
    "bifurcation_detector": (
        [
            helper.make_node(
                "BifurcationDetector",
                ["t", "cur", "prev", "pred"],
                ["tokens", "suffix"],
                domain=MS_DOMAIN,
                min_ngram_size=1,
                max_ngram_size=3,
            )
        ],
        [_info("x", INT64, [6])],
        [_info("tokens", INT64, [5]), _info("suffix", INT64, [])],
        [
            _const("cur", np.array([1, 2], dtype=np.int64)),
            _const("prev", np.array(1, dtype=np.int64)),
            _const("pred", np.array([4, 5, 8, 3, 3, 3], dtype=np.int64)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # attn
    # Every input with more than one axis is transposed: q [2,3,4,5] (4-D
    # heads), k and v with 6 new positions, past key/value with one, an
    # additive mask over the 7 positions.
    "attention": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node("Transpose", ["pk_src"], ["pk"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["pv_src"], ["pv"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "Attention",
                ["t", "k", "v", "m", "pk", "pv"],
                ["y", "present_key", "present_value"],
            ),
        ],
        [
            _info("x", FLOAT, [5, 4, 3, 2]),
            _info("k_src", FLOAT, [5, 6, 3, 2]),
            _info("v_src", FLOAT, [7, 6, 3, 2]),
            _info("m_src", FLOAT, [7, 4]),
            _info("pk_src", FLOAT, [5, 1, 3, 2]),
            _info("pv_src", FLOAT, [7, 1, 3, 2]),
        ],
        [
            _info("y", FLOAT, [2, 3, 4, 7]),
            _info("present_key", FLOAT, [2, 3, 7, 5]),
            _info("present_value", FLOAT, [2, 3, 7, 7]),
        ],
        [],
        {"": 23},
    ),
    # Rank-3 query, key and value: the heads are packed into the last axis.
    "attention_3d": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[2, 1, 0]),
            helper.make_node(
                "Attention",
                ["t", "k", "v"],
                ["y"],
                q_num_heads=4,
                kv_num_heads=2,
                is_causal=1,
            ),
        ],
        [
            _info("x", FLOAT, [12, 5, 2]),
            _info("k_src", FLOAT, [6, 5, 2]),
            _info("v_src", FLOAT, [10, 5, 2]),
        ],
        [_info("y", FLOAT, [2, 5, 20])],
        [],
        {"": 23},
    ),
    # Fused QKV projection with a transposed weight, a 2-D mask over the
    # 5 = 1 + 4 positions and past.
    "ms_attention": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node("Transpose", ["p_src"], ["p"], perm=[4, 3, 2, 1, 0]),
            helper.make_node(
                "Attention",
                ["t", "w", "bias", "m", "p"],
                ["y", "present"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        [
            _info("x", FLOAT, [10, 4, 3]),
            _info("w_src", FLOAT, [30, 10]),
            _info("p_src", FLOAT, [5, 1, 2, 3, 2]),
        ],
        [_info("y", FLOAT, [3, 4, 10]), _info("present", FLOAT, [2, 3, 2, 5, 5])],
        [
            _const("bias", _ramp((30,), np.float32)),
            _const(
                "m_src",
                (np.arange(15) % 3 != 1).astype(np.int32).reshape(5, 3),
            ),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # ORT rejects past together with an additive bias (extra_add_qk); a 3-D mask.
    "ms_attention_bias": (
        [
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["e_src"], ["e"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "Attention",
                ["t", "w", "bias", "m", "", "e"],
                ["y"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        [
            _info("x", FLOAT, [10, 4, 3]),
            _info("e_src", FLOAT, [4, 4, 2, 3]),
        ],
        [_info("y", FLOAT, [3, 4, 10])],
        [
            _const("w", _ramp((10, 30), np.float32)),
            _const("bias", _ramp((30,), np.float32)),
            _const(
                "m_src",
                (np.arange(48) % 3 != 1).astype(np.int32).reshape(4, 4, 3),
            ),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Key and value in the BNSH layout, a key padding mask and an attention bias.
    "multihead_attention": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "MultiHeadAttention",
                ["t", "k", "v", "", "m", "b"],
                ["y"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        [
            _info("x", FLOAT, [8, 4, 3]),
            _info("k_src", FLOAT, [4, 5, 2, 3]),
            _info("v_src", FLOAT, [4, 5, 2, 3]),
            _info("b_src", FLOAT, [5, 4, 2, 3]),
        ],
        [_info("y", FLOAT, [3, 4, 8])],
        [
            _const(
                "m_src",
                (np.arange(15) % 3 != 1).astype(np.int32).reshape(5, 3),
            )
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Packed key and value with a QKV bias and a past cache of one position.
    "multihead_attention_past": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["pk_src"], ["pk"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["pv_src"], ["pv"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "MultiHeadAttention",
                ["t", "k", "v", "bias", "", "", "pk", "pv"],
                ["y", "present_key", "present_value"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        [
            _info("x", FLOAT, [8, 4, 3]),
            _info("k_src", FLOAT, [8, 4, 3]),
            _info("v_src", FLOAT, [8, 4, 3]),
            _info("pk_src", FLOAT, [4, 1, 2, 3]),
            _info("pv_src", FLOAT, [4, 1, 2, 3]),
        ],
        [
            _info("y", FLOAT, [3, 4, 8]),
            _info("present_key", FLOAT, [3, 2, 5, 4]),
            _info("present_value", FLOAT, [3, 2, 5, 4]),
        ],
        [_const("bias", _ramp((24,), np.float32))],
        {"": 13, MS_DOMAIN: 1},
    ),
    # A decode step of batch 2 (ORT takes several new tokens with past only for
    # batch 1): 6 query and 3 key/value heads of size 16, a past of 4 (5 and 4
    # valid positions), seqlens_k [1, 2], rotary with position ids and an
    # attention bias per head.
    "group_query_attention": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["pk_src"], ["pk"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["pv_src"], ["pv"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["cos_src"], ["cos"], perm=[1, 0]),
            helper.make_node("Transpose", ["sin_src"], ["sin"], perm=[1, 0]),
            helper.make_node("Transpose", ["pos_src"], ["pos"], perm=[1, 0]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["sl_src"], ["sl"], perm=[1, 0]),
            helper.make_node(
                "GroupQueryAttention",
                ["t", "k", "v", "pk", "pv", "sl", "total_len"]
                + ["cos", "sin", "pos", "b"],
                ["y", "present_key", "present_value"],
                domain=MS_DOMAIN,
                num_heads=6,
                kv_num_heads=3,
                do_rotary=1,
            ),
        ],
        [
            _info("x", FLOAT, [96, 1, 2]),
            _info("k_src", FLOAT, [48, 1, 2]),
            _info("v_src", FLOAT, [48, 1, 2]),
            _info("pk_src", FLOAT, [16, 4, 3, 2]),
            _info("pv_src", FLOAT, [16, 4, 3, 2]),
            _info("b_src", FLOAT, [5, 1, 6, 1]),
        ],
        [
            _info("y", FLOAT, [2, 1, 96]),
            _info("present_key", FLOAT, [2, 3, 5, 16]),
            _info("present_value", FLOAT, [2, 3, 5, 16]),
        ],
        [
            _const("sl_src", np.array([[4], [3]], dtype=np.int32)),
            _const("total_len", np.array([5], dtype=np.int32)),
            _const("cos_src", np.cos(_ramp((8, 9), np.float32))),
            _const("sin_src", np.sin(_ramp((8, 9), np.float32))),
            _const("pos_src", np.array([[4, 3]], dtype=np.int64)),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Gated delta rule with a decay per key element and a beta per head; the
    # decay is a log factor (negative), beta lies in [0, 1].
    "linear_attention": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["s_src"], ["s"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["d_src"], ["d"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[2, 1, 0]),
            helper.make_node(
                "LinearAttention",
                ["t", "k", "v", "s", "d", "b"],
                ["y", "present_state"],
                domain=MS_DOMAIN,
                q_num_heads=4,
                kv_num_heads=2,
                update_rule="gated_delta",
                chunk_size=64,
                scale=0.5,
            ),
        ],
        [
            _info("x", FLOAT, [20, 4, 3]),
            _info("k_src", FLOAT, [10, 4, 3]),
            _info("v_src", FLOAT, [12, 4, 3]),
            _info("s_src", FLOAT, [6, 5, 2, 3]),
        ],
        [
            _info("y", FLOAT, [3, 4, 24]),
            _info("present_state", FLOAT, [3, 2, 5, 6]),
        ],
        [
            _const("d_src", -np.abs(_ramp((10, 4, 3), np.float32))),
            _const("b_src", np.abs(_ramp((2, 4, 3), np.float32)) / 2),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # uint8 input and weight, a 2-D mask over the 7 = 1 + 6 positions, past.
    "qattention": (
        [
            helper.make_node("Transpose", ["w_src"], ["w"], perm=[1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node("Transpose", ["p_src"], ["p"], perm=[4, 3, 2, 1, 0]),
            helper.make_node(
                "QAttention",
                [
                    "t",
                    "w",
                    "bias",
                    "input_scale",
                    "weight_scale",
                    "m",
                    "input_zero_point",
                    "weight_zero_point",
                    "p",
                ],
                ["y", "present"],
                domain=MS_DOMAIN,
                num_heads=3,
            ),
        ],
        [
            _info("x", TensorProto.UINT8, [12, 6, 5]),
            _info("w_src", TensorProto.UINT8, [36, 12]),
            _info("p_src", FLOAT, [4, 1, 3, 5, 2]),
        ],
        [_info("y", FLOAT, [5, 6, 12]), _info("present", FLOAT, [2, 5, 3, 7, 4])],
        [
            _const("bias", _ramp((36,), np.float32)),
            _const("input_scale", np.array(0.05, dtype=np.float32)),
            _const("weight_scale", np.array(0.1, dtype=np.float32)),
            _const("input_zero_point", np.array(3, dtype=np.uint8)),
            _const("weight_zero_point", np.array(4, dtype=np.uint8)),
            _const(
                "m_src",
                (np.arange(35) % 3 != 1).astype(np.int32).reshape(7, 5),
            ),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # X [2,3,4,6] (batch, heads, positions, head size) with position ids into
    # caches of 9 rows.
    "rotary_embedding": (
        [
            helper.make_node("Transpose", ["cos_src"], ["cos"], perm=[1, 0]),
            helper.make_node("Transpose", ["sin_src"], ["sin"], perm=[1, 0]),
            helper.make_node("Transpose", ["pos_src"], ["pos"], perm=[1, 0]),
            helper.make_node("RotaryEmbedding", ["t", "cos", "sin", "pos"], ["y"]),
        ],
        [_info("x", FLOAT, [6, 4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4, 6])],
        [
            _const("cos_src", np.cos(_ramp((3, 9), np.float32))),
            _const("sin_src", np.sin(_ramp((3, 9), np.float32))),
            _const(
                "pos_src", np.array([[0, 8], [3, 2], [7, 5], [1, 6]], dtype=np.int64)
            ),
        ],
        {"": 23},
    ),
    # Without position ids the caches are [batch, positions, head size / 2].
    "rotary_embedding_without_position_ids": (
        [
            helper.make_node("Transpose", ["cos_src"], ["cos"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["sin_src"], ["sin"], perm=[2, 1, 0]),
            helper.make_node(
                "RotaryEmbedding", ["t", "cos", "sin"], ["y"], interleaved=1
            ),
        ],
        [_info("x", FLOAT, [6, 4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 4, 6])],
        [
            _const("cos_src", np.cos(_ramp((3, 4, 2), np.float32))),
            _const("sin_src", np.sin(_ramp((3, 4, 2), np.float32))),
        ],
        {"": 23},
    ),
    # The contrib op on a rank-3 input [batch, positions, heads * head size].
    "ms_rotary_embedding": (
        [
            helper.make_node("Transpose", ["pos_src"], ["pos"], perm=[1, 0]),
            helper.make_node("Transpose", ["cos_src"], ["cos"], perm=[1, 0]),
            helper.make_node("Transpose", ["sin_src"], ["sin"], perm=[1, 0]),
            helper.make_node(
                "RotaryEmbedding",
                ["t", "pos", "cos", "sin"],
                ["y"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        [_info("x", FLOAT, [12, 4, 3])],
        [_info("y", FLOAT, [3, 4, 12])],
        [
            _const(
                "pos_src",
                np.array([[0, 8, 2], [3, 2, 4], [7, 5, 6], [1, 6, 8]], dtype=np.int64),
            ),
            _const("cos_src", np.cos(_ramp((3, 9), np.float32))),
            _const("sin_src", np.sin(_ramp((3, 9), np.float32))),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Cross attention: key and value [batch, heads, positions, head size].
    "decoder_masked_mha_cross": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node(
                "DecoderMaskedMultiHeadAttention",
                ["t", "k", "v", "m"],
                ["y"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        [
            _info("x", FLOAT, [8, 1, 3]),
            _info("k_src", FLOAT, [4, 5, 2, 3]),
            _info("v_src", FLOAT, [4, 5, 2, 3]),
        ],
        [_info("y", FLOAT, [3, 1, 8])],
        [
            _const(
                "m_src",
                (np.arange(15) % 3 != 1).astype(np.int32).reshape(5, 3),
            )
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Self attention on a shared cache of 6 rows after 3 past positions.
    "decoder_masked_mha_self": (
        [
            helper.make_node("Transpose", ["k_src"], ["k"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["v_src"], ["v"], perm=[2, 1, 0]),
            helper.make_node("Transpose", ["m_src"], ["m"], perm=[1, 0]),
            helper.make_node("Transpose", ["b_src"], ["b"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["pk_src"], ["pk"], perm=[3, 2, 1, 0]),
            helper.make_node("Transpose", ["pv_src"], ["pv"], perm=[3, 2, 1, 0]),
            helper.make_node(
                "DecoderMaskedMultiHeadAttention",
                ["t", "k", "v", "m", "b", "pk", "pv", "past_len"],
                ["y", "present_key", "present_value"],
                domain=MS_DOMAIN,
                num_heads=2,
                past_present_share_buffer=1,
            ),
        ],
        [
            _info("x", FLOAT, [8, 1, 3]),
            _info("k_src", FLOAT, [8, 1, 3]),
            _info("v_src", FLOAT, [8, 1, 3]),
            _info("b_src", FLOAT, [4, 1, 1, 1]),
            _info("pk_src", FLOAT, [4, 6, 2, 3]),
            _info("pv_src", FLOAT, [4, 6, 2, 3]),
        ],
        [
            _info("y", FLOAT, [3, 1, 8]),
            _info("present_key", FLOAT, [3, 2, 6, 4]),
            _info("present_value", FLOAT, [3, 2, 6, 4]),
        ],
        [
            _const("past_len", np.array([3], dtype=np.int32)),
            _const(
                "m_src",
                (np.arange(12) % 3 != 1).astype(np.int32).reshape(4, 3),
            ),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
    # Kernels whose views other tests covered before the cases above.
    "matmul": (
        [helper.make_node("MatMul", ["t", "w"], ["y"])],
        [_info("x", FLOAT, [4, 3, 2])],
        [_info("y", FLOAT, [2, 3, 5])],
        [_const("w", _ramp((4, 5), np.float32))],
        {"": 13},
    ),
    "matmul_integer": (
        [helper.make_node("MatMulInteger", ["t", "w", "a_zp"], ["y"])],
        [_info("x", TensorProto.UINT8, [4, 3])],
        [_info("y", TensorProto.INT32, [3, 2])],
        [
            _const("w", np.arange(8, dtype=np.uint8).reshape(4, 2)),
            _const("a_zp", np.array(2, dtype=np.uint8)),
        ],
        {"": 13},
    ),
    "where": (
        [helper.make_node("Where", ["c", "t", "z"], ["y"])],
        [_info("x", FLOAT, [3, 2]), _info("c", TensorProto.BOOL, [2, 1])],
        [_info("y", FLOAT, [2, 3])],
        [_const("z", _ramp((3,), np.float32))],
        {"": 13},
    ),
    "pow": (
        [helper.make_node("Pow", ["t", "e"], ["y"])],
        [_info("x", FLOAT, [3, 2])],
        [_info("y", FLOAT, [2, 3])],
        [_const("e", np.array([2.0, 1.0, 3.0], dtype=np.float32))],
        {"": 13},
    ),
    "qlinear_where": (
        [
            helper.make_node(
                "QLinearWhere",
                ["c", "t", "x_scale", "x_zero_point", "z", "z_scale"]
                + ["z_zero_point", "y_scale", "y_zero_point"],
                ["y"],
                domain=MS_DOMAIN,
            )
        ],
        [_info("x", TensorProto.UINT8, [3, 2]), _info("c", TensorProto.BOOL, [2, 3])],
        [_info("y", TensorProto.UINT8, [2, 3])],
        [
            _const("z", np.array([10, 20, 30], dtype=np.uint8)),
            *_scales("x", 0.5, 3, np.uint8),
            *_scales("z", 0.25, 1, np.uint8),
            *_scales("y", 0.75, 2, np.uint8),
        ],
        {"": 13, MS_DOMAIN: 1},
    ),
}

# Inputs that cannot be drawn at random: the output shape depends on them, or
# the case needs values that make a wrong subscript visible.
_EMBED_IDS = {
    "x": np.array([[0, 5, 2], [3, 1, 4]], dtype=np.int32),
    "g_src": np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int32),
}
_FIXED_INPUTS = {
    "reduce_runtime_axes": {"axes": np.array([0, 2], dtype=np.int64)},
    "embed_layer_normalization": _EMBED_IDS,
    "qembed_layer_normalization": {
        **_EMBED_IDS,
        "m_src": np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int32),
    },
    "slice_runtime_starts": {
        "starts": np.array([1, 2], dtype=np.int64),
        "ends": np.array([5, -4], dtype=np.int64),
    },
    # scan
    "cumprod_runtime_axis": {"axis": np.array(1, dtype=np.int64)},
    "reverse_sequence": {"lens": np.array([4, 1, 3], dtype=np.int64)},
    "nonzero": {
        "x": (np.arange(24) % 3 == 0).astype(np.float32).reshape(2, 3, 4)
        * np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    },
    "non_max_suppression": {
        "x": np.array(
            [[0, 0, 1, 1], [0, 0.1, 1, 1.1], [0, -0.1, 1, 0.9]]
            + [[0, 10, 1, 11], [0, 10.1, 1, 11.1], [0, 100, 1, 101]],
            dtype=np.float32,
        ).T[:, :, None],
        "s": np.array(
            [[0.9, 0.75, 0.6, 0.95, 0.5, 0.3], [0.1, 0.8, 0.7, 0.2, 0.65, 0.4]],
            dtype=np.float32,
        ).T[:, :, None],
    },
    "scatter": {"i_src": np.array([[2, 1, 0, 2], [0, 2, 1, 1]], dtype=np.int64)},
    "dft_runtime_axis": {"axis": np.array(1, dtype=np.int64)},
    "dynamic_time_warping": {
        "x": (np.arange(20) * 7 % 11).astype(np.float32).reshape(5, 4)
    },
    # Positive data: the kernel interpolates in double, onnx.reference in float,
    # which differs by more than 100 ULP where terms of mixed sign cancel.
    "grid_sample": {
        "x": np.arange(1, 121, dtype=np.float32).reshape(5, 4, 3, 2) / 8,
    },
    # Masked elements only in the last column and the same in every channel:
    # ORT stops scanning a row of the window at a masked element, where the
    # kernel skips it, and applies the mask of channel 0 to every channel.
    "maxpool_with_mask": {
        "m_src": np.ascontiguousarray(
            np.array(
                [[[[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]]]
                * 2,
                dtype=np.int32,
            )
            .reshape(1, 2, 4, 5)
            .T
        ),
    },
    # Each index lies in the window of its element in the [1, 2, 4, 6] output.
    "max_unpool": {
        "i_src": np.ascontiguousarray(
            np.array(
                [[[[0, 9, 4], [18, 15, 22]], [[30, 27, 34], [36, 45, 40]]]],
                dtype=np.int64,
            ).T
        )
    },
    # Boxes inside the image: (x1, y1, x2, y2) in pixels.
    "roi_align": {
        "rois_src": np.ascontiguousarray(
            np.array(
                [[0.5, 0.5, 4.0, 3.5], [1.0, 0.0, 5.5, 4.5], [0.0, 1.5, 3.0, 4.0]],
                dtype=np.float32,
            ).T
        ),
        "bi_src": np.array([0, 1, 1], dtype=np.int64),
    },
    # Normalized boxes (y1, x1, y2, x2).
    "crop_and_resize": {
        "rois_src": np.ascontiguousarray(
            np.array([[0.1, 0.2, 0.8, 0.9], [0.0, 0.3, 0.6, 1.0]], dtype=np.float32).T
        ),
        "box_src": np.array([1, 0], dtype=np.int32),
    },
    # mlrest
    "adam": {"x": 1 + _ramp((2, 3, 4), np.float32) ** 2},
    "adagrad": {"x": 1 + _ramp((2, 3, 4), np.float32) ** 2},
    "label_encoder": {"x": np.array([[0, 3, 7], [2, 1, 3]], dtype=np.int64)},
    "array_feature_extractor_indices": {
        "x": np.array([[3, 0], [1, 2], [0, 3]], dtype=np.int64)
    },
    "tfidf_vectorizer": {
        "x": np.array([[1, 2], [2, 3], [3, 1], [1, 2], [2, 2], [3, 1]], dtype=np.int64)
    },
    "word_conv_embedding": {
        "x": np.array([[1, 5], [2, 4], [3, 3], [4, 2], [5, 1]], dtype=np.int32)
    },
    "bifurcation_detector": {"x": np.array([0, 7, 4, 5, 1, 8, 2, 0], dtype=np.int64)},
}


# onnx.reference computes Softmax-11 over `axis` only (the opset-13 semantics)
# instead of over all axes from `axis` on, and leaves the batch and channel
# offset out of the MaxPool indices (the spec flattens the whole input). Its LRN
# loops over the batch instead of the channels, so with N < C only the first
# channels get their square sum.
_ORT_REFERENCE_CASES = frozenset({"softmax_legacy", "max_pool_with_indices", "lrn"})


def _view_case_model(case: str) -> onnx.ModelProto:
    """The model of `case`: `x` transposed with reversed axes into `t`. If it
    has one axis (a Transpose would read it in place), `t` is `x[1:-1]` of an
    `x` with two more elements."""
    nodes, inputs, outputs, initializers, opsets = _VIEW_CASES[case]
    rank = len(inputs[0].type.tensor_type.shape.dim)
    if rank == 1:
        x = onnx.ValueInfoProto()
        x.CopyFrom(inputs[0])
        extent = x.type.tensor_type.shape.dim[0].dim_value
        x.type.tensor_type.shape.dim[0].dim_value = extent + 2
        inputs = [x, *inputs[1:]]
        view_nodes = [helper.make_node("Slice", ["x", "x_start", "x_end"], ["t"])]
        view_constants = [
            _const("x_start", np.array([1], dtype=np.int64)),
            _const("x_end", np.array([extent + 1], dtype=np.int64)),
        ]
    else:
        perm = list(range(rank))[::-1]
        view_nodes = [helper.make_node("Transpose", ["x"], ["t"], perm=perm)]
        view_constants = []
    graph = helper.make_graph(
        [
            *(node for node in nodes if "x" in node.output),
            *view_nodes,
            *(node for node in nodes if "x" not in node.output),
        ],
        "views",
        inputs,
        outputs,
        initializer=[*initializers, *view_constants],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid(domain, version)
            for domain, version in opsets.items()
        ],
    )
    model.ir_version = 10
    return model


@pytest.mark.parametrize("case", sorted(_VIEW_CASES))
def test_transpose_folds_into_kernel(case: str, tmp_path: Path) -> None:
    opset = _VIEW_CASES[case][4][""]
    if opset > onnx.defs.onnx_opset_version():
        pytest.skip(f"needs ONNX opset {opset}")
    model = onnx.shape_inference.infer_shapes(_view_case_model(case))
    inputs = list(model.graph.input)
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    onnx.save(model, tmp_path / "model.onnx")
    args = ["--runtime", "onnxruntime"] if case in _ORT_REFERENCE_CASES else []
    if case in _FIXED_INPUTS:
        _write_inputs(inputs, _FIXED_INPUTS[case], tmp_path / "test_data_set_0")
        args += ["--test-data-dir", "test_data_set_0", "--test-data-inputs-only"]
    result = cli.run_cli_command(
        ["verify", *args, "--model-base-dir", str(tmp_path), "model.onnx"]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None and result.result.startswith("OK")


def _broadcast_cases() -> list[str]:
    """View cases whose kernel reads the graph input `x` only through `t`, in an
    opset with Expand."""
    cases = []
    for case, (nodes, inputs, _, _, opsets) in sorted(_VIEW_CASES.items()):
        if (
            inputs[0].name == "x"
            and 8 <= opsets[""] <= onnx.defs.onnx_opset_version()
            and case not in _FIXED_INPUTS
            and not any("x" in node.input for node in nodes)
        ):
            cases.append(case)
    return cases


def _broadcast_case_model(case: str) -> onnx.ModelProto:
    """The model of `case` with `t` an Expand of an `x` that has extent 1 on
    the first axis where `t` has more."""
    nodes, inputs, outputs, initializers, opsets = _VIEW_CASES[case]
    dims = [dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim]
    t_shape = dims[::-1]
    axis = next(axis for axis, dim in enumerate(t_shape) if dim > 1)
    x = helper.make_tensor_value_info(
        "x",
        inputs[0].type.tensor_type.elem_type,
        [1 if index == axis else dim for index, dim in enumerate(t_shape)],
    )
    graph = helper.make_graph(
        [helper.make_node("Expand", ["x", "t_shape"], ["t"]), *nodes],
        "broadcast_views",
        [x, *inputs[1:]],
        outputs,
        initializer=[*initializers, _const("t_shape", np.array(t_shape, np.int64))],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid(domain, version)
            for domain, version in opsets.items()
        ],
    )
    model.ir_version = 10
    return model


@pytest.mark.parametrize("case", _broadcast_cases())
def test_expand_folds_into_kernel(case: str, tmp_path: Path) -> None:
    """A broadcast view leaves an axis without subscript: the kernel must not
    declare an index it no longer uses, and an op that counts elements (Size)
    counts those of the view."""
    model = onnx.shape_inference.infer_shapes(_broadcast_case_model(case))
    generated = Compiler(CompilerOptions()).compile(model)
    assert "(Expand folded into this node)" in generated
    onnx.save(model, tmp_path / "model.onnx")
    args = ["--runtime", "onnxruntime"] if case in _ORT_REFERENCE_CASES else []
    # A broadcast input repeats values, so more outputs cancel to near zero
    # (Conv over equal channels, GRU); there the generated code and the float32
    # reference both round about as far from the exact value, a few ULP of 1.
    args += ["--atol-eps", "4"]
    result = cli.run_cli_command(
        ["verify", *args, "--model-base-dir", str(tmp_path), "model.onnx"]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None and result.result.startswith("OK")


def _write_inputs(
    inputs: list[onnx.ValueInfoProto], fixed: dict[str, np.ndarray], data_dir: Path
) -> None:
    """`fixed` values, random floats for the other graph inputs."""
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    for index, info in enumerate(inputs):
        shape = [dim.dim_value for dim in info.type.tensor_type.shape.dim]
        array = fixed.get(info.name)
        if array is None:
            array = rng.standard_normal(shape).astype(np.float32)
        tensor = numpy_helper.from_array(array, info.name)
        (data_dir / f"input_{index}.pb").write_bytes(tensor.SerializeToString())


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
    # A subscript expression of the kernel is one operand.
    strided = TensorView((ViewAxis(0, 1, 2),), (3,))
    assert strided.source_subscripts(("i0 % 3",)) == ("1 + 2 * (i0 % 3)",)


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


# scan
@pytest.mark.parametrize("op_type", ["Trilu", "ReverseSequence"])
def test_scan_kernel_reads_a_view_with_a_dynamic_dim(
    op_type: str, tmp_path: Path
) -> None:
    # x[3][4][N] is read as t[N][4][3]: the loop over N comes from the view.
    inputs = [helper.make_tensor_value_info("x", FLOAT, [3, 4, "N"])]
    if op_type == "Trilu":
        node = helper.make_node("Trilu", ["t"], ["y"])
    else:
        node = helper.make_node(
            "ReverseSequence", ["t", "lens"], ["y"], time_axis=1, batch_axis=0
        )
        inputs.append(helper.make_tensor_value_info("lens", INT64, ["N"]))
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["x"], ["t"], perm=[2, 1, 0]), node],
        "views",
        inputs,
        [helper.make_tensor_value_info("y", FLOAT, ["N", 4, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


def test_lstm_reads_a_view_with_a_dynamic_batch(tmp_path: Path) -> None:
    # The dynamic batch is axis 0 of the source and axis 1 of X as LSTM sees it
    # ([seq, batch, input]): the loops take the dim name from the view.
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[2, 0, 1]),
            helper.make_node("LSTM", ["t", "w", "r"], ["y", "y_h"], hidden_size=3),
        ],
        "views",
        [helper.make_tensor_value_info("x", FLOAT, ["B", 5, 3])],
        [
            helper.make_tensor_value_info("y", FLOAT, [3, 1, "B", 3]),
            helper.make_tensor_value_info("y_h", FLOAT, [1, "B", 3]),
        ],
        initializer=[
            _const("w", _ramp((1, 12, 5), np.float32)),
            _const("r", _ramp((1, 12, 3), np.float32)),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"B": 1}, {"B": 4}])


def _outputs_with_and_without_views(
    model: onnx.ModelProto, inputs: dict[str, np.ndarray]
) -> list[dict]:
    """The testbench outputs for `inputs`, compiled with `--tensor-views`
    single-write and off; with single-write, no Transpose kernel is left."""
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    outputs = []
    for tensor_views in ("single-write", "off"):
        options = CompilerOptions(
            emit_testbench=True, testbench_inputs=inputs, tensor_views=tensor_views
        )
        generated = Compiler(options).compile(model)
        assert _has_transpose_kernel(generated) == (tensor_views == "off")
        with tempfile.TemporaryDirectory() as temp_dir:
            c_path = Path(temp_dir) / "model.c"
            exe_path = Path(temp_dir) / "model"
            c_path.write_text(generated, encoding="utf-8")
            subprocess.run(
                [compiler_cmd, "-std=c99", str(c_path), "-o", str(exe_path), "-lm"],
                check=True,
                capture_output=True,
            )
            result = subprocess.run(
                [str(exe_path)], check=True, capture_output=True, text=True
            )
        outputs.append(json.loads(result.stdout)["outputs"])
    return outputs


def test_qmoe_reads_every_input_through_a_view() -> None:
    # Compared with the copies, not with ORT: ORT 1.27 reads fc2 as
    # [E, hidden, inter] where the lowering takes [E, inter, hidden], and its
    # QMoE output differs from ours also without views.
    batch, hidden, inter, experts = 3, 4, 3, 2
    transposed = {
        "input": [hidden, batch],
        "router": [experts, batch],
        "fc1_w": [hidden, 2 * inter, experts],
        "fc1_s": [2 * inter, experts],
        "fc1_b": [2 * inter, experts],
        "fc2_w": [hidden, inter, experts],
        "fc2_s": [inter, experts],
        "fc2_b": [hidden, experts],
        "router_w": [experts, batch],
    }
    float16 = {"input", "router", "fc1_b", "fc2_b", "router_w"}
    uint8 = {"fc1_w", "fc2_w"}

    def elem_type(name: str) -> int:
        if name in float16:
            return TensorProto.FLOAT16
        return TensorProto.UINT8 if name in uint8 else FLOAT

    graph = helper.make_graph(
        [
            *(
                helper.make_node(
                    "Transpose",
                    [f"{name}_src"],
                    [name],
                    perm=list(range(len(shape)))[::-1],
                )
                for name, shape in transposed.items()
            ),
            helper.make_node(
                "QMoE",
                ["input", "router", "fc1_w", "fc1_s", "fc1_b", "fc2_w", "fc2_s"]
                + ["fc2_b", "", "", "", "", "", "", "router_w"],
                ["y"],
                domain=MS_DOMAIN,
                k=2,
                normalize_routing_weights=1,
                activation_type="swiglu",
                swiglu_fusion=1,
                expert_weight_bits=8,
            ),
        ],
        "qmoe_views",
        [
            _info(f"{name}_src", elem_type(name), shape)
            for name, shape in transposed.items()
        ],
        [_info("y", TensorProto.FLOAT16, [batch, hidden])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid(MS_DOMAIN, 1),
        ],
    )
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model)
    rng = np.random.default_rng(0)
    inputs = {
        f"{name}_src": (
            rng.integers(0, 256, shape).astype(np.uint8)
            if name in uint8
            else rng.uniform(-1.0, 1.0, shape).astype(
                np.float16 if name in float16 else np.float32
            )
            / (50 if name in ("fc1_s", "fc2_s") else 1)
        )
        for name, shape in transposed.items()
    }
    with_views, with_copies = _outputs_with_and_without_views(model, inputs)
    assert with_views == with_copies


def test_sparse_to_dense_matmul_reads_b_through_a_view() -> None:
    # A is a sparse graph input, which verify cannot draw: its COO values and
    # indices are fixed here.
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["b_nk"], ["b"], perm=[1, 0]),
            helper.make_node(
                "SparseToDenseMatMul", ["a", "b"], ["y"], domain=MS_DOMAIN
            ),
        ],
        "sparse_views",
        [
            helper.make_sparse_tensor_value_info("a", FLOAT, [3, 4]),
            _info("b_nk", FLOAT, [5, 4]),
        ],
        [_info("y", FLOAT, [3, 5])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid(MS_DOMAIN, 1),
        ],
    )
    model.ir_version = 10
    inputs = {
        "a_values": np.array([1.5, -2.0, 0.5, 3.0], dtype=np.float32),
        "a_indices": np.array([[2, 1], [0, 3], [1, 0], [2, 2]], dtype=np.int64),
        "b_nk": _ramp((5, 4), np.float32),
    }
    with_views, with_copies = _outputs_with_and_without_views(model, inputs)
    assert with_views == with_copies
    dense = np.zeros((3, 4), dtype=np.float32)
    dense[tuple(inputs["a_indices"].T)] = inputs["a_values"]
    expected = dense @ inputs["b_nk"].T
    actual = decode_testbench_array(with_views["y"]["data"], np.float32)
    np.testing.assert_array_equal(actual.reshape(3, 5), expected)


@pytest.mark.parametrize("op_type", ["FastGelu", "BiasGelu", "GatherBlockQuantized"])
def test_contrib_kernel_reads_a_view_with_a_dynamic_dim(
    op_type: str, tmp_path: Path
) -> None:
    # The dynamic N is the last axis of the source and the first of the view.
    if op_type == "GatherBlockQuantized":
        # N rows of two ids each (verify feeds ones) into 4-bit packed data.
        node = helper.make_node(
            op_type,
            ["data", "t", "scales"],
            ["y"],
            domain=MS_DOMAIN,
            bits=4,
            block_size=16,
        )
        x = helper.make_tensor_value_info("x", INT64, [2, "N"])
        y = helper.make_tensor_value_info("y", FLOAT, ["N", 2, 8])
        initializers = [
            _const("data", (np.arange(12) * 37 % 256).astype(np.uint8).reshape(3, 4)),
            _const("scales", np.array([[0.5], [0.25], [2.0]], dtype=np.float32)),
        ]
    else:
        node = helper.make_node(op_type, ["t", "b"], ["y"], domain=MS_DOMAIN)
        x = helper.make_tensor_value_info("x", FLOAT, [4, "N"])
        y = helper.make_tensor_value_info("y", FLOAT, ["N", 4])
        initializers = [_const("b", np.array([0.5, -1.0, 0.25, 2.0], np.float32))]
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]), node],
        "views",
        [x],
        [y],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid(MS_DOMAIN, 1),
        ],
    )
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


@pytest.mark.parametrize("op_type", ["NegativeLogLikelihoodLoss", "TensorScatter"])
def test_kernel_reads_a_view_with_a_dynamic_batch(op_type: str, tmp_path: Path) -> None:
    # The dynamic batch is the last axis of the sources and the first of the
    # views (x[3][4][N] is read as t[N][4][3]), so the loop bounds must take
    # the dim names of the views.
    if op_type == "NegativeLogLikelihoodLoss":
        node = helper.make_node(op_type, ["t", "c"], ["y"], reduction="none")
        inputs = [
            helper.make_tensor_value_info("x", FLOAT, [3, 4, "N"]),
            helper.make_tensor_value_info("c_src", INT64, [3, "N"]),
        ]
        output = helper.make_tensor_value_info("y", FLOAT, ["N", 3])
        transposes = [helper.make_node("Transpose", ["c_src"], ["c"], perm=[1, 0])]
        opset = 13
    else:
        node = helper.make_node(op_type, ["t", "v", "w"], ["y"])
        inputs = [
            helper.make_tensor_value_info("x", FLOAT, [3, 5, "N"]),
            helper.make_tensor_value_info("u", FLOAT, [3, 2, "N"]),
            helper.make_tensor_value_info("w", INT64, ["N"]),
        ]
        output = helper.make_tensor_value_info("y", FLOAT, ["N", 5, 3])
        transposes = [helper.make_node("Transpose", ["u"], ["v"], perm=[2, 1, 0])]
        opset = 24
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[2, 1, 0]),
            *transposes,
            node,
        ],
        "views",
        inputs,
        [output],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", opset)]
    )
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


@pytest.mark.parametrize(
    ("op_type", "source", "output"),
    [
        ("DepthToSpace", [3, 2, 8, "N"], ["N", 2, 4, 6]),
        ("SpaceToDepth", [6, 4, 2, "N"], ["N", 8, 2, 3]),
    ],
)
def test_block_rearrangement_reads_a_view_with_a_dynamic_batch(
    op_type: str, source: list[int | str], output: list[int | str], tmp_path: Path
) -> None:
    # The dynamic batch is the last axis of the source and the first of the view.
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[3, 2, 1, 0]),
            helper.make_node(op_type, ["t"], ["y"], blocksize=2),
        ],
        [helper.make_tensor_value_info("x", FLOAT, source)],
        [helper.make_tensor_value_info("y", FLOAT, output)],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 3}])


def test_random_ops_read_a_view() -> None:
    # verify cannot compare random outputs: Bernoulli reads the probabilities
    # through the view, RandomUniformLike reads only the shape it gives.
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Bernoulli", ["t"], ["b"], seed=1.0),
            helper.make_node("RandomUniformLike", ["t"], ["r"], seed=2.0),
        ],
        [helper.make_tensor_value_info("x", FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info("b", FLOAT, [3, 2]),
            helper.make_tensor_value_info("r", FLOAT, [3, 2]),
        ],
        opset=15,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    assert "(double)input0[i1][i0]" in generated
    assert "float output[restrict 3][2]" in generated


@pytest.mark.parametrize("op_type", ["Momentum", "LabelEncoder"])
def test_ml_kernel_reads_a_view_with_a_dynamic_dim(
    op_type: str, tmp_path: Path
) -> None:
    # x[4][N] is read as t[N][4]: the loops run to N on axis 0 of the view.
    if op_type == "Momentum":
        node = helper.make_node(
            op_type,
            ["rate", "step", "t", "g", "t"],
            ["y", "v_new"],
            domain="ai.onnx.preview.training",
            alpha=0.9,
            beta=0.1,
            mode="standard",
            norm_coefficient=0.01,
        )
        inputs = [
            helper.make_tensor_value_info("x", FLOAT, [4, "N"]),
            helper.make_tensor_value_info("g", FLOAT, ["N", 4]),
        ]
        outputs = [helper.make_tensor_value_info("v_new", FLOAT, ["N", 4])]
        initializers = [
            _const("rate", np.array(0.1, dtype=np.float32)),
            _const("step", np.array(3, dtype=np.int64)),
        ]
        opsets = {"": 13, "ai.onnx.preview.training": 1}
    else:
        node = helper.make_node(
            op_type,
            ["t"],
            ["y"],
            domain="ai.onnx.ml",
            keys_int64s=[0, 1],
            values_floats=[0.5, 1.5],
        )
        inputs = [helper.make_tensor_value_info("x", INT64, [4, "N"])]
        outputs = []
        initializers = []
        opsets = {"": 13, "ai.onnx.ml": 2}
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]), node],
        "views",
        inputs,
        [helper.make_tensor_value_info("y", FLOAT, ["N", 4]), *outputs],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid(d, v) for d, v in opsets.items()],
    )
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"N": 1}, {"N": 5}])


def test_rotary_embedding_reads_a_view_with_a_dynamic_sequence(
    tmp_path: Path,
) -> None:
    # x[S][2][16] is read as [2][S][16]: S is axis 0 of the source and axis 1
    # of the view, where the kernel takes its token count from.
    angles = np.linspace(0.0, 2.0, 32, dtype=np.float32).reshape(8, 4)
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0, 2]),
            helper.make_node(
                "RotaryEmbedding",
                ["t", "positions", "cos", "sin"],
                ["y"],
                domain=MS_DOMAIN,
                num_heads=2,
            ),
        ],
        "views",
        [
            helper.make_tensor_value_info("x", FLOAT, ["S", 2, 16]),
            helper.make_tensor_value_info("positions", INT64, [2, "S"]),
        ],
        [helper.make_tensor_value_info("y", FLOAT, [2, "S", 16])],
        initializer=[_const("cos", np.cos(angles)), _const("sin", np.sin(angles))],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid(MS_DOMAIN, 1),
        ],
    )
    model.ir_version = 8
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"S": 1}, {"S": 4}])


def test_group_query_attention_reads_a_past_view_with_a_dynamic_length(
    tmp_path: Path,
) -> None:
    # A decode step whose past caches are [1][past][2][8] and read as
    # [1][2][past][8]: the past length is axis 1 of the source and axis 2 of
    # the view. seqlens_k and total_sequence_length come from the mask.
    one = _const("one", np.array(1, dtype=np.int64))
    axes = _const("axes", np.array([0], dtype=np.int64))
    nodes = [
        helper.make_node("Shape", ["mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "one"], ["total64"], axis=0),
        helper.make_node("Cast", ["total64"], ["total"], to=TensorProto.INT32),
        helper.make_node("Sub", ["total64", "one"], ["last64"]),
        helper.make_node("Unsqueeze", ["last64", "axes"], ["last64_1d"]),
        helper.make_node("Cast", ["last64_1d"], ["seqlens"], to=TensorProto.INT32),
        helper.make_node("Transpose", ["past_k_src"], ["past_k"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", ["past_v_src"], ["past_v"], perm=[0, 2, 1, 3]),
        helper.make_node(
            "GroupQueryAttention",
            ["q", "k", "v", "past_k", "past_v", "seqlens", "total"],
            ["out", "present_k", "present_v"],
            domain=MS_DOMAIN,
            num_heads=4,
            kv_num_heads=2,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "views",
        [
            helper.make_tensor_value_info("q", FLOAT, [1, 1, 32]),
            helper.make_tensor_value_info("k", FLOAT, [1, 1, 16]),
            helper.make_tensor_value_info("v", FLOAT, [1, 1, 16]),
            helper.make_tensor_value_info("past_k_src", FLOAT, [1, "past", 2, 8]),
            helper.make_tensor_value_info("past_v_src", FLOAT, [1, "past", 2, 8]),
            helper.make_tensor_value_info("mask", INT64, [1, "total"]),
        ],
        [
            helper.make_tensor_value_info("out", FLOAT, [1, 1, 32]),
            helper.make_tensor_value_info("present_k", FLOAT, [1, 2, "total", 8]),
            helper.make_tensor_value_info("present_v", FLOAT, [1, 2, "total", 8]),
        ],
        initializer=[one, axes],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 14),
            helper.make_operatorsetid(MS_DOMAIN, 1),
        ],
    )
    model.ir_version = 8
    generated = Compiler(CompilerOptions()).compile(model)
    assert not _has_transpose_kernel(generated)
    verify_for_dims(model, tmp_path, [{"past": 0, "total": 1}, {"past": 5, "total": 6}])


# Kernels whose view is tested outside _VIEW_CASES because verify cannot
# compare them (random outputs, a reference that disagrees).
_VIEWS_TESTED_ELSEWHERE = {
    "BernoulliOp": "test_random_ops_read_a_view",
    "RandomUniformLikeOp": "test_random_ops_read_a_view",
    "QMoEOp": "test_qmoe_reads_every_input_through_a_view",
    "SparseToDenseMatMulOp": "test_sparse_to_dense_matmul_reads_b_through_a_view",
}


def _op_classes() -> set[type[OpBase]]:
    for module in pkgutil.iter_modules(ops_package.__path__):
        importlib.import_module(f"{ops_package.__name__}.{module.name}")
    classes: set[type[OpBase]] = set()
    pending = [OpBase]
    while pending:
        for subclass in pending.pop().__subclasses__():
            pending.append(subclass)
            # Other test modules define op classes of their own.
            if subclass.__module__.startswith(ops_package.__name__):
                classes.add(subclass)
    return classes


def test_every_kernel_that_reads_views_has_a_view_case() -> None:
    # Kernels read their inputs through views unless they opt out
    # (`OpBase.__reads_views__`); a case shows that the kernel really does.
    covered: set[str] = set()
    for case, (_, _, _, _, opsets) in _VIEW_CASES.items():
        if opsets[""] > onnx.defs.onnx_opset_version():
            continue
        model = onnx.shape_inference.infer_shapes(_view_case_model(case))
        lowered = Compiler(CompilerOptions()).lower(model).lowered
        covered.update(
            type(op).__name__
            for op in lowered.ops
            if input_views(lowered.op_context, op)
        )
    reading = {
        cls.__name__
        for cls in _op_classes()
        if cls.__reads_views__ and not cls.__subclasses__() and _io_inputs(cls)
    }
    assert reading - covered - set(_VIEWS_TESTED_ELSEWHERE) == set()
    assert all(
        callable(globals().get(test)) for test in _VIEWS_TESTED_ELSEWHERE.values()
    )


def _io_inputs(cls: type[OpBase]) -> tuple[str, ...]:
    for base in cls.__mro__:
        if "__io_inputs__" in base.__dict__:
            return base.__dict__["__io_inputs__"] or ()
    return ()


def _other_view_inputs() -> list[tuple[str, str]]:
    """(case, input): the graph inputs and constants of the view cases other than
    `x` with rank 2 or more and a single reader."""
    variants = []
    for case in sorted(_VIEW_CASES):
        nodes, inputs, _, initializers, _ = _VIEW_CASES[case]
        ranks = {info.name: len(info.type.tensor_type.shape.dim) for info in inputs}
        ranks.update({init.name: len(init.dims) for init in initializers})
        readers = [name for node in nodes for name in node.input]
        variants += [
            (case, name)
            for name, rank in sorted(ranks.items())
            if name != "x" and rank >= 2 and readers.count(name) == 1
        ]
    return variants


def _with_transposed_source(
    case: str, name: str
) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """The model of `case` with `name` stored with reversed axes and read
    through a Transpose, and the fixed inputs of the case to match."""
    model = _view_case_model(case)
    graph = model.graph
    fixed = dict(_FIXED_INPUTS.get(case, {}))
    viewed = f"{name}_viewed"
    for node in graph.node:
        node.input[:] = [viewed if inp == name else inp for inp in node.input]
    for init in graph.initializer:
        if init.name == name:
            array = numpy_helper.to_array(init)
            init.CopyFrom(numpy_helper.from_array(array.transpose().copy(), name))
            rank = array.ndim
    for info in graph.input:
        if info.name == name:
            dims = info.type.tensor_type.shape.dim
            extents = [dim.dim_value for dim in dims][::-1]
            for dim, extent in zip(dims, extents):
                dim.dim_value = extent
            rank = len(extents)
            if name in fixed:
                fixed[name] = fixed[name].transpose().copy()
    perm = list(range(rank))[::-1]
    graph.node.insert(0, helper.make_node("Transpose", [name], [viewed], perm=perm))
    return onnx.shape_inference.infer_shapes(model), fixed


@pytest.mark.parametrize("case,name", _other_view_inputs())
def test_every_input_reads_a_view(case: str, name: str) -> None:
    # The cases above read only `x` through a view; here every other input of
    # rank 2 or more does, and the result must equal the one with copies.
    if _VIEW_CASES[case][4][""] > onnx.defs.onnx_opset_version():
        pytest.skip(f"needs ONNX opset {_VIEW_CASES[case][4]['']}")
    model, fixed = _with_transposed_source(case, name)
    if _has_transpose_kernel(Compiler(CompilerOptions()).compile(model)):
        pytest.skip("the kernel reads this input directly")
    inputs = {key: tuple(value.ravel().tolist()) for key, value in fixed.items()}
    with_views, with_copies = _outputs_with_and_without_views(model, inputs)
    assert with_views == with_copies


def _i64(name: str, values: list[int]) -> onnx.TensorProto:
    return _const(name, np.array(values, dtype=np.int64))


def _kernel_op_types(generated: str) -> list[str]:
    """The OpType of every kernel in `generated` (from the kernel comments)."""
    return re.findall(r"^ \* OpType: (\S+)$", generated, flags=re.MULTILINE)


# Ops that only move data, folded into the kernel behind them, each composed
# with a Transpose on one side: (nodes, inputs, outputs, constants, opset,
# folded op types).
_PRODUCER_CASES = {
    "slice_then_transpose": (
        [
            helper.make_node("Slice", ["x", "s0", "s1", "s2", "s3"], ["s"]),
            helper.make_node("Transpose", ["s"], ["t"], perm=[1, 0]),
            helper.make_node("MatMul", ["t", "w"], ["y"]),
        ],
        [_info("x", FLOAT, [5, 7])],
        [_info("y", FLOAT, [4, 2])],
        [
            _i64("s0", [1, 0]),
            _i64("s1", [4, 7]),
            _i64("s2", [0, 1]),
            _i64("s3", [1, 2]),
            _const("w", _ramp((3, 2), np.float32)),
        ],
        13,
        {"Slice", "Transpose"},
    ),
    "transpose_then_slice": (
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Slice", ["t", "s0", "s1", "s2"], ["s"]),
            helper.make_node("Add", ["s", "z"], ["y"]),
        ],
        [_info("x", FLOAT, [5, 7]), _info("z", FLOAT, [3, 5])],
        [_info("y", FLOAT, [3, 5])],
        [_i64("s0", [2]), _i64("s1", [5]), _i64("s2", [0])],
        13,
        {"Slice", "Transpose"},
    ),
    "split": (
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Split", ["t", "sizes"], ["a", "b"], axis=1),
            helper.make_node("Mul", ["a", "b"], ["y"]),
        ],
        [_info("x", FLOAT, [6, 3])],
        [_info("y", FLOAT, [3, 3])],
        [_i64("sizes", [3, 3])],
        13,
        {"Split", "Transpose"},
    ),
    "squeeze_and_unsqueeze": (
        [
            helper.make_node("Squeeze", ["x", "squeezed"], ["s"]),
            helper.make_node("Transpose", ["s"], ["t"], perm=[1, 0]),
            helper.make_node("Unsqueeze", ["t", "unsqueezed"], ["u"]),
            helper.make_node("Softmax", ["u"], ["y"], axis=-1),
        ],
        [_info("x", FLOAT, [1, 3, 1, 4])],
        [_info("y", FLOAT, [4, 1, 3])],
        [_i64("squeezed", [0, 2]), _i64("unsqueezed", [1])],
        13,
        {"Squeeze", "Transpose", "Unsqueeze"},
    ),
    "reshape_of_unit_axes": (
        [
            helper.make_node("Reshape", ["x", "shape"], ["r"]),
            helper.make_node("ReduceSum", ["r", "axes"], ["y"], keepdims=0),
        ],
        [_info("x", FLOAT, [3, 4])],
        [_info("y", FLOAT, [3, 1])],
        [_i64("shape", [3, 1, 4]), _i64("axes", [2])],
        13,
        {"Reshape"},
    ),
    "expand": (
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0]),
            helper.make_node("Expand", ["t", "shape"], ["e"]),
            helper.make_node("Add", ["e", "z"], ["y"]),
        ],
        [_info("x", FLOAT, [1, 3]), _info("z", FLOAT, [2, 3, 4])],
        [_info("y", FLOAT, [2, 3, 4])],
        [_i64("shape", [2, 3, 4])],
        13,
        {"Expand", "Transpose"},
    ),
    "identity_into_a_flat_reader": (
        [
            helper.make_node("Identity", ["x"], ["i"]),
            helper.make_node("Reshape", ["i", "shape"], ["y"]),
        ],
        [_info("x", FLOAT, [3, 4])],
        [_info("y", FLOAT, [4, 3])],
        [_i64("shape", [4, 3])],
        13,
        {"Identity"},
    ),
    "gather_of_a_constant_index": (
        [
            helper.make_node("Gather", ["x", "index"], ["g"], axis=1),
            helper.make_node("Transpose", ["g"], ["t"], perm=[1, 0]),
            helper.make_node("MatMul", ["t", "w"], ["y"]),
        ],
        [_info("x", FLOAT, [4, 3, 5])],
        [_info("y", FLOAT, [5, 2])],
        [
            _const("index", np.array(-2, dtype=np.int64)),
            _const("w", _ramp((4, 2), np.float32)),
        ],
        13,
        {"Gather", "Transpose"},
    ),
}


@pytest.mark.parametrize("case", sorted(_PRODUCER_CASES))
def test_op_that_moves_data_folds_into_its_reader(case: str, tmp_path: Path) -> None:
    nodes, inputs, outputs, constants, opset, folded = _PRODUCER_CASES[case]
    model = _model(nodes, inputs, outputs, tuple(constants), opset)
    kernels = _kernel_op_types(Compiler(CompilerOptions()).compile(model))
    assert not folded & set(kernels), kernels
    verify_for_dims(model, tmp_path, [{}])


def test_views_compose_with_runtime_dims(tmp_path: Path) -> None:
    # Unsqueeze and a Slice of the static axis fold; the runtime axis n is
    # read whole along the view.
    model = _model(
        [
            helper.make_node("Slice", ["x", "s0", "s1", "s2", "s3"], ["s"]),
            helper.make_node("Unsqueeze", ["s", "axes"], ["u"]),
            helper.make_node("Expand", ["u", "shape"], ["e"]),
            helper.make_node("Add", ["e", "z"], ["y"]),
        ],
        [_info("x", FLOAT, ["n", 6]), _info("z", FLOAT, [2, "n", 3])],
        [_info("y", FLOAT, [2, "n", 3])],
        (_i64("s0", [1]), _i64("s1", [6]), _i64("s2", [1]), _i64("s3", [2]))
        + (_i64("axes", [0]),)
        + (_i64("shape", [2, 1, 1]),),
    )
    kernels = _kernel_op_types(Compiler(CompilerOptions()).compile(model))
    assert kernels == ["Add"], kernels
    verify_for_dims(model, tmp_path, [{"n": 1}, {"n": 4}])


def test_op_that_moves_data_into_a_graph_output_stays() -> None:
    model = _model(
        [
            helper.make_node("Slice", ["x", "s0", "s1"], ["y"]),
            helper.make_node("Relu", ["y"], ["r"]),
        ],
        [_info("x", FLOAT, [5])],
        [_info("y", FLOAT, [3]), _info("r", FLOAT, [3])],
        (_i64("s0", [1]), _i64("s1", [4])),
    )
    assert "Slice" in _kernel_op_types(Compiler(CompilerOptions()).compile(model))


def test_identity_between_different_runtime_dims_stays() -> None:
    """A reader of the source would see the dim `N` in place of `M`."""
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["t"]),
            helper.make_node("Add", ["t", "c"], ["y"]),
        ],
        "identity_dims",
        [_info("x", FLOAT, ["N"]), _info("c", FLOAT, ["M"])],
        [_info("y", FLOAT, ["M"])],
        value_info=[_info("t", FLOAT, ["M"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert "node0_identity(" in generated


def test_split_stays_if_one_output_cannot_be_viewed() -> None:
    # The Reshape reads `b` flat, so the Split keeps writing both outputs.
    model = _model(
        [
            helper.make_node("Split", ["x", "sizes"], ["a", "b"], axis=1),
            helper.make_node("Relu", ["a"], ["ra"]),
            helper.make_node("Reshape", ["b", "shape"], ["rb"]),
        ],
        [_info("x", FLOAT, [2, 6])],
        [_info("ra", FLOAT, [2, 2]), _info("rb", FLOAT, [8])],
        (_i64("sizes", [2, 4]), _i64("shape", [8])),
    )
    assert "Split" in _kernel_op_types(Compiler(CompilerOptions()).compile(model))


def test_view_with_a_runtime_start() -> None:
    """The new rows of a growing state start at its runtime length."""
    rows = DimOf("past", 1, "p")
    view = TensorView.part_along(3, 1, 0, 2, rows)
    assert view.source_subscripts(("i0", "i1", "i2")) == ("i0", "p + i1", "i2")
    assert view.source_subscripts(("i0", "0", "i2")) == ("i0", "p", "i2")
    assert not view.source_axes[1].is_full
    behind = TensorView.part_along(3, 1, 1, 1, rows)
    assert behind.source_subscripts(("i0", "0", "i2")) == ("i0", "p + 1", "i2")
    spelled = view.with_dim_spellings(lambda dim: f"{dim.spelling}_dim")
    assert spelled.source_subscripts(("i0", "i1", "i2")) == ("i0", "p_dim + i1", "i2")
    # Composition keeps the runtime term and adds the constant starts.
    sliced = TensorView((ViewAxis(0), ViewAxis(1, 1), ViewAxis(2)), (None, 1, None))
    assert view.then(sliced).source_subscripts(("i0", "i1", "i2")) == (
        "i0",
        "p + 1 + i1",
        "i2",
    )
    with pytest.raises(ValueError, match="two runtime starts"):
        view.then(view)
