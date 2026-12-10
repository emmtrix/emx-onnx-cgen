"""Tensor views: Transpose folded into the kernels that read its output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.ops import TransposeOp
from emx_onnx_cgen.ir.state import StatePair
from emx_onnx_cgen.ir.tensor_view import INPUT_VIEWS_KEY, TensorView, ViewAxis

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
}

# Inputs that cannot be drawn at random: the output shape depends on them.
# verify draws integer inputs of a model without state from [-4, 4), whatever
# the ops index with them; the embedding ids need values in range.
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
}


# onnx.reference computes Softmax-11 over `axis` only (the opset-13 semantics)
# instead of over all axes from `axis` on, and leaves the batch and channel
# offset out of the MaxPool indices (the spec flattens the whole input). Its LRN
# loops over the batch instead of the channels, so with N < C only the first
# channels get their square sum.
_ORT_REFERENCE_CASES = frozenset({"softmax_legacy", "max_pool_with_indices", "lrn"})


@pytest.mark.parametrize("case", sorted(_VIEW_CASES))
def test_transpose_folds_into_kernel(case: str, tmp_path: Path) -> None:
    nodes, inputs, outputs, initializers, opsets = _VIEW_CASES[case]
    perm = list(range(len(inputs[0].type.tensor_type.shape.dim)))[::-1]
    graph = helper.make_graph(
        [
            *(node for node in nodes if "x" in node.output),
            helper.make_node("Transpose", ["x"], ["t"], perm=perm),
            *(node for node in nodes if "x" not in node.output),
        ],
        "views",
        inputs,
        outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid(domain, version)
            for domain, version in opsets.items()
        ],
    )
    model.ir_version = 10
    if opsets[""] > onnx.defs.onnx_opset_version():
        pytest.skip(f"needs ONNX opset {opsets['']}")
    model = onnx.shape_inference.infer_shapes(model)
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
