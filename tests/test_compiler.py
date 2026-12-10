from __future__ import annotations

import gc
import weakref
from pathlib import Path

import onnx
from onnx import TensorProto, helper
import pytest

from shared.scalar_types import ScalarType

from emx_onnx_cgen.codegen.c_emitter import NodeInfo
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.errors import ShapeInferenceError, UnsupportedOpError
from emx_onnx_cgen.ir.context import GraphContext
from emx_onnx_cgen.ir.model import Graph, TensorType, Value
from emx_onnx_cgen.ir.op_base import EmitContext, Emitter, OpBase
from emx_onnx_cgen.ir.op_context import OpContext


class _FailingValidateOp(OpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)

    def __init__(self, input0: str, output: str) -> None:
        self.input0 = input0
        self.output = output

    def validate(self, ctx: OpContext) -> None:
        raise ShapeInferenceError("validation failed")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        raise NotImplementedError


def _make_split_dynamic_dim_model() -> onnx.ModelProto:
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node(
                    "Split",
                    ["x"],
                    ["y0", "y1"],
                    axis=0,
                    num_outputs=2,
                    name="split_dynamic",
                )
            ],
            name="split_dynamic_graph",
            # Split of a runtime axis: the parts would have runtime sizes.
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2, 3])],
            outputs=[
                helper.make_tensor_value_info("y0", TensorProto.FLOAT, ["N", 2, 3]),
                helper.make_tensor_value_info("y1", TensorProto.FLOAT, ["N", 2, 3]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def _make_constant_of_shape_via_neg_model() -> onnx.ModelProto:
    minus_one = helper.make_tensor("minus_one", TensorProto.INT64, [1], [-1])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Neg", ["minus_one"], ["shape_len"]),
                helper.make_node("ConstantOfShape", ["shape_len"], ["out"]),
            ],
            name="constant_of_shape_via_neg_graph",
            inputs=[],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N"])],
            initializer=[minus_one],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def _make_range_from_shape_gather_model() -> onnx.ModelProto:
    zero = helper.make_tensor("zero", TensorProto.INT64, [1], [0])
    one = helper.make_tensor("one", TensorProto.INT64, [1], [1])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Shape", ["x"], ["x_shape"]),
                helper.make_node("Gather", ["x_shape", "zero"], ["limit"]),
                helper.make_node("Squeeze", ["zero", "zero"], ["start"]),
                helper.make_node("Squeeze", ["one", "zero"], ["delta"]),
                helper.make_node("Range", ["start", "limit", "delta"], ["out"]),
            ],
            name="range_from_shape_gather_graph",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
            outputs=[helper.make_tensor_value_info("out", TensorProto.INT64, ["N"])],
            initializer=[zero, one],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def _make_range_with_float_constants_model() -> onnx.ModelProto:
    start = helper.make_tensor("start", TensorProto.FLOAT, [], [0.0])
    limit = helper.make_tensor("limit", TensorProto.FLOAT, [], [3.0])
    delta = helper.make_tensor("delta", TensorProto.FLOAT, [], [1.0])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Range", ["start", "limit", "delta"], ["out"]),
            ],
            name="range_float_constants_graph",
            inputs=[],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N"])],
            initializer=[start, limit, delta],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def _make_range_from_rank_size_model() -> onnx.ModelProto:
    zero = helper.make_tensor("zero", TensorProto.INT64, [1], [0])
    one = helper.make_tensor("one", TensorProto.INT64, [1], [1])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Shape", ["x"], ["x_shape"]),
                helper.make_node("Size", ["x_shape"], ["rank"]),
                helper.make_node("Squeeze", ["zero", "zero"], ["start"]),
                helper.make_node("Squeeze", ["one", "zero"], ["delta"]),
                helper.make_node("Range", ["start", "rank", "delta"], ["out"]),
            ],
            name="range_from_rank_size_graph",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
            outputs=[helper.make_tensor_value_info("out", TensorProto.INT64, ["N"])],
            initializer=[zero, one],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def _make_reshape_target_from_rank_size_model() -> onnx.ModelProto:
    zero = helper.make_tensor("zero", TensorProto.INT64, [1], [0])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Shape", ["shape_src"], ["shape_src_shape"]),
                helper.make_node("Size", ["shape_src_shape"], ["rank"]),
                helper.make_node("Unsqueeze", ["rank", "zero"], ["target_shape"]),
                helper.make_node("Reshape", ["data", "target_shape"], ["out"]),
            ],
            name="reshape_target_from_rank_size_graph",
            inputs=[
                helper.make_tensor_value_info(
                    "shape_src", TensorProto.FLOAT, [2, 3, 4]
                ),
                helper.make_tensor_value_info("data", TensorProto.FLOAT, [3]),
            ],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N"])],
            initializer=[zero],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def _make_range_with_shape_preserving_consumer_model() -> onnx.ModelProto:
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    one = helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])
    two = helper.make_tensor("two", TensorProto.FLOAT, [], [2.0])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Cast", ["x"], ["limit"], to=TensorProto.FLOAT),
                helper.make_node("Range", ["zero", "limit", "one"], ["range_out"]),
                helper.make_node("Mul", ["range_out", "two"], ["out"]),
            ],
            name="range_shape_preserving_consumer_graph",
            inputs=[helper.make_tensor_value_info("x", TensorProto.INT32, [])],
            outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, [3])],
            initializer=[zero, one, two],
            value_info=[
                helper.make_tensor_value_info("range_out", TensorProto.FLOAT, ["N"])
            ],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def _make_reduce_after_resolveable_reshape_model() -> onnx.ModelProto:
    new_shape = helper.make_tensor("new_shape", TensorProto.INT64, [3], [3, 2, -1])
    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [2])
    return helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node("Reshape", ["x", "new_shape"], ["reshaped"]),
                helper.make_node(
                    "ReduceMean", ["reshaped", "axes"], ["out"], keepdims=1
                ),
            ],
            name="reduce_after_reshape_graph",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4, 2])],
            outputs=[
                helper.make_tensor_value_info("out", TensorProto.FLOAT, [3, 2, 1])
            ],
            initializer=[new_shape, axes],
            value_info=[
                helper.make_tensor_value_info(
                    "reshaped", TensorProto.FLOAT, [3, 2, "N"]
                )
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


_OFFICIAL_AFFINE_GRID_EXPANDED_MODELS = (
    "onnx-backend-test-data/node/test_affine_grid_2d_align_corners_expanded/model.onnx",
    "onnx-backend-test-data/node/test_affine_grid_2d_expanded/model.onnx",
    "onnx-backend-test-data/node/test_affine_grid_3d_align_corners_expanded/model.onnx",
    "onnx-backend-test-data/node/test_affine_grid_3d_expanded/model.onnx",
)

_OFFICIAL_CENTER_CROP_PAD_EXPANDED_MODELS = (
    "onnx-backend-test-data/node/test_center_crop_pad_crop_and_pad_expanded/model.onnx",
    "onnx-backend-test-data/node/test_center_crop_pad_crop_axes_chw_expanded/model.onnx",
    "onnx-backend-test-data/node/test_center_crop_pad_crop_axes_hwc_expanded/model.onnx",
    "onnx-backend-test-data/node/test_center_crop_pad_crop_expanded/model.onnx",
    "onnx-backend-test-data/node/test_center_crop_pad_crop_negative_axes_hwc_expanded/model.onnx",
    "onnx-backend-test-data/node/test_center_crop_pad_pad_expanded/model.onnx",
)

_OFFICIAL_SEQUENCE_MODELS = (
    "onnx-backend-test-data/simple/test_sequence_model8/model.onnx",
)


def test_compile_reports_lowering_failure_node_context_by_default() -> None:
    compiler = Compiler(CompilerOptions())

    with pytest.raises(
        ShapeInferenceError, match="Split needs a static split axis"
    ) as exc_info:
        compiler.compile(_make_split_dynamic_dim_model())

    message = str(exc_info.value)
    assert "while lowering node_index=0, op_type=Split, name=split_dynamic" in message
    assert (
        "inputs=[x: tensor[dtype=float, shape=(-1, 2, 3), "
        "dim_params=('N', None, None)]]"
    ) in message
    assert (
        "outputs=[y0: tensor[dtype=float, shape=(-1, 2, 3), "
        "dim_params=('N', None, None)], y1: tensor[dtype=float, "
        "shape=(-1, 2, 3), dim_params=('N', None, None)]]"
    ) in message
    assert "Lowering debug context:" not in message


def test_compile_debug_lowering_failure_context_enabled() -> None:
    compiler = Compiler(CompilerOptions(debug_lowering_failures=True))

    with pytest.raises(
        ShapeInferenceError, match="Split needs a static split axis"
    ) as exc_info:
        compiler.compile(_make_split_dynamic_dim_model())

    message = str(exc_info.value)
    assert "while lowering node_index=0, op_type=Split, name=split_dynamic" in message
    assert "Lowering debug context:" in message
    assert "node_index: 0" in message
    assert "op_type: Split" in message
    assert "name: split_dynamic" in message
    assert (
        "x: tensor[dtype=float, shape=(-1, 2, 3), dim_params=('N', None, None)]"
        in message
    )
    assert (
        "y0: tensor[dtype=float, shape=(-1, 2, 3), dim_params=('N', None, None)]"
        in message
    )


def test_op_phase_failures_report_node_context() -> None:
    compiler = Compiler(CompilerOptions())
    graph = Graph(
        inputs=(
            Value(
                name="x",
                type=TensorType(
                    dtype=ScalarType.F32,
                    shape=(2, 3),
                    dim_params=(None, None),
                ),
            ),
        ),
        outputs=(
            Value(
                name="y",
                type=TensorType(
                    dtype=ScalarType.F32,
                    shape=(2, 3),
                    dim_params=(None, None),
                ),
            ),
        ),
        nodes=(),
        initializers=(),
    )
    ctx = GraphContext(graph)
    op_ctx = OpContext(ctx)
    op = _FailingValidateOp("x", "y")
    node_info = NodeInfo(
        op_type="Identity",
        name="identity_validate",
        inputs=("x",),
        outputs=("y",),
        attrs={},
    )

    with pytest.raises(ShapeInferenceError, match="validation failed") as exc_info:
        compiler._run_op_phase(  # noqa: SLF001
            "validate",
            (op,),
            (node_info,),
            ctx,
            lambda current_op: current_op.validate(op_ctx),
        )

    message = str(exc_info.value)
    assert (
        "during validate for node_index=0, op_type=Identity, "
        "name=identity_validate, op_class=_FailingValidateOp"
    ) in message
    assert "x: tensor[dtype=float, shape=(2, 3), dim_params=(None, None)]" in message
    assert "y: tensor[dtype=float, shape=(2, 3), dim_params=(None, None)]" in message


def test_compile_reports_unsupported_op_with_domain() -> None:
    model = helper.make_model(
        helper.make_graph(
            nodes=[
                helper.make_node(
                    "CustomUnsupported",
                    ["x"],
                    ["y"],
                    domain="com.microsoft",
                )
            ],
            name="custom_unsupported_graph",
            inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        ),
        opset_imports=[helper.make_opsetid("com.microsoft", 1)],
    )

    compiler = Compiler(CompilerOptions())

    with pytest.raises(
        UnsupportedOpError, match=r"Unsupported op com\.microsoft\.CustomUnsupported"
    ):
        compiler.compile(model)


def test_compile_resolves_constant_of_shape_from_negated_int_list() -> None:
    generated = Compiler(CompilerOptions()).compile(
        _make_constant_of_shape_via_neg_model()
    )

    assert "OpType: ConstantOfShape" in generated


def test_compile_resolves_range_length_from_shape_gather_chain() -> None:
    generated = Compiler(CompilerOptions()).compile(
        _make_range_from_shape_gather_model()
    )

    assert "OpType: Range" in generated


def test_compile_allows_range_shape_inference_with_float_constants() -> None:
    generated = Compiler(CompilerOptions()).compile(
        _make_range_with_float_constants_model()
    )

    assert "OpType: Range" in generated


def test_compile_resolves_range_length_from_rank_size_chain() -> None:
    generated = Compiler(CompilerOptions()).compile(_make_range_from_rank_size_model())

    assert "OpType: Range" in generated


def test_compile_resolves_reshape_target_from_rank_size_chain() -> None:
    generated = Compiler(CompilerOptions()).compile(
        _make_reshape_target_from_rank_size_model()
    )

    assert "OpType: Reshape" in generated


def test_compile_resolves_range_shape_from_shape_preserving_consumer_chain() -> None:
    generated = Compiler(CompilerOptions()).compile(
        _make_range_with_shape_preserving_consumer_model()
    )

    assert "OpType: Range" in generated


def test_compile_reuses_common_shape_resolution_for_reduce_inputs() -> None:
    generated = Compiler(CompilerOptions()).compile(
        _make_reduce_after_resolveable_reshape_model()
    )

    assert "OpType: ReduceMean" in generated


@pytest.mark.parametrize(
    "repo_relative_model_path", _OFFICIAL_AFFINE_GRID_EXPANDED_MODELS
)
def test_compile_official_affine_grid_expanded_without_shape_inputs(
    repo_relative_model_path: str,
) -> None:
    model_path = Path(__file__).resolve().parents[1] / repo_relative_model_path
    if not model_path.exists():
        pytest.skip(f"Missing official ONNX model: {repo_relative_model_path}")

    generated = Compiler(CompilerOptions()).compile(onnx.load(model_path))

    assert "OpType: ConstantOfShape" in generated


@pytest.mark.parametrize(
    "repo_relative_model_path", _OFFICIAL_CENTER_CROP_PAD_EXPANDED_MODELS
)
def test_compile_official_center_crop_pad_expanded_without_shape_inputs(
    repo_relative_model_path: str,
) -> None:
    model_path = Path(__file__).resolve().parents[1] / repo_relative_model_path
    if not model_path.exists():
        pytest.skip(f"Missing official ONNX model: {repo_relative_model_path}")

    generated = Compiler(CompilerOptions()).compile(onnx.load(model_path))

    assert "OpType: Pad" in generated


@pytest.mark.parametrize("repo_relative_model_path", _OFFICIAL_SEQUENCE_MODELS)
def test_compile_official_sequence_model_without_shape_inputs(
    repo_relative_model_path: str,
) -> None:
    model_path = Path(__file__).resolve().parents[1] / repo_relative_model_path
    if not model_path.exists():
        pytest.skip(f"Missing official ONNX model: {repo_relative_model_path}")

    generated = Compiler(CompilerOptions()).compile(onnx.load(model_path))

    assert "OpType: SequenceLength" in generated


def test_op_context_keeps_ops_with_derived_values_alive() -> None:
    # Derived values are stored by id(op): a dropped op would free its id, and a
    # new op with the same id would inherit them (stale input views did that).
    graph = Graph(inputs=(), outputs=(), nodes=(), initializers=())
    op_ctx = OpContext(GraphContext(graph))

    class _Op:
        pass

    op, copy = _Op(), _Op()
    op_ctx.set_derived(op, "key", 1)
    op_ctx.copy_derived(op, copy)
    refs = [weakref.ref(op), weakref.ref(copy)]
    del op, copy
    gc.collect()
    assert all(ref() is not None for ref in refs)
