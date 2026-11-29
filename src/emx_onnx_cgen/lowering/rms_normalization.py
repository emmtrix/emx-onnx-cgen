from __future__ import annotations

from ..ir.ops import RMSNormalizationOp
from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.model import Graph, Node
from ..validation import normalize_axis
from .common import (
    ensure_output_like_input,
    node_dtype,
    optional_name,
    shape_product,
    value_shape,
)
from .registry import register_lowering


def _ensure_broadcastable(
    op_type: str,
    name: str,
    shape: tuple[int, ...],
    normalized_shape: tuple[int, ...],
) -> None:
    if len(shape) != len(normalized_shape):
        raise ShapeInferenceError(f"{op_type} {name} rank must match normalized rank")
    for dim, expected in zip(shape, normalized_shape):
        if dim not in {1, expected}:
            raise ShapeInferenceError(
                f"{op_type} {name} shape {shape} must be broadcastable "
                f"to {normalized_shape}"
            )


@register_lowering("RMSNormalization")
def lower_rms_normalization(graph: Graph, node: Node) -> RMSNormalizationOp:
    if len(node.inputs) != 2 or len(node.outputs) != 1:
        raise UnsupportedOpError("RMSNormalization must have 2 inputs and 1 output")
    return _lower_rms_normalization(graph, node)


@register_lowering("SimplifiedLayerNormalization")
def lower_simplified_layer_normalization(
    graph: Graph, node: Node
) -> RMSNormalizationOp:
    """ONNX Runtime's RMSNormalization, with an optional ``inv_std_var`` output."""

    if len(node.inputs) != 2 or not 1 <= len(node.outputs) <= 2:
        raise UnsupportedOpError(
            "SimplifiedLayerNormalization must have 2 inputs and 1 or 2 outputs"
        )
    if optional_name(node.outputs, 1) is not None:
        raise UnsupportedOpError(
            "SimplifiedLayerNormalization output 1 (inv_std_var) is not "
            "supported; it is only used for training, remove it from the model"
        )
    return _lower_rms_normalization(graph, node)


def _lower_rms_normalization(graph: Graph, node: Node) -> RMSNormalizationOp:
    op_type = node.op_type
    output_name = node.outputs[0]
    op_dtype = node_dtype(graph, node, *node.inputs)
    if not op_dtype.is_float:
        raise UnsupportedOpError(
            f"{op_type} supports float16, float, and double inputs only"
        )
    input_shape = value_shape(graph, node.inputs[0], node)
    ensure_output_like_input(graph, node, output_name, op_dtype, input_shape)
    axis = normalize_axis(int(node.attrs.get("axis", -1)), input_shape, node)
    normalized_shape = input_shape[axis:]
    scale_shape = value_shape(graph, node.inputs[1], node)
    _ensure_broadcastable(op_type, "scale", scale_shape, normalized_shape)
    epsilon = float(node.attrs.get("epsilon", 1e-5))
    stash_type = int(node.attrs.get("stash_type", 1))
    if stash_type != 1:
        raise UnsupportedOpError(f"{op_type} supports stash_type=1 only")
    if any(dim < 0 for dim in normalized_shape):
        raise UnsupportedOpError(
            f"{op_type} needs static normalized axes, got {normalized_shape}"
        )
    leading = input_shape[:axis]
    # Leading axes may be runtime dims (the kernel loops to their names).
    outer = shape_product(leading) if all(dim >= 0 for dim in leading) else -1
    inner = shape_product(normalized_shape)
    return RMSNormalizationOp(
        input0=node.inputs[0],
        scale=node.inputs[1],
        output=output_name,
        shape=input_shape,
        normalized_shape=normalized_shape,
        scale_shape=scale_shape,
        outer=outer,
        inner=inner,
        axis=axis,
        epsilon=epsilon,
        dtype=op_dtype,
    )
