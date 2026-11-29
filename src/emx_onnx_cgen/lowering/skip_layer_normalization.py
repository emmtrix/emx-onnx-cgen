from __future__ import annotations

from ..ir.ops import SkipLayerNormalizationOp
from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.model import Graph, Node
from .common import (
    ensure_output_like_input,
    node_dtype,
    optional_name,
    shape_product,
    value_dtype,
    value_shape,
)
from .registry import MICROSOFT_DOMAIN, register_lowering


def _validate_broadcast(
    op_type: str,
    name: str,
    input_shape: tuple[int, ...],
    tensor_shape: tuple[int, ...],
) -> None:
    """Validate that tensor_shape is broadcast-compatible with input_shape."""
    if len(tensor_shape) > len(input_shape):
        raise ShapeInferenceError(
            f"{op_type} {name} rank {len(tensor_shape)} exceeds "
            f"input rank {len(input_shape)}"
        )
    offset = len(input_shape) - len(tensor_shape)
    for i, (ts_dim, in_dim) in enumerate(
        zip(tensor_shape, input_shape[offset:]), start=offset
    ):
        if ts_dim not in {1, in_dim}:
            raise ShapeInferenceError(
                f"{op_type} {name} dimension {i} size {ts_dim} "
                f"is not broadcastable to {in_dim}"
            )


@register_lowering("SkipLayerNormalization", domains=(MICROSOFT_DOMAIN,))
def lower_skip_layer_normalization(
    graph: Graph, node: Node
) -> SkipLayerNormalizationOp:
    return _lower_skip_normalization(graph, node, simplified=False)


@register_lowering("SkipSimplifiedLayerNormalization", domains=(MICROSOFT_DOMAIN,))
def lower_skip_simplified_layer_normalization(
    graph: Graph, node: Node
) -> SkipLayerNormalizationOp:
    return _lower_skip_normalization(graph, node, simplified=True)


def _lower_skip_normalization(
    graph: Graph, node: Node, *, simplified: bool
) -> SkipLayerNormalizationOp:
    op_type = node.op_type
    if len(node.inputs) < 3:
        raise UnsupportedOpError(
            f"{op_type} requires at least 3 inputs (input, skip, gamma)"
        )
    max_inputs = 4 if simplified else 5
    if len(node.inputs) > max_inputs:
        raise UnsupportedOpError(
            f"{op_type} accepts at most {max_inputs} inputs, got {len(node.inputs)}"
        )
    if len(node.outputs) < 1:
        raise UnsupportedOpError(f"{op_type} requires at least 1 output")

    input_name = node.inputs[0]
    skip_name = node.inputs[1]
    gamma_name = node.inputs[2]
    # The simplified variant has no beta: its fourth input is the bias.
    beta_name = None if simplified else optional_name(node.inputs, 3)
    bias_name = optional_name(node.inputs, 3 if simplified else 4)

    # Outputs: output (0), mean (1), inv_std_var (2),
    #          skip_input_bias_add_output (3, optional)
    output_name = node.outputs[0]
    skip_input_bias_add_name = optional_name(node.outputs, 3)
    for index, output in ((1, "mean"), (2, "inv_std_var")):
        if optional_name(node.outputs, index) is not None:
            raise UnsupportedOpError(
                f"{op_type} output {index} ({output}) is not supported; "
                "it is only used for training, remove it from the model"
            )

    op_dtype = node_dtype(graph, node, input_name, skip_name, gamma_name)
    if not op_dtype.is_float:
        raise UnsupportedOpError(
            f"{op_type} supports float16, float, and double inputs only"
        )

    input_shape = value_shape(graph, input_name, node)
    if len(input_shape) < 2:
        raise UnsupportedOpError(f"{op_type} input must have at least 2 dimensions")

    ensure_output_like_input(graph, node, output_name, op_dtype, input_shape)

    hidden_size = input_shape[-1]

    skip_shape = value_shape(graph, skip_name, node)
    _validate_broadcast(op_type, "skip", input_shape, skip_shape)

    gamma_shape = value_shape(graph, gamma_name, node)
    if gamma_shape != (hidden_size,):
        raise ShapeInferenceError(
            f"{op_type} gamma shape {gamma_shape} must be ({hidden_size},)"
        )

    beta_shape: tuple[int, ...] | None = None
    if beta_name is not None:
        beta_dtype = value_dtype(graph, beta_name, node)
        if beta_dtype != op_dtype:
            raise UnsupportedOpError(f"{op_type} beta dtype must match input dtype")
        beta_shape = value_shape(graph, beta_name, node)
        if beta_shape != (hidden_size,):
            raise ShapeInferenceError(
                f"{op_type} beta shape {beta_shape} must be ({hidden_size},)"
            )

    bias_shape: tuple[int, ...] | None = None
    if bias_name is not None:
        bias_dtype = value_dtype(graph, bias_name, node)
        if bias_dtype != op_dtype:
            raise UnsupportedOpError(f"{op_type} bias dtype must match input dtype")
        bias_shape = value_shape(graph, bias_name, node)
        if bias_shape != (hidden_size,):
            raise ShapeInferenceError(
                f"{op_type} bias shape {bias_shape} must be ({hidden_size},)"
            )

    if skip_input_bias_add_name is not None:
        ensure_output_like_input(
            graph, node, skip_input_bias_add_name, op_dtype, input_shape
        )

    epsilon = float(node.attrs.get("epsilon", 1e-12))
    if hidden_size < 0:
        raise UnsupportedOpError(f"{op_type} needs a static hidden size")
    leading = input_shape[:-1]
    # Leading axes may be runtime dims (the kernel loops to their names).
    outer = shape_product(leading) if all(dim >= 0 for dim in leading) else -1

    return SkipLayerNormalizationOp(
        input0=input_name,
        skip=skip_name,
        gamma=gamma_name,
        beta=beta_name,
        bias=bias_name,
        output=output_name,
        skip_input_bias_add_output=skip_input_bias_add_name,
        shape=input_shape,
        skip_shape=skip_shape,
        gamma_shape=gamma_shape,
        beta_shape=beta_shape,
        bias_shape=bias_shape,
        hidden_size=hidden_size,
        outer=outer,
        epsilon=epsilon,
        dtype=op_dtype,
        simplified=simplified,
    )
