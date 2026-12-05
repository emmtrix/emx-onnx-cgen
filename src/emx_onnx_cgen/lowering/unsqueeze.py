from __future__ import annotations

from shared.scalar_types import ScalarType

from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.context import GraphContext
from ..ir.model import Graph, Initializer, Node
from ..ir.ops import ReshapeOp
from ..lowering.common import value_dtype, value_has_dim_params, value_shape
from .registry import register_lowering


def _value_shape(graph: Graph, name: str, node: Node) -> tuple[int, ...]:
    return value_shape(graph, name, node)


def _value_dtype(graph: Graph, name: str, node: Node) -> ScalarType:
    return value_dtype(graph, name, node)


def _find_initializer(graph: Graph, name: str) -> Initializer | None:
    for initializer in graph.initializers:
        if initializer.name == name:
            return initializer
    return None


def _validate_shape(shape: tuple[int, ...], node: Node, label: str) -> None:
    for dim in shape:
        if dim < 0:
            raise ShapeInferenceError(
                f"{node.op_type} does not support dynamic dims in {label}"
            )


def _normalize_axes(axes: list[int], output_rank: int, node: Node) -> tuple[int, ...]:
    normalized: list[int] = []
    for axis in axes:
        if axis < 0:
            axis += output_rank
        if axis < 0 or axis >= output_rank:
            raise ShapeInferenceError(
                f"{node.op_type} axis {axis} is out of range for rank {output_rank}"
            )
        normalized.append(axis)
    if len(set(normalized)) != len(normalized):
        raise ShapeInferenceError(f"{node.op_type} axes must be unique")
    return tuple(sorted(normalized))


def _resolve_axes(graph: Graph, node: Node) -> tuple[int, ...] | None:
    axes_attr = node.optional_attr_ints("axes")
    axes_values: list[int] | None = None
    if len(node.inputs) == 2:
        axes_initializer = _find_initializer(graph, node.inputs[1])
        if axes_initializer is not None:
            if axes_initializer.type.dtype not in {ScalarType.I64, ScalarType.I32}:
                raise UnsupportedOpError(
                    "Unsqueeze axes input must be int64 or int32, "
                    f"got {axes_initializer.type.dtype.onnx_name}"
                )
            axes_values = [int(value) for value in axes_initializer.data.reshape(-1)]
    elif axes_attr is not None:
        axes_values = [int(value) for value in axes_attr]
    if axes_values is None and axes_attr is None and len(node.inputs) != 2:
        raise UnsupportedOpError("Unsqueeze requires axes")
    if axes_values is None:
        return None
    if not axes_values:
        raise UnsupportedOpError("Unsqueeze requires non-empty axes")
    return tuple(axes_values)


def _expected_output_shape(
    input_shape: tuple[int, ...], axes: tuple[int, ...], node: Node
) -> tuple[int, ...]:
    output_rank = len(input_shape) + len(axes)
    normalized_axes = _normalize_axes(list(axes), output_rank, node)
    output_dims: list[int] = []
    input_index = 0
    for axis in range(output_rank):
        if axis in normalized_axes:
            output_dims.append(1)
        else:
            output_dims.append(input_shape[input_index])
            input_index += 1
    return tuple(output_dims)


@register_lowering("Unsqueeze")
def lower_unsqueeze(graph: Graph, node: Node) -> ReshapeOp:
    if len(node.outputs) != 1 or len(node.inputs) not in {1, 2}:
        raise UnsupportedOpError("Unsqueeze must have 1 or 2 inputs and 1 output")
    input_shape = _value_shape(graph, node.inputs[0], node)
    output_shape = _value_shape(graph, node.outputs[0], node)
    if value_has_dim_params(graph, node.outputs[0]):
        output_shape = ()
    input_dtype = _value_dtype(graph, node.inputs[0], node)
    output_dtype = _value_dtype(graph, node.outputs[0], node)
    if input_dtype != output_dtype:
        raise UnsupportedOpError(
            "Unsqueeze expects matching input/output dtypes, "
            f"got {input_dtype.onnx_name} and {output_dtype.onnx_name}"
        )
    axes = _resolve_axes(graph, node)
    if axes is None:
        # Without constant axes the inserted axes are recovered by matching the
        # input dims against the output dims, which needs static dims. With
        # constant axes, dynamic dims simply move to their new position.
        _validate_shape(input_shape, node, "input")
        _validate_shape(output_shape, node, "output")
        if len(node.inputs) == 2:
            axes_dtype = _value_dtype(graph, node.inputs[1], node)
            if axes_dtype not in {ScalarType.I64, ScalarType.I32}:
                raise UnsupportedOpError(
                    "Unsqueeze axes input must be int64 or int32, "
                    f"got {axes_dtype.onnx_name}"
                )
        if len(output_shape) <= len(input_shape):
            raise ShapeInferenceError("Unsqueeze output rank must exceed input rank")
        input_index = 0
        for dim in output_shape:
            if input_index < len(input_shape) and dim == input_shape[input_index]:
                input_index += 1
            else:
                if dim != 1:
                    raise ShapeInferenceError(
                        "Unsqueeze output shape must insert ones only"
                    )
        if input_index != len(input_shape):
            raise ShapeInferenceError(
                "Unsqueeze output shape must contain input shape in order"
            )
    else:
        expected_shape = _expected_output_shape(input_shape, axes, node)
        if output_shape and expected_shape != output_shape:
            raise ShapeInferenceError(
                f"Unsqueeze output shape must be {expected_shape}, got {output_shape}"
            )
        output_shape = expected_shape
    if isinstance(graph, GraphContext):
        graph.set_shape(node.outputs[0], output_shape)
    return ReshapeOp(
        input0=node.inputs[0],
        output=node.outputs[0],
    )
