from __future__ import annotations

import numpy as np

from shared.scalar_types import ScalarType

from ..ir.ops import SplitOp
from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.context import GraphContext
from ..ir.model import Graph, Initializer, Node
from ..lowering.common import (
    optional_name,
    resolve_int_list_from_value,
    value_dtype,
    value_shape,
)
from ..validation import normalize_axis
from .registry import register_lowering


def _find_initializer(graph: Graph, name: str) -> Initializer | None:
    for initializer in graph.initializers:
        if initializer.name == name:
            return initializer
    return None


def _read_split_sizes(graph: Graph, name: str, node: Node) -> list[int] | None:
    initializer = _find_initializer(graph, name)
    if initializer is None:
        return None
    if initializer.type.dtype not in {ScalarType.I64, ScalarType.I32}:
        raise UnsupportedOpError(f"{node.op_type} split input must be int64 or int32")
    if len(initializer.type.shape) != 1:
        raise UnsupportedOpError(f"{node.op_type} split input must be a 1D tensor")
    values = np.array(initializer.data, dtype=np.int64).reshape(-1)
    if values.size == 0:
        raise ShapeInferenceError(f"{node.op_type} split input cannot be empty")
    return [int(value) for value in values]


def _validate_static_split_axis(shape: tuple[int, ...], axis: int, node: Node) -> None:
    # Other axes may be runtime dims (the part copies loop to their names);
    # the split axis is divided into static parts.
    if shape[axis] < 0:
        raise ShapeInferenceError(
            f"{node.op_type} needs a static split axis, got shape {shape}"
        )


def _validate_output_ranks(
    output_shapes: list[tuple[int, ...]],
    input_shape: tuple[int, ...],
    node: Node,
) -> None:
    expected_rank = len(input_shape)
    for output_shape in output_shapes:
        if not output_shape:
            continue
        if len(output_shape) != expected_rank:
            raise ShapeInferenceError(
                f"{node.op_type} output rank must match input rank "
                f"{expected_rank}, got {len(output_shape)}"
            )


def _output_shape_matches(
    output_shape: tuple[int, ...],
    computed_shape: tuple[int, ...],
) -> bool:
    if len(output_shape) != len(computed_shape):
        return False
    return all(
        output_dim < 0 or output_dim == computed_dim
        for output_dim, computed_dim in zip(output_shape, computed_shape)
    )


def _normalize_num_outputs(node: Node, output_count: int) -> int:
    num_outputs_attr = node.optional_attr_int("num_outputs")
    if num_outputs_attr is None:
        return output_count
    num_outputs = int(num_outputs_attr)
    if num_outputs <= 0:
        raise UnsupportedOpError("Split num_outputs must be positive")
    if output_count != num_outputs:
        raise ShapeInferenceError(
            f"Split expects {num_outputs} outputs, got {output_count}"
        )
    return num_outputs


@register_lowering("Split")
def lower_split(graph: Graph, node: Node) -> SplitOp:
    if len(node.inputs) < 1 or len(node.outputs) < 1:
        raise UnsupportedOpError("Split must have at least 1 input and 1 output")
    if len(node.inputs) > 2:
        raise UnsupportedOpError("Split supports up to 2 inputs")
    input_name = node.inputs[0]
    if not input_name:
        raise UnsupportedOpError("Split input must be provided")
    input_shape = value_shape(graph, input_name, node)
    axis = normalize_axis(node.attr_int("axis", 0), input_shape, node)
    _validate_static_split_axis(input_shape, axis, node)
    output_shapes = [value_shape(graph, output, node) for output in node.outputs]
    _validate_output_ranks(output_shapes, input_shape, node)
    input_dtype = value_dtype(graph, input_name, node)
    output_dtypes = {value_dtype(graph, output, node) for output in node.outputs}
    if output_dtypes != {input_dtype}:
        dtype_names = ", ".join(
            dtype.onnx_name for dtype in sorted(output_dtypes, key=str)
        )
        raise UnsupportedOpError(f"Split expects matching dtypes, got {dtype_names}")
    split_name = optional_name(node.inputs, 1)
    if split_name is not None and "num_outputs" in node.attrs:
        raise UnsupportedOpError(
            "Split cannot specify both split input and num_outputs"
        )
    if split_name is not None:
        split_sizes = _read_split_sizes(graph, split_name, node)
        if split_sizes is None:
            split_shape, split_dtype = (
                value_shape(graph, split_name, node),
                value_dtype(graph, split_name, node),
            )
            if split_dtype not in {ScalarType.I64, ScalarType.I32}:
                raise UnsupportedOpError(
                    f"{node.op_type} split input must be int64 or int32"
                )
            if len(split_shape) != 1:
                raise UnsupportedOpError(
                    f"{node.op_type} split input must be a 1D tensor"
                )
            if split_shape[0] != len(node.outputs):
                raise ShapeInferenceError(
                    f"Split expects {len(node.outputs)} outputs, got {split_shape[0]}"
                )
            split_sizes = resolve_int_list_from_value(graph, split_name, node)
            if split_sizes is None:
                if all(output_shape for output_shape in output_shapes):
                    split_sizes = [shape[axis] for shape in output_shapes]
                else:
                    raise ShapeInferenceError(
                        "Split sizes must be constant when output shapes "
                        "are unavailable"
                    )
        if len(split_sizes) != len(node.outputs):
            raise ShapeInferenceError(
                f"Split expects {len(split_sizes)} outputs, got {len(node.outputs)}"
            )
        if any(size < 0 for size in split_sizes):
            raise ShapeInferenceError("Split sizes must be non-negative")
        if sum(split_sizes) != input_shape[axis]:
            raise ShapeInferenceError("Split sizes must sum to the axis dimension")
    else:
        num_outputs = _normalize_num_outputs(node, len(node.outputs))
        axis_dim = input_shape[axis]
        base = axis_dim // num_outputs
        remainder = axis_dim % num_outputs
        split_sizes = [base + 1] * remainder + [base] * (num_outputs - remainder)
    computed_shapes: list[tuple[int, ...]] = []
    for size, output_shape in zip(split_sizes, output_shapes):
        if size < 0:
            raise ShapeInferenceError("Split output size must be non-negative")
        shape = list(input_shape)
        shape[axis] = size
        computed_shape = tuple(shape)
        if output_shape and not _output_shape_matches(output_shape, computed_shape):
            raise ShapeInferenceError(
                f"Split output shape must be {computed_shape}, got {output_shape}"
            )
        computed_shapes.append(computed_shape)
    if isinstance(graph, GraphContext):
        for output_name, shape in zip(node.outputs, computed_shapes):
            graph.set_shape(output_name, shape)
    return SplitOp(
        input0=input_name,
        outputs=tuple(node.outputs),
        axis=axis,
        split_sizes=tuple(split_sizes),
    )
