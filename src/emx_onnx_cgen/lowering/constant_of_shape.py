from __future__ import annotations

from onnx import numpy_helper

from shared.scalar_types import ScalarType

from ..ir.ops import ConstantOfShapeOp
from ..dtypes import scalar_type_from_onnx
from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.context import GraphContext
from ..ir.model import Graph, Node
from ..lowering.common import (
    optional_tensor_attr,
    resolve_int_list_from_value,
    value_dtype as _value_dtype,
    value_shape as _value_shape,
)
from .registry import register_lowering


def _parse_value_attr(node: Node) -> tuple[ScalarType, float | int | bool]:
    value_attr = optional_tensor_attr(node, "value")
    if value_attr is None:
        return ScalarType.F32, 0.0
    dtype = scalar_type_from_onnx(value_attr.data_type)
    if dtype is None:
        raise UnsupportedOpError(
            f"ConstantOfShape has unsupported value dtype {value_attr.data_type}"
        )
    data = numpy_helper.to_array(value_attr)
    if data.size != 1:
        raise UnsupportedOpError("ConstantOfShape value must be a scalar")
    return dtype, data.reshape(-1)[0].item()


@register_lowering("ConstantOfShape")
def lower_constant_of_shape(graph: Graph, node: Node) -> ConstantOfShapeOp:
    if len(node.inputs) != 1 or len(node.outputs) != 1:
        raise UnsupportedOpError("ConstantOfShape must have 1 input and 1 output")
    input_shape = _value_shape(graph, node.inputs[0], node)
    if len(input_shape) != 1:
        raise UnsupportedOpError("ConstantOfShape expects a 1D shape input")
    output_shape = _value_shape(graph, node.outputs[0], node)
    if output_shape == () or any(dim < 0 for dim in output_shape):
        shape_values = resolve_int_list_from_value(graph, node.inputs[0], node)
        if (
            shape_values is not None
            and len(shape_values) == input_shape[0]
            and all(dim >= 0 for dim in shape_values)
        ):
            output_shape = tuple(shape_values)
    rank_unknown = output_shape == () and input_shape[0] > 0
    if not rank_unknown and input_shape[0] != len(output_shape):
        raise ShapeInferenceError("ConstantOfShape input length must match output rank")
    # A dynamic output axis is fine once it is named: the fill loop runs to
    # the runtime dimension and the shape input is not read.
    output_dim_params = graph.find_value(node.outputs[0]).tensor_type.dim_params
    for axis, dim in enumerate(output_shape):
        named = axis < len(output_dim_params) and output_dim_params[axis]
        if dim < 0 and not named:
            raise ShapeInferenceError(
                f"ConstantOfShape output shape must be static, got {output_shape}"
            )
    input_dtype = _value_dtype(graph, node.inputs[0], node)
    if input_dtype != ScalarType.I64:
        raise UnsupportedOpError(
            f"ConstantOfShape expects int64 shape input, got {input_dtype.onnx_name}"
        )
    output_dtype = _value_dtype(graph, node.outputs[0], node)
    value_dtype, value = _parse_value_attr(node)
    if output_dtype != value_dtype:
        raise UnsupportedOpError(
            "ConstantOfShape output dtype must match value dtype, "
            f"got {output_dtype.onnx_name} and {value_dtype.onnx_name}"
        )
    if isinstance(graph, GraphContext):
        graph.set_shape(node.outputs[0], output_shape)
    return ConstantOfShapeOp(
        input0=node.inputs[0],
        output=node.outputs[0],
        value=value,
    )
