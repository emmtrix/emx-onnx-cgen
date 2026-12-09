"""ONNX attribute values in the JSON-compatible form of the unit specification."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import helper, numpy_helper

# Tensor attributes with more elements are summarized (dtype and shape).
_MAX_LISTED_TENSOR_ELEMENTS = 16


def elem_type_name(elem_type: int) -> str:
    return onnx.TensorProto.DataType.Name(elem_type).lower()


def attribute_json(attr: onnx.AttributeProto) -> object:
    return json_value(helper.get_attribute_value(attr))


def json_value(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, float):
        # ONNX float attributes are float32: the shortest float32 spelling.
        return float(str(np.float32(value)))
    if isinstance(value, onnx.TensorProto):
        array = numpy_helper.to_array(value)
        if array.size > _MAX_LISTED_TENSOR_ELEMENTS:
            return {
                "tensor": {
                    "dtype": elem_type_name(value.data_type),
                    "shape": list(array.shape),
                }
            }
        return json_value(array.tolist())
    if isinstance(value, onnx.GraphProto):
        return {"graph": value.name}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (onnx.SparseTensorProto, onnx.TypeProto)):
        return {"value": type(value).__name__}
    return value
