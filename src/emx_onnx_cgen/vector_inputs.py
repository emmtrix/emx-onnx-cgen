"""Graph inputs of the reference vectors (``emx-onnx-cgen vectors``).

Per graph input its element type, static shape, range and classes, and how
to draw values from them. A float32 input takes the float32 values inside
its range, an integer input the integers. The range comes from the spec
metadata (``specified``), else from ``--range`` (``option``); without both,
an 8- or 16-bit integer input takes the range of its type (``type``) and a
float input that only QuantizeLinear nodes read takes the values they
represent (``quantization``). Format and use: ``docs/reference-vectors.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import numpy_helper

from .errors import ReferenceVectorError
from .real_inputs import GraphInput
from .unit_spec.metadata import (
    SPEC_PREFIX,
    VALUE_KEYS,
    Interval,
    ValueMetadata,
    parse_interval,
    spec_props,
)

INTEGER_TYPES = {
    onnx.TensorProto.INT8: np.dtype(np.int8),
    onnx.TensorProto.UINT8: np.dtype(np.uint8),
    onnx.TensorProto.INT16: np.dtype(np.int16),
    onnx.TensorProto.UINT16: np.dtype(np.uint16),
    onnx.TensorProto.INT32: np.dtype(np.int32),
    onnx.TensorProto.UINT32: np.dtype(np.uint32),
    onnx.TensorProto.INT64: np.dtype(np.int64),
    onnx.TensorProto.UINT64: np.dtype(np.uint64),
}
# Wider integer inputs (indices, token IDs, sizes) rarely take every value
# of their type; they need a stated range.
TYPE_RANGE_BITS = 16

# The integers a QuantizeLinear may produce, by the type of its zero point.
_QUANTIZED_LIMITS = {
    onnx.TensorProto.INT4: (-8, 7),
    onnx.TensorProto.UINT4: (0, 15),
    onnx.TensorProto.INT8: (-128, 127),
    onnx.TensorProto.UINT8: (0, 255),
    onnx.TensorProto.INT16: (-32768, 32767),
    onnx.TensorProto.UINT16: (0, 65535),
}


@dataclass(frozen=True)
class VectorInput:
    value: onnx.ValueInfoProto
    dtype: np.dtype
    shape: tuple[int, ...]
    value_range: Interval
    # specified, option, type or quantization.
    range_source: str
    classes: tuple[Interval, ...]
    class_names: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.value.name

    @property
    def is_integer(self) -> bool:
        return np.issubdtype(self.dtype, np.integer)

    def spec(self) -> GraphInput:
        return GraphInput(self.name, self.shape, self.value_range, self.dtype)

    def bounds(self) -> tuple[np.generic, np.generic]:
        """The lowest and highest element inside the range."""
        low, high = self.value_range.low, self.value_range.high
        return self.element(low, "up"), self.element(high, "down")

    def element(self, value: float, rounding: str = "nearest") -> np.generic:
        """The element nearest to ``value`` inside the range; an integer
        input rounds ``up``, ``down`` or to the ``nearest`` integer."""
        low, high = self.value_range.low, self.value_range.high
        if not self.is_integer:
            return _inside(value, low, high)
        rounded = {"up": math.ceil, "down": math.floor}.get(rounding, round)(value)
        return self.dtype.type(min(max(rounded, math.ceil(low)), math.floor(high)))

    def uniform(self, rng: np.random.Generator, interval: Interval) -> np.ndarray:
        """Every element uniform over ``interval``."""
        if self.is_integer:
            return rng.integers(
                math.ceil(interval.low),
                math.floor(interval.high),
                size=self.shape,
                dtype=self.dtype,
                endpoint=True,
            )
        low = _inside(interval.low, interval.low, interval.high)
        high = _inside(interval.high, interval.low, interval.high)
        values = rng.uniform(interval.low, interval.high, size=self.shape)
        return np.clip(values.astype(np.float32), low, high)

    def mixed(self, rng: np.random.Generator) -> np.ndarray:
        """Per element uniform over a random class."""
        choice = rng.integers(len(self.classes), size=self.shape)
        values = np.empty(self.shape, dtype=self.dtype)
        for index, interval in enumerate(self.classes):
            drawn = self.uniform(rng, interval)
            values[choice == index] = drawn[choice == index]
        return values

    def class_label(self, index: int) -> str:
        interval = self.classes[index].text
        if self.class_names:
            return f"class {self.class_names[index]} {interval}"
        return f"class {interval}"


def vector_inputs(model: onnx.ModelProto, value_range: str | None) -> list[VectorInput]:
    """The graph inputs without a value; ``value_range`` (``--range``) is the
    range of those that state none."""
    initializers = {init.name for init in model.graph.initializer}
    values = [value for value in model.graph.input if value.name not in initializers]
    if not values:
        raise ReferenceVectorError("The model has no graph input to give values to")
    stated = [_metadata(value).value_range for value in values]
    if value_range is not None and all(stated):
        if len(values) == 1:
            raise ReferenceVectorError(
                f"--range {value_range}: graph input {values[0].name!r} "
                f"states {SPEC_PREFIX}range = {stated[0].text}. Hint: drop --range, "
                "or change the model metadata"
            )
        raise ReferenceVectorError(
            f"--range {value_range}: every graph input states its "
            f"{SPEC_PREFIX}range. Hint: drop --range, or change the model metadata"
        )
    return [_vector_input(model, value, value_range) for value in values]


def _metadata(value: onnx.ValueInfoProto) -> ValueMetadata:
    owner = f"graph input {value.name!r}"
    return ValueMetadata.from_props(
        spec_props(value.metadata_props, VALUE_KEYS, owner), owner
    )


def _vector_input(
    model: onnx.ModelProto, value: onnx.ValueInfoProto, option: str | None
) -> VectorInput:
    owner = f"graph input {value.name!r}"
    elem_type = value.type.tensor_type.elem_type
    if not value.type.HasField("tensor_type") or (
        elem_type != onnx.TensorProto.FLOAT and elem_type not in INTEGER_TYPES
    ):
        raise ReferenceVectorError(
            f"vectors supports float32 and integer inputs for now; {owner} is neither"
        )
    dtype = INTEGER_TYPES.get(elem_type, np.dtype(np.float32))
    shape = _static_shape(value, owner)
    meta = _metadata(value)
    if meta.value_range is not None:
        value_range, source = meta.value_range, "specified"
    elif option is not None:
        value_range = parse_interval(option, key="range", owner="--range")
        source = "option"
    elif dtype.kind in "iu" and dtype.itemsize * 8 <= TYPE_RANGE_BITS:
        limits = np.iinfo(dtype)
        value_range = Interval(
            f"[{limits.min}..{limits.max}]", float(limits.min), float(limits.max)
        )
        source = "type"
    elif (quantized := _quantizer_range(model, value.name)) is not None:
        value_range, source = quantized, "quantization"
    else:
        raise ReferenceVectorError(
            f"{owner} has no {SPEC_PREFIX}range. Hint: add the key to the "
            "graph input (IR version 10 or later), or pass --range [low..high]"
        )
    if dtype.kind in "iu":
        _check_integer_range(owner, dtype, value_range, meta.classes)
    names = tuple(
        name.strip() for name in (meta.class_names or "").split(",") if name.strip()
    )
    return VectorInput(
        value=value,
        dtype=dtype,
        shape=shape,
        value_range=value_range,
        range_source=source,
        classes=meta.classes,
        class_names=names if len(names) == len(meta.classes) else (),
    )


def _check_integer_range(
    owner: str, dtype: np.dtype, value_range: Interval, classes: tuple[Interval, ...]
) -> None:
    limits = np.iinfo(dtype)
    if value_range.low < limits.min or value_range.high > limits.max:
        raise ReferenceVectorError(
            f"The range {value_range.text} of {owner} exceeds its type {dtype.name} "
            f"[{limits.min}..{limits.max}]. Hint: state a range within the type"
        )
    for interval in (value_range, *classes):
        if math.ceil(interval.low) > math.floor(interval.high):
            raise ReferenceVectorError(
                f"{interval.text} of {owner} holds no integer, but {owner} is "
                f"{dtype.name}. Hint: state integer bounds"
            )


def _static_shape(value: onnx.ValueInfoProto, owner: str) -> tuple[int, ...]:
    dims = value.type.tensor_type.shape.dim
    if not value.type.tensor_type.HasField("shape") or any(
        not dim.HasField("dim_value") for dim in dims
    ):
        raise ReferenceVectorError(
            f"vectors supports static shapes for now; {owner} has a dynamic "
            "or unknown dimension. Hint: pin it with --input-dim NAME=N (as for "
            "compile), or export the model with static shapes"
        )
    return tuple(dim.dim_value for dim in dims)


def _quantizer_range(model: onnx.ModelProto, name: str) -> Interval | None:
    """The values that the QuantizeLinear nodes reading ``name`` represent,
    ``scale * (qmin - zero_point)`` to ``scale * (qmax - zero_point)`` (the
    hull over all of them), if only such nodes with a constant positive
    scale and zero point per tensor read it; beyond, they saturate."""
    readers = [node for node in model.graph.node if name in node.input]
    if not readers or any(
        _reads_in_subgraph(attr.g, name)
        or any(_reads_in_subgraph(g, name) for g in attr.graphs)
        for node in model.graph.node
        for attr in node.attribute
    ):
        return None
    constants = {init.name: init for init in model.graph.initializer}
    lows, highs = [], []
    for node in readers:
        if (
            node.op_type != "QuantizeLinear"
            or node.domain not in ("", "ai.onnx")
            or list(node.input).count(name) != 1
            or node.input[0] != name
            or len(node.input) < 2
            or node.input[1] not in constants
        ):
            return None
        scale = numpy_helper.to_array(constants[node.input[1]]).astype(np.float64)
        if scale.size != 1 or not (math.isfinite(scale.item()) and scale.item() > 0):
            return None
        if len(node.input) > 2 and node.input[2]:
            if node.input[2] not in constants:
                return None
            zero_point = constants[node.input[2]]
            quantized_type = zero_point.data_type
            point = numpy_helper.to_array(zero_point)
            if point.size != 1:
                return None
            point = int(point.item())
        else:
            quantized_type = next(
                (a.i for a in node.attribute if a.name == "output_dtype" and a.i),
                onnx.TensorProto.UINT8,
            )
            point = 0
        if quantized_type not in _QUANTIZED_LIMITS:
            return None
        qmin, qmax = _QUANTIZED_LIMITS[quantized_type]
        lows.append(scale.item() * (qmin - point))
        highs.append(scale.item() * (qmax - point))
    # Spelled as the float32 values, as short as reads them back; the bounds
    # are that text, as for a stated range, so that the vectors lie within
    # the range the file writes.
    text = f"[{_shortest(np.float32(min(lows)))}..{_shortest(np.float32(max(highs)))}]"
    return parse_interval(text, key="range", owner=f"the quantization of {name!r}")


def _reads_in_subgraph(graph: onnx.GraphProto, name: str) -> bool:
    for node in graph.node:
        if name in node.input:
            return True
        for attr in node.attribute:
            if _reads_in_subgraph(attr.g, name) or any(
                _reads_in_subgraph(g, name) for g in attr.graphs
            ):
                return True
    return False


def _shortest(value: np.float32) -> str:
    text = np.format_float_positional(value, unique=True, trim="0")
    return text if "." in text else f"{text}.0"


def _inside(value: float, low: float, high: float) -> np.float32:
    """The float32 nearest to ``value`` within ``[low, high]``."""
    result = np.float32(value)
    # In float64: NumPy compares a float32 with a Python float in float32,
    # where a float32 just beyond a decimal bound would be equal to it.
    if float(result) < low:
        result = np.nextafter(result, np.float32(np.inf))
    if float(result) > high:
        result = np.nextafter(result, np.float32(-np.inf))
    return np.float32(result)
