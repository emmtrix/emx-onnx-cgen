"""Fixed values for graph inputs (``--input-value NAME=VALUE``).

Some exports take configuration as an input value, e.g. ``num_logits_to_keep``
of LFM2, which slices the logits to the last ``N`` tokens. The output shape
then depends on a value, which static code cannot express. Pinning the value
turns the input into a constant: the input gets an initializer with that
value (an ONNX input with a default), so the generated model function no
longer takes it, constant folding sees the value, and ONNX Runtime uses the
same default when the input is not fed. Dims named after a pinned integer
scalar get its value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np
import onnx
from onnx import helper, numpy_helper

_SPEC = re.compile(r"^\s*([^=\s]+)\s*=\s*(.+?)\s*$")


def parse_input_values(specs: Sequence[str]) -> dict[str, list[float]]:
    """``NAME=VALUE`` or ``NAME=[V0,V1,...]`` entries; numbers only."""

    values: dict[str, list[float]] = {}
    for spec in specs:
        match = _SPEC.match(spec)
        if match is None:
            raise ValueError(f"--input-value {spec!r}: expected NAME=VALUE")
        name, text = match.groups()
        if name in values:
            raise ValueError(f"--input-value {name}: given more than once")
        items = text[1:-1] if text.startswith("[") and text.endswith("]") else text
        try:
            values[name] = [float(item) for item in items.split(",") if item.strip()]
        except ValueError as exc:
            raise ValueError(f"--input-value {spec!r}: values must be numbers") from exc
        if not values[name]:
            raise ValueError(f"--input-value {spec!r}: no value given")
    return values


def apply_input_values(
    model: onnx.ModelProto, values: Mapping[str, Sequence[float]]
) -> None:
    """Give each named graph input an initializer with its value, in place.

    The input must be a tensor of static shape whose element count matches.
    """

    initializers = {init.name for init in model.graph.initializer}
    inputs = {value.name: value for value in model.graph.input}
    for name, items in values.items():
        value_info = inputs.get(name)
        if value_info is None:
            raise ValueError(f"--input-value {name}: no model input named {name!r}")
        if name in initializers:
            raise ValueError(f"--input-value {name}: the input already has a value")
        if value_info.type.WhichOneof("value") != "tensor_type":
            raise ValueError(f"--input-value {name}: only tensor inputs can be pinned")
        tensor_type = value_info.type.tensor_type
        dims = list(tensor_type.shape.dim)
        if any(not dim.HasField("dim_value") for dim in dims):
            raise ValueError(
                f"--input-value {name}: the input needs a static shape (pin its "
                "dims with --input-dim)"
            )
        shape = tuple(dim.dim_value for dim in dims)
        count = int(np.prod(shape, dtype=np.int64))
        if len(items) != count:
            raise ValueError(
                f"--input-value {name}: {len(items)} values for shape {list(shape)}"
            )
        np_dtype = helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)
        if np_dtype.kind not in "biuf":
            raise ValueError(f"--input-value {name}: only numeric inputs can be pinned")
        array = np.array(items, dtype=np.float64)
        if np_dtype.kind in "biu" and not np.all(array == np.round(array)):
            raise ValueError(f"--input-value {name}: integer input needs integers")
        model.graph.initializer.append(
            numpy_helper.from_array(array.astype(np_dtype).reshape(shape), name)
        )
        if count == 1 and np_dtype.kind in "iu":
            _pin_dims_named(model, name, int(array[0]))


def _pin_dims_named(model: onnx.ModelProto, name: str, value: int) -> None:
    """Give the dims named after a pinned scalar input its value.

    Exports name the axis an input value sizes after that input (LFM2:
    ``logits[batch, num_logits_to_keep, vocab]``).
    """

    graph = model.graph
    for value_info in graph.input:
        if value_info.type.WhichOneof("value") != "tensor_type":
            continue
        if any(dim.dim_param == name for dim in value_info.type.tensor_type.shape.dim):
            raise ValueError(
                f"--input-value {name}: input {value_info.name!r} has a dim named "
                f"{name!r}; pin it with --input-dim {name}={value} instead"
            )
    for value_info in (*graph.output, *graph.value_info):
        if value_info.type.WhichOneof("value") != "tensor_type":
            continue
        for dim in value_info.type.tensor_type.shape.dim:
            if dim.HasField("dim_param") and dim.dim_param == name:
                dim.ClearField("dim_param")
                dim.dim_value = value
