"""The requirement templates of QuantizeLinear and DequantizeLinear (see
``templates``), of onnx and of ``com.microsoft``."""

from __future__ import annotations

from typing import Sequence

from .templates import (
    FLOAT_TYPES,
    RequirementText,
    TemplateInput,
    TensorArg,
    every_element,
    index_vars,
    register_requirement_template,
    shapes_known,
    shapes_paragraph,
    subscript,
)

_MICROSOFT = "com.microsoft"

# The values of the integer types QuantizeLinear saturates to.
_INTEGER_RANGES = {
    "int2": (-2, 1),
    "uint2": (0, 3),
    "int4": (-8, 7),
    "uint4": (0, 15),
    "int8": (-128, 127),
    "uint8": (0, 255),
    "int16": (-32768, 32767),
    "uint16": (0, 65535),
}
_QUANTIZE_INPUTS = frozenset({*FLOAT_TYPES - {"double"}, "int32"})
_DEQUANTIZE_INPUTS = frozenset({*_INTEGER_RANGES, "int32"})
_SCALE_TYPES = frozenset({"float", "float16", "bfloat16"})


def _quantize_linear(data: TemplateInput) -> RequirementText | None:
    x, scale, zero_point, y = (
        data.input(0),
        data.input(1),
        data.input(2),
        data.output(0),
    )
    if not shapes_known(x, scale, y) or zero_point and zero_point.shape is None:
        return None
    assert x is not None and scale is not None and y is not None
    assert x.shape is not None and y.shape is not None
    limits = _INTEGER_RANGES.get(y.elem_type or "")
    if (
        limits is None
        or x.elem_type not in _QUANTIZE_INPUTS
        or scale.elem_type not in _SCALE_TYPES
    ):
        return None
    variables = index_vars(len(y.shape))
    indices = _scale_indices(data, x, scale, variables)
    if indices is None or x.shape != y.shape:
        return None
    quotient = f"{subscript(x.ref, variables)} / {subscript(scale.ref, indices)}"
    value = f"round({quotient})"
    if zero_point is not None:
        zero_indices = _zero_point_indices(scale, zero_point, indices)
        if zero_indices is None:
            return None
        value += f" + {subscript(zero_point.ref, zero_indices)}"
    formula = f"{subscript(y.ref, variables)} = saturate({value})"
    low, high = limits
    conversion = (
        f"The input is converted to {scale.elem_type}; the"
        if x.elem_type != scale.elem_type
        else "The"
    )
    return RequirementText(
        (
            every_element(y, formula, variables),
            shapes_paragraph((x, scale, zero_point, y)),
            f"{conversion} division is the IEEE 754 division in the type of "
            f"the scale ({scale.elem_type}); round(v) rounds to the nearest "
            "integer, halfway cases to the even one; saturate(v) clamps v to "
            f"[{low}..{high}], the range of {y.elem_type}"
            + ("" if zero_point is not None else "; no zero point (0)")
            + ". "
            + _granularity_text(data, x, scale, indices),
        )
    )


def _dequantize_linear(data: TemplateInput) -> RequirementText | None:
    x, scale, zero_point, y = (
        data.input(0),
        data.input(1),
        data.input(2),
        data.output(0),
    )
    if not shapes_known(x, scale, y) or zero_point and zero_point.shape is None:
        return None
    assert x is not None and scale is not None and y is not None
    assert x.shape is not None and y.shape is not None
    if (
        x.elem_type not in _DEQUANTIZE_INPUTS
        or scale.elem_type not in _SCALE_TYPES
        or y.elem_type not in _SCALE_TYPES
    ):
        return None
    variables = index_vars(len(y.shape))
    indices = _scale_indices(data, x, scale, variables)
    if indices is None or x.shape != y.shape:
        return None
    element = subscript(x.ref, variables)
    if zero_point is not None:
        zero_indices = _zero_point_indices(scale, zero_point, indices)
        if zero_indices is None:
            return None
        element = f"({element} - {subscript(zero_point.ref, zero_indices)})"
    formula = (
        f"{subscript(y.ref, variables)} = {element} * {subscript(scale.ref, indices)}"
    )
    difference = (
        "The difference to the zero point is exact (an integer); it is converted to "
        if zero_point is not None
        else "The input is converted to "
    )
    return RequirementText(
        (
            every_element(y, formula, variables),
            shapes_paragraph((x, scale, zero_point, y)),
            f"{difference}the type of the output ({y.elem_type}), rounded to "
            "nearest even, and the multiplication is the IEEE 754 "
            "multiplication in that type"
            + ("" if zero_point is not None else "; no zero point (0)")
            + ". "
            + _granularity_text(data, x, scale, indices),
        )
    )


register_requirement_template(
    "QuantizeLinear",
    attributes=("axis", "block_size", "output_dtype", "saturate"),
)(_quantize_linear)
register_requirement_template(
    "QuantizeLinear", attributes=("axis",), domain=_MICROSOFT
)(_quantize_linear)
register_requirement_template(
    "DequantizeLinear", attributes=("axis", "block_size", "output_dtype")
)(_dequantize_linear)
register_requirement_template(
    "DequantizeLinear", attributes=("axis",), domain=_MICROSOFT
)(_dequantize_linear)


def _axis(data: TemplateInput, rank: int) -> int | None:
    axis = int(data.attribute("axis", 1))
    axis = axis + rank if axis < 0 else axis
    return axis if 0 <= axis < rank else None


def _scale_indices(
    data: TemplateInput,
    x: TensorArg,
    scale: TensorArg,
    variables: Sequence[str],
) -> list[str] | None:
    """The subscripts of the scale (and zero point) for the element of x at
    ``variables``; None for a granularity the template does not cover."""
    assert x.shape is not None and scale.shape is not None
    if all(dim == 1 for dim in scale.shape):
        return ["0"] * len(scale.shape)
    axis = _axis(data, len(x.shape))
    if axis is None:
        return None
    block = int(data.attribute("block_size", 0))
    if block == 0:
        if len(scale.shape) == 1 and scale.shape[0] == x.shape[axis]:
            return [variables[axis]]
        return None
    if len(scale.shape) != len(x.shape):
        return None
    indices = []
    for index, (x_dim, s_dim) in enumerate(zip(x.shape, scale.shape, strict=True)):
        if index != axis:
            if x_dim != s_dim:
                return None
            indices.append(variables[index])
        elif not isinstance(x_dim, int) or s_dim != -(-x_dim // block):
            return None
        else:
            indices.append(f"{variables[index]} / {block}")
    return indices


def _zero_point_indices(
    scale: TensorArg, zero_point: TensorArg, indices: Sequence[str]
) -> list[str] | None:
    """The subscripts of the zero point: those of the scale; a single
    zero point may have another rank than a single scale ([] and [1])."""
    assert scale.shape is not None and zero_point.shape is not None
    if zero_point.shape == scale.shape:
        return list(indices)
    if all(dim == 1 for dim in (*scale.shape, *zero_point.shape)):
        return ["0"] * len(zero_point.shape)
    return None


def _granularity_text(
    data: TemplateInput, x: TensorArg, scale: TensorArg, indices: Sequence[str]
) -> str:
    if all(index == "0" for index in indices):
        return "One scale for the whole tensor (per-tensor)."
    assert x.shape is not None
    axis = _axis(data, len(x.shape))
    if len(indices) == 1:
        return f"One scale per index of axis {axis} (per-axis)."
    block = data.attribute("block_size")
    return (
        f"One scale per block of {block} indices of axis {axis} (blocked); "
        "/ is the integer division."
    )
