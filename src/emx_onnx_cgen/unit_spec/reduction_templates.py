"""Requirement templates of the Reduce ops (see ``templates``)."""

from __future__ import annotations

from .templates import (
    extent_product,
    last_index,
    RequirementText,
    TemplateInput,
    every_index,
    index_vars,
    literal,
    register_requirement_template,
    shapes_known,
    shapes_paragraph,
    subscript,
)

# The value of a reduction over ``{over}`` (the summation variables) of the
# elements ``{x}``; ``{count}`` is the number of reduced elements.
_FORMULAS = {
    "ReduceSum": "sum({over}) {x}",
    "ReduceMean": "sum({over}) {x} / {count}",
    "ReduceMax": "max({over}) {x}",
    "ReduceMin": "min({over}) {x}",
    "ReduceProd": "prod({over}) {x}",
    "ReduceL1": "sum({over}) |{x}|",
    "ReduceL2": "sqrt(sum({over}) {x}^2)",
    "ReduceSumSquare": "sum({over}) {x}^2",
    "ReduceLogSum": "log(sum({over}) {x})",
    "ReduceLogSumExp": "log(sum({over}) exp({x}))",
}
# The opset from which the axes are an input instead of an attribute.
_AXES_INPUT_SINCE = {"ReduceSum": 13}
_NON_NEGATIVE = frozenset({"ReduceL1", "ReduceL2", "ReduceSumSquare"})
# Max and Min compute no new values: they hold for integer types too.
_ANY_NUMBER = frozenset({"ReduceMax", "ReduceMin"})
_INTEGER_TYPES = frozenset(
    {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
)


@register_requirement_template(
    *_FORMULAS, attributes=("axes", "keepdims", "noop_with_empty_axes")
)
def reduction(data: TemplateInput) -> RequirementText | None:
    op_type = data.node.op_type
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y):
        return None
    assert x is not None and y is not None
    assert x.shape is not None and y.shape is not None
    if not (x.is_float or (op_type in _ANY_NUMBER and x.elem_type in _INTEGER_TYPES)):
        return None
    rank = len(x.shape)
    axes = _axes(data, rank)
    if rank == 0 or axes is None:
        return None
    noop = bool(data.attribute("noop_with_empty_axes", 0))
    if not axes and noop:
        return _identity(x, y)
    reduced = sorted(axes) if axes else list(range(rank))
    if any(x.shape[axis] == 0 for axis in reduced):
        # An empty reduction has a value per op (0, 1, -inf, ...): generic.
        return None
    keepdims = bool(data.attribute("keepdims", 1))
    out_vars = index_vars(rank)
    x_indices = [
        f"m{axis}" if axis in reduced else out_vars[axis] for axis in range(rank)
    ]
    if keepdims:
        y_indices = ["0" if axis in reduced else out_vars[axis] for axis in range(rank)]
    else:
        y_indices = [out_vars[axis] for axis in range(rank) if axis not in reduced]
    if len(y_indices) != len(y.shape):
        return None
    over = ", ".join(f"m{axis} = 0 .. {last_index(x.shape[axis])}" for axis in reduced)
    count = extent_product([x.shape[axis] for axis in reduced])
    value = _FORMULAS[op_type].format(
        over=over, x=subscript(x.ref, x_indices), count=count
    )
    formula = f"{subscript(y.ref, y_indices)} = {value}"
    axes_text = ", ".join(str(axis) for axis in reduced)
    paragraphs = [
        every_index(y, formula, y_indices),
        shapes_paragraph((x, y)),
        f"The reduction runs over {'axes' if len(reduced) > 1 else 'axis'} "
        f"{axes_text} of {x.text}"
        + (" (no axes given: all axes)" if not axes else "")
        + "; "
        + (
            "a reduced axis keeps extent 1 in the output (keepdims = 1)."
            if keepdims
            else "a reduced axis is dropped from the output (keepdims = 0)."
        ),
    ]
    if op_type not in _ANY_NUMBER:
        paragraphs.append(_arithmetic_text(op_type))
    return RequirementText(
        tuple(paragraphs),
        postcondition=(
            f"every element of {y.ref} >= 0 or NaN"
            if op_type in _NON_NEGATIVE
            else None
        ),
    )


def _axes(data: TemplateInput, rank: int) -> list[int] | None:
    """The normalized axes; empty if none are given, None if unknown."""
    opset = data.node.opset or 18
    if opset < _AXES_INPUT_SINCE.get(data.node.op_type, 18):
        values = data.attribute("axes")
        if values is None:
            return []
        if not isinstance(values, list):
            return None
    else:
        axes_input = data.input(1)
        if axes_input is None:
            return []
        if axes_input.int_values is None:
            return None
        values = list(axes_input.int_values)
    result = []
    for value in values:
        if not isinstance(value, int) or not -rank <= value < rank:
            return None
        result.append(value % rank)
    return sorted(set(result))


def _identity(x, y) -> RequirementText:
    assert y.shape is not None
    variables = index_vars(len(y.shape))
    formula = f"{subscript(y.ref, variables)} = {subscript(x.ref, variables)}"
    return RequirementText(
        (
            every_index(y, formula, variables),
            shapes_paragraph((x, y)),
            "No axes are given and noop_with_empty_axes = 1: the output is the input.",
        )
    )


def _arithmetic_text(op_type: str) -> str:
    text = (
        "Every operation is in the element type; the order of the "
        + ("product" if op_type == "ReduceProd" else "sum")
        + " is not specified."
    )
    if op_type == "ReduceL2":
        text += " sqrt is the real function."
    elif op_type == "ReduceLogSum":
        text += " log is the real function (log(0) = -inf, NaN below 0)."
    elif op_type == "ReduceLogSumExp":
        text += (
            " exp and log are the real functions; the value does not change "
            "when the maximum m of the reduced elements is subtracted from "
            f"every element first and added to the result "
            f"({literal('m + log(sum exp(x - m))')}), so it is finite for "
            "finite elements even where exp overflows the element type."
        )
    return text
