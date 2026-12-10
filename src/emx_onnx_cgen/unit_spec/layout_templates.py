"""The requirement templates of the ops that only move elements: Reshape
(and Flatten, Squeeze, Unsqueeze), Transpose and Concat (see
``templates``)."""

from __future__ import annotations

from typing import Sequence

from .templates import (
    RequirementText,
    TemplateInput,
    bounds_text,
    index_vars,
    literal,
    register_requirement_template,
    shape_text,
    shapes_known,
    shapes_paragraph,
    subscript,
    every_element,
)

_INTEGER_DIVISION = "/ is the integer division and % the remainder."

# The attribute that gives the output shape, per op; with a known output
# shape it does not change which element goes where.
_RESHAPE_ATTRIBUTES = {
    "Reshape": ("allowzero",),
    "Flatten": ("axis",),
    "Squeeze": ("axes",),
    "Unsqueeze": ("axes",),
}


@register_requirement_template(
    *_RESHAPE_ATTRIBUTES, attributes=("allowzero", "axis", "axes")
)
def reshape(data: TemplateInput) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y):
        return None
    assert x is not None and y is not None
    assert x.shape is not None and y.shape is not None
    if not _static(x.shape) or not _static(y.shape):
        return None
    if _count(x.shape) != _count(y.shape) or _count(y.shape) == 0:
        return None
    variables = index_vars(len(y.shape))
    paragraphs = []
    if _squeezed(x.shape) == _squeezed(y.shape):
        # Only axes of extent 1 differ: the other axes keep their index.
        formula = (
            f"{subscript(y.ref, variables)} = "
            f"{subscript(x.ref, _same_axes(x.shape, y.shape, variables))}"
        )
        paragraphs.append(every_element(y, formula, variables))
    else:
        position = _position(y.shape, variables)
        formula = (
            f"{subscript(y.ref, variables)} = "
            f"{subscript(x.ref, _unravel(x.shape, 'p'))}"
        )
        paragraphs.append(every_element(y, formula, variables))
        paragraphs.append(
            f"{literal('p = ' + position)} is the position of the element in "
            "row-major (C) order"
            + (f"; {_INTEGER_DIVISION}" if "/" in formula else ".")
        )
    op_type = data.node.op_type
    paragraphs.append(shapes_paragraph((x, y)))
    paragraphs.append(
        f"{op_type} only changes the shape: the elements keep their row-major "
        "order" + _attribute_note(data, _RESHAPE_ATTRIBUTES[op_type]) + "."
    )
    return RequirementText(tuple(paragraphs))


@register_requirement_template("Transpose", attributes=("perm",))
def transpose(data: TemplateInput) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y):
        return None
    assert x is not None and y is not None
    assert x.shape is not None and y.shape is not None
    rank = len(x.shape)
    if len(y.shape) != rank:
        return None
    perm_attribute = data.attribute("perm")
    perm = (
        [int(axis) for axis in perm_attribute]
        if isinstance(perm_attribute, list)
        else list(reversed(range(rank)))
    )
    if sorted(perm) != list(range(rank)):
        return None
    if any(y.shape[axis] != x.shape[perm[axis]] for axis in range(rank)):
        return None
    variables = index_vars(rank)
    x_indices = [""] * rank
    for axis, source in enumerate(perm):
        x_indices[source] = variables[axis]
    formula = f"{subscript(y.ref, variables)} = {subscript(x.ref, x_indices)}"
    perm_text = "[" + ", ".join(str(axis) for axis in perm) + "]"
    return RequirementText(
        (
            every_element(y, formula, variables),
            shapes_paragraph((x, y)),
            f"Attribute perm = {perm_text}"
            + (" (default: the axes reversed)" if perm_attribute is None else "")
            + ": axis a of the output is axis perm[a] of the input.",
        )
    )


@register_requirement_template("Concat", attributes=("axis",))
def concat(data: TemplateInput) -> RequirementText | None:
    y = data.output(0)
    parts = [arg for arg in data.inputs if arg.present]
    if y is None or not parts or not shapes_known(y, *parts):
        return None
    assert y.shape is not None
    rank = len(y.shape)
    if rank == 0:
        return None
    axis = int(data.attribute("axis", 1))
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank:
        return None
    extents = []
    for part in parts:
        assert part.shape is not None
        extent = part.shape[axis] if len(part.shape) == rank else None
        if not isinstance(extent, int):
            return None
        extents.append(extent)
    if sum(extents) != y.shape[axis]:
        return None
    variables = index_vars(rank)
    var = variables[axis]
    cases: list[tuple[str, str]] = []
    offset = 0
    for part, extent in zip(parts, extents, strict=True):
        if extent == 0:
            continue
        indices = list(variables)
        indices[axis] = var if offset == 0 else f"{var} - {offset}"
        formula = f"{subscript(y.ref, variables)} = {subscript(part.ref, indices)}"
        if offset == 0:
            condition = f"{var} < {extent}"
        else:
            condition = f"{offset} <= {var} < {offset + extent}"
        cases.append((literal(formula), condition))
        offset += extent
    texts = (
        [cases[0][0]]
        if len(cases) == 1
        else [f"{formula} for {condition}" for formula, condition in cases]
    )
    return RequirementText(
        (
            f"For every element of {y.text} (shape {shape_text(y.shape)}), "
            f"that is for {bounds_text(variables, y.shape)}: " + "; ".join(texts) + ".",
            shapes_paragraph((*parts, y)),
            f"The inputs follow each other along axis {axis} in input order"
            + (
                "; inputs of extent 0 on that axis contribute nothing"
                if 0 in extents
                else ""
            )
            + ".",
        )
    )


def _static(shape: Sequence[int | str]) -> bool:
    return all(isinstance(dim, int) for dim in shape)


def _count(shape: Sequence[int | str]) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def _squeezed(shape: Sequence[int | str]) -> list[int | str]:
    return [dim for dim in shape if dim != 1]


def _same_axes(
    x_shape: Sequence[int | str],
    y_shape: Sequence[int | str],
    variables: Sequence[str],
) -> list[str]:
    """The subscripts of X when X and Y differ only in axes of extent 1."""
    kept = iter(var for var, dim in zip(variables, y_shape, strict=True) if dim != 1)
    return ["0" if dim == 1 else next(kept) for dim in x_shape]


def _strides(shape: Sequence[int | str]) -> list[int]:
    strides = []
    stride = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= int(dim)
    return list(reversed(strides))


def _position(shape: Sequence[int | str], variables: Sequence[str]) -> str:
    terms = [
        var if stride == 1 else f"{var} * {stride}"
        for var, dim, stride in zip(variables, shape, _strides(shape), strict=True)
        if dim != 1
    ]
    return " + ".join(terms) if terms else "0"


def _unravel(shape: Sequence[int | str], position: str) -> list[str]:
    indices = []
    leading = True
    for dim, stride in zip(shape, _strides(shape), strict=True):
        if dim == 1:
            indices.append("0")
            continue
        index = position if stride == 1 else f"{position} / {stride}"
        if not leading:
            index += f" % {dim}"
        indices.append(index)
        leading = False
    return indices


def _attribute_note(data: TemplateInput, names: Sequence[str]) -> str:
    values = [
        f"{name} = {data.attribute(name)}"
        for name in names
        if data.attribute(name) is not None
    ]
    if not values:
        return ""
    return " (" + ", ".join(values) + ")"
