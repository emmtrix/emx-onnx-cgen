"""Requirement templates of Conv and the pooling ops (see ``templates``).

The spatial axes follow the batch axis ``n`` and the channel axis; output
position ``o`` and kernel position ``k`` of an axis read the input at
``o * stride + k * dilation - pad_begin``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .templates import (
    RequirementText,
    TemplateInput,
    TensorArg,
    every_element,
    every_index,
    extent_product,
    index_vars,
    last_index,
    number,
    register_requirement_template,
    shape_text,
    shapes_known,
    shapes_paragraph,
    subscript,
)


@dataclass(frozen=True)
class _Window:
    """The sliding window of one node, per spatial axis."""

    kernel: tuple[int, ...]
    strides: tuple[int, ...]
    dilations: tuple[int, ...]
    begin: tuple[int, ...]
    end: tuple[int, ...]
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    auto_pad: str

    @property
    def inside(self) -> bool:
        """Whether every window lies inside the input (no padding read)."""
        return all(
            begin == 0 and (out - 1) * stride + (kernel - 1) * dilation < size
            for begin, out, stride, kernel, dilation, size in zip(
                self.begin,
                self.out_spatial,
                self.strides,
                self.kernel,
                self.dilations,
                self.in_spatial,
                strict=True,
            )
        )

    def position(self, axis: int, out_var: str, kernel_var: str) -> str:
        """The input index that output and kernel position read."""
        stride, dilation = self.strides[axis], self.dilations[axis]
        text = out_var if stride == 1 else f"{out_var} * {stride}"
        text += f" + {kernel_var}" if dilation == 1 else f" + {kernel_var} * {dilation}"
        pad = self.begin[axis]
        return f"{text} - {pad}" if pad else text

    def kernel_sum_vars(self, kernel_vars: Sequence[str]) -> str:
        return ", ".join(
            f"{var} = 0 .. {extent - 1}"
            for var, extent in zip(kernel_vars, self.kernel, strict=True)
        )

    def attributes_text(self) -> str:
        pads = [*self.begin, *self.end]
        text = (
            f"kernel_shape = {list(self.kernel)}, strides = {list(self.strides)}, "
            f"dilations = {list(self.dilations)}, pads = {pads}"
        )
        if self.auto_pad != "NOTSET":
            text += (
                f" (from auto_pad = {self.auto_pad}: the padding an axis needs, "
                "split between begin and end, an odd one more at the "
                + ("end" if self.auto_pad == "SAME_UPPER" else "begin")
                + ")"
                if self.auto_pad.startswith("SAME")
                else f" (auto_pad = {self.auto_pad})"
            )
        return text

    def padded_text(self) -> str:
        """The input indices inside the padded input, per spatial axis."""
        return ", ".join(
            f"[-{begin}..{extent + end - 1}]"
            for begin, extent, end in zip(
                self.begin, self.in_spatial, self.end, strict=True
            )
        )


def _ints(value: object, count: int, default: int) -> tuple[int, ...] | None:
    if value is None:
        return (default,) * count
    if not isinstance(value, list) or not all(isinstance(v, int) for v in value):
        return None
    return tuple(value)


def _window(
    data: TemplateInput,
    x: TensorArg,
    y: TensorArg,
    kernel: Sequence[int | str] | None = None,
) -> _Window | None:
    """The window of a node with static spatial extents; None otherwise."""
    assert x.shape is not None and y.shape is not None
    rank = len(x.shape) - 2
    if rank < 1 or len(y.shape) != len(x.shape):
        return None
    in_spatial = x.shape[2:]
    out_spatial = y.shape[2:]
    kernel = data.attribute("kernel_shape") or (list(kernel) if kernel else None)
    if not all(isinstance(dim, int) for dim in [*in_spatial, *out_spatial]):
        return None
    kernel_shape = _ints(kernel, rank, 1) if kernel is not None else None
    strides = _ints(data.attribute("strides"), rank, 1)
    dilations = _ints(data.attribute("dilations"), rank, 1)
    pads = _ints(data.attribute("pads"), 2 * rank, 0)
    if None in (kernel_shape, strides, dilations, pads):
        return None
    assert kernel_shape is not None and strides is not None
    assert dilations is not None and pads is not None
    if not (len(kernel_shape) == len(strides) == len(dilations) == rank):
        return None
    if len(pads) != 2 * rank:
        return None
    auto_pad = str(data.attribute("auto_pad", "NOTSET"))
    begin, end = list(pads[:rank]), list(pads[rank:])
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        # Whether the padding counts the dilation is not specified, and
        # ONNX Runtime and onnx.reference leave it out: no template.
        if any(dilation != 1 for dilation in dilations):
            return None
        for axis in range(rank):
            out, size = int(out_spatial[axis]), int(in_spatial[axis])
            span = (kernel_shape[axis] - 1) * dilations[axis] + 1
            total = max(0, (out - 1) * strides[axis] + span - size)
            small = total // 2
            begin[axis] = small if auto_pad == "SAME_UPPER" else total - small
            end[axis] = total - begin[axis]
    elif auto_pad == "VALID":
        begin, end = [0] * rank, [0] * rank
    elif auto_pad != "NOTSET":
        return None
    return _Window(
        kernel=kernel_shape,
        strides=strides,
        dilations=dilations,
        begin=tuple(begin),
        end=tuple(end),
        in_spatial=tuple(int(dim) for dim in in_spatial),
        out_spatial=tuple(int(dim) for dim in out_spatial),
        auto_pad=auto_pad,
    )


@register_requirement_template(
    "Conv",
    attributes=("auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"),
)
def conv(data: TemplateInput) -> RequirementText | None:
    x, w, b, y = data.input(0), data.input(1), data.input(2), data.output(0)
    if not shapes_known(x, w, y) or not (x.is_float and w.is_float):
        return None
    assert x is not None and w is not None and y is not None
    assert x.shape is not None and w.shape is not None and y.shape is not None
    if len(w.shape) != len(x.shape) or not all(
        isinstance(dim, int) for dim in w.shape[1:]
    ):
        return None
    window = _window(data, x, y, w.shape[2:])
    group = data.attribute("group", 1)
    if window is None or not isinstance(group, int) or group < 1:
        return None
    if b is not None and b.shape is None:
        return None
    rank = len(window.kernel)
    out_vars = index_vars(rank, "o")
    kernel_vars = index_vars(rank, "k")
    per_group = w.shape[1]
    out_channels = y.shape[1]
    if group == 1:
        channel = "c"
    elif isinstance(out_channels, int) and out_channels % group == 0:
        channel = f"m / {out_channels // group} * {per_group} + c"
    else:
        return None
    positions = [
        window.position(axis, out_vars[axis], kernel_vars[axis]) for axis in range(rank)
    ]
    x_term = subscript(x.ref, ["n", channel, *positions])
    w_term = subscript(w.ref, ["m", "c", *kernel_vars])
    total = (
        f"sum(c = 0 .. {per_group - 1}, {window.kernel_sum_vars(kernel_vars)}) "
        f"{x_term} * {w_term}"
    )
    if b is not None:
        total = f"{subscript(b.ref, ['m'])} + {total}"
    variables = ["n", "m", *out_vars]
    formula = f"{subscript(y.ref, variables)} = {total}"
    paragraphs = [
        every_element(y, formula, variables),
        shapes_paragraph((x, w, b, y)),
        _padding_text(x, window)
        + f"Attributes: {window.attributes_text()}, group = {group}"
        + (
            f"; m / {out_channels // group} is the integer division (the group of "
            "output channel m)."
            if group > 1 and isinstance(out_channels, int)
            else "."
        ),
        "Every product and sum is in the element type; the order of the sum "
        "is not specified.",
    ]
    return RequirementText(tuple(paragraphs))


def _padding_text(x: TensorArg, window: _Window) -> str:
    """How a term outside the input counts, with a trailing space; empty
    if every window lies inside the input."""
    if window.inside:
        return ""
    return (
        f"A term whose input index on a spatial axis lies outside "
        f"{x.text} {shape_text(x.shape)} reads 0 (padding). "
    )


@register_requirement_template(
    "MaxPool",
    attributes=(
        "auto_pad",
        "ceil_mode",
        "dilations",
        "kernel_shape",
        "pads",
        "storage_order",
        "strides",
    ),
)
def max_pool(data: TemplateInput) -> RequirementText | None:
    # storage_order only orders the Indices output, which keeps the node
    # generic.
    if data.output(1) is not None:
        return None
    return _pool(data, "max")


@register_requirement_template(
    "AveragePool",
    attributes=(
        "auto_pad",
        "ceil_mode",
        "count_include_pad",
        "dilations",
        "kernel_shape",
        "pads",
        "strides",
    ),
)
def average_pool(data: TemplateInput) -> RequirementText | None:
    return _pool(data, "average")


@register_requirement_template(
    "LpPool",
    attributes=(
        "auto_pad",
        "ceil_mode",
        "dilations",
        "kernel_shape",
        "p",
        "pads",
        "strides",
    ),
)
def lp_pool(data: TemplateInput) -> RequirementText | None:
    return _pool(data, "lp")


def _pool(data: TemplateInput, kind: str) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y) or not (x.is_float and y.is_float):
        return None
    assert x is not None and y is not None
    assert x.shape is not None and y.shape is not None
    window = _window(data, x, y)
    if window is None:
        return None
    rank = len(window.kernel)
    out_vars = index_vars(rank, "o")
    kernel_vars = index_vars(rank, "k")
    positions = [
        window.position(axis, out_vars[axis], kernel_vars[axis]) for axis in range(rank)
    ]
    element = subscript(x.ref, ["n", "c", *positions])
    over = window.kernel_sum_vars(kernel_vars)
    variables = ["n", "c", *out_vars]
    left = subscript(y.ref, variables)
    p = data.attribute("p", 2)
    rest = _padding_text(x, window)
    if kind == "max":
        formula = f"{left} = max({over}) {element}"
        if not window.inside:
            rest = (
                "The maximum runs only over the window positions whose input "
                f"indices all lie inside {x.text} {shape_text(x.shape)}. "
            )
    elif kind == "lp":
        formula = f"{left} = (sum({over}) |{element}|^{number(p)})^(1/{number(p)})"
    elif window.inside:
        formula = f"{left} = sum({over}) {element} / {extent_product(window.kernel)}"
    else:
        formula = f"{left} = sum({over}) {element} / count"
        rest += _count_text(data, window) + " "
    paragraphs = [
        every_element(y, formula, variables),
        shapes_paragraph((x, y)),
        rest
        + f"Attributes: {window.attributes_text()}"
        + (f", p = {number(p)}." if kind == "lp" else "."),
    ]
    if kind == "max":
        return RequirementText(tuple(paragraphs))
    paragraphs.append(
        "Every operation is in the element type; the order of the sum is not specified."
    )
    return RequirementText(
        tuple(paragraphs),
        postcondition=f"every element of {y.ref} >= 0 or NaN" if kind == "lp" else None,
    )


def _count_text(data: TemplateInput, window: _Window) -> str:
    if data.attribute("count_include_pad", 0):
        return (
            "count is the number of window positions whose input indices lie "
            f"inside the padded input, {window.padded_text()} per spatial axis "
            "(count_include_pad = 1); a position past the end padding, which "
            "ceil_mode can add, does not count."
        )
    return (
        "count is the number of window positions whose input indices lie "
        "inside the input (count_include_pad = 0)."
    )


@register_requirement_template("GlobalAveragePool", "GlobalMaxPool", attributes=())
def global_pool(data: TemplateInput) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y) or not (x.is_float and y.is_float):
        return None
    assert x is not None and y is not None
    assert x.shape is not None and y.shape is not None
    rank = len(x.shape) - 2
    if rank < 1 or len(y.shape) != len(x.shape):
        return None
    spatial = x.shape[2:]
    sum_vars = index_vars(rank, "m")
    over = ", ".join(
        f"{var} = 0 .. {last_index(extent)}"
        for var, extent in zip(sum_vars, spatial, strict=True)
    )
    element = subscript(x.ref, ["n", "c", *sum_vars])
    left = subscript(y.ref, ["n", "c", *(["0"] * rank)])
    if data.node.op_type == "GlobalMaxPool":
        formula = f"{left} = max({over}) {element}"
    else:
        formula = f"{left} = sum({over}) {element} / {extent_product(spatial)}"
    paragraphs = [
        every_index(y, formula, ["n", "c", *(["0"] * rank)]),
        shapes_paragraph((x, y)),
    ]
    if data.node.op_type == "GlobalAveragePool":
        paragraphs.append(
            "Every operation is in the element type; the order of the sum is "
            "not specified."
        )
    return RequirementText(tuple(paragraphs))
