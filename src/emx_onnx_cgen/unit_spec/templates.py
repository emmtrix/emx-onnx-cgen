"""Requirement templates: the ONNX semantics of an op for one node.

A template gets the stage 1 data of a node (attributes with schema defaults,
shapes, types) and the C parameters that carry its tensors, and states what
the node computes for these shapes and attributes. It describes ONNX, not the
kernel: the test tool computes the expected outputs from this text, so a
kernel that does something else fails. A template returns None for a node it
does not cover (e.g. an element type it has no formula for); the node then
keeps the generic requirement.

Formulas index tensors with one subscript per axis, ``Y[i0, i1]``, and name
a tensor by the C parameter that carries it, or by its quoted ONNX name if
the generated code uses its constant value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .coverage import RuleRegistry
from .needs import rst_escape
from .onnx_spec import OnnxNode

FLOAT_TYPES = frozenset({"float", "double", "float16", "bfloat16"})


@dataclass(frozen=True)
class TensorArg:
    """An input or output of the node, with the C parameter that carries it."""

    name: str
    # None: the node passes no parameter (the code uses a constant value).
    param: str | None
    shape: tuple[int | str, ...] | None
    elem_type: str | None
    # The values of a small integer constant, flattened.
    int_values: tuple[int, ...] | None = None

    @property
    def present(self) -> bool:
        return bool(self.name)

    @property
    def ref(self) -> str:
        return self.param if self.param else '"' + self.name.replace("`", "'") + '"'

    @property
    def text(self) -> str:
        """The reference in running RST text (outside a literal)."""
        return rst_escape(self.ref)

    @property
    def rank(self) -> int | None:
        return None if self.shape is None else len(self.shape)

    @property
    def is_float(self) -> bool:
        return self.elem_type in FLOAT_TYPES


@dataclass(frozen=True)
class TemplateInput:
    node: OnnxNode
    function: str
    inputs: tuple[TensorArg, ...]
    outputs: tuple[TensorArg, ...]

    def input(self, index: int) -> TensorArg | None:
        if index < len(self.inputs) and self.inputs[index].present:
            return self.inputs[index]
        return None

    def output(self, index: int) -> TensorArg | None:
        if index < len(self.outputs) and self.outputs[index].present:
            return self.outputs[index]
        return None

    def attribute(self, name: str, default: object = None) -> object:
        return self.node.attributes.get(name, default)


@dataclass(frozen=True)
class RequirementText:
    # Paragraphs after the generic first sentence; RST, formulas as literals.
    paragraphs: tuple[str, ...]
    precondition: str | None = None
    postcondition: str | None = None


Template = Callable[[TemplateInput], "RequirementText | None"]
_TEMPLATES: RuleRegistry[Template] = RuleRegistry("requirement template")


def register_requirement_template(
    *op_types: str, attributes: Iterable[str] | None, domain: str = ""
) -> Callable[[Template], Template]:
    """Register a template for ``op_types``, which handles ``attributes``
    (``coverage.py``)."""

    def register(template: Template) -> Template:
        _TEMPLATES.add(op_types, template, attributes=attributes, domain=domain)
        return template

    return register


def requirement_template(node: OnnxNode) -> Template | None:
    """The template for a node, if it covers the node."""
    return _TEMPLATES.lookup(
        node.op_type, node.domain, node.opset, node.attributes, node.inputs
    )


def template_ops() -> tuple[str, ...]:
    """The ops with a template, as ``op`` or ``domain.op``."""
    return tuple(
        sorted(
            op if not domain else f"{domain}.{op}" for domain, op in _TEMPLATES.keys()
        )
    )


# -- formatting ---------------------------------------------------------------


def literal(text: str) -> str:
    return f"``{text}``"


def shape_text(shape: Sequence[int | str] | None) -> str:
    if shape is None:
        return "unknown shape"
    return "[" + ", ".join(str(dim) for dim in shape) + "]"


def number(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return f"{value:.1f}"
    return str(value)


def index_vars(rank: int, prefix: str = "i") -> list[str]:
    return [f"{prefix}{axis}" for axis in range(rank)]


def subscript(ref: str, indices: Sequence[str]) -> str:
    return f"{ref}[{', '.join(indices)}]" if indices else ref


def bounds_text(variables: Sequence[str], shape: Sequence[int | str]) -> str:
    """``0 <= i0 < 2 and 0 <= i1 < N``."""
    return " and ".join(
        f"0 <= {var} < {dim}" for var, dim in zip(variables, shape, strict=True)
    )


def broadcast_indices(
    arg_shape: Sequence[int | str],
    out_shape: Sequence[int | str],
    out_vars: Sequence[str],
) -> list[str] | None:
    """The subscripts of an input for output index ``out_vars`` under
    multidirectional (numpy) broadcasting; None if the shapes do not
    broadcast to ``out_shape`` (the template then does not apply)."""
    offset = len(out_shape) - len(arg_shape)
    if offset < 0:
        return None
    indices = []
    for axis, dim in enumerate(arg_shape):
        out_dim = out_shape[axis + offset]
        if dim == 1 and out_dim != 1:
            indices.append("0")
        elif dim == out_dim or isinstance(dim, str) or isinstance(out_dim, str):
            indices.append(out_vars[axis + offset])
        else:
            return None
    return indices


def shapes_known(*args: TensorArg | None) -> bool:
    return all(arg is not None and arg.shape is not None for arg in args)


def every_element(output: TensorArg, formula: str, variables: Sequence[str]) -> str:
    assert output.shape is not None
    if not variables:
        return f"{output.text} is a scalar: {literal(formula)}."
    return (
        f"For every element of {output.text} (shape {shape_text(output.shape)}), "
        f"that is for {bounds_text(variables, output.shape)}: {literal(formula)}."
    )


def last_index(extent: int | str) -> str:
    """The last index of an axis, for ``m = 0 .. last``."""
    return str(extent - 1) if isinstance(extent, int) else f"{extent} - 1"


def extent_product(extents: Sequence[int | str]) -> str:
    """The number of elements of ``extents``: a number if all are static."""
    if all(isinstance(extent, int) for extent in extents):
        count = 1
        for extent in extents:
            count *= int(extent)
        return str(count)
    return "(" + " * ".join(str(extent) for extent in extents) + ")"


def every_index(output: TensorArg, formula: str, indices: Sequence[str]) -> str:
    """Like ``every_element`` for an output whose subscripts are partly
    fixed (``"0"`` for an axis of extent 1 that the formula does not index)."""
    assert output.shape is not None
    bound = [
        (var, dim)
        for var, dim in zip(indices, output.shape, strict=True)
        if not var.isdigit()
    ]
    if not bound:
        return f"{output.text} (shape {shape_text(output.shape)}): {literal(formula)}."
    return (
        f"For every element of {output.text} (shape {shape_text(output.shape)}), "
        f"that is for {bounds_text([v for v, _ in bound], [d for _, d in bound])}: "
        f"{literal(formula)}."
    )


def shapes_paragraph(args: Sequence[TensorArg | None]) -> str:
    parts = [
        f"{arg.text} {shape_text(arg.shape)} ({arg.elem_type or 'unknown type'})"
        for arg in args
        if arg is not None
    ]
    return "Shapes: " + ", ".join(parts) + "."


# -- templates ----------------------------------------------------------------

from . import op_templates as _op_templates  # noqa: E402,F401  (registers)
from . import pooling_templates as _pooling_templates  # noqa: E402,F401
from . import reduction_templates as _reduction_templates  # noqa: E402,F401
from . import layout_templates as _layout_templates  # noqa: E402,F401
from . import quantize_templates as _quantize_templates  # noqa: E402,F401
