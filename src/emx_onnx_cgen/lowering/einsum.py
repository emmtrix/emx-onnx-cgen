from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.model import Graph, Node
from ..ir.ops import EinsumOp
from .common import node_dtype as _node_dtype
from .common import value_shape as _value_shape
from .registry import register_lowering

_ELLIPSIS = "..."


def _ellipsis_label(index: int) -> str:
    # Not a letter, so it cannot clash with the equation's own labels.
    return f".{index}"


def _split_term(term: str, equation: str) -> tuple[str, str | None]:
    """The letters before and after the ellipsis (``None`` without one)."""

    if term.count(_ELLIPSIS) > 1:
        raise UnsupportedOpError(
            f"Einsum equation '{equation}' has more than one ellipsis in '{term}'"
        )
    before, found, after = term.partition(_ELLIPSIS)
    for label in before + after:
        if not label.isascii() or not label.isalpha():
            raise UnsupportedOpError(
                f"Einsum equation '{equation}' has an invalid label '{label}'"
            )
    return (before, after) if found else (before, None)


def _term_labels(term: str, rank: int, equation: str) -> tuple[str, ...]:
    before, after = _split_term(term, equation)
    if after is None:
        if len(before) != rank:
            raise ShapeInferenceError(
                f"Einsum term '{term}' of '{equation}' needs rank {len(before)}, "
                f"got rank {rank}"
            )
        return tuple(before)
    own_rank = rank - len(before) - len(after)
    if own_rank < 0:
        raise ShapeInferenceError(
            f"Einsum term '{term}' of '{equation}' needs at least rank "
            f"{len(before) + len(after)}, got rank {rank}"
        )
    broadcast = tuple(_ellipsis_label(index) for index in range(own_rank))
    return (*before, *broadcast, *after)


def parse_einsum_equation(
    equation: str, input_ranks: Sequence[int]
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    """Labels of every input axis and of the output axes.

    The dims an ellipsis stands for get the labels ``.0``, ``.1``, ... (the
    same number in every term; a dim of size 1 broadcasts). Without ``->``
    the output is the ellipsis dims followed by the labels used once, in
    ASCII order.
    """

    normalized = equation.replace(" ", "")
    lhs, arrow, rhs = normalized.partition("->")
    terms = lhs.split(",")
    if len(terms) != len(input_ranks):
        raise UnsupportedOpError(
            f"Einsum equation '{equation}' has {len(terms)} terms for "
            f"{len(input_ranks)} inputs"
        )
    ellipsis_ranks = []
    for term, rank in zip(terms, input_ranks):
        before, after = _split_term(term, equation)
        if after is not None:
            ellipsis_ranks.append(rank - len(before) - len(after))
    if len(set(ellipsis_ranks)) > 1:
        raise UnsupportedOpError(
            f"Einsum equation '{equation}' uses its ellipsis for different "
            f"numbers of dims ({ellipsis_ranks}); ONNX needs the same number"
        )
    ellipsis_rank = max(ellipsis_ranks, default=0)
    input_labels = tuple(
        _term_labels(term, rank, equation) for term, rank in zip(terms, input_ranks)
    )
    broadcast = tuple(_ellipsis_label(index) for index in range(ellipsis_rank))
    if not arrow:
        counts = Counter(label for term in terms for label in term if label != ".")
        once = sorted(label for label, count in counts.items() if count == 1)
        return input_labels, (*broadcast, *once)
    before, after = _split_term(rhs, equation)
    if after is None:
        if ellipsis_rank:
            raise UnsupportedOpError(
                f"Einsum equation '{equation}' broadcasts an ellipsis but has "
                "none in its output"
            )
        output_labels = tuple(before)
    else:
        output_labels = (*before, *broadcast, *after)
    known = {label for labels in input_labels for label in labels}
    for label in output_labels:
        if label not in known:
            raise UnsupportedOpError(
                f"Einsum equation '{equation}' has output label '{label}' "
                "without an input"
            )
    if len(set(output_labels)) != len(output_labels):
        raise UnsupportedOpError(
            f"Einsum equation '{equation}' repeats an output label"
        )
    return input_labels, output_labels


def _label_sizes(
    equation: str,
    input_labels: Sequence[tuple[str, ...]],
    input_shapes: Sequence[tuple[int, ...]],
) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for labels, shape in zip(input_labels, input_shapes):
        for label, dim in zip(labels, shape):
            known = sizes.get(label)
            if known is None or known == 1 and label.startswith("."):
                sizes[label] = dim
            elif dim != known and not (dim == 1 and label.startswith(".")):
                raise ShapeInferenceError(
                    f"Einsum '{equation}' label '{label}' has sizes {known} and "
                    f"{dim} (input shapes {list(input_shapes)})"
                )
    return sizes


@register_lowering("Einsum")
def lower_einsum(graph: Graph, node: Node) -> EinsumOp:
    if not node.inputs or len(node.outputs) != 1:
        raise UnsupportedOpError("Einsum must have 1 output and at least 1 input")
    equation_value = node.attrs.get("equation")
    if equation_value is None:
        raise UnsupportedOpError("Einsum equation attribute is required")
    equation = (
        equation_value.decode()
        if isinstance(equation_value, (bytes, bytearray))
        else str(equation_value)
    )
    input_shapes = tuple(_value_shape(graph, name, node) for name in node.inputs)
    output_shape = _value_shape(graph, node.outputs[0], node)
    op_dtype = _node_dtype(graph, node, *node.inputs, *node.outputs)
    input_labels, output_labels = parse_einsum_equation(
        equation, [len(shape) for shape in input_shapes]
    )
    sizes = _label_sizes(equation, input_labels, input_shapes)
    expected = tuple(sizes[label] for label in output_labels)
    if output_shape != expected:
        raise ShapeInferenceError(
            f"Einsum '{equation}' output must have shape {expected}, got "
            f"{output_shape} (input shapes {list(input_shapes)})"
        )
    return EinsumOp(
        inputs=tuple(node.inputs),
        output=node.outputs[0],
        input_labels=input_labels,
        output_labels=output_labels,
        input_shapes=input_shapes,
        output_shape=output_shape,
        dtype=op_dtype,
        input_dtype=op_dtype,
    )
