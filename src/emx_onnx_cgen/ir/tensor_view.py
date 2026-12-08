"""A kernel input that reads its source tensor through a permutation of the axes.

A `Transpose` whose output only feeds kernels that can index a permuted view is
folded into them (`permuted_views.py`, docs/permuted-input-views.md): the
consumer reads the transpose's source directly. Its parameter is declared with
the source shape, and every access subscripts the source in its own axis order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

_T = TypeVar("_T")

# Key of the `OpContext` derived value that maps an input field to its view.
INPUT_VIEWS_KEY = "input_views"


@dataclass(frozen=True)
class PermutedView:
    """Axis `i` of the viewed tensor is axis `perm[i]` of the source (ONNX
    Transpose semantics: `view.shape[i] == source.shape[perm[i]]`)."""

    perm: tuple[int, ...]

    def shape(self, source_shape: Sequence[_T]) -> tuple[_T, ...]:
        """The shape of the view, from the shape of its source."""
        return tuple(source_shape[axis] for axis in self.perm)

    def dim_names(self, source_names: Mapping[int, _T]) -> dict[int, _T]:
        """Runtime dim names per axis of the view, from those of the source."""
        return {
            axis: source_names[source_axis]
            for axis, source_axis in enumerate(self.perm)
            if source_axis in source_names
        }

    def source_subscripts(self, subscripts: Sequence[str]) -> tuple[str, ...]:
        """The subscripts of the source element at `subscripts` of the view."""
        if len(subscripts) != len(self.perm):
            raise ValueError(
                f"{len(subscripts)} subscripts for a view of rank {len(self.perm)}"
            )
        source = [""] * len(self.perm)
        for axis, source_axis in enumerate(self.perm):
            source[source_axis] = subscripts[axis]
        return tuple(source)

    def then(self, perm: Sequence[int]) -> PermutedView:
        """The view of `Transpose(this view, perm)` on the same source."""
        return PermutedView(tuple(self.perm[axis] for axis in perm))


class _DerivedLookup(Protocol):
    def maybe_derived(self, op: object, key: str) -> object | None: ...


def input_views(lookup: _DerivedLookup, op: object) -> Mapping[str, PermutedView]:
    """The views of `op`'s input fields, by field name (none for most ops)."""
    views = lookup.maybe_derived(op, INPUT_VIEWS_KEY)
    if views is None:
        return {}
    assert isinstance(views, dict)
    return views
