"""A kernel input that reads its source tensor through a view.

A view maps every element of the tensor an op sees to an element of a source
tensor, with one subscript per source axis: `start + step * v` for the loop
variable `v` of a view axis, or a fixed subscript. This expresses Transpose
(permuted axes), Slice and Split (offsets and steps), Squeeze/Unsqueeze (fixed
subscript 0, axes without a source axis) and broadcasting (a view axis no
source axis follows) without a copy. Kernels keep indexing a multi-dimensional
array with one subscript per axis.

A view may also compute the element from the source element (`ValueMap`):
DequantizeLinear with a constant scalar scale and zero point. Only kernels
that opt in (`OpBase.reads_value_view`) read such a view.

`view_folding.py` folds ops that only move data into the kernels that read
their output (docs/tensor-views.md); each such op states the view of its
output (`OpBase.output_views`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, TypeVar

_T = TypeVar("_T")

# Key of the `OpContext` derived value that maps an input field to its view.
INPUT_VIEWS_KEY = "input_views"
# Key of the derived value that maps an output field to the view it writes
# (`--tensor-views multi-write`): the kernel writes its output into that part
# of a larger tensor (a part of a Concat output).
OUTPUT_VIEWS_KEY = "output_views"


@dataclass(frozen=True)
class DimOf:
    """The runtime extent of axis `axis` of `tensor`, as a term of a start:
    the length of a growing state, at which its new rows begin.

    `spelling` is how a subscript spells it: the dim param of the ONNX model
    in kernel comments, the C name of the dim parameter once the emitter
    resolved it (`TensorView.with_dim_spellings`)."""

    tensor: str
    axis: int
    spelling: str


@dataclass(frozen=True)
class ValueMap:
    """How the element an op sees is computed from the source element:
    `((compute_type)src - zero_point) * scale`, the arithmetic of the
    DequantizeLinear kernel, with the constant scalar scale and zero point as
    literals. It does not depend on the subscripts, so it composes with every
    index map."""

    compute_type: str
    zero_point: str | None
    scale: str

    def apply(self, element: str) -> str:
        value = f"({self.compute_type}){element}"
        if self.zero_point is not None:
            value = f"({value} - {self.zero_point})"
        return f"({value} * {self.scale})"


@dataclass(frozen=True)
class ViewAxis:
    """The subscript of one source axis: `start + step * v` with the loop
    variable `v` of view axis `view_axis`, or `start` if `view_axis` is None.
    `runtime_start` adds a runtime extent to `start`."""

    view_axis: int | None
    start: int = 0
    step: int = 1
    runtime_start: DimOf | None = None

    @property
    def is_full(self) -> bool:
        """Whether the source axis is read whole and in order."""
        return (
            self.view_axis is not None
            and self.start == 0
            and self.step == 1
            and self.runtime_start is None
        )

    def _start_text(self) -> str:
        if self.runtime_start is None:
            return str(self.start)
        if self.start == 0:
            return self.runtime_start.spelling
        return f"{self.runtime_start.spelling} + {self.start}"

    def subscript(self, subscripts: Sequence[str]) -> str:
        if self.view_axis is None:
            return self._start_text()
        variable = subscripts[self.view_axis]
        if variable == "0":
            return self._start_text()
        if self.step == 0:
            return self._start_text()
        if self.start == 0 and self.step == 1 and self.runtime_start is None:
            return variable
        # A subscript expression of the kernel (`i0 % 3`) is one operand here.
        if not variable.isidentifier():
            variable = f"({variable})"
        term = variable if abs(self.step) == 1 else f"{abs(self.step)} * {variable}"
        if self.start == 0 and self.step > 0 and self.runtime_start is None:
            return term
        sign = "+" if self.step > 0 else "-"
        return f"{self._start_text()} {sign} {term}"


@dataclass(frozen=True)
class TensorView:
    """How the tensor an op sees (the view) is read from its source.

    `source_axes` has one entry per source axis. `extents` has one entry per
    view axis: its extent, or None if a source axis is read whole along it
    (`ViewAxis.is_full`), so that the extent and a runtime dim name follow
    the source.
    """

    source_axes: tuple[ViewAxis, ...]
    extents: tuple[int | None, ...]
    value_map: ValueMap | None = None

    def __post_init__(self) -> None:
        for view_axis, extent in enumerate(self.extents):
            if extent is None and self._full_source_axis(view_axis) is None:
                raise ValueError(
                    f"View axis {view_axis} has no extent and no source axis "
                    "that is read whole along it"
                )
        for axis in self.source_axes:
            if axis.view_axis is not None and not 0 <= axis.view_axis < self.rank:
                raise ValueError(
                    f"Source axis maps to view axis {axis.view_axis} of a view "
                    f"of rank {self.rank}"
                )

    @classmethod
    def permutation(cls, perm: Sequence[int]) -> TensorView:
        """The view of `Transpose(source, perm)`: `view.shape[i] ==
        source.shape[perm[i]]`."""
        view_axis_of = {source_axis: axis for axis, source_axis in enumerate(perm)}
        return cls(
            tuple(ViewAxis(view_axis_of[axis]) for axis in range(len(perm))),
            (None,) * len(perm),
        )

    @classmethod
    def identity(cls, rank: int) -> TensorView:
        """The view that reads every element of a source of rank `rank` in place."""
        return cls.permutation(range(rank))

    @classmethod
    def part_along(
        cls,
        rank: int,
        axis: int,
        start: int,
        extent: int,
        runtime_start: DimOf | None = None,
    ) -> TensorView:
        """The view of the part ``[start, start + extent)`` along ``axis`` of a
        source of rank ``rank``, as Concat assembles its output from parts;
        ``runtime_start`` adds a runtime extent to ``start``."""
        return cls(
            tuple(
                ViewAxis(index, start, runtime_start=runtime_start)
                if index == axis
                else ViewAxis(index)
                for index in range(rank)
            ),
            tuple(extent if index == axis else None for index in range(rank)),
        )

    @classmethod
    def inside(cls, starts: Sequence[int], extents: Sequence[int | None]) -> TensorView:
        """The view of the box at `starts` of a source of the same rank, as Pad
        places its input in its output; an extent of None (with start 0)
        reads the source axis whole."""
        return cls(
            tuple(ViewAxis(index, start) for index, start in enumerate(starts)),
            tuple(extents),
        )

    @property
    def rank(self) -> int:
        return len(self.extents)

    @property
    def runtime_starts(self) -> tuple[DimOf, ...]:
        return tuple(
            axis.runtime_start
            for axis in self.source_axes
            if axis.runtime_start is not None
        )

    def with_dim_spellings(self, spell: Callable[[DimOf], str]) -> TensorView:
        """The view with the runtime starts spelled by `spell`."""
        return replace(
            self,
            source_axes=tuple(
                axis
                if axis.runtime_start is None
                else replace(
                    axis,
                    runtime_start=replace(
                        axis.runtime_start, spelling=spell(axis.runtime_start)
                    ),
                )
                for axis in self.source_axes
            ),
        )

    @property
    def is_identity(self) -> bool:
        """Whether the view reads its source in place: one full source axis per
        view axis, in order, and the element as it is."""
        return (
            self.value_map is None
            and len(self.source_axes) == self.rank
            and all(
                axis.is_full and axis.view_axis == index and extent is None
                for index, (axis, extent) in enumerate(
                    zip(self.source_axes, self.extents)
                )
            )
        )

    def read(self, element: str) -> str:
        """The value the op sees, from the source element `element`."""
        return element if self.value_map is None else self.value_map.apply(element)

    def describe(self, source: str, name: str) -> str:
        """`name[i0][i1]` in terms of `source`, for kernel comments."""
        variables = tuple(f"i{axis}" for axis in range(self.rank))
        seen = name + "".join(f"[{variable}]" for variable in variables)
        read = source + "".join(
            f"[{subscript}]" for subscript in self.source_subscripts(variables)
        )
        return f"{seen} = {self.read(read)}"

    def written_elements(self, target: str) -> str:
        """The elements of `target` that an op writes through the view
        (`c[i0][6 + i1]`), in terms of the indices of the op's output."""
        variables = tuple(f"i{axis}" for axis in range(self.rank))
        return target + "".join(
            f"[{subscript}]" for subscript in self.source_subscripts(variables)
        )

    def describe_write(self, target: str, name: str) -> str:
        """Where an op writes `name` in `target`, for kernel comments."""
        variables = tuple(f"i{axis}" for axis in range(self.rank))
        seen = name + "".join(f"[{variable}]" for variable in variables)
        return f"{self.written_elements(target)} = {seen}"

    def _full_source_axis(self, view_axis: int) -> int | None:
        for source_axis, axis in enumerate(self.source_axes):
            if axis.view_axis == view_axis and axis.is_full:
                return source_axis
        return None

    def shape(self, source_shape: Sequence[int]) -> tuple[int, ...]:
        """The shape of the view, from the shape of its source."""
        return tuple(
            source_shape[self._full_source_axis(axis)] if extent is None else extent
            for axis, extent in enumerate(self.extents)
        )

    def dim_names(self, source_names: Mapping[int, _T]) -> dict[int, _T]:
        """Runtime dim names per axis of the view, from those of the source."""
        names: dict[int, _T] = {}
        for axis, extent in enumerate(self.extents):
            source_axis = self._full_source_axis(axis) if extent is None else None
            if source_axis is not None and source_axis in source_names:
                names[axis] = source_names[source_axis]
        return names

    def source_subscripts(self, subscripts: Sequence[str]) -> tuple[str, ...]:
        """The subscripts of the source element at `subscripts` of the view."""
        if len(subscripts) != self.rank:
            raise ValueError(
                f"{len(subscripts)} subscripts for a view of rank {self.rank}"
            )
        return tuple(axis.subscript(subscripts) for axis in self.source_axes)

    def then(self, view: TensorView) -> TensorView:
        """`view` read through this view: the source of `view` is this view."""
        composed: list[ViewAxis] = []
        for axis in self.source_axes:
            if axis.view_axis is None:
                composed.append(axis)
                continue
            inner = view.source_axes[axis.view_axis]
            start = axis.start + axis.step * inner.start
            runtime_start = axis.runtime_start
            if inner.runtime_start is not None:
                # One runtime term per subscript, not scaled by a step.
                if runtime_start is not None or axis.step != 1:
                    raise ValueError(
                        "Cannot compose views with two runtime starts on one axis"
                    )
                runtime_start = inner.runtime_start
            if inner.view_axis is None:
                composed.append(ViewAxis(None, start, runtime_start=runtime_start))
            else:
                composed.append(
                    ViewAxis(
                        inner.view_axis,
                        start,
                        axis.step * inner.step,
                        runtime_start,
                    )
                )
        extents = tuple(
            self.extents[view._full_source_axis(axis)] if extent is None else extent
            for axis, extent in enumerate(view.extents)
        )
        if self.value_map is not None and view.value_map is not None:
            raise ValueError("Cannot compose two views that compute their elements")
        return TensorView(tuple(composed), extents, self.value_map or view.value_map)


class _DerivedLookup(Protocol):
    def maybe_derived(self, op: object, key: str) -> object | None: ...


def seen_shape(
    source_shape: tuple[int, ...], view: TensorView | None
) -> tuple[int, ...]:
    """The shape of the tensor an op reads through `view` (or directly)."""
    return source_shape if view is None else view.shape(source_shape)


def seen_dim_names(
    source_names: Mapping[int, _T], view: TensorView | None
) -> Mapping[int, _T]:
    """Runtime dim names per axis of the tensor an op reads through `view`."""
    return source_names if view is None else view.dim_names(source_names)


def view_key(field: str, index: int | None = None) -> str:
    """The key of an input's view in `input_views`: the field name, or
    `field[index]` for element `index` of a tuple field (`inputs[1]`)."""
    return field if index is None else f"{field}[{index}]"


def view_keys(op: object, fields: Sequence[str], name: str) -> tuple[str, ...]:
    """The `view_key` of every input slot of `op` in `fields` that reads `name`:
    the field, or each element of a tuple field."""
    keys: list[str] = []
    for field in fields:
        value = getattr(op, field)
        if isinstance(value, tuple):
            keys.extend(
                view_key(field, index)
                for index, element in enumerate(value)
                if element == name
            )
        else:
            keys.append(view_key(field))
    return tuple(keys)


def input_views(lookup: _DerivedLookup, op: object) -> Mapping[str, TensorView]:
    """The views of `op`'s inputs, by `view_key` (none for most ops)."""
    views = lookup.maybe_derived(op, INPUT_VIEWS_KEY)
    if views is None:
        return {}
    assert isinstance(views, dict)
    return views


def output_views(lookup: _DerivedLookup, op: object) -> Mapping[str, TensorView]:
    """The views that `op` writes its outputs through, by output field (none
    unless `--tensor-views multi-write` placed an output in a larger tensor)."""
    views = lookup.maybe_derived(op, OUTPUT_VIEWS_KEY)
    if views is None:
        return {}
    assert isinstance(views, dict)
    return views
