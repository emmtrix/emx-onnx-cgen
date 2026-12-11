"""Loop nests that let generated kernels index their array parameters directly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class AxisLoopNest:
    """The loops of a kernel that reduces over the axes `[reduce_begin, reduce_end)`.

    The kept axes become the outer loops, the reduced axes the inner reduction loops. Every
    axis has its own loop variable `i<axis>`, so that the kernel indexes the arrays directly
    (`x[i0][i1][i2]`) instead of through a flat pointer and a computed offset. A kept axis of
    static extent 1 gets no loop and is indexed with `0` (see `ElementLoopNest`).
    """

    loop_vars: tuple[str, ...]
    loop_sizes: tuple[str | int, ...]
    reduce_vars: tuple[str, ...]
    reduce_sizes: tuple[str | int, ...]
    # Subscripts of the current element, e.g. `("i0", "i1", "i2")`
    subscripts: tuple[str, ...]
    # Subscripts of the first element of the reduced axes, e.g. `("i0", "0", "i2")`
    first_subscripts: tuple[str, ...]

    @staticmethod
    def over(
        shape_exprs: Sequence[str | int], reduce_begin: int, reduce_end: int
    ) -> "AxisLoopNest":
        rank = len(shape_exprs)
        if not 0 <= reduce_begin < reduce_end <= rank:
            raise ValueError(
                f"Reduced axes [{reduce_begin}, {reduce_end}) are invalid for rank {rank}"
            )

        def reduced(dim: int) -> bool:
            return reduce_begin <= dim < reduce_end

        def var(dim: int) -> str:
            if not reduced(dim) and _is_unit_extent(shape_exprs[dim]):
                return "0"
            return f"i{dim}"

        kept = [dim for dim in range(rank) if not reduced(dim) and var(dim) != "0"]
        return AxisLoopNest(
            loop_vars=tuple(f"i{dim}" for dim in kept),
            loop_sizes=tuple(shape_exprs[dim] for dim in kept),
            reduce_vars=tuple(f"i{dim}" for dim in range(reduce_begin, reduce_end)),
            reduce_sizes=tuple(shape_exprs[reduce_begin:reduce_end]),
            subscripts=tuple(var(dim) for dim in range(rank)),
            first_subscripts=tuple(
                "0" if reduced(dim) else var(dim) for dim in range(rank)
            ),
        )

    @property
    def index(self) -> str:
        """Index of the current element, e.g. `[i0][i1][i2]`."""
        return "".join(f"[{var}]" for var in self.subscripts)

    @property
    def first_index(self) -> str:
        """Index of the first element of the reduced axes, e.g. `[i0][0][i2]`."""
        return "".join(f"[{var}]" for var in self.first_subscripts)

    @property
    def reduce_index(self) -> str:
        """Index of the current element within the reduced axes, e.g. `[i1]`."""
        return "".join(f"[{var}]" for var in self.reduce_vars)

    @property
    def reduce_extent(self) -> str:
        """Declarator of a local array over the reduced axes, e.g. `[C]`."""
        return "".join(f"[{size}]" for size in self.reduce_sizes)

    @property
    def zero_starts(self) -> tuple[int, ...]:
        return (0,) * len(self.reduce_vars)

    @property
    def after_first_starts(self) -> tuple[int, ...]:
        """Starts of a pass that is seeded with the first element: a single reduced axis skips
        it, several reduced axes visit it again, which a max-like reduction tolerates.
        """
        if len(self.reduce_vars) == 1:
            return (1,)
        return self.zero_starts


@dataclass(frozen=True)
class ElementLoopNest:
    """The loops of a kernel that visits every element of its output once.

    Every axis has a loop variable `i<axis>` (`var_prefix`), except a static axis of extent 1:
    it gets no loop and is indexed with `0` (`output[i0][0][i2]`). A dynamic axis keeps its
    loop, since it may have the extent 1 only at run time.
    """

    # Subscript of each axis: its loop variable, or `0`
    index_vars: tuple[str, ...]
    loop_vars: tuple[str, ...]
    loop_sizes: tuple[str | int, ...]

    @staticmethod
    def over(
        shape_exprs: Sequence[str | int], var_prefix: str = "i"
    ) -> "ElementLoopNest":
        index_vars = tuple(
            "0" if _is_unit_extent(dim) else f"{var_prefix}{axis}"
            for axis, dim in enumerate(shape_exprs)
        )
        looped = [(var, dim) for var, dim in zip(index_vars, shape_exprs) if var != "0"]
        return ElementLoopNest(
            index_vars=index_vars,
            loop_vars=tuple(var for var, _ in looped),
            loop_sizes=tuple(dim for _, dim in looped),
        )

    @property
    def index(self) -> str:
        """Index of the current element, e.g. `[i0][0][i2]`."""
        return "".join(f"[{var}]" for var in self.index_vars)


def _is_unit_extent(dim: str | int) -> bool:
    return isinstance(dim, int) and dim == 1


@dataclass(frozen=True)
class ConcatPart:
    """One part of a tensor that is concatenated from (or split into) parts along `axis`.

    The loops run over the part, without loops over its static axes of extent 1 (see
    `ElementLoopNest`); the part is indexed with `part_subscripts` (`[i0][i1][i2]`), the
    whole tensor with `whole_subscripts`, which shift the axis by the sizes of the
    preceding parts (`[i0][i1 + 3][i2]`, `[i0][3][i2]` for a part of extent 1).
    """

    loop_vars: tuple[str, ...]
    loop_sizes: tuple[str | int, ...]
    part_subscripts: tuple[str, ...]
    whole_subscripts: tuple[str, ...]

    @staticmethod
    def along(
        axis: int, part_shapes: Sequence[Sequence[str | int]]
    ) -> tuple["ConcatPart | None", ...]:
        """The parts in order; `None` for a part that is statically empty."""
        parts: list[ConcatPart | None] = []
        offsets: list[str | int] = []
        for shape in part_shapes:
            offset = _sum_expr(offsets)
            offsets.append(shape[axis])
            if any(dim == 0 for dim in shape):
                parts.append(None)
                continue
            nest = ElementLoopNest.over(shape)
            parts.append(
                ConcatPart(
                    loop_vars=nest.loop_vars,
                    loop_sizes=nest.loop_sizes,
                    part_subscripts=nest.index_vars,
                    whole_subscripts=tuple(
                        _offset_expr(var, offset) if dim == axis else var
                        for dim, var in enumerate(nest.index_vars)
                    ),
                )
            )
        return tuple(parts)

    @staticmethod
    def box(starts: Sequence[int], extents: Sequence[int]) -> "ConcatPart":
        """The box of extents `extents` at `starts` of a static tensor, such as
        a slab of the border that Pad writes around its input."""
        nest = ElementLoopNest.over(extents)
        return ConcatPart(
            loop_vars=nest.loop_vars,
            loop_sizes=nest.loop_sizes,
            part_subscripts=nest.index_vars,
            whole_subscripts=tuple(
                _offset_expr(var, str(start))
                for var, start in zip(nest.index_vars, starts)
            ),
        )

    @property
    def part_index(self) -> str:
        return "".join(f"[{var}]" for var in self.part_subscripts)

    @property
    def whole_index(self) -> str:
        return "".join(f"[{var}]" for var in self.whole_subscripts)


def _offset_expr(var: str, offset: str) -> str:
    if offset == "0":
        return var
    if var == "0":
        return offset
    return f"{var} + {offset}"


def _sum_expr(terms: Sequence[str | int]) -> str:
    """`terms` summed, with the static terms folded into one constant."""
    constant = sum(term for term in terms if isinstance(term, int))
    symbolic = [str(term) for term in terms if not isinstance(term, int)]
    if constant or not symbolic:
        symbolic.append(str(constant))
    return " + ".join(symbolic)
