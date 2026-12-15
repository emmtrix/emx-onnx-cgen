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


@dataclass(frozen=True)
class ReshapeLoopNest:
    """The loops of a Reshape that indexes its input and its output directly.

    The axes of both shapes fall into groups of the same number of elements; a static axis
    of extent 1 belongs to no group and gets the subscript `0`. A group of one axis on each
    side shares a loop. A group of one input axis and several output axes (a split) loops
    over the output axes and computes the input subscript from them (`input[i1 * 8 + i2]`); a
    group of several input axes and one output axis (a merge) loops over the input axes
    `j<axis>` and computes the output subscript. A group with several axes on both sides
    (`[6, 4]` to `[4, 6]`) needs a division, so `between` returns `None`; so it does for
    dynamic axes that do not match by name and for empty tensors.
    """

    loop_vars: tuple[str, ...]
    loop_sizes: tuple[str | int, ...]
    input_subscripts: tuple[str, ...]
    output_subscripts: tuple[str, ...]

    @staticmethod
    def between(
        input_dims: Sequence[str | int], output_dims: Sequence[str | int]
    ) -> "ReshapeLoopNest | None":
        # A negative dim is an unnamed dynamic one, which matches no axis.
        if any(
            isinstance(dim, int) and dim <= 0 for dim in (*input_dims, *output_dims)
        ):
            return None
        input_axes = [
            axis for axis, dim in enumerate(input_dims) if not _is_unit_extent(dim)
        ]
        output_axes = [
            axis for axis, dim in enumerate(output_dims) if not _is_unit_extent(dim)
        ]
        # A rank-0 tensor is a `[1]` array in a Reshape kernel.
        input_subscripts = ["0"] * max(len(input_dims), 1)
        output_subscripts = ["0"] * max(len(output_dims), 1)
        loop_vars: list[str] = []
        loop_sizes: list[str | int] = []
        groups = _reshape_groups(input_dims, input_axes, output_dims, output_axes)
        if groups is None:
            return None
        for group_inputs, group_outputs in groups:
            if len(group_inputs) == 1:
                vars_ = [f"i{axis}" for axis in group_outputs]
                sizes = [output_dims[axis] for axis in group_outputs]
                for axis, var in zip(group_outputs, vars_):
                    output_subscripts[axis] = var
                input_subscripts[group_inputs[0]] = _row_major_subscript(vars_, sizes)
            else:
                vars_ = [f"j{axis}" for axis in group_inputs]
                sizes = [input_dims[axis] for axis in group_inputs]
                for axis, var in zip(group_inputs, vars_):
                    input_subscripts[axis] = var
                output_subscripts[group_outputs[0]] = _row_major_subscript(vars_, sizes)
            loop_vars.extend(vars_)
            loop_sizes.extend(sizes)
        return ReshapeLoopNest(
            loop_vars=tuple(loop_vars),
            loop_sizes=tuple(loop_sizes),
            input_subscripts=tuple(input_subscripts),
            output_subscripts=tuple(output_subscripts),
        )

    @property
    def input_index(self) -> str:
        return "".join(f"[{var}]" for var in self.input_subscripts)

    @property
    def output_index(self) -> str:
        return "".join(f"[{var}]" for var in self.output_subscripts)


def _reshape_groups(
    input_dims: Sequence[str | int],
    input_axes: Sequence[int],
    output_dims: Sequence[str | int],
    output_axes: Sequence[int],
) -> list[tuple[list[int], list[int]]] | None:
    """The groups of `ReshapeLoopNest`, or `None` if a group has several axes on both
    sides or the axes do not group."""
    groups: list[tuple[list[int], list[int]]] = []
    next_input = next_output = 0
    while next_input < len(input_axes) and next_output < len(output_axes):
        group_inputs = [input_axes[next_input]]
        group_outputs = [output_axes[next_output]]
        next_input += 1
        next_output += 1
        input_count = input_dims[group_inputs[0]]
        output_count = output_dims[group_outputs[0]]
        if str(input_count) != str(output_count):
            if not isinstance(input_count, int) or not isinstance(output_count, int):
                return None
            while input_count != output_count:
                if input_count < output_count:
                    if next_input == len(input_axes):
                        return None
                    dim = input_dims[input_axes[next_input]]
                    if not isinstance(dim, int):
                        return None
                    group_inputs.append(input_axes[next_input])
                    input_count *= dim
                    next_input += 1
                else:
                    if next_output == len(output_axes):
                        return None
                    dim = output_dims[output_axes[next_output]]
                    if not isinstance(dim, int):
                        return None
                    group_outputs.append(output_axes[next_output])
                    output_count *= dim
                    next_output += 1
            if len(group_inputs) > 1 and len(group_outputs) > 1:
                return None
        groups.append((group_inputs, group_outputs))
    if next_input != len(input_axes) or next_output != len(output_axes):
        return None
    return groups


def _row_major_subscript(vars_: Sequence[str], sizes: Sequence[str | int]) -> str:
    """The subscript of an axis that the axes `vars_` of extents `sizes` merge into, e.g.
    `(i1 * 4 + i2) * 8 + i3`."""
    subscript = vars_[0]
    for var, size in zip(vars_[1:], sizes[1:]):
        if " + " in subscript:
            subscript = f"({subscript})"
        subscript = f"{subscript} * {size} + {var}"
    return subscript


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
