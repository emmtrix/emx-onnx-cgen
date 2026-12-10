"""What a kernel passes to the scalar helpers (``ref_scalar_*``) it calls.

An op declares it with ``OpBase.helper_calls``; the binding manifest keeps
it per node function, and the unit specification (``--spec-out``,
``docs/unit-spec.md``) bounds the arguments of a helper with it from the
ranges of the node's inputs. Inputs are numbered as in the node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from shared.scalar_functions import ScalarFunction
from shared.scalar_types import ScalarType

Bound = tuple[float, float]


class HelperArgument(Protocol):
    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        """The bound of the argument from the bounds of the node's inputs;
        None if an input it needs has none."""
        ...


@dataclass(frozen=True)
class InputElement:
    """An element of one of ``inputs``. A fold that keeps one of them
    (a running maximum) passes such an element too."""

    inputs: tuple[int, ...]

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        bounds = [_input(inputs, index) for index in self.inputs]
        if not bounds or any(bound is None for bound in bounds):
            return None
        return (
            min(bound[0] for bound in bounds if bound is not None),
            max(bound[1] for bound in bounds if bound is not None),
        )


@dataclass(frozen=True)
class MinusMaximum:
    """``x - max(x)``: an element of ``input`` minus the maximum over the
    axes the kernel reduces, at most 0."""

    input: int = 0

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        x = _input(inputs, self.input)
        return None if x is None else (x[0] - x[1], 0.0)


@dataclass(frozen=True)
class SumOfExpMinusMaximum:
    """The sum of ``exp(x - max(x))`` over the ``count`` elements of the
    reduced axes: one term is ``exp(0) = 1``, every term at most 1."""

    count: int | None
    input: int = 0

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        # An empty axis has no term exp(0) = 1.
        if self.count is None or self.count < 1 or _input(inputs, self.input) is None:
            return None
        return 1.0, float(self.count)


@dataclass(frozen=True)
class Constant:
    """A value the kernel passes for every call (an exponent)."""

    value: float

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        return self.value, self.value


@dataclass(frozen=True)
class OneOf:
    """One of ``arguments``: a running maximum that starts at a constant
    (-inf) and then keeps an element."""

    arguments: tuple[HelperArgument, ...]

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        bounds = [argument.bound(inputs) for argument in self.arguments]
        if not bounds or any(bound is None for bound in bounds):
            return None
        return (
            min(bound[0] for bound in bounds if bound is not None),
            max(bound[1] for bound in bounds if bound is not None),
        )


@dataclass(frozen=True)
class Larger:
    """``max(a, b)`` of two arguments (Clip passes ``max(x, min)`` on to
    its ``minimum``)."""

    first: HelperArgument
    second: HelperArgument

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        first, second = self.first.bound(inputs), self.second.bound(inputs)
        if first is None or second is None:
            return None
        return max(first[0], second[0]), max(first[1], second[1])


@dataclass(frozen=True)
class Magnitude:
    """``|x|`` for x an element of ``input``."""

    input: int = 0

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        x = _input(inputs, self.input)
        return None if x is None else _magnitude(x)


@dataclass(frozen=True)
class SumOfTerms:
    """A sum of ``count`` terms ``f(x)`` over elements x of ``input``, with
    ``f`` one of ``x``, ``|x|^power`` and ``exp(x)``. With ``every_term``
    False the sum may have fewer terms (a pooling window at the border), so
    its lower bound is 0 for terms that are not negative. None if a term or
    the sum exceeds ``limit``, the largest finite value of the type the
    kernel adds in: the argument is then inf."""

    count: int | None
    term: str  # "x", "power" or "exp"
    limit: float
    power: float = 1.0
    every_term: bool = True
    input: int = 0

    def bound(self, inputs: Sequence[Bound | None]) -> Bound | None:
        x = _input(inputs, self.input)
        if x is None or self.count is None or self.count < 1:
            return None
        try:
            if self.term == "exp":
                low, high = math.exp(x[0]), math.exp(x[1])
            elif self.term == "power":
                small, large = _magnitude(x)
                low, high = small**self.power, large**self.power
            else:
                low, high = x
        except OverflowError:
            return None
        if self.every_term:
            low, high = self.count * low, self.count * high
        else:
            assert low >= 0, "a sum of fewer terms needs non-negative terms"
            low, high = 0.0, self.count * high
        if max(abs(low), abs(high)) > self.limit:
            return None
        return low, high


@dataclass(frozen=True)
class HelperCall:
    """The arguments a kernel passes to the helper of ``function``."""

    function: ScalarFunction
    dtype: ScalarType
    arguments: tuple[HelperArgument, ...]
    # How the kernel computes the arguments, for the spec; ``{op_type}``
    # stands for the op type of the node.
    reason: str
    params: tuple[float, ...] = ()


def _input(inputs: Sequence[Bound | None], index: int) -> Bound | None:
    return inputs[index] if 0 <= index < len(inputs) else None


def _magnitude(x: Bound) -> Bound:
    low, high = x
    if low <= 0 <= high:
        return 0.0, max(-low, high)
    return min(abs(low), abs(high)), max(abs(low), abs(high))
