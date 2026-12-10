"""Interval rules for the elementwise ops that are not monotone.

The activations HardSwish, Mish and Swish (and Gelu, ``sound_contrib.py``)
fall down to one minimum and rise after it (``Valley``); SwiGLU multiplies
the Swish of its gate with its value. PRelu is linear on
either side of 0, Cosh has its minimum at 0, and Tan rises between its
poles. The monotone elementwise ops share the rule of ``sound.py``.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .boxes import Box, NodeContext
from .sound import Result, _product, _rule

Function = Callable[[np.ndarray], np.ndarray]


class Valley:
    """A function that falls down to its minimum and rises after it: on an
    interval, its values at the bounds give the upper bound, and the lower
    one too unless the minimum lies within."""

    # Width around the computed minimum within which the rule takes the
    # minimum itself, and how much below it the bound lies, for the error of
    # the search.
    _NEAR = 1e-6
    _MARGIN = 1e-12

    def __init__(self, function: Function) -> None:
        self.function = function
        self.argmin = self._argmin(function)
        self.minimum = float(function(np.float64(self.argmin))) - self._MARGIN

    @staticmethod
    def _argmin(function: Function) -> float:
        """Golden-section search on [-2, 0], where the Gelu and Swish
        variants have their minimum."""
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        low, high = -2.0, 0.0
        for _ in range(100):
            left = high - ratio * (high - low)
            right = low + ratio * (high - low)
            if function(np.float64(left)) < function(np.float64(right)):
                high = right
            else:
                low = left
        return (low + high) / 2.0

    def box(self, x: Box) -> Box:
        at_low, at_high = self.function(x.low), self.function(x.high)
        low = np.where(
            x.high < self.argmin - self._NEAR,
            at_high,
            np.where(x.low > self.argmin + self._NEAR, at_low, self.minimum),
        )
        return Box(low, np.maximum(at_low, at_high))


def _hard_swish(x: np.ndarray) -> np.ndarray:
    return x * np.clip(x / 6.0 + 0.5, 0.0, 1.0)


def _mish(x: np.ndarray) -> np.ndarray:
    return x * np.tanh(np.logaddexp(0.0, x))


def _silu(x: np.ndarray) -> np.ndarray:
    """x * sigmoid(x), with a sigmoid that does not overflow."""
    return x * np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


_VALLEYS = {"HardSwish": Valley(_hard_swish), "Mish": Valley(_mish)}
_SILU = Valley(_silu)


@_rule(*_VALLEYS, attributes=())
def _valley(ctx: NodeContext) -> Result:
    x = ctx.box(0)
    return None if x is None else _VALLEYS[ctx.node.op_type].box(x)


@_rule("Swish", attributes=("alpha",))
def _swish(ctx: NodeContext) -> Result:
    x = ctx.box(0)
    alpha = float(ctx.attribute("alpha", 1.0))  # type: ignore[arg-type]
    return None if x is None else _swish_box(x, alpha)


@_rule("SwiGLU", attributes=("alpha",))
def _swiglu(ctx: NodeContext) -> Result:
    """Swish of the gate A times the value B."""
    gate, value = ctx.box(0), ctx.box(1)
    if gate is None or value is None:
        return None
    alpha = float(ctx.attribute("alpha", 1.0))  # type: ignore[arg-type]
    return _product(_swish_box(gate, alpha), value)


def _swish_box(x: Box, alpha: float) -> Box:
    """x sigmoid(alpha x) = silu(alpha x) / alpha."""
    if alpha == 0:
        return Box(0.5 * x.low, 0.5 * x.high)
    scaled = _product(x, Box.interval(alpha, alpha))
    return _product(_SILU.box(scaled), Box.interval(1.0 / alpha, 1.0 / alpha))


@_rule("PRelu", attributes=())
def _prelu(ctx: NodeContext) -> Result:
    """x for x >= 0, slope * x below: the part of the interval on each side
    of 0, joined where it contains 0."""
    x, slope = ctx.box(0), ctx.box(1)
    if x is None or slope is None:
        return None
    negative = _product(slope, Box(np.minimum(x.low, 0.0), np.minimum(x.high, 0.0)))
    positive = Box(np.maximum(x.low, 0.0), np.maximum(x.high, 0.0))
    below, above = x.high <= 0, x.low >= 0
    return Box(
        np.where(
            above,
            positive.low,
            np.where(below, negative.low, np.minimum(negative.low, 0.0)),
        ),
        np.where(
            above,
            positive.high,
            np.where(below, negative.high, np.maximum(negative.high, positive.high)),
        ),
    )


@_rule("Cosh", attributes=())
def _cosh(ctx: NodeContext) -> Result:
    x = ctx.box(0)
    if x is None:
        return None
    at_low, at_high = np.cosh(x.low), np.cosh(x.high)
    spans_zero = (x.low <= 0) & (x.high >= 0)
    return Box(
        np.where(spans_zero, 1.0, np.minimum(at_low, at_high)),
        np.maximum(at_low, at_high),
    )


@_rule("Tan", attributes=())
def _tan(ctx: NodeContext) -> Result:
    """Rising between the poles at pi/2 + k pi; no bound across one."""
    x = ctx.box(0)
    if x is None:
        return None
    branch_low = np.floor((x.low + np.pi / 2) / np.pi)
    branch_high = np.floor((x.high + np.pi / 2) / np.pi)
    if np.any(branch_low != branch_high):
        return None
    return Box(np.tan(x.low), np.tan(x.high))
