"""Interval rules for the normalizations over groups of elements.

InstanceNormalization and GroupNormalization normalize groups of elements
as LayerNormalization does over its last axes (``layer_normalized`` in
``sound.py``) and then scale and shift each channel: InstanceNormalization
the spatial elements of one channel, GroupNormalization those of a group of
channels. LpNormalization divides by the norm along one axis.

MeanVarianceNormalization has no rule: its function body computes the
variance as ``E[x**2] - E[x]**2``, which rounds below 0 for nearly constant
inputs, and the square root is then NaN.
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext
from .sound import Result, _magnitude, _product, _rule, layer_normalized


@_rule("InstanceNormalization", attributes=("epsilon",))
def _instance_normalization(ctx: NodeContext) -> Result:
    x = ctx.full(0)
    if x is None or x.low.ndim < 3:
        return None
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    return _scaled(ctx, _normalized(x, x.low.shape, epsilon), x.low.ndim)


@_rule("GroupNormalization", attributes=("epsilon", "num_groups", "stash_type"))
def _group_normalization(ctx: NodeContext) -> Result:
    x = ctx.full(0)
    if x is None or x.low.ndim < 2:
        return None
    groups = int(ctx.attribute("num_groups", 0))  # type: ignore[call-overload]
    shape = x.low.shape
    if groups <= 0 or shape[1] % groups:
        return None
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    grouped = (shape[0], groups, -1)
    normalized = _normalized(
        Box(x.low.reshape(grouped), x.high.reshape(grouped)), shape, epsilon
    )
    # GroupNormalization-18 (before opset 21) scales and shifts each group.
    repeats = shape[1] // groups if ctx.opset < 21 else 1
    return _scaled(ctx, normalized, len(shape), repeats)


def _normalized(x: Box, shape: tuple[int, ...], epsilon: float) -> Box | None:
    """``x`` normalized over its axes from 2 on, in ``shape``."""
    result = layer_normalized(x, 2, epsilon, Box.interval(1.0, 1.0), None)
    if result is None:
        return None
    y = result[0]
    return Box(y.low.reshape(shape), y.high.reshape(shape))


def _scaled(
    ctx: NodeContext, normalized: Box | None, rank: int, repeats: int = 1
) -> Result:
    """Times the scale and plus the bias of each channel (each given for
    ``repeats`` channels)."""
    scale = _per_channel(ctx.box(1), rank, repeats)
    bias = _per_channel(ctx.box(2), rank, repeats)
    if normalized is None or scale is None or bias is None:
        return None
    y = _product(normalized, scale)
    return Box(y.low + bias.low, y.high + bias.high)


def _per_channel(box: Box | None, rank: int, repeats: int) -> Box | None:
    """A box of shape (C / repeats,) on axis 1 of a tensor of ``rank``."""
    if box is None or box.low.ndim == 0:
        return box
    if box.low.ndim != 1:
        return None
    shape = (-1,) + (1,) * (rank - 2)
    return Box(
        np.repeat(np.asarray(box.low), repeats).reshape(shape),
        np.repeat(np.asarray(box.high), repeats).reshape(shape),
    )


@_rule("LpNormalization", attributes=("axis", "p"))
def _lp_normalization(ctx: NodeContext) -> Result:
    """``y_i = x_i / (|x_i|**p + s)**(1/p)``, with ``s`` the sum over the
    other elements, rises with ``x_i`` and falls in magnitude with ``s``:
    each bound at the bound of ``x_i``, with the smallest ``s`` where it is
    positive and the largest where it is negative (0 for a zero norm, as
    onnx.reference)."""
    x = ctx.full(0)
    p = int(ctx.attribute("p", 2))  # type: ignore[call-overload]
    if x is None or x.low.ndim == 0 or p not in (1, 2):
        return None
    axis = int(ctx.attribute("axis", -1)) % x.low.ndim  # type: ignore[call-overload]
    magnitude = _magnitude(x)
    smallest, largest = magnitude.low**p, magnitude.high**p
    others_smallest = smallest.sum(axis=axis, keepdims=True) - smallest
    others_largest = largest.sum(axis=axis, keepdims=True) - largest

    def normalized(value: np.ndarray, others: np.ndarray) -> np.ndarray:
        norm = (np.abs(value) ** p + others) ** (1.0 / p)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(norm > 0, value / norm, 0.0)

    high = np.where(
        x.high >= 0,
        normalized(x.high, others_smallest),
        normalized(x.high, others_largest),
    )
    low = np.where(
        x.low <= 0,
        normalized(x.low, others_smallest),
        normalized(x.low, others_largest),
    )
    return Box(low, high)
