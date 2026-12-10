"""Interval rules for the normalizations over groups of elements.

InstanceNormalization and GroupNormalization normalize groups of elements
as LayerNormalization does over its last axes (``layer_normalized`` in
``sound.py``) and then scale and shift each channel: InstanceNormalization
the spatial elements of one channel, GroupNormalization those of a group of
channels. LpNormalization divides by the norm along one axis.
MeanVarianceNormalization divides the deviation from the mean by the
standard deviation plus 1e-9, LRN each element by a power of the sum of the
squares in its window of channels.
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext
from .normalized_bounds import deviation_from_mean
from .sound import (
    Result,
    _magnitude,
    _product,
    _rule,
    _square,
    layer_normalized,
)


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


# The function body adds it to the standard deviation.
_MVN_EPSILON = 1e-9


@_rule("MeanVarianceNormalization", attributes=("axes",))
def _mean_variance_normalization(ctx: NodeContext) -> Result:
    """Per element, ``d = x_i - mean`` from the box exactly; the standard
    deviation is at least ``|d| / sqrt(n - 1)``, so the normalized value is
    at most ``|d| / (|d| / sqrt(n - 1) + 1e-9)`` in magnitude, with the sign
    of d. The bound is that of the exact variance: the function body
    computes it as ``E[x**2] - E[x]**2``, which can round below 0 (and the
    square root to NaN) for nearly constant inputs; emx subtracts the mean
    first."""
    x = ctx.full(0)
    # 1e-9 rounds to 0 in float16 and bfloat16: a constant input gives 0 / 0.
    if x is None or ctx.output_type() not in ("float", "double"):
        return None
    shape = x.low.shape
    rank = len(shape)
    axes = [int(axis) for axis in ctx.attribute("axes", (0, 2, 3))]  # type: ignore[union-attr]
    if not axes or any(not -rank <= axis < rank for axis in axes):
        return None
    reduced = tuple(sorted({axis % rank for axis in axes}))
    order = tuple(axis for axis in range(rank) if axis not in reduced) + reduced
    rows = tuple(shape[axis] for axis in order[: rank - len(reduced)]) + (-1,)
    low = x.low.transpose(order).reshape(rows)
    high = x.high.transpose(order).reshape(rows)
    count = low.shape[-1]
    if count == 0:
        return None
    d_low, d_high = deviation_from_mean(low, high)
    y_low = -_deviation_magnitude(np.maximum(-d_low, 0.0), count)
    y_high = _deviation_magnitude(np.maximum(d_high, 0.0), count)
    permuted = tuple(shape[axis] for axis in order)
    inverse = np.argsort(order)
    return Box(
        y_low.reshape(permuted).transpose(inverse),
        y_high.reshape(permuted).transpose(inverse),
    )


def _deviation_magnitude(distance: np.ndarray, count: int) -> np.ndarray:
    """The largest |x_i - mean| / (std + epsilon) for a distance from the
    mean of at most ``distance``."""
    if count == 1:
        return np.zeros_like(distance)
    limit = np.sqrt(count - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = distance / (distance / limit + _MVN_EPSILON)
    return np.where(distance > 0, np.minimum(value, limit), 0.0)


@_rule("LRN", attributes=("alpha", "beta", "bias", "size"))
def _lrn(ctx: NodeContext) -> Result:
    """``y = x / (bias + alpha / size * s)**beta`` with ``s`` the sum of the
    squares in the window of channels around x, x included. With the sum of
    the other squares ``o`` fixed, ``t / (b + k * t**2)**beta`` (``t = |x|``,
    ``b = bias + k * o``) rises up to ``sqrt(b / (k * (2 * beta - 1)))``
    and falls behind it, and it falls with ``o``: the largest magnitude at
    the smallest ``o``, the smallest at the largest ``o``."""
    x = ctx.full(0)
    size = int(ctx.attribute("size", 0))  # type: ignore[call-overload]
    alpha = float(ctx.attribute("alpha", 1e-4))  # type: ignore[arg-type]
    beta = float(ctx.attribute("beta", 0.75))  # type: ignore[arg-type]
    bias = float(ctx.attribute("bias", 1.0))  # type: ignore[arg-type]
    if x is None or x.low.ndim < 2 or size <= 0:
        return None
    if alpha < 0 or beta <= 0 or bias <= 0:
        return None
    factor = alpha / size
    squares = _square(x)
    others_low = _window_sum(squares.low, size) - squares.low
    others_high = _window_sum(squares.high, size) - squares.high
    smallest_base = bias + factor * np.maximum(others_low, 0.0)
    largest_base = bias + factor * np.maximum(others_high, 0.0)

    def scaled(t: np.ndarray, base: np.ndarray) -> np.ndarray:
        return t / (base + factor * t**2) ** beta

    def largest(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """The largest value for ``t`` in ``[low..high]``."""
        if beta > 0.5 and factor > 0:
            peak = np.sqrt(smallest_base / (factor * (2 * beta - 1)))
            return scaled(np.clip(peak, low, high), smallest_base)
        return scaled(high, smallest_base)

    def smallest(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        return np.minimum(scaled(low, largest_base), scaled(high, largest_base))

    positive_low, positive_high = np.maximum(x.low, 0.0), np.maximum(x.high, 0.0)
    negative_low, negative_high = np.maximum(-x.high, 0.0), np.maximum(-x.low, 0.0)
    high = np.where(
        x.high > 0,
        largest(positive_low, positive_high),
        -smallest(negative_low, negative_high),
    )
    low = np.where(
        x.low < 0,
        -largest(negative_low, negative_high),
        smallest(positive_low, positive_high),
    )
    return Box(low, high)


def _window_sum(values: np.ndarray, size: int) -> np.ndarray:
    """Per channel (axis 1) c, the sum over the channels from
    ``c - floor((size - 1) / 2)`` to ``c + ceil((size - 1) / 2)``."""
    before = (size - 1) // 2
    after = size - 1 - before
    channels = values.shape[1]
    padded = np.concatenate(
        [np.zeros_like(values[:, :1]), np.cumsum(values, axis=1)], axis=1
    )
    start = np.clip(np.arange(channels) - before, 0, channels)
    end = np.clip(np.arange(channels) + after + 1, 0, channels)
    return padded[:, end] - padded[:, start]
