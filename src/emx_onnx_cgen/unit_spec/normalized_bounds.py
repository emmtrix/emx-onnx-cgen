"""Interval bounds of the values that LayerNormalization normalizes, for
the interval and the zonotope rule."""

from __future__ import annotations

import numpy as np


def normalized_bounds(
    low: np.ndarray, high: np.ndarray, axis: int, epsilon: float
) -> tuple[np.ndarray, np.ndarray]:
    """The bounds of ``(x - mean) / sqrt(variance + epsilon)`` over the axes
    from ``axis`` on, per element of ``x`` within ``low`` and ``high``.

    Per element, ``d = x_i - mean`` from the box exactly; since the
    variance is at least ``d**2 / (n - 1)``, the normalized value is at most
    ``g(|d|) = |d| / sqrt(d**2 / (n - 1) + epsilon)`` in magnitude, with the
    sign of d (and below sqrt(n - 1))."""
    shape = low.shape
    count = int(np.prod(shape[axis:]))
    rows = (int(np.prod(shape[:axis])), count)
    d_low, d_high = deviation_from_mean(low.reshape(rows), high.reshape(rows))
    return (
        -normalized_magnitude(np.maximum(-d_low, 0.0), count, epsilon).reshape(shape),
        normalized_magnitude(np.maximum(d_high, 0.0), count, epsilon).reshape(shape),
    )


def deviation_from_mean(
    low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The exact bounds of ``x_i - mean`` per element of rows (the last
    axis) with the bounds ``low`` and ``high``."""
    count = low.shape[-1]
    sum_low = low.sum(axis=-1, keepdims=True)
    sum_high = high.sum(axis=-1, keepdims=True)
    share = 1.0 - 1.0 / count
    # x_i - mean = (1 - 1/n) x_i - (sum of the other elements) / n
    return (
        share * low - (sum_high - high) / count,
        share * high - (sum_low - low) / count,
    )


def normalized_magnitude(distance: np.ndarray, count: int, epsilon: float):
    """The largest |x_i - mean| / sqrt(variance + epsilon) for a distance
    from the mean of at most ``distance``."""
    if count == 1:
        return np.zeros_like(distance)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = distance / np.sqrt(distance**2 / (count - 1) + epsilon)
    return np.where(distance > 0, np.minimum(value, np.sqrt(count - 1)), 0.0)
