"""Interval rules for the ops that resample the spatial axes.

Resize and Upsample with nearest or linear interpolation take each output
element from the input elements with weights that are not negative and add
up to 1: the op is monotone in the input. Cubic interpolation has negative
weights that still add up to 1: with ``n`` the largest sum of the negative
weights of an output element, it lies within ``[l - n (h - l), h + n (h - l)]``
for input values within ``[l, h]``. GridSample, RoiAlign and CropAndResize
sample their input at computed positions: within the values of their
channel (and 0 or the extrapolation value outside the input), widened so
for cubic interpolation. DeformConv convolves such samples, AffineGrid
multiplies theta with coordinates within ``[-1, 1]``. ConvTranspose with
constant weights is linear, like Conv. LpPool grows with the magnitude of
every element in its window.
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext, node_evaluator
from .coverage import EVERY_ATTRIBUTE
from .sound import Result, _conv_box, _magnitude, _monotone, _product, _rule

_MICROSOFT = "com.microsoft"


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


@_rule("Resize", "Upsample", attributes=EVERY_ATTRIBUTE)  # evaluated
def _resize(ctx: NodeContext) -> Result:
    """Per element for constant scales or sizes and a known shape, else the
    hull of the input (and the value outside the crop of
    ``tf_crop_and_resize``)."""
    mode = _text(ctx.attribute("mode", "nearest"))
    if mode == "cubic":
        return _cubic_resize(ctx)
    if mode not in ("nearest", "linear"):
        return None
    try:
        exact = _monotone(ctx)
    except Exception:  # noqa: BLE001 - the evaluation failed: the hull below
        exact = None
    if exact:
        return exact
    box = ctx.box(0)
    if box is None:
        return None
    low, high = box.hull()
    mode = _text(ctx.attribute("coordinate_transformation_mode", "half_pixel"))
    if mode == "tf_crop_and_resize":
        outside = float(ctx.attribute("extrapolation_value", 0.0))  # type: ignore[arg-type]
        low, high = min(low, outside), max(high, outside)
    return Box.interval(low, high)


@_rule("ConvTranspose", attributes=EVERY_ATTRIBUTE)  # evaluated
def _conv_transpose(ctx: NodeContext) -> Result:
    """Exact per element for constant weights, as Conv."""
    x, weights = ctx.full(0), ctx.constant(1)
    bias = ctx.constant(2) if ctx.name(2) else None
    if x is None or weights is None or (ctx.name(2) and bias is None):
        return None
    return _conv_box(ctx, x, weights, bias, "ConvTranspose")


@_rule("LpPool", attributes=EVERY_ATTRIBUTE)  # evaluated
def _lp_pool(ctx: NodeContext) -> Result:
    """The pool of the smallest and of the largest magnitudes."""
    x = ctx.full(0)
    if x is None or ctx.static_shape(0) is None:
        return None
    magnitude = _magnitude(x)
    evaluator = node_evaluator(ctx)
    name = ctx.name(0)
    low = evaluator.run(None, {name: np.asarray(magnitude.low, np.float64)})[0]
    high = evaluator.run(None, {name: np.asarray(magnitude.high, np.float64)})[0]
    return Box(np.asarray(low, np.float64), np.asarray(high, np.float64))


# -- cubic interpolation ------------------------------------------------------------

# The grid of the fractional offsets of the sample positions, and the margin
# that covers the largest negative share between two points of it: for a
# coefficient within [-1, 0] a weight changes by at most 12 (times the
# antialias scale) per unit offset, so the share of the negative weights
# moves by less than 0.006 between two points.
_OFFSETS = np.linspace(0.0, 1.0, 2049)
_GRID_MARGIN = 0.01


def _cubic_negative_sum(
    a: float, scale: float | None, exclude_outside: bool
) -> float | None:
    """The largest sum of the negative weights of one output element of a
    cubic interpolation along one axis (coefficient ``a``; ``scale`` below
    1 for antialias, whose kernel spans 1/scale more taps), after the
    weights of taps outside the input are dropped and the rest renormalized
    with ``exclude_outside``. None for a coefficient outside [-1, 0]."""
    if not -1 <= a <= 0:
        return None
    stretch = 1.0 if scale is None or scale >= 1 else scale
    start = int(np.floor(-2 / stretch) + 1)
    taps = np.arange(start, 2 - start)
    distance = np.abs(stretch * (taps[None, :] - _OFFSETS[:, None]))
    near = ((a + 2) * distance - (a + 3)) * distance * distance + 1
    far = ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a
    weights = np.where(distance <= 1, near, np.where(distance < 2, far, 0.0))
    count = len(taps)
    # Taps outside the input are a prefix or a suffix of them. The sample
    # position lies within the input or less than a step beyond it, so one
    # of the two taps next to it (offsets 0 and 1) is inside.
    inner = (-start, 1 - start)
    cuts = [
        (first, last)
        for first in range(count)
        for last in range(count - first)
        if first <= inner[1] and count - last > inner[0]
    ]
    largest = 0.0
    for first, last in cuts if exclude_outside else [(0, 0)]:
        kept = weights[:, first : count - last]
        total = kept.sum(axis=1)
        if np.any(total < 0):
            return None
        # A sum of 0 lies at a position the coordinates do not reach (an
        # inner tap a whole step away); next to it the negative share
        # tends to 0.
        reached = total > 1e-9
        negative = -np.minimum(kept[reached], 0.0).sum(axis=1) / total[reached]
        largest = max(largest, float(negative.max()))
    return largest + _GRID_MARGIN


def _widened(low: np.ndarray, high: np.ndarray, negative: float) -> Box:
    """``[l - n (h - l), h + n (h - l)]``: the bound of a sum with weights
    that add up to 1 and whose negative ones add up to at most ``n``."""
    width = high - low
    return Box(low - negative * width, high + negative * width)


def _rounded(ctx: NodeContext, box: Box) -> Box:
    """The bound of the result rounded to an integer output type."""
    elem_type = ctx.output_type()
    if elem_type is None or not np.issubdtype(np.dtype(elem_type), np.integer):
        return box
    return Box(np.floor(box.low), np.ceil(box.high))


def _negative_sum(axes: list[float]) -> float:
    """The negative weights of a product of one weight per axis: their
    magnitudes multiply, and the sum ``1 + 2 n`` of the magnitudes too."""
    magnitude = 1.0
    for negative in axes:
        magnitude *= 1 + 2 * negative
    return (magnitude - 1) / 2


def _channel_hull(x: Box, axes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The hull over ``axes`` (kept with extent 1)."""
    return (
        np.asarray(x.low, np.float64).min(axis=axes, keepdims=True),
        np.asarray(x.high, np.float64).max(axis=axes, keepdims=True),
    )


def _resize_scales(ctx: NodeContext, shape: tuple[int, ...]) -> list[float] | None:
    """The scale per axis of a Resize (opset 11 on) with constant scales or
    sizes, 1 for the axes it leaves out."""
    rank = len(shape)
    axes = [int(axis) % rank for axis in ctx.attribute("axes", range(rank))]  # type: ignore[call-overload]
    scales = ctx.constant(2)
    sizes = ctx.constant(3)
    result = [1.0] * rank
    if scales is not None and scales.size:
        if scales.size != len(axes):
            return None
        for axis, scale in zip(axes, scales.reshape(-1)):
            result[axis] = float(scale)
        return result
    if sizes is None or sizes.size != len(axes) or 0 in shape:
        return None
    ratios = [float(size) / shape[axis] for axis, size in zip(axes, sizes.reshape(-1))]
    policy = _text(ctx.attribute("keep_aspect_ratio_policy", "stretch"))
    if policy == "not_larger":
        ratios = [min(ratios)] * len(ratios)
    elif policy == "not_smaller":
        ratios = [max(ratios)] * len(ratios)
    for axis, ratio in zip(axes, ratios):
        result[axis] = ratio
    return result


def _cubic_resize(ctx: NodeContext) -> Result:
    """Within the hull over the resized axes, widened by the negative
    weights (and the extrapolation value of ``tf_crop_and_resize``)."""
    x = ctx.full(0)
    if x is None:
        return None
    a = float(ctx.attribute("cubic_coeff_a", -0.75))  # type: ignore[arg-type]
    exclude_outside = bool(ctx.attribute("exclude_outside", 0))
    antialias = bool(ctx.attribute("antialias", 0))
    mode = _text(ctx.attribute("coordinate_transformation_mode", "half_pixel"))
    shape = ctx.static_shape(0)
    scales = _resize_scales(ctx, shape) if shape is not None else None
    if scales is None:
        if antialias or x.low.ndim == 0:
            return None
        # Unknown scales: every axis may be resized.
        scales = [0.5] * x.low.ndim
    negatives = []
    resized = []
    for axis, scale in enumerate(scales):
        # A scale of 1 maps every output element onto its input element
        # (any transformation but the crop).
        if scale == 1 and mode != "tf_crop_and_resize":
            continue
        negative = _cubic_negative_sum(a, scale if antialias else None, exclude_outside)
        if negative is None:
            return None
        negatives.append(negative)
        resized.append(axis)
    low, high = _channel_hull(x, tuple(resized))
    bound = _widened(low, high, _negative_sum(negatives))
    if mode == "tf_crop_and_resize":
        outside = float(ctx.attribute("extrapolation_value", 0.0))  # type: ignore[arg-type]
        bound = Box(np.minimum(bound.low, outside), np.maximum(bound.high, outside))
    return _rounded(ctx, bound)


# -- sampling at computed positions -------------------------------------------------


def _sampled(
    ctx: NodeContext, spatial_from: int, outside: float | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """The hull of input 0 over the axes from ``spatial_from`` on, per
    element of the axes before (batch and channel), joined with the value
    ``outside`` of a position outside the input."""
    x = ctx.full(0)
    if x is None:
        return None
    if x.low.ndim <= spatial_from:
        low, high = x.hull()
        low_array, high_array = np.asarray(low), np.asarray(high)
    else:
        axes = tuple(range(spatial_from, x.low.ndim))
        low_array, high_array = _channel_hull(x, axes)
    if outside is not None:
        low_array = np.minimum(low_array, outside)
        high_array = np.maximum(high_array, outside)
    return np.asarray(low_array, np.float64), np.asarray(high_array, np.float64)


# GridSample of opset 16 names the modes bilinear and bicubic, 20 on linear
# and cubic, like the contrib op; align_corners only moves the positions.
@_rule("GridSample", attributes=("align_corners", "mode", "padding_mode"))
@_rule(
    "GridSample",
    domain=_MICROSOFT,
    attributes=("align_corners", "mode", "padding_mode"),
)
def _grid_sample(ctx: NodeContext) -> Result:
    """Per batch and channel within the values of the input (and 0 for
    zeros padding), widened for cubic interpolation (a = -0.75) by the
    negative weights of each spatial axis."""
    mode = _text(ctx.attribute("mode", "bilinear" if ctx.opset < 20 else "linear"))
    padding = _text(ctx.attribute("padding_mode", "zeros"))
    if padding not in ("zeros", "border", "reflection"):
        return None
    hull = _sampled(ctx, 2, 0.0 if padding == "zeros" else None)
    if hull is None:
        return None
    low, high = hull
    if mode in ("nearest", "linear", "bilinear"):
        return Box(low, high)
    if mode not in ("cubic", "bicubic"):
        return None
    grid = ctx.static_shape(1)
    x = ctx.box(0)
    assert x is not None
    # The last axis of the grid holds a coordinate per spatial axis.
    spatial = grid[-1] if grid else x.low.ndim - 2 if x.low.ndim > 2 else 3
    negative = _cubic_negative_sum(-0.75, None, False)
    assert negative is not None
    return _rounded(ctx, _widened(low, high, _negative_sum([negative] * spatial)))


def _over_batch(low: np.ndarray, high: np.ndarray) -> Box:
    """The hull over the batch: the boxes take any batch element."""
    if low.ndim == 0:
        return Box(low, high)
    return Box(low.min(axis=0, keepdims=True), high.max(axis=0, keepdims=True))


@_rule(
    "RoiAlign",
    attributes=(
        "coordinate_transformation_mode",
        "mode",
        "output_height",
        "output_width",
        "sampling_ratio",
        "spatial_scale",
    ),
)
def _roi_align(ctx: NodeContext) -> Result:
    """Per channel within the values of the input and 0: the mean (or the
    largest) of bilinear samples, which are 0 outside the input. ONNX
    Runtime's max mode takes the largest weighted part of a sample, which
    lies between 0 and its value."""
    hull = _sampled(ctx, 2, 0.0)
    if hull is None:
        return None
    return _over_batch(*hull)


@_rule("CropAndResize", domain=_MICROSOFT, attributes=("extrapolation_value", "mode"))
def _crop_and_resize(ctx: NodeContext) -> Result:
    """Per channel within the values of the input and the extrapolation
    value (bilinear or nearest samples)."""
    if _text(ctx.attribute("mode", "bilinear")) not in ("bilinear", "nearest"):
        return None
    outside = float(ctx.attribute("extrapolation_value", 0.0))  # type: ignore[arg-type]
    hull = _sampled(ctx, 2, outside)
    if hull is None:
        return None
    return _over_batch(*hull)


@_rule("AffineGrid", attributes=("align_corners",))
def _affine_grid(ctx: NodeContext) -> Result:
    """``theta @ (x, y[, z], 1)`` with the coordinates within [-1, 1]: per
    batch and output coordinate, the last column of theta plus the others
    times [-1, 1]."""
    theta = ctx.full(0)
    if theta is None or theta.low.ndim != 3:
        return None
    rows = theta.low.shape[1]
    if theta.low.shape[2] != rows + 1:
        return None
    magnitude = _magnitude(Box(theta.low[..., :rows], theta.high[..., :rows]))
    spread = magnitude.high.sum(axis=-1)
    low = theta.low[..., rows] - spread
    high = theta.high[..., rows] + spread
    # (N, rows) as (N, 1, ..., 1, rows) for an output (N, spatial..., rows).
    shape = (low.shape[0],) + (1,) * rows + (rows,)
    return Box(low.reshape(shape), high.reshape(shape))


@_rule(
    "DeformConv",
    attributes=(
        "dilations",
        "group",
        "kernel_shape",
        "offset_group",
        "pads",
        "strides",
    ),
)
def _deform_conv(ctx: NodeContext) -> Result:
    """Per batch and output channel: the bias plus the weights times
    samples within the values of their input channel and 0 (bilinear, 0
    outside the input), times the mask."""
    hull = _sampled(ctx, 2, 0.0)
    weights = ctx.full(1)
    x = ctx.full(0)
    if hull is None or weights is None or x is None or x.low.ndim < 3:
        return None
    if weights.low.ndim != x.low.ndim:
        return None
    low, high = hull
    group = int(ctx.attribute("group", 1))  # type: ignore[call-overload]
    outputs, per_group = weights.low.shape[:2]
    if outputs % group or low.shape[1] != per_group * group:
        return None
    samples = Box(low, high)
    if ctx.name(4):
        mask = ctx.box(4)
        if mask is None:
            return None
        samples = _product(samples, Box.interval(*mask.hull()))
    batch = low.shape[0]
    spatial = x.low.ndim - 2
    parts = []
    for index in range(group):
        rows = slice(index * outputs // group, (index + 1) * outputs // group)
        channels = slice(index * per_group, (index + 1) * per_group)
        # (N, 1, C/group, 1, ...) times (1, O/group, C/group, kernel...).
        values = Box(samples.low[:, None, channels], samples.high[:, None, channels])
        terms = _product(Box(weights.low[None, rows], weights.high[None, rows]), values)
        axes = tuple(range(2, terms.low.ndim))
        parts.append(Box(terms.low.sum(axis=axes), terms.high.sum(axis=axes)))
    low = np.concatenate([part.low for part in parts], axis=1)
    high = np.concatenate([part.high for part in parts], axis=1)
    if ctx.name(3):
        bias = ctx.full(3)
        if bias is None:
            return None
        low, high = low + bias.low, high + bias.high
    shape = (batch, outputs) + (1,) * spatial
    return Box(low.reshape(shape), high.reshape(shape))
