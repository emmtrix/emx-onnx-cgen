"""Interval rules for the ops that resample the spatial axes.

Resize and Upsample with nearest or linear interpolation take each output
element from the input elements with weights that are not negative and add
up to 1: the op is monotone in the input (cubic interpolation has negative
weights and no rule). ConvTranspose with constant weights is linear, like
Conv. LpPool grows with the magnitude of every element in its window.
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext, node_evaluator
from .coverage import EVERY_ATTRIBUTE
from .sound import Result, _conv_box, _magnitude, _monotone, _rule


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


@_rule("Resize", "Upsample", attributes=EVERY_ATTRIBUTE)  # evaluated
def _resize(ctx: NodeContext) -> Result:
    """Per element for constant scales or sizes and a known shape, else the
    hull of the input (and the value outside the crop of
    ``tf_crop_and_resize``)."""
    if _text(ctx.attribute("mode", "nearest")) not in ("nearest", "linear"):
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
