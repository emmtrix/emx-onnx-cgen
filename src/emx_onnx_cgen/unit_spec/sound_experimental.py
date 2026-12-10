"""Interval rules for the experimental ops of opset 1 to 9.

onnx no longer has schemas of Affine, Scale, ImageScaler and Crop; their
rules follow the schemas of ONNX Runtime (``RUNTIME_SCHEMAS`` in
``coverage.py``). Affine, Scale and ImageScaler are affine maps with
constant coefficients, Crop takes a part of its input.
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext
from .sound import Result, _product, _rule


@_rule("Affine", attributes=("alpha", "beta"))
def _affine(ctx: NodeContext) -> Result:
    """``alpha * x + beta``."""
    x = ctx.box(0)
    if x is None:
        return None
    alpha = float(ctx.attribute("alpha", 1.0))  # type: ignore[arg-type]
    beta = float(ctx.attribute("beta", 0.0))  # type: ignore[arg-type]
    scaled = _product(x, Box.interval(alpha, alpha))
    return Box(scaled.low + beta, scaled.high + beta)


@_rule("Scale", attributes=("scale",))
def _scale(ctx: NodeContext) -> Result:
    x = ctx.box(0)
    scale = float(ctx.attribute("scale", 1.0))  # type: ignore[arg-type]
    return None if x is None else _product(x, Box.interval(scale, scale))


@_rule("ImageScaler", attributes=("bias", "scale"))
def _image_scaler(ctx: NodeContext) -> Result:
    """``scale * x + bias[c]`` per channel (axis 1)."""
    x = ctx.full(0)
    if x is None or x.low.ndim < 2:
        return None
    scale = float(ctx.attribute("scale", 1.0))  # type: ignore[arg-type]
    bias = np.asarray(ctx.attribute("bias", ()) or (), np.float64)
    if bias.size not in (0, x.low.shape[1]):
        return None
    scaled = _product(x, Box.interval(scale, scale))
    if bias.size == 0:
        return scaled
    channel = bias.reshape((1, -1) + (1,) * (x.low.ndim - 2))
    return Box(scaled.low + channel, scaled.high + channel)


@_rule("Crop", attributes=("border", "scale"))
def _crop(ctx: NodeContext) -> Result:
    """Elements of the input."""
    x = ctx.box(0)
    return None if x is None else Box.interval(*x.hull())
