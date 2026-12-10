"""Interval rules for the reductions that are not monotone in their input,
Hardmax and CumProd.

ReduceL1, ReduceL2 and ReduceSumSquare grow with the magnitude of every
reduced element: the reduction of the smallest and of the largest
magnitudes. ReduceProd and CumProd multiply the intervals of the elements
one after the other, which is exact per element since every element is a
variable of its own. Hardmax is 1 only where the element can be the first
maximum of its row and 0 only where it cannot fail to be. ReduceLogSum and
ReduceLogSumExp are increasing (``_MONOTONE`` in ``sound.py``).
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext, node_evaluator
from .sound import Result, _magnitude, _product, _rule

_REDUCE_ATTRIBUTES = ("axes", "keepdims", "noop_with_empty_axes")


def _reduced_axes(ctx: NodeContext, rank: int) -> tuple[int, ...] | None:
    """The axes a reduction reduces, from the attribute (before opset 18)
    or the constant input; () for a reduction without effect
    (``noop_with_empty_axes``)."""
    if ctx.name(1):
        value = ctx.constant(1)
        if value is None:
            return None
        axes = [int(axis) for axis in np.asarray(value).reshape(-1)]
    else:
        axes = [int(axis) for axis in ctx.attribute("axes", None) or ()]  # type: ignore[union-attr]
    if not axes:
        return () if ctx.attribute("noop_with_empty_axes", 0) else tuple(range(rank))
    if any(not -rank <= axis < rank for axis in axes):
        return None
    return tuple(sorted({axis % rank for axis in axes}))


@_rule("ReduceL1", "ReduceL2", "ReduceSumSquare", attributes=_REDUCE_ATTRIBUTES)
def _magnitude_reduction(ctx: NodeContext) -> Result:
    """The reduction of the smallest and of the largest magnitudes."""
    x = ctx.full(0)
    if x is None or ctx.static_shape(0) is None:
        return None
    axes = _reduced_axes(ctx, x.low.ndim)
    # Without axes the output is the input (or, in onnx.reference, its
    # square): no rule.
    if not axes:
        return None
    magnitude = _magnitude(x)
    evaluator = node_evaluator(ctx)
    others = {ctx.name(1): ctx.constant(1)} if ctx.name(1) else {}
    bounds = [
        evaluator.run(None, {ctx.name(0): np.asarray(values, np.float64), **others})[0]
        for values in (magnitude.low, magnitude.high)
    ]
    return Box(*(np.asarray(bound, np.float64) for bound in bounds))


@_rule("ReduceProd", attributes=_REDUCE_ATTRIBUTES)
def _reduce_prod(ctx: NodeContext) -> Result:
    x = ctx.full(0)
    # One interval for all elements of an unknown shape says nothing about
    # their number.
    if x is None or ctx.static_shape(0) is None:
        return None
    rank = x.low.ndim
    axes = _reduced_axes(ctx, rank)
    if axes is None:
        return None
    if not axes:
        return x
    kept = tuple(axis for axis in range(rank) if axis not in axes)
    order = kept + axes
    shape = tuple(x.low.shape[axis] for axis in kept) + (-1,)
    low = x.low.transpose(order).reshape(shape)
    high = x.high.transpose(order).reshape(shape)
    product = Box(np.ones(shape[:-1]), np.ones(shape[:-1]))
    for index in range(low.shape[-1]):
        product = _product(product, Box(low[..., index], high[..., index]))
    if ctx.attribute("keepdims", 1):
        out_shape = tuple(
            1 if axis in axes else x.low.shape[axis] for axis in range(rank)
        )
        product = Box(product.low.reshape(out_shape), product.high.reshape(out_shape))
    return product


@_rule("CumProd", attributes=("exclusive", "reverse"))
def _cum_prod(ctx: NodeContext) -> Result:
    x, axis_value = ctx.full(0), ctx.constant(1)
    if x is None or axis_value is None or axis_value.size != 1:
        return None
    rank = x.low.ndim
    axis = int(axis_value.reshape(-1)[0])
    if not -rank <= axis < rank:
        return None
    low = np.moveaxis(x.low, axis, -1)
    high = np.moveaxis(x.high, axis, -1)
    reverse = bool(ctx.attribute("reverse", 0))
    exclusive = bool(ctx.attribute("exclusive", 0))
    if reverse:
        low, high = low[..., ::-1], high[..., ::-1]
    product = Box(np.ones(low.shape[:-1]), np.ones(low.shape[:-1]))
    lows, highs = [], []
    for index in range(low.shape[-1]):
        step = _product(product, Box(low[..., index], high[..., index]))
        result = product if exclusive else step
        lows.append(result.low)
        highs.append(result.high)
        product = step
    if not lows:
        return x
    out_low, out_high = np.stack(lows, axis=-1), np.stack(highs, axis=-1)
    if reverse:
        out_low, out_high = out_low[..., ::-1], out_high[..., ::-1]
    return Box(np.moveaxis(out_low, -1, axis), np.moveaxis(out_high, -1, axis))


@_rule("Hardmax", attributes=("axis",))
def _hardmax(ctx: NodeContext) -> Result:
    """1 where the element is above the largest lower bound of the other
    elements (it cannot fail to be the first maximum), 0 where it is below
    it (it cannot be a maximum); ties go to the first maximum, which only
    narrows these cases."""
    x = ctx.full(0)
    if x is None or x.low.ndim == 0:
        return None
    rank = x.low.ndim
    axis = int(ctx.attribute("axis", -1 if ctx.opset >= 13 else 1))  # type: ignore[call-overload]
    if not -rank <= axis < rank:
        return None
    axis %= rank
    shape = x.low.shape
    if ctx.opset < 13:
        # The trailing axes from ``axis`` on form one axis.
        rows = (int(np.prod(shape[:axis])), int(np.prod(shape[axis:])))
        low, high = x.low.reshape(rows), x.high.reshape(rows)
    else:
        low, high = np.moveaxis(x.low, axis, -1), np.moveaxis(x.high, axis, -1)
    others_low, others_high = _largest_of_others(low), _largest_of_others(high)
    certain = np.asarray(low > others_high, np.float64)
    possible = np.asarray(high >= others_low, np.float64)
    if ctx.opset < 13:
        return Box(certain.reshape(shape), possible.reshape(shape))
    return Box(np.moveaxis(certain, -1, axis), np.moveaxis(possible, -1, axis))


def _largest_of_others(values: np.ndarray) -> np.ndarray:
    """Per element of the last axis, the largest value of the other
    elements (-inf for a single element)."""
    pad = np.full(values.shape[:-1] + (1,), -np.inf)
    before = np.maximum.accumulate(np.concatenate([pad, values], axis=-1), axis=-1)
    after = np.maximum.accumulate(
        np.concatenate([pad, values[..., ::-1]], axis=-1), axis=-1
    )[..., ::-1]
    return np.maximum(before[..., :-1], after[..., 1:])
