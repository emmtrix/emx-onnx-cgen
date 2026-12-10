"""Interval rules for comparisons, logic and the ops that build masks and
indices.

A bool tensor is bounded like an integer one, by ``[0..1]`` per element:
``[1..1]`` where the value is true for every input within the bounds,
``[0..0]`` where it is false for all of them. Comparisons decide where the
intervals of their operands do not overlap; the logic ops combine these
bounds, and ``Where`` picks the bound of the chosen input (``sound.py``).
The other ops of this module give the values they copy or create: Trilu
and the Scatter ops the values of their data and zeros or updates, Range
the values between its start and limit, ArgMax, ArgMin and TopK the
indices of the axis (TopK also the values of its input), Shape and Size
the dims they read, EyeLike zeros and ones, IsInf and IsNaN zeros for
finite bounds. The bitwise ops bound their result by the sign and the
bit length of their operands.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Callable

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .boxes import Box, NodeContext, node_evaluator
from .sound import Result, _monotone, _rule

# -- comparisons -----------------------------------------------------------------

# Per comparison: where it holds for every value within the bounds of its
# operands, and where it holds for some value.
_Decided = tuple[np.ndarray, np.ndarray]
_COMPARISONS: dict[str, Callable[[Box, Box], _Decided]] = {
    "Less": lambda a, b: (a.high < b.low, a.low < b.high),
    "LessOrEqual": lambda a, b: (a.high <= b.low, a.low <= b.high),
    "Greater": lambda a, b: (a.low > b.high, a.high > b.low),
    "GreaterOrEqual": lambda a, b: (a.low >= b.high, a.high >= b.low),
    "Equal": lambda a, b: (
        (a.low == a.high) & (b.low == b.high) & (a.low == b.low),
        (a.low <= b.high) & (b.low <= a.high),
    ),
}


@_rule(*_COMPARISONS, attributes=())
def _comparison(ctx: NodeContext) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None:
        return None
    compare = _COMPARISONS[ctx.node.op_type]
    if ctx.name(0) == ctx.name(1):
        # x < x: the same element on both sides, so the comparison of a value
        # with itself.
        zero = Box(np.zeros_like(a.low), np.zeros_like(a.high))
        a = b = zero
    return _decided(*compare(a, b))


def _decided(always: np.ndarray, sometimes: np.ndarray) -> Box:
    return Box(np.asarray(always, np.float64), np.asarray(sometimes, np.float64))


# -- logic -----------------------------------------------------------------------


@_rule("Not", attributes=())
def _not(ctx: NodeContext) -> Result:
    box = ctx.box(0)
    return None if box is None else Box(1.0 - box.high, 1.0 - box.low)


@_rule("And", "Or", attributes=())
def _and_or(ctx: NodeContext) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None:
        return None
    combine = np.minimum if ctx.node.op_type == "And" else np.maximum
    return Box(combine(a.low, b.low), combine(a.high, b.high))


@_rule("Xor", attributes=())
def _xor(ctx: NodeContext) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None:
        return None
    if ctx.name(0) == ctx.name(1):
        return Box(np.zeros_like(a.low), np.zeros_like(a.high))
    fixed = (a.low == a.high) & (b.low == b.high)
    return _decided(fixed & (a.low != b.low), ~(fixed & (a.low == b.low)))


# -- arithmetic ------------------------------------------------------------------


@_rule("Mod", attributes=("fmod",))
def _mod(ctx: NodeContext) -> Result:
    """The remainder has the sign of the divisor (``fmod`` 0) or of the
    dividend (``fmod`` 1) and is smaller than the divisor in magnitude; with
    the dividend on that side, not larger than the dividend either. Where
    the quotient is the same for every dividend within its bounds, the
    remainder is the dividend shifted by a multiple of the divisor."""
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None or np.any((b.low <= 0) & (b.high >= 0)):
        return None
    if ctx.name(0) == ctx.name(1):
        return Box(np.zeros_like(a.low), np.zeros_like(a.high))
    largest = np.maximum(np.abs(b.low), np.abs(b.high))
    if int(ctx.attribute("fmod", 0)):  # type: ignore[call-overload]
        low = np.where(a.low >= 0, 0.0, np.maximum(a.low, -largest))
        high = np.where(a.high <= 0, 0.0, np.minimum(a.high, largest))
        quotient = np.trunc
    else:
        positive = b.low > 0
        low = np.where(
            positive, 0.0, np.where(a.high <= 0, np.maximum(a.low, -largest), -largest)
        )
        high = np.where(
            positive, np.where(a.low >= 0, np.minimum(a.high, largest), largest), 0.0
        )
        quotient = np.floor
    first, last = quotient(a.low / b.low), quotient(a.high / b.low)
    shifted = (b.low == b.high) & (first == last)
    return Box(
        np.where(shifted, a.low - first * b.low, low),
        np.where(shifted, a.high - first * b.low, high),
    )


# -- masks and indices -----------------------------------------------------------


@_rule("Trilu", attributes=("upper",))
def _trilu(ctx: NodeContext) -> Result:
    """The values of the input or zero: per element for a constant ``k``
    and a known shape, else one interval with zero."""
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
    return Box.interval(min(low, 0.0), max(high, 0.0))


@_rule("ScatterND", attributes=("reduction",))
def _scatter_nd(ctx: NodeContext) -> Result:
    return _scattered(ctx)


@_rule("ScatterElements", attributes=("axis", "reduction"))
def _scatter_elements(ctx: NodeContext) -> Result:
    return _scattered(ctx)


def _scattered(ctx: NodeContext) -> Result:
    """Each element is its data value or an update (their minimum or maximum
    for the reductions ``min``/``max``), wherever the indices point."""
    reduction = ctx.attribute("reduction", "none")
    if isinstance(reduction, bytes):
        reduction = reduction.decode()
    data, updates = ctx.box(0), ctx.box(2)
    if data is None or updates is None or reduction not in ("none", "min", "max"):
        return None
    low, high = updates.hull()
    return Box(np.minimum(data.low, low), np.maximum(data.high, high))


@_rule("Range", attributes=("stash_type",))
def _range(ctx: NodeContext) -> Result:
    """The values lie between start and limit, whatever the step. A 16-bit
    float range that adds up in its own type (``stash_type`` 0, or before
    opset 27) can round beyond them."""
    if ctx.output_type() in ("float16", "bfloat16"):
        return None
    start, limit = ctx.box(0), ctx.box(1)
    if start is None or limit is None:
        return None
    (start_low, start_high), (limit_low, limit_high) = start.hull(), limit.hull()
    return Box.interval(min(start_low, limit_low), max(start_high, limit_high))


@_rule("ConstantOfShape", attributes=("value",))
def _constant_of_shape(ctx: NodeContext) -> Result:
    """The value for every element (a shape known before needs no rule: the
    output is a constant)."""
    value = ctx.attribute("value", None)
    if value is None:
        return Box.interval(0.0, 0.0)
    assert isinstance(value, onnx.TensorProto)
    values = numpy_helper.to_array(value).astype(np.float64).reshape(-1)
    return Box.interval(float(values.min()), float(values.max()))


@_rule("Shape", attributes=("start", "end"))
def _shape(ctx: NodeContext) -> Result:
    """The dims of the input where they are known (Python's slice clamps
    ``start`` and ``end`` as the op does)."""
    shape = ctx.shapes.get(ctx.name(0))
    if shape is None:
        return None
    start = int(ctx.attribute("start", 0))  # type: ignore[call-overload]
    end = ctx.attribute("end", None)
    dims = shape[start : None if end is None else int(end)]  # type: ignore[call-overload]
    if not dims or not all(isinstance(dim, int) for dim in dims):
        return None
    return Box.point(np.asarray(dims, np.float64))


@_rule("Size", attributes=())
def _size(ctx: NodeContext) -> Result:
    shape = ctx.static_shape(0)
    if shape is None:
        return None
    size = float(np.prod(shape, dtype=np.float64))
    return Box.interval(size, size)


@_rule("ArgMax", "ArgMin", attributes=("axis", "keepdims", "select_last_index"))
def _arg_extreme(ctx: NodeContext) -> Result:
    shape = ctx.shapes.get(ctx.name(0))
    if shape is None or not shape:
        return None
    dim = shape[int(ctx.attribute("axis", 0)) % len(shape)]  # type: ignore[call-overload]
    if not isinstance(dim, int) or dim <= 0:
        return None
    return Box.interval(0.0, float(dim - 1))


@_rule("CastLike", attributes=("round_mode", "saturate"))
def _cast_like(ctx: NodeContext) -> Result:
    """A Cast to the type of the second input."""
    target = ctx.output_type() or ctx.elem_types.get(ctx.name(1))
    if target is None:
        return None
    attributes = {
        attr.name: helper.get_attribute_value(attr) for attr in ctx.node.attribute
    }
    cast = helper.make_node(
        "Cast",
        [ctx.name(0)],
        list(ctx.node.output),
        to=onnx.TensorProto.DataType.Value(target.upper()),
        **attributes,
    )
    return _monotone(replace(ctx, node=cast))


@_rule("Trilu", domain="com.microsoft", attributes=("upper",))
def _contrib_trilu(ctx: NodeContext) -> Result:
    """The Trilu of onnx (opset 14)."""
    node = onnx.NodeProto()
    node.CopyFrom(ctx.node)
    node.domain = ""
    return _trilu(replace(ctx, node=node, opset=max(ctx.opset, 14)))


@_rule("Scatter", attributes=("axis",))
def _scatter(ctx: NodeContext) -> Result:
    """ScatterElements before opset 11."""
    return _scattered(ctx)


@_rule("TensorScatter", attributes=("axis", "mode"))
def _tensor_scatter(ctx: NodeContext) -> Result:
    """The past cache with rows of the update written into it."""
    cache, update = ctx.box(0), ctx.box(1)
    if cache is None or update is None:
        return None
    low, high = update.hull()
    return Box(np.minimum(cache.low, low), np.maximum(cache.high, high))


@_rule("TopK", attributes=("axis", "largest", "sorted"))
def _top_k(ctx: NodeContext) -> Result:
    """The values are order statistics, which rise with every input element:
    per element for a constant K and a known shape, else the hull of the
    input. The indices are those of the axis."""
    x = ctx.box(0)
    shape = ctx.static_shape(0)
    if x is None:
        return None
    indices = None
    if shape:
        dim = shape[int(ctx.attribute("axis", -1)) % len(shape)]  # type: ignore[call-overload]
        if dim > 0:
            indices = Box.interval(0.0, float(dim - 1))
    values = Box.interval(*x.hull())
    k, full = ctx.constant(1), ctx.full(0)
    if k is not None and shape is not None and full is not None:
        evaluator = node_evaluator(ctx)
        feeds = {ctx.name(1): k}
        low = evaluator.run(None, {ctx.name(0): full.low, **feeds})[0]
        high = evaluator.run(None, {ctx.name(0): full.high, **feeds})[0]
        values = Box(np.asarray(low, np.float64), np.asarray(high, np.float64))
    return [values, indices]


@_rule("IsInf", "IsNaN", attributes=("detect_negative", "detect_positive"))
def _is_special(ctx: NodeContext) -> Result:
    """False: a value within finite bounds is neither infinite nor NaN."""
    x = ctx.box(0)
    if x is None or not (np.isfinite(x.low).all() and np.isfinite(x.high).all()):
        return None
    zeros = np.zeros_like(x.low)
    return Box(zeros, zeros)


@_rule("EyeLike", attributes=("dtype", "k"))
def _eye_like(ctx: NodeContext) -> Result:
    """The identity of the input's shape, which a known shape fixes."""
    shape = ctx.static_shape(0)
    if shape is None:
        return Box.interval(0.0, 1.0)
    evaluator = node_evaluator(ctx)
    eye = evaluator.run(None, {ctx.name(0): np.zeros(shape, np.float32)})[0]
    return Box.point(np.asarray(eye, np.float64))


# -- bitwise ops -----------------------------------------------------------------


def _bit_length(values: np.ndarray) -> np.ndarray:
    """The bits of a two's complement value without its sign bit."""
    magnitude = np.where(values < 0, -values - 1, values)
    return np.frexp(magnitude)[1]


def _signed_limit(*boxes: Box) -> np.ndarray:
    """``2**k`` for the smallest ``k`` with every bound in ``[-2**k, 2**k)``,
    which the bitwise ops keep their results in."""
    bits = functools.reduce(
        np.maximum,
        [_bit_length(bound) for box in boxes for bound in (box.low, box.high)],
    )
    return np.ldexp(1.0, bits)


@_rule("BitwiseAnd", "BitwiseOr", "BitwiseXor", attributes=())
def _bitwise(ctx: NodeContext) -> Result:
    """Within ``[-2**k, 2**k)`` like their operands. And only clears bits:
    with a non-negative operand it is between 0 and that operand, of two
    negative ones at most the smaller. Or only sets bits: of non-negative
    operands at least the larger one, with a negative one negative. Xor of
    operands of one sign is non-negative, of opposite signs negative."""
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None:
        return None
    limit = _signed_limit(a, b)
    low, high = -limit, limit - 1
    a_positive, b_positive = a.low >= 0, b.low >= 0
    a_negative, b_negative = a.high < 0, b.high < 0
    op_type = ctx.node.op_type
    if op_type == "BitwiseAnd":
        low = np.where(a_positive | b_positive, 0.0, low)
        high = np.where(a_positive, np.minimum(high, a.high), high)
        high = np.where(b_positive, np.minimum(high, b.high), high)
        high = np.where(a_negative & b_negative, np.minimum(a.high, b.high), high)
    elif op_type == "BitwiseOr":
        low = np.where(a_positive & b_positive, np.maximum(a.low, b.low), low)
        high = np.where(a_negative | b_negative, -1.0, high)
    else:
        same_sign = (a_positive & b_positive) | (a_negative & b_negative)
        opposite_sign = (a_positive & b_negative) | (a_negative & b_positive)
        low = np.where(same_sign, 0.0, low)
        high = np.where(opposite_sign, -1.0, high)
    return Box(low, high)


@_rule("BitwiseNot", attributes=())
def _bitwise_not(ctx: NodeContext) -> Result:
    """``-x - 1`` for a signed type, ``2**n - 1 - x`` for an unsigned one."""
    x = ctx.box(0)
    elem_type = ctx.output_type()
    if x is None or elem_type is None:
        return None
    try:
        limits = np.iinfo(np.dtype(elem_type))
    except (TypeError, ValueError):
        return None
    largest = -1.0 if limits.min < 0 else float(limits.max)
    return Box(largest - x.high, largest - x.low)


@_rule("BitShift", attributes=("direction",))
def _bit_shift(ctx: NodeContext) -> Result:
    """``x * 2**s`` or ``floor(x / 2**s)``: monotone in x, and in s in the
    direction of the sign of x, so the extremes lie at the corners. A shift
    beyond the bits of the type gives no bound; a left shift that leaves
    the type wraps around, which ``_typed`` rejects."""
    x, shift = ctx.box(0), ctx.box(1)
    elem_type = ctx.output_type()
    if x is None or shift is None or elem_type is None:
        return None
    try:
        bits = np.iinfo(np.dtype(elem_type)).bits
    except (TypeError, ValueError):
        return None
    if np.any(shift.low < 0) or np.any(shift.high >= bits):
        return None
    direction = ctx.attribute("direction", b"")
    if isinstance(direction, bytes):
        direction = direction.decode()
    if direction == "LEFT":
        corners = [
            x_bound * 2.0**s
            for x_bound in (x.low, x.high)
            for s in (shift.low, shift.high)
        ]
    elif direction == "RIGHT":
        corners = [
            np.floor(x_bound / 2.0**s)
            for x_bound in (x.low, x.high)
            for s in (shift.low, shift.high)
        ]
    else:
        return None
    return Box(
        functools.reduce(np.minimum, corners), functools.reduce(np.maximum, corners)
    )
