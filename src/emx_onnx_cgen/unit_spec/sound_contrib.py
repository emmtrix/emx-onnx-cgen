"""Interval rules for the ops of ONNX Runtime exports.

The contrib ops of ``com.microsoft`` (the fused Gelu, normalization,
rotary embedding, attention and 4-bit MatMul of transformer exports) and
their onnx counterparts. The rules follow the operator documentation of
ONNX Runtime (``onnxruntime/core/graph/contrib_ops``) and of onnx; what they
cover is in ``coverage.py`` (``RUNTIME_SCHEMAS``, ``REVIEWED_VERSIONS``).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .boxes import Box, NodeContext
from .sound import (
    Result,
    _heads,
    _interval_matmul,
    _magnitude,
    _merge_heads,
    _product,
    _rule,
    _square,
    layer_normalized,
)
from .sound_activations import Valley

_MICROSOFT = "com.microsoft"

# -- Gelu ------------------------------------------------------------------------

_erf = np.vectorize(math.erf, otypes=[np.float64])


def _erf_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _tanh_gelu(linear: float, cubic: float) -> Callable[[np.ndarray], np.ndarray]:
    """0.5 x (1 + tanh(linear x + cubic x**3))."""
    return lambda x: 0.5 * x * (1.0 + np.tanh(linear * x + cubic * x**3))


_GELU = Valley(_erf_gelu)
_GELU_TANH = Valley(
    _tanh_gelu(math.sqrt(2.0 / math.pi), 0.044715 * math.sqrt(2.0 / math.pi))
)
# The constants of the FastGelu documentation, sqrt(2 / pi) and
# 0.044715 sqrt(2 / pi) rounded.
_FAST_GELU = Valley(_tanh_gelu(0.797885, 0.035677))


@_rule("Gelu", attributes=("approximate",))
def _gelu(ctx: NodeContext) -> Result:
    x = ctx.box(0)
    approximate = ctx.attribute("approximate", b"none")
    valley = {b"none": _GELU, b"tanh": _GELU_TANH}.get(approximate)  # type: ignore[call-overload]
    return None if x is None or valley is None else valley.box(x)


@_rule("FastGelu", domain=_MICROSOFT, attributes=())
def _fast_gelu(ctx: NodeContext) -> Result:
    """Gelu (tanh approximation) of X + bias."""
    x = _sum(ctx, (0, 1))
    return None if x is None else _FAST_GELU.box(x)


@_rule("BiasGelu", domain=_MICROSOFT, attributes=())
def _bias_gelu(ctx: NodeContext) -> Result:
    """Gelu of A + B."""
    x = _sum(ctx, (0, 1))
    return None if x is None else _GELU.box(x)


def _sum(ctx: NodeContext, indices: tuple[int, ...]) -> Box | None:
    """The sum of the inputs at ``indices`` that the node has, broadcast."""
    total: Box | None = None
    for index in indices:
        if not ctx.name(index):
            continue
        box = ctx.full(index)
        if box is None:
            return None
        total = (
            box if total is None else Box(total.low + box.low, total.high + box.high)
        )
    return total


# -- normalization ---------------------------------------------------------------


@_rule("SkipLayerNormalization", domain=_MICROSOFT, attributes=("epsilon",))
def _skip_layer_normalization(ctx: NodeContext) -> Result:
    """LayerNormalization over the last axis of input + skip + bias, with
    gamma and beta; the fourth output is the sum."""
    total = _sum(ctx, (0, 1, 4))
    gamma = ctx.box(2)
    beta = ctx.box(3) if ctx.name(3) else None
    if total is None:
        return None
    epsilon = float(ctx.attribute("epsilon", 1e-12))  # type: ignore[arg-type]
    if gamma is None or (ctx.name(3) and beta is None):
        return [None, None, None, total]
    normalized = layer_normalized(total, -1, epsilon, gamma, beta)
    return [None, None, None, total] if normalized is None else [*normalized, total]


@_rule("SkipSimplifiedLayerNormalization", domain=_MICROSOFT, attributes=("epsilon",))
def _skip_simplified_layer_normalization(ctx: NodeContext) -> Result:
    """RMSNormalization over the last axis of input + skip + bias, with
    gamma; output 1 (mean) is not computed, output 3 is the sum."""
    total = _sum(ctx, (0, 1, 3))
    gamma = ctx.box(2)
    if total is None:
        return None
    epsilon = float(ctx.attribute("epsilon", 1e-12))  # type: ignore[arg-type]
    normalized = None if gamma is None else _rms_normalized(total, -1, epsilon, gamma)
    if normalized is None:
        return [None, None, None, total]
    y, inverse = normalized
    return [y, None, inverse, total]


# stash_type: the precision of the computation, the rule is exact.
@_rule("RMSNormalization", attributes=("axis", "epsilon", "stash_type"))
def _rms_normalization(ctx: NodeContext) -> Result:
    normalized = _rms_rule(ctx)
    return None if normalized is None else normalized[0]


@_rule("SimplifiedLayerNormalization", attributes=("axis", "epsilon", "stash_type"))
def _simplified_layer_normalization(ctx: NodeContext) -> Result:
    """ONNX Runtime's RMSNormalization, with the inverse root mean square as
    a second output."""
    return _rms_rule(ctx)


def _rms_rule(ctx: NodeContext) -> list[Box] | None:
    x, scale = ctx.full(0), ctx.box(1)
    if x is None or scale is None:
        return None
    axis = int(ctx.attribute("axis", -1))  # type: ignore[arg-type]
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    return _rms_normalized(x, axis, epsilon, scale)


def _rms_normalized(x: Box, axis: int, epsilon: float, scale: Box) -> list[Box] | None:
    """``x / sqrt(mean(x**2) + epsilon) * scale`` over the axes from
    ``axis`` on, and ``1 / sqrt(mean(x**2) + epsilon)``.

    Per element, the mean of the squares is at least ``(x_i**2 + s) / n``
    with ``s`` the smallest squares of the other elements; the normalized
    value ``d / sqrt((d**2 + s) / n + epsilon)`` rises with ``d = |x_i|``
    (to at most sqrt(n)) and has the sign of x_i."""
    rank = x.low.ndim
    if rank == 0 or not -rank <= axis < rank:
        return None
    axis %= rank
    shape = x.low.shape
    count = int(np.prod(shape[axis:]))
    if count == 0:
        return None
    rows = (int(np.prod(shape[:axis])), count)
    squares = _square(x)
    least = squares.low.reshape(rows)
    others = least.sum(axis=1, keepdims=True) - least

    def normalized(distance: np.ndarray) -> np.ndarray:
        distance = distance.reshape(rows)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = distance / np.sqrt((distance**2 + others) / count + epsilon)
        value = np.where(distance > 0, np.minimum(value, np.sqrt(count)), 0.0)
        return value.reshape(shape)

    y = _product(
        Box(-normalized(np.maximum(-x.low, 0.0)), normalized(np.maximum(x.high, 0.0))),
        scale,
    )
    stats_shape = shape[:axis] + (1,) * (rank - axis)
    mean_low = squares.low.reshape(rows).mean(axis=1).reshape(stats_shape)
    mean_high = squares.high.reshape(rows).mean(axis=1).reshape(stats_shape)
    with np.errstate(divide="ignore"):
        inverse = Box(
            1.0 / np.sqrt(mean_high + epsilon), 1.0 / np.sqrt(mean_low + epsilon)
        )
    return [y, inverse]


# -- rotary embedding and attention ----------------------------------------------


@_rule(
    "RotaryEmbedding", attributes=("interleaved", "num_heads", "rotary_embedding_dim")
)
def _rotary_embedding(ctx: NodeContext) -> Result:
    """Inputs X, cos_cache, sin_cache, position_ids."""
    return _rotated(ctx.box(0), ctx.box(1), ctx.box(2))


# The attributes choose the layout of the input and which elements rotate,
# which the bound does not depend on.
@_rule(
    "RotaryEmbedding",
    domain=_MICROSOFT,
    attributes=(
        "interleaved",
        "is_packed_batching",
        "num_heads",
        "rotary_embedding_dim",
    ),
)
def _contrib_rotary_embedding(ctx: NodeContext) -> Result:
    """Inputs input, position_ids, cos_cache, sin_cache."""
    return _rotated(ctx.box(0), ctx.box(2), ctx.box(3))


def _rotated(x: Box | None, cos: Box | None, sin: Box | None) -> Box | None:
    """One bound for every element: an element is either an input element
    or ``x1 cos - x2 sin`` / ``x1 sin + x2 cos`` of two of them, with cos and
    sin from the caches."""
    if x is None or cos is None or sin is None:
        return None
    values, cosines, sines = (_hull_box(box) for box in (x, cos, sin))
    with_cos = _product(values, cosines)
    with_sin = _magnitude_box(_product(values, sines))
    rotated = Box(with_cos.low + with_sin.low, with_cos.high + with_sin.high)
    return _union(values, rotated)


# scale, softcap and smooth_softmax change the weights only; local_window_size
# the keys a query attends to; the heads the layout. qk_output adds an
# output and the quantization of the KV cache (k_quant_type, v_quant_type,
# kv_cache_bit_width) changes the cache values, which the rule does not
# handle.
@_rule(
    "GroupQueryAttention",
    domain=_MICROSOFT,
    attributes=(
        "do_rotary",
        "kv_num_heads",
        "local_window_size",
        "num_heads",
        "rotary_interleaved",
        "scale",
        "smooth_softmax",
        "softcap",
    ),
)
def _group_query_attention(ctx: NodeContext) -> Result:
    """One bound per output. The output is a convex combination of the
    values over the past and the new keys, or less with smooth_softmax or a
    head sink (the weights add up to less than 1): within their hull and 0.
    The present key and value hold the past and the new rows (the key
    rotated with do_rotary), and 0 in the rows beyond them (e.g. a present
    as long as a past buffer that is longer than its valid rows)."""
    query = ctx.box(0)
    # Without key and value, the query is packed with them.
    key = ctx.box(1) if ctx.name(1) else query
    value = ctx.box(2) if ctx.name(2) else query
    if key is not None and ctx.attribute("do_rotary", 0):
        key = _rotated(key, ctx.box(7), ctx.box(8))
    present_key = _present(ctx, key, 3)
    present_value = _present(ctx, value, 4)
    return [present_value, present_key, present_value]


_ZERO = Box.interval(0.0, 0.0)


def _present(ctx: NodeContext, new: Box | None, past_index: int) -> Box | None:
    if new is None:
        return None
    present = _union(_hull_box(new), _ZERO)
    if not ctx.name(past_index):
        return present
    past = ctx.box(past_index)
    return None if past is None else _union(present, _hull_box(past))


def _hull_box(box: Box) -> Box:
    return Box.interval(*box.hull())


def _union(a: Box, b: Box) -> Box:
    return Box(np.minimum(a.low, b.low), np.maximum(a.high, b.high))


def _magnitude_box(box: Box) -> Box:
    """The bound of both ``v`` and ``-v`` for ``v`` within the box."""
    largest = _magnitude(box).high
    return Box(-largest, largest)


# -- MultiHeadAttention ----------------------------------------------------------

# Inputs that can mask every key of a query row: key_padding_mask and
# attention_bias (an additive -inf).
_MULTI_HEAD_MASKS = (4, 5)


# scale changes the weights only, unidirectional and mask_filter_value the
# keys a query attends to.
@_rule(
    "MultiHeadAttention",
    domain=_MICROSOFT,
    attributes=("mask_filter_value", "num_heads", "scale", "unidirectional"),
)
def _multi_head_attention(ctx: NodeContext) -> Result:
    """The weights are a convex combination: each output element lies within
    the values of its batch and column over the past and the new keys (over
    all batches with cache_indirection, which takes past rows from other
    beams), and 0 where a mask can drop every key of a row. The present key
    and value are the past followed by the new rows."""
    heads = int(ctx.attribute("num_heads", 0))  # type: ignore[call-overload]
    q_shape = ctx.static_shape(0)
    if heads <= 0 or q_shape is None or len(q_shape) != 3:
        return None
    hidden = q_shape[2]
    keys = _multi_head_cache(ctx, 1, heads, hidden)
    values = _multi_head_cache(ctx, 2, heads, hidden)
    if ctx.name(8):
        # Buffer sharing: the present holds rows beyond the valid ones.
        return [_multi_head_output(ctx, values, q_shape[1]), None, None]
    return [_multi_head_output(ctx, values, q_shape[1]), keys, values]


def _multi_head_output(ctx: NodeContext, values: Box | None, length: int) -> Box | None:
    if values is None:
        return None
    axes = (0, 2) if ctx.name(9) else (2,)
    low = values.low.min(axis=axes, keepdims=True)
    high = values.high.max(axis=axes, keepdims=True)
    if any(ctx.name(index) for index in _MULTI_HEAD_MASKS):
        low, high = np.minimum(low, 0.0), np.maximum(high, 0.0)
    batch, heads, _, size = values.low.shape
    shape = (batch, heads, length, size)
    low, high = np.broadcast_to(low, shape), np.broadcast_to(high, shape)
    return Box(_merge_heads(low), _merge_heads(high))


def _multi_head_cache(
    ctx: NodeContext, part: int, heads: int, hidden: int
) -> Box | None:
    """The keys (``part`` 1) or values (2) as (batch, heads, length, size):
    the past (input ``part + 5``) followed by the new rows (input ``part``)
    with their part of the bias. Packed inputs are not covered."""
    new = _multi_head_new_rows(ctx, part, heads)
    if new is None:
        return None
    if ctx.name(3):
        bias = ctx.full(3)
        if bias is None or bias.low.ndim != 1:
            return None
        start = part * hidden
        bias_low, bias_high = bias.low[start:], bias.high[start:]
        if part == 1:
            bias_low, bias_high = bias_low[:hidden], bias_high[:hidden]
        size = new.low.shape[3]
        if bias_low.size != heads * size:
            return None
        bias_low = bias_low.reshape(1, heads, 1, size)
        bias_high = bias_high.reshape(1, heads, 1, size)
        shape = ctx.static_shape(part) if ctx.name(part) else None
        if shape is None or len(shape) != 3:
            # Given per head: the bias may not be added.
            bias_low = np.minimum(bias_low, 0.0)
            bias_high = np.maximum(bias_high, 0.0)
        new = Box(new.low + bias_low, new.high + bias_high)
    if not ctx.name(part + 5):
        return new
    past = ctx.full(part + 5)
    if past is None or past.low.ndim != 4 or past.low.shape[3] != new.low.shape[3]:
        return None
    return Box(
        np.concatenate([past.low, new.low], axis=2),
        np.concatenate([past.high, new.high], axis=2),
    )


def _multi_head_new_rows(ctx: NodeContext, part: int, heads: int) -> Box | None:
    box = ctx.full(part) if ctx.name(part) else None
    if box is None:
        return None
    if box.low.ndim == 3:
        return _heads(box, heads)
    return box if box.low.ndim == 4 else None


# -- MatMulNBits -----------------------------------------------------------------

_PACKED_BITS = (2, 4, 8)


# accuracy_level allows the runtime to compute with a lower precision of A
# (e.g. int8); the specified value is the product.
@_rule(
    "MatMulNBits",
    domain=_MICROSOFT,
    attributes=("K", "N", "accuracy_level", "bits", "block_size"),
)
def _matmul_nbits(ctx: NodeContext) -> Result:
    """A times the dequantized weights (transposed), plus bias."""
    a = ctx.full(0)
    weights = _nbits_weights(ctx)
    if a is None or a.low.ndim == 0 or weights is None:
        return None
    if a.low.shape[-1] != weights.shape[1]:
        return None
    y = _interval_matmul(a, Box.point(weights.T))
    if ctx.name(5):
        bias = ctx.box(5)
        if bias is None:
            return None
        y = Box(y.low + bias.low, y.high + bias.high)
    return y


def _nbits_weights(ctx: NodeContext) -> np.ndarray | None:
    """The weights (N, K): ``(q - zero_point) * scale`` with the scale and
    zero point of the block of each k (``k // block_size``, or ``g_idx[k]``),
    the zero point ``2**(bits - 1)`` by default."""
    k, n = int(ctx.attribute("K", 0)), int(ctx.attribute("N", 0))  # type: ignore[call-overload]
    bits = int(ctx.attribute("bits", 4))  # type: ignore[call-overload]
    block_size = int(ctx.attribute("block_size", 0))  # type: ignore[call-overload]
    packed, scales = ctx.constant(1), ctx.constant(2)
    if (
        packed is None
        or scales is None
        or bits not in _PACKED_BITS
        or k <= 0
        or n <= 0
        or block_size <= 0
    ):
        return None
    blocks = -(-k // block_size)
    if packed.size * 8 != n * blocks * block_size * bits or scales.size != n * blocks:
        return None
    group = np.arange(k) // block_size
    if ctx.name(4):
        indices = ctx.constant(4)
        if indices is None or indices.size < k:
            return None
        group = indices.reshape(-1)[:k].astype(np.int64)
        if np.any((group < 0) | (group >= blocks)):
            return None
    quantized = _unpacked(packed.reshape(n, -1), bits)[:, :k].astype(np.float64)
    zero_point: np.ndarray | float = float(2 ** (bits - 1))
    if ctx.name(3):
        zero_points = ctx.constant(3)
        if zero_points is None:
            return None
        if zero_points.dtype == np.uint8:
            zero_point = _unpacked(zero_points.reshape(n, -1), bits)[:, :blocks]
        else:
            zero_point = zero_points.reshape(n, blocks)
        zero_point = np.asarray(zero_point, np.float64)[:, group]
    scale = scales.astype(np.float64).reshape(n, blocks)[:, group]
    return (quantized - zero_point) * scale


def _unpacked(packed: np.ndarray, bits: int) -> np.ndarray:
    """The ``bits``-bit values of each row of bytes, the low bits of a byte
    first."""
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    values = (packed.astype(np.uint8)[..., None] >> shifts) & ((1 << bits) - 1)
    return values.reshape(packed.shape[0], -1)
