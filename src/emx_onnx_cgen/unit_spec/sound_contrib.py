"""Interval rules for the ops of ONNX Runtime exports.

The contrib ops of ``com.microsoft`` (the fused Gelu, normalization,
embedding, rotary embedding, attention and 4-bit MatMul of transformer
exports, the fused MatMul, Conv and pooling ops of the graph
optimizations) and their onnx counterparts. The rules follow the operator documentation of
ONNX Runtime (``onnxruntime/core/graph/contrib_ops``) and of onnx; what they
cover is in ``coverage.py`` (``RUNTIME_SCHEMAS``, ``REVIEWED_VERSIONS``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import onnx
from onnx import helper

from .boxes import Box, NodeContext
from .coverage import EVERY_ATTRIBUTE
from .sound import (
    Result,
    _conv_box,
    _heads,
    _interval_matmul,
    _magnitude,
    _merge_heads,
    _monotone,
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
# output, which the rule does not handle.
@_rule(
    "GroupQueryAttention",
    domain=_MICROSOFT,
    attributes=(
        "do_rotary",
        "k_quant_type",
        "kv_cache_bit_width",
        "kv_num_heads",
        "local_window_size",
        "num_heads",
        "rotary_interleaved",
        "scale",
        "smooth_softmax",
        "softcap",
        "v_quant_type",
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
    quantization = _text(ctx.attribute("k_quant_type", b"NONE"))
    if quantization != _text(ctx.attribute("v_quant_type", b"NONE")):
        return None
    if quantization != "NONE":
        bits = int(ctx.attribute("kv_cache_bit_width", 0))  # type: ignore[call-overload]
        cache = _QuantizedCache.of(bits)
        if cache is None:
            return None
        present_key, _ = cache.present(ctx, key, 3, 12)
        present_value, values = cache.present(ctx, value, 4, 13)
        # The new rows may enter the attention before their quantization.
        output = (
            None
            if values is None or value is None
            else _union(_union(values, _hull_box(value)), _ZERO)
        )
        return [output, present_key, present_value]
    present_key = _present(ctx, key, 3)
    present_value = _present(ctx, value, 4)
    return [present_value, present_key, present_value]


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


@dataclass(frozen=True)
class _QuantizedCache:
    """The KV cache of GroupQueryAttention in ``bits``-bit integers: each
    new value is ``clamp(round(v / scale))``; a 4-bit cache packs two of
    them, plus 8, into a byte (the lower one first)."""

    bits: int

    @classmethod
    def of(cls, bits: int) -> "_QuantizedCache | None":
        return cls(bits) if bits in (4, 8) else None

    @property
    def limits(self) -> tuple[float, float]:
        largest = 2.0 ** (self.bits - 1)
        return -largest, largest - 1

    def present(
        self, ctx: NodeContext, new: Box | None, past: int, scale_index: int
    ) -> tuple[Box | None, Box | None]:
        """The bound of the present cache and of the values it stands for
        (the integers times the scale)."""
        scale = ctx.box(scale_index)
        if new is None or scale is None:
            return None, None
        low, high = self.limits
        scale_low, scale_high = scale.hull()
        # Rows beyond the past and the new ones hold 0.
        q_low = q_high = 0.0
        if scale_low > 0:
            ratio = _product(
                _hull_box(new), Box.interval(1 / scale_high, 1 / scale_low)
            )
            # floor and ceil instead of round: the kernel divides in float32.
            q_low = min(q_low, float(np.clip(np.floor(ratio.low.min()), low, high)))
            q_high = max(q_high, float(np.clip(np.ceil(ratio.high.max()), low, high)))
        else:
            q_low, q_high = low, high
        if ctx.name(past):
            past_box = ctx.box(past)
            if past_box is None:
                return None, None
            if self.bits == 8:
                past_low, past_high = past_box.hull()
                q_low = min(q_low, max(past_low, low))
                q_high = max(q_high, min(past_high, high))
            else:
                q_low, q_high = low, high
        values = _product(
            Box.interval(q_low, q_high), Box.interval(scale_low, scale_high)
        )
        if self.bits == 8:
            return Box.interval(q_low, q_high), values
        packed = Box.interval(17 * (q_low + 8), 17 * (q_high + 8))
        if ctx.name(past):
            past_box = ctx.box(past)
            assert past_box is not None
            packed = _union(packed, _hull_box(past_box))
        return _union(packed, _ZERO), values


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


# -- Attention -------------------------------------------------------------------


def attention_rows(
    ctx: NodeContext, qkv: Box, part: int, hidden: int, heads: int, *, past: int
) -> Box | None:
    """The keys (``part`` 1) or values (2) of the packed ``qkv`` as (batch,
    heads, length, size): the past (input ``past``, keys and values stacked)
    followed by the new rows."""
    columns = slice(part * hidden, (part + 1) * hidden)
    new = _heads(Box(qkv.low[..., columns], qkv.high[..., columns]), heads)
    if new is None or not ctx.name(past):
        return new
    cache = ctx.full(past)
    if cache is None or cache.low.ndim != 5 or cache.low.shape[0] != 2:
        return None
    past_low, past_high = cache.low[part - 1], cache.high[part - 1]
    if past_low.shape[:2] != new.low.shape[:2] or past_low.shape[3] != new.low.shape[3]:
        return None
    return Box(
        np.concatenate([past_low, new.low], axis=2),
        np.concatenate([past_high, new.high], axis=2),
    )


def attention_output(
    ctx: NodeContext, values: Box | None, *, masks: tuple[int, ...]
) -> Box | None:
    """The weights are a convex combination: within the values of the batch,
    head and column over all keys, and 0 where a mask (an input in
    ``masks``) can drop every key of a row."""
    shape = ctx.static_shape(0)
    if values is None or shape is None:
        return None
    low = values.low.min(axis=2, keepdims=True)
    high = values.high.max(axis=2, keepdims=True)
    if any(ctx.name(index) for index in masks):
        low, high = np.minimum(low, 0.0), np.maximum(high, 0.0)
    batch, heads, _, size = values.low.shape
    rows = (batch, heads, shape[1], size)
    low, high = np.broadcast_to(low, rows), np.broadcast_to(high, rows)
    return Box(_merge_heads(low), _merge_heads(high))


# do_rotary and rotary_embedding_dim rotate the queries and keys, which the
# present key then does not bound; scale, unidirectional and
# mask_filter_value change the weights only. qkv_hidden_sizes (Q, K and V of
# other sizes) is not handled.
@_rule(
    "Attention",
    domain=_MICROSOFT,
    attributes=(
        "do_rotary",
        "mask_filter_value",
        "num_heads",
        "past_present_share_buffer",
        "rotary_embedding_dim",
        "scale",
        "unidirectional",
    ),
)
def _contrib_attention(ctx: NodeContext) -> Result:
    """Q, K and V are ``input @ weights + bias``; the output lies within the
    values over the past and the new keys (and 0 with mask_index or
    attention_bias), the present is the past key and value followed by the
    new rows."""
    heads = int(ctx.attribute("num_heads", 0))  # type: ignore[call-overload]
    x, weights = ctx.full(0), ctx.full(1)
    bias = ctx.full(2) if ctx.name(2) else None
    if heads <= 0 or x is None or weights is None or (ctx.name(2) and bias is None):
        return None
    if x.low.ndim != 3 or weights.low.ndim != 2 or weights.low.shape[1] % 3:
        return None
    qkv = _interval_matmul(x, weights)
    if bias is not None:
        qkv = Box(qkv.low + bias.low, qkv.high + bias.high)
    hidden = qkv.low.shape[2] // 3
    keys = attention_rows(ctx, qkv, 1, hidden, heads, past=4)
    values = attention_rows(ctx, qkv, 2, hidden, heads, past=4)
    output = attention_output(ctx, values, masks=(3, 5))
    if keys is None or values is None:
        return [output, None]
    if ctx.attribute("past_present_share_buffer", 0) or ctx.attribute("do_rotary", 0):
        return [output, None]
    present = Box(np.stack([keys.low, values.low]), np.stack([keys.high, values.high]))
    return [output, present]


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


# -- fused and other contrib ops -------------------------------------------------


@_rule("ExpandDims", domain=_MICROSOFT, attributes=())
def _expand_dims(ctx: NodeContext) -> Result:
    """Unsqueeze at the constant axis; the hull of the input otherwise."""
    x, axis = ctx.full(0), ctx.constant(1)
    if x is None:
        return None
    if axis is None or axis.size != 1 or ctx.static_shape(0) is None:
        return Box.interval(*x.hull())
    rank = x.low.ndim + 1
    position = int(axis.reshape(-1)[0])
    if not -rank <= position < rank:
        return None
    position %= rank
    return Box(np.expand_dims(x.low, position), np.expand_dims(x.high, position))


@_rule("MatMulInteger16", domain=_MICROSOFT, attributes=())
def _matmul_integer16(ctx: NodeContext) -> Result:
    a, b = ctx.full(0), ctx.full(1)
    if a is None or b is None or a.low.ndim == 0 or b.low.ndim == 0:
        return None
    return _interval_matmul(a, b)


@_rule(
    "FusedMatMul",
    domain=_MICROSOFT,
    attributes=("alpha", "transA", "transB", "transBatchA", "transBatchB"),
)
def _fused_matmul(ctx: NodeContext) -> Result:
    """``alpha * op(A) @ op(B)``: transBatch moves the first axis in front
    of the last one, trans then swaps the last two."""
    factors = []
    for index, suffix in ((0, "A"), (1, "B")):
        box = ctx.full(index)
        if box is None or box.low.ndim == 0:
            return None
        rank = box.low.ndim
        if ctx.attribute(f"transBatch{suffix}", 0):
            if rank < 3:
                return None
            order = [*range(1, rank - 1), 0, rank - 1]
            box = Box(np.transpose(box.low, order), np.transpose(box.high, order))
        # A vector has no axes to swap.
        if ctx.attribute(f"trans{suffix}", 0) and rank >= 2:
            box = Box(np.swapaxes(box.low, -1, -2), np.swapaxes(box.high, -1, -2))
        factors.append(box)
    alpha = float(ctx.attribute("alpha", 1.0))  # type: ignore[arg-type]
    return _product(_interval_matmul(*factors), Box.interval(alpha, alpha))


def _leaky_relu(values: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(values >= 0, values, alpha * values)


# Per activation of FusedConv: its function of the values and the
# activation_params (or their defaults in ONNX Runtime), increasing where
# the check of the parameters holds.
_FUSED_ACTIVATIONS: dict[str, tuple[tuple[float, ...], Callable]] = {
    "Relu": ((), lambda v, p: np.maximum(v, 0.0)),
    "Tanh": ((), lambda v, p: np.tanh(v)),
    "Sigmoid": ((), lambda v, p: 1.0 / (1.0 + np.exp(-v))),
    "LeakyRelu": ((0.01,), lambda v, p: _leaky_relu(v, p[0])),
    "HardSigmoid": ((0.2, 0.5), lambda v, p: np.clip(p[0] * v + p[1], 0.0, 1.0)),
    "Clip": ((), lambda v, p: np.clip(v, p[0], p[1])),
}
_FUSED_PARAMETERS = {"LeakyRelu": 1, "HardSigmoid": 2, "Clip": 2}


@_rule("FusedConv", domain=_MICROSOFT, attributes=EVERY_ATTRIBUTE)  # as a Conv
def _fused_conv(ctx: NodeContext) -> Result:
    """``activation(Conv(X, W, B) + Z)`` with constant weights; the
    activations are increasing (LeakyRelu and HardSigmoid for a slope that
    is not negative)."""
    activation = ctx.attribute("activation", b"")
    if isinstance(activation, bytes):
        activation = activation.decode()
    entry = _FUSED_ACTIVATIONS.get(activation)  # type: ignore[arg-type]
    if entry is None:
        return None
    defaults, function = entry
    params = tuple(ctx.attribute("activation_params", ()) or ()) or defaults  # type: ignore[arg-type]
    if len(params) != _FUSED_PARAMETERS.get(activation, 0):  # type: ignore[arg-type]
        return None
    if activation in ("LeakyRelu", "HardSigmoid") and params[0] < 0:
        return None
    x, weights = ctx.full(0), ctx.constant(1)
    bias = ctx.constant(2) if ctx.name(2) else None
    if x is None or weights is None or (ctx.name(2) and bias is None):
        return None
    conv_node = onnx.NodeProto()
    conv_node.CopyFrom(ctx.node)
    conv_node.domain = ""
    kept = [a for a in conv_node.attribute if a.name not in _ACTIVATION_ATTRIBUTES]
    del conv_node.attribute[:]
    conv_node.attribute.extend(kept)
    total = _conv_box(replace(ctx, node=conv_node), x, weights, bias)
    if total is None:
        return None
    if ctx.name(3):
        z = ctx.box(3)
        if z is None:
            return None
        total = Box(total.low + z.low, total.high + z.high)
    return Box(function(total.low, params), function(total.high, params))


_ACTIVATION_ATTRIBUTES = ("activation", "activation_params")


@_rule("MaxpoolWithMask", domain=_MICROSOFT, attributes=EVERY_ATTRIBUTE)  # MaxPool
def _maxpool_with_mask(ctx: NodeContext) -> Result:
    """MaxPool where no mask element can be 0 (a window without an element
    gives the lowest value of the type), else no bound."""
    mask = ctx.box(1)
    if mask is None or not np.all((mask.low > 0) | (mask.high < 0)):
        return None
    pool = helper.make_node(
        "MaxPool", [ctx.name(0)], list(ctx.node.output), name=ctx.node.name
    )
    pool.attribute.extend(ctx.node.attribute)
    try:
        exact = _monotone(replace(ctx, node=pool))
    except Exception:  # noqa: BLE001 - the evaluation failed: the hull below
        exact = None
    if exact:
        return exact
    x = ctx.box(0)
    return None if x is None else Box.interval(*x.hull())


@_rule("NhwcMaxPool", domain=_MICROSOFT, attributes=EVERY_ATTRIBUTE)  # values only
def _nhwc_max_pool(ctx: NodeContext) -> Result:
    """Elements of the input."""
    x = ctx.box(0)
    return None if x is None else Box.interval(*x.hull())


# -- EmbedLayerNormalization ------------------------------------------------------


# mask_index_type only types the mask index for shape inference.
@_rule(
    "EmbedLayerNormalization",
    domain=_MICROSOFT,
    attributes=("epsilon", "mask_index_type"),
)
def _embed_layer_normalization(ctx: NodeContext) -> Result:
    """LayerNormalization of the sum of the word, position and segment
    embeddings; mask_index counts the elements of the mask that are
    1 (``mask_count``), the embedding sum is the sum."""
    embedding = embedding_sum(
        ctx,
        word=ctx.full(2),
        position=ctx.full(3),
        segment=ctx.full(4) if ctx.name(4) else None,
        position_ids=8,
    )
    gamma = ctx.box(5)
    beta = ctx.box(6) if ctx.name(6) else None
    if embedding is None or gamma is None or (ctx.name(6) and beta is None):
        return None
    epsilon = float(ctx.attribute("epsilon", 1e-12))  # type: ignore[arg-type]
    normalized = layer_normalized(embedding, -1, epsilon, gamma, beta)
    output = None if normalized is None else normalized[0]
    return [output, mask_count(ctx, 7), embedding]


def embedding_sum(
    ctx: NodeContext,
    *,
    word: Box | None,
    position: Box | None,
    segment: Box | None,
    position_ids: int | None,
) -> Box | None:
    """The sum of the rows of the word table (ids in input 0), of the
    position table (ids in input ``position_ids`` or the positions 0, 1,
    ...) and of the segment table (ids in input 1) as (batch, sequence,
    hidden)."""
    shape = ctx.static_shape(0)
    if shape is None or len(shape) != 2 or word is None or position is None:
        return None
    total = _rows(ctx, word, 0, shape)
    if position_ids is not None and ctx.name(position_ids):
        positions = _rows(ctx, position, position_ids, shape)
    elif position.low.ndim == 2 and position.low.shape[0] >= shape[1]:
        positions = Box(position.low[None, : shape[1]], position.high[None, : shape[1]])
    else:
        positions = None
    parts = [positions]
    if segment is not None:
        parts.append(_rows(ctx, segment, 1, shape) if ctx.name(1) else None)
    for part in parts:
        if total is None or part is None:
            return None
        total = Box(total.low + part.low, total.high + part.high)
    return total


def _rows(ctx: NodeContext, table: Box, ids: int, shape: tuple[int, ...]) -> Box | None:
    """The rows of ``table`` at the ids of input ``ids`` broadcast to
    (batch, sequence, hidden): exact for constant ids, else the hull over
    the rows between the bounds of the ids."""
    if table.low.ndim != 2:
        return None
    count = table.low.shape[0]
    constant = ctx.constant(ids)
    if constant is not None:
        index = np.asarray(constant, np.int64)
        if index.size == 0 or index.min() < 0 or index.max() >= count:
            return None
        return Box(table.low[index], table.high[index])
    box = ctx.box(ids)
    if box is None:
        return None
    low, high = box.hull()
    first, last = max(math.ceil(low), 0), min(math.floor(high), count - 1)
    if first > last:
        return None
    rows = slice(first, last + 1)
    hidden = (shape[0], shape[1], table.low.shape[1])
    return Box(
        np.broadcast_to(table.low[rows].min(axis=0), hidden),
        np.broadcast_to(table.high[rows].max(axis=0), hidden),
    )


def mask_count(ctx: NodeContext, mask: int) -> Box | None:
    """Per batch, the number of elements of the mask that are 1 (ONNX
    Runtime ignores other values; 0 without a mask)."""
    shape = ctx.static_shape(0)
    if shape is None or len(shape) != 2:
        return None
    if not ctx.name(mask):
        zeros = np.zeros(shape[0])
        return Box(zeros, zeros)
    box = ctx.full(mask)
    if box is None or box.low.shape != tuple(shape):
        return None
    certain = (box.low == 1) & (box.high == 1)
    possible = (box.low <= 1) & (box.high >= 1)
    return Box(
        certain.sum(axis=-1, dtype=np.float64), possible.sum(axis=-1, dtype=np.float64)
    )
