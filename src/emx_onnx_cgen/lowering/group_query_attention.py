"""Lowering of com.microsoft.GroupQueryAttention.

The semantics follow ONNX Runtime's CPU kernel (checked against ORT 1.27):
for batch entry ``b`` with ``total = seqlens_k[b] + 1`` and ``S`` new tokens,
the past tokens are ``past[:total - S]`` (all ``total`` rows without new
tokens), present holds them followed by the new tokens and zeros, and query
``i`` sits at position ``total - S_q + i``. Past and present may share their
length (ORT's shared buffer) or not (present = past + new tokens); both are
the same computation.
"""

from __future__ import annotations

import math

from shared.scalar_types import ScalarType

import sympy

from ..dim_params import parse_dim_param
from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.model import Graph, Node
from ..ir.ops import GroupQueryAttentionOp, GroupQueryAttentionParams
from .common import node_dtype as _node_dtype
from .common import optional_name as _optional_name
from .common import value_dtype as _value_dtype
from .common import value_shape as _value_shape
from .registry import MICROSOFT_DOMAIN, register_lowering

_SUPPORTED_ATTRS = frozenset(
    {
        "num_heads",
        "kv_num_heads",
        "scale",
        "local_window_size",
        "do_rotary",
        "rotary_interleaved",
        "smooth_softmax",
        "softcap",
        "qk_output",
        "k_quant_type",
        "v_quant_type",
        "kv_cache_bit_width",
    }
)
_QUANT_TYPES = ("NONE", "PER_TENSOR", "PER_CHANNEL")


def _quant_type(node: Node, name: str) -> str:
    value = node.attrs.get(name, "NONE")
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    quant_type = str(value).upper()
    if quant_type not in _QUANT_TYPES:
        raise UnsupportedOpError(
            f"GroupQueryAttention {name}={quant_type} is not supported "
            f"(expected one of {', '.join(_QUANT_TYPES)})"
        )
    return quant_type


def _seq_dim_param(graph: Graph, name: str) -> str | None:
    try:
        value = graph.find_value(name)
    except KeyError:
        return None
    dim_params = getattr(value.type, "dim_params", ())
    return dim_params[2] if len(dim_params) > 2 else None


def _axis(graph: Graph, name: str, node: Node, axis: int) -> int | str | None:
    """The static length or the dim name of ``name``'s ``axis``."""

    dim = _value_shape(graph, name, node)[axis]
    if dim >= 0:
        return dim
    try:
        value = graph.find_value(name)
    except KeyError:
        return None
    dim_params = getattr(value.type, "dim_params", ())
    return dim_params[axis] if len(dim_params) > axis else None


def _seq_axis(graph: Graph, name: str, node: Node) -> int | str | None:
    """The static length or the dim name of a cache's sequence axis."""

    return _axis(graph, name, node, 2)


def _cache_seq_len(graph: Graph, node: Node, key_name: str, value_name: str) -> int:
    """Sequence length of a key/value cache pair; -1 for a (named) runtime dim."""

    key_axis = _seq_axis(graph, key_name, node)
    if key_axis is None:
        raise UnsupportedOpError(
            f"GroupQueryAttention {key_name} needs a static or named sequence "
            "axis; name the dimension or export with static shapes"
        )
    # The kernel bounds key and value by the key's length.
    if _seq_axis(graph, value_name, node) != key_axis:
        raise ShapeInferenceError(
            f"GroupQueryAttention {key_name} and {value_name} must have the same "
            "sequence axis"
        )
    return key_axis if isinstance(key_axis, int) else -1


def _check_cache_shape(
    graph: Graph,
    node: Node,
    name: str,
    batch: int,
    kv_num_heads: int,
    cache_head: int,
) -> None:
    shape = _value_shape(graph, name, node)
    if len(shape) != 4:
        raise ShapeInferenceError(f"GroupQueryAttention {name} must be 4D")
    if shape[0] != batch or shape[1] != kv_num_heads:
        raise ShapeInferenceError(
            f"GroupQueryAttention {name} shape {shape} must be "
            f"[{batch}, {kv_num_heads}, seq, {cache_head}]"
        )
    if shape[3] != cache_head:
        raise ShapeInferenceError(
            f"GroupQueryAttention {name} head size {shape[3]} must be {cache_head}"
        )


def _resolve_heads(node: Node) -> tuple[int, int]:
    num_heads = node.attrs.get("num_heads")
    kv_num_heads = node.attrs.get("kv_num_heads")
    if num_heads is None or kv_num_heads is None:
        raise UnsupportedOpError(
            "GroupQueryAttention requires num_heads and kv_num_heads"
        )
    num_heads, kv_num_heads = int(num_heads), int(kv_num_heads)
    if num_heads <= 0 or kv_num_heads <= 0:
        raise ShapeInferenceError(
            "GroupQueryAttention num_heads and kv_num_heads must be > 0"
        )
    if num_heads % kv_num_heads != 0:
        raise ShapeInferenceError(
            "GroupQueryAttention requires num_heads to be a multiple of kv_num_heads"
        )
    return num_heads, kv_num_heads


def _check_unsupported(node: Node) -> None:
    unknown = sorted(set(node.attrs) - _SUPPORTED_ATTRS)
    if unknown:
        raise UnsupportedOpError(
            f"GroupQueryAttention attributes {', '.join(unknown)} are not supported"
        )
    if int(node.attrs.get("qk_output", 0)) != 0:
        raise UnsupportedOpError("GroupQueryAttention qk_output is not supported")
    if _optional_name(node.inputs, 11) is not None:
        raise UnsupportedOpError(
            "GroupQueryAttention input 11 (head_sink) is not supported"
        )
    if len(node.inputs) < 7 or len(node.outputs) < 3:
        raise UnsupportedOpError(
            "GroupQueryAttention needs inputs query..total_sequence_length and "
            "the outputs output, present_key and present_value"
        )
    if _optional_name(node.inputs, 1) is None or _optional_name(node.inputs, 2) is None:
        raise UnsupportedOpError(
            "GroupQueryAttention with packed QKV (no key/value input) is not supported"
        )


def _resolve_quantization(
    graph: Graph, node: Node, dtype: ScalarType, head_size: int, kv_num_heads: int
) -> tuple[int, ScalarType, int, int, int]:
    """(bits, cache dtype, cache head size, k_scale size, v_scale size)."""

    k_type = _quant_type(node, "k_quant_type")
    v_type = _quant_type(node, "v_quant_type")
    if k_type != v_type:
        raise UnsupportedOpError(
            "GroupQueryAttention requires matching k/v quantization types"
        )
    present_key = node.outputs[1]
    cache_dtype = _value_dtype(graph, present_key, node)
    k_scale = _optional_name(node.inputs, 12)
    v_scale = _optional_name(node.inputs, 13)
    if k_type == "NONE":
        if k_scale is not None or v_scale is not None:
            raise UnsupportedOpError(
                "GroupQueryAttention k_scale/v_scale require a quantized cache"
            )
        if cache_dtype != dtype:
            raise ShapeInferenceError(
                "GroupQueryAttention present cache dtype must match the query dtype"
            )
        return 0, cache_dtype, head_size, 0, 0
    bits = int(node.attrs.get("kv_cache_bit_width", 8))
    expected = {8: ScalarType.I8, 4: ScalarType.U8}.get(bits)
    if expected is None:
        raise UnsupportedOpError(
            f"GroupQueryAttention kv_cache_bit_width={bits} is not supported (8 or 4)"
        )
    if cache_dtype != expected:
        raise UnsupportedOpError(
            f"GroupQueryAttention with a {bits}-bit cache needs a "
            f"{expected.onnx_name} cache, got {cache_dtype.onnx_name}"
        )
    if bits == 4 and head_size % 2 != 0:
        raise ShapeInferenceError(
            "GroupQueryAttention with an int4 cache needs an even head size"
        )
    if k_scale is None or v_scale is None:
        raise UnsupportedOpError(
            "GroupQueryAttention quantized cache requires k_scale and v_scale"
        )
    # Per channel: one scale per KV head and channel, packed like key/value.
    expected_scale = (kv_num_heads * head_size,) if k_type == "PER_CHANNEL" else (1,)
    for name in (k_scale, v_scale):
        scale_shape = _value_shape(graph, name, node)
        if scale_shape != expected_scale and not (
            k_type == "PER_TENSOR" and scale_shape == ()
        ):
            raise ShapeInferenceError(
                f"GroupQueryAttention {k_type} scale {name} must have shape "
                f"{list(expected_scale)}, got {list(scale_shape)}"
            )
        if _value_dtype(graph, name, node) != dtype:
            raise UnsupportedOpError(
                "GroupQueryAttention k_scale/v_scale must have the query dtype"
            )
    cache_head = head_size // 2 if bits == 4 else head_size
    return bits, cache_dtype, cache_head, expected_scale[0], expected_scale[0]


def resolve_group_query_attention_spec(
    graph: Graph,
    node: Node,
    dtype: ScalarType,
) -> GroupQueryAttentionParams:
    if not dtype.is_float:
        raise UnsupportedOpError(
            "GroupQueryAttention supports float16, bfloat16, float and double only"
        )
    _check_unsupported(node)
    num_heads, kv_num_heads = _resolve_heads(node)

    query_shape = _value_shape(graph, node.inputs[0], node)
    key_shape = _value_shape(graph, node.inputs[1], node)
    value_shape = _value_shape(graph, node.inputs[2], node)
    if len(query_shape) != 3 or len(key_shape) != 3 or len(value_shape) != 3:
        raise ShapeInferenceError("GroupQueryAttention expects 3D query/key/value")
    batch, q_seq, q_hidden = query_shape
    if key_shape[0] != batch or value_shape[0] != batch:
        raise ShapeInferenceError("GroupQueryAttention batch sizes must match")
    kv_seq = key_shape[1]
    if value_shape[1] != kv_seq:
        raise ShapeInferenceError(
            "GroupQueryAttention key/value sequence lengths must match"
        )
    if batch < 0:
        raise UnsupportedOpError(
            "GroupQueryAttention needs a static batch size; pin it with --input-dim"
        )
    # The sequence lengths may be runtime dims (prefill), named like the
    # cache lengths; key/value then need the query's dim.
    q_axis = _axis(graph, node.inputs[0], node, 1)
    kv_axis = _axis(graph, node.inputs[1], node, 1)
    if q_axis is None or kv_axis is None:
        raise UnsupportedOpError(
            "GroupQueryAttention needs static or named query/key sequence axes"
        )
    if kv_axis not in {0, q_axis} or _axis(graph, node.inputs[2], node, 1) != kv_axis:
        raise ShapeInferenceError(
            "GroupQueryAttention key/value need the query's sequence length "
            "(or 0 to attend to the past cache only)"
        )
    if q_hidden % num_heads != 0:
        raise ShapeInferenceError(
            "GroupQueryAttention query hidden size must be divisible by num_heads"
        )
    head_size = q_hidden // num_heads
    if key_shape[2] != kv_num_heads * head_size:
        raise ShapeInferenceError(
            "GroupQueryAttention key hidden size must be kv_num_heads * head_size"
        )
    if value_shape[2] % kv_num_heads != 0:
        raise ShapeInferenceError(
            "GroupQueryAttention value hidden size must be divisible by kv_num_heads"
        )
    v_head_size = value_shape[2] // kv_num_heads

    output_shape = _value_shape(graph, node.outputs[0], node)
    expected_output = (batch, q_seq, num_heads * v_head_size)
    if output_shape != expected_output:
        raise ShapeInferenceError(
            f"GroupQueryAttention output shape must be {expected_output}, "
            f"got {output_shape}"
        )

    seqlens_name, total_name = node.inputs[5], node.inputs[6]
    if not seqlens_name or not total_name:
        raise UnsupportedOpError(
            "GroupQueryAttention requires seqlens_k and total_sequence_length"
        )
    if (
        _value_dtype(graph, seqlens_name, node) != ScalarType.I32
        or _value_dtype(graph, total_name, node) != ScalarType.I32
    ):
        raise UnsupportedOpError(
            "GroupQueryAttention seqlens_k and total_sequence_length must be int32"
        )
    seqlens_shape = _value_shape(graph, seqlens_name, node)
    if len(seqlens_shape) == 1 and seqlens_shape[0] == batch:
        seqlens_rows, seqlens_cols = batch, 1
    elif len(seqlens_shape) == 2 and seqlens_shape in {(batch, 1), (1, batch)}:
        seqlens_rows, seqlens_cols = seqlens_shape
    else:
        raise ShapeInferenceError(
            f"GroupQueryAttention seqlens_k shape {list(seqlens_shape)} must be "
            f"[{batch}], [{batch}, 1] or [1, {batch}]"
        )
    if _value_shape(graph, total_name, node) not in {(), (1,)}:
        raise ShapeInferenceError(
            "GroupQueryAttention total_sequence_length must be a scalar or have "
            "shape [1]"
        )

    quant_bits, cache_dtype, cache_head, k_scale_size, v_scale_size = (
        _resolve_quantization(graph, node, dtype, head_size, kv_num_heads)
    )
    if quant_bits and v_head_size != head_size:
        raise ShapeInferenceError(
            "GroupQueryAttention quantized cache needs equal key and value head sizes"
        )
    cache_v_head = cache_head if quant_bits else v_head_size

    past_key, past_value = (
        _optional_name(node.inputs, 3),
        _optional_name(node.inputs, 4),
    )
    if (past_key is None) != (past_value is None):
        raise UnsupportedOpError(
            "GroupQueryAttention expects both past_key and past_value or neither"
        )
    present_key, present_value = node.outputs[1], node.outputs[2]
    if not present_key or not present_value:
        raise UnsupportedOpError(
            "GroupQueryAttention requires present_key and present_value"
        )
    for name, head in ((present_key, cache_head), (present_value, cache_v_head)):
        _check_cache_shape(graph, node, name, batch, kv_num_heads, head)
        if _value_dtype(graph, name, node) != cache_dtype:
            raise UnsupportedOpError(
                "GroupQueryAttention present_key and present_value must have the "
                "same dtype"
            )
    present_seq_len = _cache_seq_len(graph, node, present_key, present_value)
    past_seq_len = 0
    if past_key is not None:
        for name, head in ((past_key, cache_head), (past_value, cache_v_head)):
            _check_cache_shape(graph, node, name, batch, kv_num_heads, head)
            if _value_dtype(graph, name, node) != cache_dtype:
                raise UnsupportedOpError(
                    "GroupQueryAttention past and present caches must have the "
                    "same dtype"
                )
        past_seq_len = _cache_seq_len(graph, node, past_key, past_value)
        if 0 <= present_seq_len < past_seq_len:
            raise ShapeInferenceError(
                "GroupQueryAttention present sequence length must not be smaller "
                "than the past sequence length"
            )
    elif kv_seq == 0:
        raise UnsupportedOpError(
            "GroupQueryAttention without new key/value tokens needs a past cache"
        )

    do_rotary = int(node.attrs.get("do_rotary", 0)) != 0
    cos_cache, sin_cache = (
        _optional_name(node.inputs, 7),
        _optional_name(node.inputs, 8),
    )
    position_ids = _optional_name(node.inputs, 9)
    rotary_half = cos_rows = pos_rows = pos_cols = 0
    if do_rotary:
        if cos_cache is None or sin_cache is None:
            raise UnsupportedOpError(
                "GroupQueryAttention do_rotary requires cos_cache and sin_cache"
            )
        cos_shape = _value_shape(graph, cos_cache, node)
        if len(cos_shape) != 2 or _value_shape(graph, sin_cache, node) != cos_shape:
            raise ShapeInferenceError(
                "GroupQueryAttention cos_cache/sin_cache must be equal 2D tensors"
            )
        cos_rows, rotary_half = cos_shape
        if min(cos_rows, rotary_half) <= 0 or 2 * rotary_half > head_size:
            raise ShapeInferenceError(
                f"GroupQueryAttention cos_cache shape {list(cos_shape)} does not "
                f"fit head size {head_size}"
            )
        for name in (cos_cache, sin_cache):
            if _value_dtype(graph, name, node) != dtype:
                raise UnsupportedOpError(
                    "GroupQueryAttention cos_cache/sin_cache must have the query dtype"
                )
        if position_ids is not None:
            pos_shape = _value_shape(graph, position_ids, node)
            # A runtime query length must be the same dim, not just dynamic.
            if pos_shape != (batch, q_seq) or (
                q_seq < 0 and _axis(graph, position_ids, node, 1) != q_axis
            ):
                raise ShapeInferenceError(
                    f"GroupQueryAttention position_ids shape {list(pos_shape)} "
                    f"must be [{batch}, {q_seq}]"
                )
            if _value_dtype(graph, position_ids, node) != ScalarType.I64:
                raise UnsupportedOpError(
                    "GroupQueryAttention position_ids must be int64"
                )
            pos_rows, pos_cols = pos_shape
    elif cos_cache is not None or sin_cache is not None or position_ids is not None:
        raise UnsupportedOpError(
            "GroupQueryAttention cos_cache, sin_cache and position_ids require "
            "do_rotary=1"
        )

    bias_batch, bias_heads = _attention_bias_broadcast(
        graph, node, dtype, batch, num_heads, q_axis
    )

    softcap = float(node.attrs.get("softcap", 0.0))
    if softcap < 0:
        raise ShapeInferenceError("GroupQueryAttention softcap must be >= 0")
    local_window_size = int(node.attrs.get("local_window_size", -1))
    if local_window_size == 0 or local_window_size < -1:
        raise ShapeInferenceError(
            "GroupQueryAttention local_window_size must be -1 or positive"
        )

    return GroupQueryAttentionParams(
        batch=batch,
        q_seq=q_seq,
        kv_seq=kv_seq,
        num_heads=num_heads,
        kv_num_heads=kv_num_heads,
        head_size=head_size,
        v_head_size=v_head_size,
        past_seq_len=past_seq_len,
        present_seq_len=present_seq_len,
        scale=float(node.attrs.get("scale", 1.0 / math.sqrt(head_size))),
        softcap=softcap,
        local_window_size=local_window_size,
        smooth_softmax=int(node.attrs.get("smooth_softmax", -1)) == 1,
        seqlens_rank=len(seqlens_shape),
        seqlens_rows=seqlens_rows,
        seqlens_cols=seqlens_cols,
        do_rotary=do_rotary,
        rotary_interleaved=int(node.attrs.get("rotary_interleaved", 0)) != 0,
        rotary_half=rotary_half,
        cos_cache_rows=cos_rows,
        position_ids_rows=pos_rows,
        position_ids_cols=pos_cols,
        quant_bits=quant_bits,
        cache_dtype=cache_dtype,
        k_scale_size=k_scale_size,
        v_scale_size=v_scale_size,
        bias_batch=bias_batch,
        bias_heads=bias_heads,
    )


def _same_dim(first: int | str | None, second: int | str | None) -> bool:
    """Equal static sizes, or dim_params naming the same expression."""

    if first is None or second is None:
        return False
    if isinstance(first, int) or isinstance(second, int):
        return first == second
    if first == second:
        return True
    left, right = parse_dim_param(first), parse_dim_param(second)
    return left is not None and right is not None and sympy.expand(left - right) == 0


def _attention_bias_broadcast(
    graph: Graph,
    node: Node,
    dtype: ScalarType,
    batch: int,
    num_heads: int,
    q_axis: int | str,
) -> tuple[int, int]:
    """Batch and head extents of attention_bias (0, 0 without one).

    ORT adds attention_bias[b][h][q][k] to the scaled (and soft-capped)
    scores; its batch and head axes may be 1 to broadcast. Its key axis must
    be the present length, so every key position the kernel visits has an
    entry.
    """

    bias = _optional_name(node.inputs, 10)
    if bias is None:
        return 0, 0
    shape = _value_shape(graph, bias, node)
    if len(shape) != 4:
        raise ShapeInferenceError(
            f"GroupQueryAttention attention_bias must be 4D, got {list(shape)}"
        )
    if shape[0] not in {1, batch} or shape[1] not in {1, num_heads}:
        raise ShapeInferenceError(
            f"GroupQueryAttention attention_bias shape {list(shape)} must be "
            f"[1 or {batch}, 1 or {num_heads}, sequence_length, total_length]"
        )
    present = node.outputs[1]
    if not _same_dim(_axis(graph, bias, node, 2), q_axis) or not _same_dim(
        _axis(graph, bias, node, 3), _axis(graph, present, node, 2)
    ):
        raise UnsupportedOpError(
            "GroupQueryAttention attention_bias needs the query length and the "
            f"present length as its last axes, got {list(shape)}"
        )
    if _value_dtype(graph, bias, node) != dtype:
        raise UnsupportedOpError(
            "GroupQueryAttention attention_bias must have the query dtype"
        )
    return shape[0], shape[1]


@register_lowering("GroupQueryAttention", domains=(MICROSOFT_DOMAIN,))
def lower_group_query_attention(graph: Graph, node: Node) -> GroupQueryAttentionOp:
    query, key, value, output = (
        node.inputs[0],
        node.inputs[1],
        node.inputs[2],
        node.outputs[0],
    )
    op_dtype = _node_dtype(graph, node, query, key, value, output)
    spec = resolve_group_query_attention_spec(graph, node, op_dtype)
    return GroupQueryAttentionOp(
        query=query,
        key=key,
        value=value,
        past_key=_optional_name(node.inputs, 3),
        past_value=_optional_name(node.inputs, 4),
        seqlens_k=node.inputs[5],
        total_sequence_length=node.inputs[6],
        cos_cache=_optional_name(node.inputs, 7) if spec.do_rotary else None,
        sin_cache=_optional_name(node.inputs, 8) if spec.do_rotary else None,
        position_ids=_optional_name(node.inputs, 9) if spec.do_rotary else None,
        attention_bias=_optional_name(node.inputs, 10),
        k_scale=_optional_name(node.inputs, 12) if spec.quant_bits else None,
        v_scale=_optional_name(node.inputs, 13) if spec.quant_bits else None,
        output=output,
        present_key=node.outputs[1],
        present_value=node.outputs[2],
        params=spec,
        dtype=op_dtype,
    )
