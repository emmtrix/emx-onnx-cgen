"""Interval rules for the quantized ops of ONNX Runtime (``com.microsoft``).

The QLinear ops dequantize their inputs (``(x - zero_point) * scale``, a
constant positive scale), compute the float op and quantize the result
again; the bound of the float op comes from its interval rule
(``_float_rule``), and the requantized bound is one step wider for the
rounding of the kernels (``_requantized``). QGemm, MatMulIntegerToFloat
and DynamicQuantizeMatMul are matrix products of dequantized factors (the
latter two and QAttention with a scale of either sign, ``_scaled``);
DynamicQuantizeMatMul quantizes ``A`` itself, which moves each element by
at most one step of its scale. QAttention bounds the attention of the
dequantized products like MultiHeadAttention, GatherBlockQuantized gathers
from its dequantized table. The contrib QuantizeLinear and
DequantizeLinear follow the rule of the onnx ops.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

import numpy as np
from onnx import helper

from .boxes import Box, NodeContext
from .coverage import NodeAttributes
from .sound import (
    _RULES,
    Result,
    _apply,
    _dequantized,
    _heads,
    _interval_matmul,
    _merge_heads,
    _monotone,
    _positive,
    _requantized,
    _rule,
    _shifted,
)

_MICROSOFT = "com.microsoft"


def _float_rule(
    ctx: NodeContext,
    op_type: str,
    inputs: Sequence[tuple[Box | None, int]],
    attributes: Mapping[str, object] | None = None,
    *,
    constants: Mapping[int, np.ndarray] | None = None,
    opset: int | None = None,
) -> Box | None:
    """The bound of the float op ``op_type`` on the boxes of ``inputs``,
    each with the index of the node input whose shape it has (constants by
    their position in ``inputs``)."""
    constants = constants or {}
    if any(
        box is None and position not in constants
        for position, (box, _) in enumerate(inputs)
    ):
        return None
    names = [f"x{position}" for position in range(len(inputs))]
    node = helper.make_node(op_type, names, ["y"], **(attributes or {}))
    boxes = {name: box for name, (box, _) in zip(names, inputs) if box is not None}
    shapes = {
        name: ctx.static_shape(index)
        for name, (_, index) in zip(names, inputs)
        if ctx.static_shape(index) is not None
    }
    float_ctx = NodeContext(
        node,
        boxes,
        {names[position]: value for position, value in constants.items()},
        shapes,
        dict.fromkeys([*names, "y"], "float"),
        opset or ctx.opset,
    )
    rule = _RULES.lookup(op_type, "", float_ctx.opset, NodeAttributes(node), names)
    results = _apply(rule, float_ctx)
    return results[0] if results else None


def _scaled(
    ctx: NodeContext, index: int, scale_index: int, zero_index: int
) -> Box | None:
    """``(x - zero_point) * scale`` for a constant scale of either sign (the
    scale of a weight can be negative)."""
    shifted = _shifted(ctx, index, zero_index, per_row=False)
    scale = ctx.constant(scale_index)
    if shifted is None or scale is None:
        return None
    scale = np.asarray(scale, np.float64)
    low, high = shifted.low * scale, shifted.high * scale
    return Box(np.minimum(low, high), np.maximum(low, high))


def _quantized(ctx: NodeContext, real: Box | None, scale: int, zero: int) -> Result:
    return None if real is None else _requantized(ctx, real, scale, zero)


def _input(ctx: NodeContext, index: int, scale: int, zero: int) -> Box | None:
    return _dequantized(ctx, index, scale, zero, per_row=False)


# -- elementwise and pooling -----------------------------------------------------


@_rule("QLinearAdd", "QLinearMul", domain=_MICROSOFT, attributes=())
def _qlinear_binary(ctx: NodeContext) -> Result:
    op_type = ctx.node.op_type.removeprefix("QLinear")
    a, b = _input(ctx, 0, 1, 2), _input(ctx, 3, 4, 5)
    return _quantized(ctx, _float_rule(ctx, op_type, [(a, 0), (b, 3)]), 6, 7)


@_rule("QLinearSigmoid", domain=_MICROSOFT, attributes=())
def _qlinear_sigmoid(ctx: NodeContext) -> Result:
    x = _input(ctx, 0, 1, 2)
    return _quantized(ctx, _float_rule(ctx, "Sigmoid", [(x, 0)]), 3, 4)


@_rule("QLinearLeakyRelu", domain=_MICROSOFT, attributes=("alpha",))
def _qlinear_leaky_relu(ctx: NodeContext) -> Result:
    x = _input(ctx, 0, 1, 2)
    alpha = float(ctx.attribute("alpha", 0.01))  # type: ignore[arg-type]
    real = _float_rule(ctx, "LeakyRelu", [(x, 0)], {"alpha": alpha})
    return _quantized(ctx, real, 3, 4)


_POOL_ATTRIBUTES = (
    "auto_pad",
    "ceil_mode",
    "count_include_pad",
    "kernel_shape",
    "pads",
    "strides",
)


@_rule(
    "QLinearAveragePool",
    domain=_MICROSOFT,
    attributes=(*_POOL_ATTRIBUTES, "channels_last"),
)
def _qlinear_average_pool(ctx: NodeContext) -> Result:
    if ctx.attribute("channels_last", 0):
        return None
    attributes = {
        attr.name: helper.get_attribute_value(attr)
        for attr in ctx.node.attribute
        if attr.name in _POOL_ATTRIBUTES
    }
    x = _input(ctx, 0, 1, 2)
    real = _float_rule(ctx, "AveragePool", [(x, 0)], attributes)
    return _quantized(ctx, real, 3, 4)


@_rule("QLinearGlobalAveragePool", domain=_MICROSOFT, attributes=("channels_last",))
def _qlinear_global_average_pool(ctx: NodeContext) -> Result:
    """The mean over the spatial axes (1 to rank - 2 for channels last)."""
    x = _input(ctx, 0, 1, 2)
    shape = ctx.static_shape(0)
    if x is None or shape is None or len(shape) < 3:
        return None
    x = Box(np.broadcast_to(x.low, shape), np.broadcast_to(x.high, shape))
    rank = len(shape)
    spatial = (
        tuple(range(1, rank - 1))
        if ctx.attribute("channels_last", 0)
        else tuple(range(2, rank))
    )
    real = Box(
        x.low.mean(axis=spatial, keepdims=True),
        x.high.mean(axis=spatial, keepdims=True),
    )
    return _quantized(ctx, real, 3, 4)


@_rule("QLinearSoftmax", domain=_MICROSOFT, attributes=("axis", "opset"))
def _qlinear_softmax(ctx: NodeContext) -> Result:
    """Softmax of the opset the node names (the axes from ``axis`` on before
    opset 13)."""
    opset = ctx.attribute("opset", None)
    if opset is None:
        return None
    x = _input(ctx, 0, 1, 2)
    axis = int(ctx.attribute("axis", -1))  # type: ignore[call-overload]
    real = _float_rule(ctx, "Softmax", [(x, 0)], {"axis": axis}, opset=int(opset))  # type: ignore[call-overload]
    return _quantized(ctx, real, 3, 4)


@_rule("QLinearConcat", domain=_MICROSOFT, attributes=("axis",))
def _qlinear_concat(ctx: NodeContext) -> Result:
    """Inputs from 2 on in groups of three: tensor, scale, zero point."""
    count = len(ctx.node.input) - 2
    if count <= 0 or count % 3:
        return None
    parts = [
        (_input(ctx, index, index + 1, index + 2), index)
        for index in range(2, len(ctx.node.input), 3)
    ]
    axis = int(ctx.attribute("axis", 0))  # type: ignore[call-overload]
    return _quantized(ctx, _float_rule(ctx, "Concat", parts, {"axis": axis}), 0, 1)


@_rule("QLinearWhere", domain=_MICROSOFT, attributes=())
def _qlinear_where(ctx: NodeContext) -> Result:
    x, y = _input(ctx, 1, 2, 3), _input(ctx, 4, 5, 6)
    condition = ctx.constant(0)
    inputs = [(ctx.box(0), 0), (x, 1), (y, 4)]
    constants = {0: condition} if condition is not None else None
    real = _float_rule(ctx, "Where", inputs, constants=constants)
    return _quantized(ctx, real, 7, 8)


# -- matrix products -------------------------------------------------------------


@_rule("QGemm", domain=_MICROSOFT, attributes=("alpha", "transA", "transB"))
def _qgemm(ctx: NodeContext) -> Result:
    """``alpha * a_scale * b_scale * ((A - a_zp) @ (B - b_zp) + C)``: C is
    an int32 in the scale of the product (per column of B), then quantized
    with ``y_scale`` or a float without it."""
    a = _shifted(ctx, 0, 2, per_row=False)
    b_box = ctx.full(3)
    a_scale, b_scale = _positive(ctx, 1), _positive(ctx, 4)
    if a is None or b_box is None or a_scale is None or b_scale is None:
        return None
    if a.low.ndim != 2 or b_box.low.ndim != 2 or a_scale.size != 1:
        return None
    if ctx.attribute("transA", 0):
        a = Box(a.low.T, a.high.T)
    if ctx.attribute("transB", 0):
        b_box = Box(b_box.low.T, b_box.high.T)
    b = _minus_zero_point(ctx, b_box, 5)
    if b is None:
        return None
    product = _interval_matmul(a, b)
    if ctx.name(6):
        c = ctx.box(6)
        if c is None:
            return None
        product = Box(product.low + c.low, product.high + c.high)
    factor = (
        float(ctx.attribute("alpha", 1.0)) * float(a_scale.reshape(-1)[0]) * b_scale
    )  # type: ignore[arg-type]
    real = Box(
        np.minimum(product.low * factor, product.high * factor),
        np.maximum(product.low * factor, product.high * factor),
    )
    return _quantized(ctx, real, 7, 8) if ctx.name(7) else real


def _minus_zero_point(ctx: NodeContext, box: Box, zero_index: int) -> Box | None:
    """``box`` minus a zero point per column (its last axis), in float64."""
    low = np.asarray(box.low, np.float64)
    high = np.asarray(box.high, np.float64)
    if not ctx.name(zero_index):
        return Box(low, high)
    zero = ctx.box(zero_index)
    if zero is None:
        return None
    return Box(
        low - np.asarray(zero.high, np.float64), high - np.asarray(zero.low, np.float64)
    )


@_rule("MatMulIntegerToFloat", domain=_MICROSOFT, attributes=())
def _matmul_integer_to_float(ctx: NodeContext) -> Result:
    """``(A - a_zp) * a_scale @ (B - b_zp) * b_scale + bias``, with one scale
    and zero point for A and per column of B."""
    a_scale = ctx.constant(2)
    a_zero = ctx.box(4) if ctx.name(4) else None
    if a_scale is None or a_scale.size != 1:
        return None
    if a_zero is not None and a_zero.low.size != 1:
        return None
    a = _scaled(ctx, 0, 2, 4)
    b = _scaled(ctx, 1, 3, 5)
    return _with_bias(ctx, _matrix_product(a, b), 6)


@_rule("DynamicQuantizeMatMul", domain=_MICROSOFT, attributes=())
def _dynamic_quantize_matmul(ctx: NodeContext) -> Result:
    """A is quantized to uint8 over the range of its values and 0; each
    element moves by at most one step of that scale (rounding and the
    rounded zero point)."""
    a = ctx.full(0)
    b = _scaled(ctx, 1, 2, 3)
    if a is None:
        return None
    spread = max(0.0, float(np.max(a.high))) - min(0.0, float(np.min(a.low)))
    step = spread / 255.0
    widened = Box(a.low - step, a.high + step)
    return _with_bias(ctx, _matrix_product(widened, b), 4)


def _matrix_product(a: Box | None, b: Box | None) -> Box | None:
    if a is None or b is None or a.low.ndim == 0 or b.low.ndim == 0:
        return None
    return _interval_matmul(a, b)


def _with_bias(ctx: NodeContext, product: Box | None, index: int) -> Result:
    if product is None or not ctx.name(index):
        return product
    bias = ctx.box(index)
    if bias is None:
        return None
    return Box(product.low + bias.low, product.high + bias.high)


# -- QuantizeLinear and DequantizeLinear -----------------------------------------


@_rule("QuantizeLinear", "DequantizeLinear", domain=_MICROSOFT, attributes=("axis",))
def _contrib_quantize_linear(ctx: NodeContext) -> Result:
    """The rule of the onnx op of the same name."""
    node = helper.make_node(
        ctx.node.op_type, list(ctx.node.input), list(ctx.node.output)
    )
    node.attribute.extend(ctx.node.attribute)
    return _monotone(replace(ctx, node=node))


# -- QAttention ------------------------------------------------------------------


# scale changes the weights only, unidirectional, mask_filter_value and the
# mask the keys a query attends to; do_rotary rotates the keys, which the
# present key then does not bound.
@_rule(
    "QAttention",
    domain=_MICROSOFT,
    attributes=(
        "do_rotary",
        "mask_filter_value",
        "num_heads",
        "past_present_share_buffer",
        "scale",
        "unidirectional",
    ),
)
def _qattention(ctx: NodeContext) -> Result:
    """Q, K and V are ``input @ weight + bias`` of the dequantized factors
    (one scale and zero point for the input, per column of the weight). The
    weights of the values are a convex combination: each output element lies
    within the values of its batch, head and column over the past and the
    new keys, and 0 with a mask. The present is the past key and value
    (``past[0]``, ``past[1]``) followed by the new rows."""
    heads = int(ctx.attribute("num_heads", 0))  # type: ignore[call-overload]
    x_scale, x_zero = ctx.constant(3), ctx.box(6)
    if heads <= 0 or x_scale is None or x_scale.size != 1:
        return None
    if ctx.name(6) and (x_zero is None or x_zero.low.size != 1):
        return None
    x = _scaled(ctx, 0, 3, 6)
    weight = _scaled(ctx, 1, 4, 7)
    bias = ctx.full(2)
    if x is None or weight is None or bias is None:
        return None
    if x.low.ndim != 3 or weight.low.ndim != 2 or weight.low.shape[1] % 3:
        return None
    product = _interval_matmul(x, weight)
    qkv = Box(product.low + bias.low, product.high + bias.high)
    hidden = qkv.low.shape[2] // 3
    keys = _qattention_rows(ctx, qkv, 1, hidden, heads)
    values = _qattention_rows(ctx, qkv, 2, hidden, heads)
    output = _qattention_output(ctx, values)
    if keys is None or values is None or ctx.attribute("past_present_share_buffer", 0):
        return [output, None]
    if ctx.attribute("do_rotary", 0):
        return [output, None]
    present = Box(np.stack([keys.low, values.low]), np.stack([keys.high, values.high]))
    return [output, present]


def _qattention_rows(
    ctx: NodeContext, qkv: Box, part: int, hidden: int, heads: int
) -> Box | None:
    """The keys (``part`` 1) or values (2) as (batch, heads, length, size):
    the past followed by the new rows."""
    columns = slice(part * hidden, (part + 1) * hidden)
    new = _heads(Box(qkv.low[..., columns], qkv.high[..., columns]), heads)
    if new is None or not ctx.name(8):
        return new
    past = ctx.full(8)
    if past is None or past.low.ndim != 5 or past.low.shape[0] != 2:
        return None
    past_low, past_high = past.low[part - 1], past.high[part - 1]
    if past_low.shape[:2] != new.low.shape[:2] or past_low.shape[3] != new.low.shape[3]:
        return None
    return Box(
        np.concatenate([past_low, new.low], axis=2),
        np.concatenate([past_high, new.high], axis=2),
    )


def _qattention_output(ctx: NodeContext, values: Box | None) -> Box | None:
    shape = ctx.static_shape(0)
    if values is None or shape is None:
        return None
    low = values.low.min(axis=2, keepdims=True)
    high = values.high.max(axis=2, keepdims=True)
    if ctx.name(5):
        low, high = np.minimum(low, 0.0), np.maximum(high, 0.0)
    batch, heads, _, size = values.low.shape
    rows = (batch, heads, shape[1], size)
    low, high = np.broadcast_to(low, rows), np.broadcast_to(high, rows)
    return Box(_merge_heads(low), _merge_heads(high))


# -- GatherBlockQuantized --------------------------------------------------------

# Bits per element of the data types of GatherBlockQuantized whose values the
# kernel reads as they are (uint32 and uint64 are reinterpreted as signed).
_BLOCK_DATA_BITS = {
    "int4": 4,
    "uint4": 4,
    "int8": 8,
    "uint8": 8,
    "int16": 16,
    "uint16": 16,
    "int32": 32,
    "int64": 64,
}


@_rule(
    "GatherBlockQuantized",
    domain=_MICROSOFT,
    attributes=("bits", "block_size", "gather_axis", "quantize_axis"),
)
def _gather_block_quantized(ctx: NodeContext) -> Result:
    """A Gather of the dequantized table ``(data - zero_point) * scale``
    (one scale and zero point per block along ``quantize_axis``), for a
    constant table: exact for constant indices, else within the rows the
    indices can select (an index is clamped into the gathered axis)."""
    table = _block_table(ctx)
    indices_shape = ctx.static_shape(1)
    if table is None or indices_shape is None:
        return None
    rank = table.ndim
    axis = int(ctx.attribute("gather_axis", 0))  # type: ignore[call-overload]
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank or _block_packed(ctx):
        axis = 0
    size = table.shape[axis]
    output_shape = table.shape[:axis] + indices_shape + table.shape[axis + 1 :]
    indices = ctx.constant(1)
    if indices is not None:
        indices = np.asarray(indices, np.int64)
        indices = np.clip(np.where(indices < 0, indices + size, indices), 0, size - 1)
        return Box.point(np.take(table, indices, axis=axis))
    box = ctx.box(1)
    if box is None:
        return None
    first, last = box.hull()
    if first < 0 or not box.is_finite():
        first, last = 0, size - 1
    first, last = int(first), int(last)
    first, last = min(first, size - 1), min(last, size - 1)
    rows = table.take(range(first, last + 1), axis=axis)
    shape = table.shape[:axis] + (1,) * len(indices_shape) + table.shape[axis + 1 :]
    low = rows.min(axis=axis, keepdims=True).reshape(shape)
    high = rows.max(axis=axis, keepdims=True).reshape(shape)
    return Box(np.broadcast_to(low, output_shape), np.broadcast_to(high, output_shape))


def _block_packed(ctx: NodeContext) -> bool:
    """uint8 data with fewer bits holds several values per byte."""
    bits = int(ctx.attribute("bits", 4))  # type: ignore[call-overload]
    return ctx.elem_types.get(ctx.name(0)) == "uint8" and bits < 8


def _block_table(ctx: NodeContext) -> np.ndarray | None:
    """The dequantized data, unpacked along ``quantize_axis``."""
    data, scales = ctx.constant(0), ctx.constant(2)
    data_type = ctx.elem_types.get(ctx.name(0))
    bits = int(ctx.attribute("bits", 4))  # type: ignore[call-overload]
    block_size = int(ctx.attribute("block_size", 128))  # type: ignore[call-overload]
    if data is None or scales is None or data_type not in _BLOCK_DATA_BITS:
        return None
    if block_size <= 0 or data.ndim == 0:
        return None
    rank = data.ndim
    axis = int(ctx.attribute("quantize_axis", 1))  # type: ignore[call-overload]
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank:
        axis = rank - 1
    packed = _block_packed(ctx)
    # Packed data is gathered along axis 0, which must not be the packed axis.
    if packed and (bits not in (2, 4) or axis == 0):
        return None
    values = _unpacked(data, bits, axis) if packed else data.astype(np.float64)
    length = values.shape[axis]
    blocks = -(-length // block_size)
    if scales.shape != values.shape[:axis] + (blocks,) + values.shape[axis + 1 :]:
        return None
    if ctx.name(3):
        zero = ctx.constant(3)
        if zero is None:
            return None
        if zero.ndim != rank:
            return None
        if packed and zero.shape[axis] == -(-blocks // (8 // bits)):
            zero = _unpacked(zero, bits, axis)
        if zero.shape[axis] < blocks:
            return None
        zero = np.take(zero.astype(np.float64), range(blocks), axis=axis)
        if zero.shape != scales.shape:
            return None
    else:
        signed = data_type.startswith("int")
        effective = bits if packed else _BLOCK_DATA_BITS[data_type]
        zero = np.full(scales.shape, 0.0 if signed else float(1 << (effective - 1)))
    block_of = np.arange(length) // block_size
    zero = np.take(zero, block_of, axis=axis)
    scale = np.take(np.asarray(scales, np.float64), block_of, axis=axis)
    return (values - zero) * scale


def _unpacked(packed: np.ndarray, bits: int, axis: int) -> np.ndarray:
    """The values of ``bits`` each in the bytes along ``axis``, the lowest
    bits first."""
    count = 8 // bits
    moved = np.moveaxis(np.asarray(packed, np.uint8), axis, -1)
    shifts = np.arange(count, dtype=np.uint8) * bits
    values = (moved[..., None] >> shifts) & ((1 << bits) - 1)
    values = values.reshape(moved.shape[:-1] + (moved.shape[-1] * count,))
    return np.moveaxis(values.astype(np.float64), -1, axis)
