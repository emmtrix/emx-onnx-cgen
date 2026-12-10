"""Interval rules for the quantized ops of ONNX Runtime (``com.microsoft``).

The QLinear ops dequantize their inputs (``(x - zero_point) * scale``, a
constant positive scale), compute the float op and quantize the result
again; the bound of the float op comes from its interval rule
(``_float_rule``), and the requantized bound is one step wider for the
rounding of the kernels (``_requantized``). QGemm, MatMulIntegerToFloat
and DynamicQuantizeMatMul are matrix products of dequantized factors;
DynamicQuantizeMatMul quantizes ``A`` itself, which moves each element by
at most one step of its scale. The contrib QuantizeLinear and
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
    _interval_matmul,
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
    a_scale = _positive(ctx, 2)
    a_zero = ctx.box(4) if ctx.name(4) else None
    if a_scale is None or a_scale.size != 1:
        return None
    if a_zero is not None and a_zero.low.size != 1:
        return None
    a = _dequantized(ctx, 0, 2, 4, per_row=False)
    b = _dequantized(ctx, 1, 3, 5, per_row=False)
    return _with_bias(ctx, _matrix_product(a, b), 6)


@_rule("DynamicQuantizeMatMul", domain=_MICROSOFT, attributes=())
def _dynamic_quantize_matmul(ctx: NodeContext) -> Result:
    """A is quantized to uint8 over the range of its values and 0; each
    element moves by at most one step of that scale (rounding and the
    rounded zero point)."""
    a = ctx.full(0)
    b = _dequantized(ctx, 1, 2, 3, per_row=False)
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
