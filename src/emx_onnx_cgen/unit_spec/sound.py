"""Sound bounds of the tensors of a model by interval propagation.

Every tensor gets an interval per element (a ``Box``), from the specified
ranges of the graph inputs and the values of the constants, by one rule per
op. A rule holds for every input within the bounds, so the bounds follow
from the model and its specified input ranges alone, with no sample data.
The computation is in float64; the float32 kernels round differently, by a
few ulp at most.

Most rules use that an op is monotone in its data inputs while its other
inputs (indices, shapes, axes, Clip limits) are constants: then the op
applied to the lower bounds gives the lower bound of every output element,
and the same for the upper bounds (``_MONOTONE``). Linear ops with
constant weights (MatMul, Gemm, Conv) are exact per element in
midpoint-radius form; Softmax and LogSoftmax are exact per element too.

A tensor whose shape is unknown keeps one interval for all elements (a box
of rank 0), as long as the ops keep their values within it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import onnx
from onnx import TypeProto, helper

Bound = tuple[float, float]
FLOAT_TYPES = frozenset({"float", "double", "float16", "bfloat16"})
_FLOAT_MAX = {
    "float": float(np.finfo(np.float32).max),
    "double": float(np.finfo(np.float64).max),
    "float16": float(np.finfo(np.float16).max),
    "bfloat16": 3.3895313892515355e38,
}


@dataclass(frozen=True)
class Box:
    """Lower and upper bound per element; rank 0 bounds every element."""

    low: np.ndarray
    high: np.ndarray

    @staticmethod
    def point(values: np.ndarray) -> Box:
        """The values as both bounds, not copied: a model's constants can be
        large, and the rules compute in float64 anyway."""
        return Box(values, values)

    @staticmethod
    def interval(low: float, high: float) -> Box:
        return Box(np.asarray(low, dtype=np.float64), np.asarray(high, np.float64))

    def hull(self) -> Bound:
        return float(np.min(self.low)), float(np.max(self.high))

    def mid_rad(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.low + self.high) / 2, (self.high - self.low) / 2

    def is_finite(self) -> bool:
        return bool(np.isfinite(self.low).all() and np.isfinite(self.high).all())


@dataclass(frozen=True)
class _Context:
    node: onnx.NodeProto
    boxes: Mapping[str, Box]
    constants: Mapping[str, np.ndarray]
    shapes: Mapping[str, tuple[int | str | None, ...]]
    elem_types: Mapping[str, str | None]
    opset: int

    def name(self, index: int) -> str:
        return self.node.input[index] if index < len(self.node.input) else ""

    def box(self, index: int) -> Box | None:
        name = self.name(index)
        return self.boxes.get(name) if name else None

    def full(self, index: int) -> Box | None:
        """The box of an input, with one interval per element where the
        shape is known."""
        box = self.box(index)
        shape = self.static_shape(index)
        if box is None or shape is None or box.low.shape == shape:
            return box
        try:
            return Box(
                np.broadcast_to(box.low, shape), np.broadcast_to(box.high, shape)
            )
        except ValueError:
            return None

    def constant(self, index: int) -> np.ndarray | None:
        name = self.name(index)
        return self.constants.get(name) if name else None

    def static_shape(self, index: int) -> tuple[int, ...] | None:
        shape = self.shapes.get(self.name(index))
        if shape is None or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            return None
        return tuple(shape)  # type: ignore[arg-type]

    def attribute(self, name: str, default: object) -> object:
        for attr in self.node.attribute:
            if attr.name == name:
                return helper.get_attribute_value(attr)
        return default

    def output_type(self) -> str | None:
        return self.elem_types.get(self.node.output[0])


Result = Box | Sequence[Box | None] | None
Rule = Callable[[_Context], Result]
_RULES: dict[str, Rule] = {}


def _rule(*op_types: str) -> Callable[[Rule], Rule]:
    def register(rule: Rule) -> Rule:
        for op_type in op_types:
            _RULES[op_type] = rule
        return rule

    return register


def supported_ops() -> tuple[str, ...]:
    """The ops (default domain) that interval propagation supports."""
    return tuple(sorted(_RULES))


def sound_bounds(
    graph: onnx.GraphProto,
    inputs: Mapping[str, Bound],
    constants: Mapping[str, np.ndarray],
    shapes: Mapping[str, tuple[int | str | None, ...]],
    elem_types: Mapping[str, str | None],
    opset: int,
) -> dict[str, Bound]:
    """The bound of every tensor of ``graph`` that follows from ``inputs``,
    including the constants (their exact min/max)."""
    boxes: dict[str, Box] = {
        name: Box.interval(low, high) for name, (low, high) in inputs.items()
    }
    for name, values in constants.items():
        box = _constant_box(values)
        if box is not None:
            boxes[name] = box
    for node in graph.node:
        rule = _RULES.get(node.op_type)
        if node.domain not in ("", "ai.onnx") or rule is None:
            continue
        if not node.output or all(name in boxes for name in node.output if name):
            continue
        context = _Context(node, boxes, constants, shapes, elem_types, opset)
        with np.errstate(all="ignore"):
            try:
                result = rule(context)
            except Exception:  # noqa: BLE001 - a failed rule gives no bound
                # An op the evaluation does not cover (e.g. a broadcast the
                # shapes do not allow, or an attribute onnx.reference does not
                # implement): no bound, as for an op without a rule.
                result = None
        results = [result] if result is None or isinstance(result, Box) else result
        for name, box in zip(node.output, results):
            if not name or name in boxes or box is None:
                continue
            box = _typed(box, elem_types.get(name))
            if box is not None:
                boxes[name] = box
    return {name: box.hull() for name, box in boxes.items()}


def _constant_box(values: np.ndarray) -> Box | None:
    if values.size == 0 or not (
        np.issubdtype(values.dtype, np.floating)
        or np.issubdtype(values.dtype, np.integer)
    ):
        return None
    box = Box.point(values)
    return box if box.is_finite() else None


def _typed(box: Box, elem_type: str | None) -> Box | None:
    """Finite, integral for an integer type, and within the limits of the
    type: integer arithmetic wraps around, and a float beyond its largest
    value is infinite, so a bound beyond them does not hold."""
    if not box.is_finite():
        return None
    if elem_type is None or elem_type in FLOAT_TYPES:
        low, high = box.hull()
        largest = _FLOAT_MAX.get(elem_type or "float", _FLOAT_MAX["float"])
        return box if -largest <= low and high <= largest else None
    try:
        limits = np.iinfo(np.dtype(elem_type))
    except (TypeError, ValueError):  # bool, small floats, strings
        return None
    box = Box(np.floor(box.low), np.ceil(box.high))
    low, high = box.hull()
    return box if limits.min <= low and high <= limits.max else None


# -- monotone ops ----------------------------------------------------------------

# Per op: the sign of the op in each data input (1 increasing, -1
# decreasing); every other input must be a constant. Outputs are input
# values, constants, or increasing functions of them.
_INCREASING_FIRST = {0: 1}
_MONOTONE: dict[str, Mapping[int, int] | None] = {
    **dict.fromkeys(
        (
            "Identity",
            "Reshape",
            "Flatten",
            "Squeeze",
            "Unsqueeze",
            "Transpose",
            "Expand",
            "Tile",
            "Slice",
            "Gather",
            "GatherElements",
            "GatherND",
            "DepthToSpace",
            "SpaceToDepth",
            "Pad",
            "Split",
            "ReduceMax",
            "ReduceMin",
            "ReduceMean",
            "ReduceSum",
            "CumSum",
            "MaxPool",
            "AveragePool",
            "GlobalMaxPool",
            "GlobalAveragePool",
            "Relu",
            "Clip",
            "Exp",
            "Tanh",
            "Sigmoid",
            "Erf",
            "Floor",
            "Ceil",
            "Round",
            "Softplus",
            "Softsign",
            "Sqrt",
            "Log",
            "Atan",
            "Sinh",
            "Asinh",
            "Cast",
        ),
        _INCREASING_FIRST,
    ),
    # Every input is a data input.
    **dict.fromkeys(("Concat", "Max", "Min", "Mean", "Sum", "Add"), None),
    "Sub": {0: 1, 1: -1},
    "Neg": {0: -1},
    "Where": {1: 1, 2: 1},
}
# Increasing only for these attribute values.
_NON_NEGATIVE_ATTRIBUTES = {
    "LeakyRelu": ("alpha", 0.01),
    "Elu": ("alpha", 1.0),
    "HardSigmoid": ("alpha", 0.2),
}
# Ops whose outputs are values of the data inputs (or their means): with
# non-constant indices, the hull of the data inputs still bounds them.
_WITHIN_HULL = frozenset(
    {
        "Identity",
        "Reshape",
        "Flatten",
        "Squeeze",
        "Unsqueeze",
        "Transpose",
        "Expand",
        "Tile",
        "Slice",
        "Gather",
        "GatherElements",
        "GatherND",
        "DepthToSpace",
        "SpaceToDepth",
        "Split",
        "ReduceMax",
        "ReduceMin",
        "ReduceMean",
        "MaxPool",
        "GlobalMaxPool",
        "GlobalAveragePool",
        "Concat",
        "Max",
        "Min",
        "Mean",
        "Where",
    }
)


@_rule(*_MONOTONE, *_NON_NEGATIVE_ATTRIBUTES, "Selu", "Dropout")
def _monotone(ctx: _Context) -> Result:
    op_type = ctx.node.op_type
    if op_type in _NON_NEGATIVE_ATTRIBUTES:
        name, default = _NON_NEGATIVE_ATTRIBUTES[op_type]
        if float(ctx.attribute(name, default)) < 0:  # type: ignore[arg-type]
            return None
    if op_type == "Selu" and (
        float(ctx.attribute("alpha", 1.0)) < 0  # type: ignore[arg-type]
        or float(ctx.attribute("gamma", 1.0)) < 0  # type: ignore[arg-type]
    ):
        return None
    if op_type == "Dropout":
        return _dropout(ctx)
    if op_type == "Cast" and not _cast_is_monotone(ctx):
        return None
    signs = _MONOTONE.get(op_type, _INCREASING_FIRST)
    if signs is None:
        signs = {index: 1 for index, name in enumerate(ctx.node.input) if name}
    others = [
        index
        for index, name in enumerate(ctx.node.input)
        if name and index not in signs
    ]
    if any(ctx.constant(index) is None for index in others):
        return _hull(ctx, signs) if op_type in _WITHIN_HULL else None
    boxes = {index: ctx.full(index) for index in signs if ctx.name(index)}
    if any(box is None for box in boxes.values()):
        return None
    if op_type not in _ELEMENTWISE and any(
        ctx.static_shape(index) is None for index in boxes
    ):
        return _hull(ctx, signs) if op_type in _WITHIN_HULL else None
    feeds_low = {ctx.name(index): ctx.constant(index) for index in others}
    feeds_high = dict(feeds_low)
    # A tensor that feeds two inputs gets one value: Sub(x, x) is then
    # [0..0], right because both operands are the same element.
    for index, box in boxes.items():
        assert box is not None
        low, high = (box.low, box.high) if signs[index] > 0 else (box.high, box.low)
        feeds_low[ctx.name(index)] = np.ascontiguousarray(low, np.float64)
        feeds_high[ctx.name(index)] = np.ascontiguousarray(high, np.float64)
    evaluator = _evaluator(ctx)
    lows = evaluator.run(None, feeds_low)
    highs = evaluator.run(None, feeds_high)
    results: list[Box | None] = []
    for low, high in zip(lows, highs):
        low, high = np.asarray(low, np.float64), np.asarray(high, np.float64)
        results.append(Box(np.minimum(low, high), np.maximum(low, high)))
    if op_type in ("MaxPool",):
        return results[:1]  # the indices output is not a value
    return results


_ELEMENTWISE = frozenset(
    {
        "Identity",
        "Relu",
        "Clip",
        "Exp",
        "Tanh",
        "Sigmoid",
        "Erf",
        "Floor",
        "Ceil",
        "Round",
        "Softplus",
        "Softsign",
        "Sqrt",
        "Log",
        "Atan",
        "Sinh",
        "Asinh",
        "Cast",
        "Max",
        "Min",
        "Mean",
        "Sum",
        "Add",
        "Sub",
        "Neg",
        "Where",
        "LeakyRelu",
        "Elu",
        "HardSigmoid",
        "Selu",
    }
)


def _cast_is_monotone(ctx: _Context) -> bool:
    """A cast to an integer type wraps around (or is undefined) outside the
    type's limits, so it is monotone only within them."""
    target = ctx.output_type()
    if target in (None, *FLOAT_TYPES):
        return True
    box = ctx.box(0)
    try:
        limits = np.iinfo(np.dtype(target))
    except (TypeError, ValueError):  # bool, strings
        return False
    if box is None:
        return False
    low, high = box.hull()
    return limits.min <= np.trunc(low) and np.trunc(high) <= limits.max


def _hull(ctx: _Context, signs: Mapping[int, int]) -> Box | None:
    """One interval over the data inputs, for outputs that are their values."""
    boxes = [ctx.box(index) for index in signs if ctx.name(index)]
    if not boxes or any(box is None for box in boxes):
        return None
    hulls = [box.hull() for box in boxes if box is not None]
    return Box.interval(min(h[0] for h in hulls), max(h[1] for h in hulls))


def _dropout(ctx: _Context) -> Result:
    """The identity in inference mode; training mode scales the output."""
    if ctx.name(2):
        training = ctx.constant(2)
        if training is None or training.size != 1 or bool(training.reshape(-1)[0]):
            return None
    return [ctx.box(0)]


def _evaluator(ctx: _Context):
    """The node alone as a model of the graph's opset, for onnx.reference."""
    from onnx.reference import ReferenceEvaluator

    node = ctx.node
    graph = helper.make_graph(
        [node],
        "node",
        [helper.make_value_info(name, TypeProto()) for name in node.input if name],
        [helper.make_value_info(name, TypeProto()) for name in node.output if name],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", ctx.opset)], ir_version=8
    )
    return ReferenceEvaluator(model)


# -- arithmetic ----------------------------------------------------------------


@_rule("Mul")
def _mul(ctx: _Context) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None:
        return None
    if ctx.name(0) == ctx.name(1):
        # x * x: the same element twice, a square (never negative).
        return _square(a)
    return _product(a, b)


@_rule("Div")
def _div(ctx: _Context) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    # Integer division truncates: the quotient may leave the real interval.
    if a is None or b is None or ctx.output_type() not in FLOAT_TYPES:
        return None
    if np.any((b.low <= 0) & (b.high >= 0)):
        return None
    return _product(a, Box(1.0 / b.high, 1.0 / b.low))


@_rule("Reciprocal")
def _reciprocal(ctx: _Context) -> Result:
    box = ctx.box(0)
    if box is None or np.any((box.low <= 0) & (box.high >= 0)):
        return None
    return Box(1.0 / box.high, 1.0 / box.low)


@_rule("Abs")
def _abs(ctx: _Context) -> Result:
    box = ctx.box(0)
    return None if box is None else _magnitude(box)


def _magnitude(box: Box) -> Box:
    """The bound of |x| per element."""
    low = np.where(box.low >= 0, box.low, np.where(box.high <= 0, -box.high, 0.0))
    return Box(low, np.maximum(np.abs(box.low), np.abs(box.high)))


def _square(box: Box) -> Box:
    magnitude = _magnitude(box)
    return Box(magnitude.low**2, magnitude.high**2)


def _product(a: Box, b: Box) -> Box:
    products = (a.low * b.low, a.low * b.high, a.high * b.low, a.high * b.high)
    return Box(np.minimum.reduce(products), np.maximum.reduce(products))


# -- linear ops ----------------------------------------------------------------


@_rule("MatMul")
def _matmul(ctx: _Context) -> Result:
    a, b = ctx.full(0), ctx.full(1)
    if a is None or b is None or a.low.ndim == 0 or b.low.ndim == 0:
        return None
    return _interval_matmul(a, b)


@_rule("Gemm")
def _gemm(ctx: _Context) -> Result:
    a, b = ctx.full(0), ctx.full(1)
    if a is None or b is None or a.low.ndim != 2 or b.low.ndim != 2:
        return None
    if ctx.attribute("transA", 0):
        a = Box(a.low.T, a.high.T)
    if ctx.attribute("transB", 0):
        b = Box(b.low.T, b.high.T)
    product = _interval_matmul(a, b)
    alpha = float(ctx.attribute("alpha", 1.0))  # type: ignore[arg-type]
    beta = float(ctx.attribute("beta", 1.0))  # type: ignore[arg-type]
    result = _product(product, Box.interval(alpha, alpha))
    if ctx.name(2) and beta != 0:
        c = ctx.box(2)
        if c is None:
            return None
        c = _product(c, Box.interval(beta, beta))
        result = Box(result.low + c.low, result.high + c.high)
    return result


def _interval_matmul(a: Box, b: Box) -> Box:
    """Midpoint-radius product: exact where one factor is a constant."""
    a_mid, a_rad = a.mid_rad()
    b_mid, b_rad = b.mid_rad()
    mid = np.matmul(a_mid, b_mid)
    rad = np.zeros_like(mid)
    if np.any(b_rad):
        rad = rad + np.matmul(np.abs(a_mid), b_rad)
    if np.any(a_rad):
        rad = rad + np.matmul(a_rad, np.abs(b_mid))
        if np.any(b_rad):
            rad = rad + np.matmul(a_rad, b_rad)
    return Box(mid - rad, mid + rad)


@_rule("Conv")
def _conv(ctx: _Context) -> Result:
    """Exact per element: the weights are constants, padding adds zeros."""
    x, weights = ctx.full(0), ctx.constant(1)
    if x is None or weights is None or x.low.ndim < 3:
        return None
    bias = ctx.constant(2) if ctx.name(2) else None
    if ctx.name(2) and bias is None:
        return None
    mid, rad = x.mid_rad()
    evaluator = _evaluator(ctx)
    names = [name for name in ctx.node.input if name]
    feeds = {names[0]: mid, names[1]: np.asarray(weights, np.float64)}
    if bias is not None:
        feeds[names[2]] = np.asarray(bias, np.float64)
    out_mid = np.asarray(evaluator.run(None, feeds)[0], np.float64)
    feeds = {names[0]: rad, names[1]: np.abs(np.asarray(weights, np.float64))}
    if bias is not None:
        feeds[names[2]] = np.zeros(bias.shape)
    out_rad = np.asarray(evaluator.run(None, feeds)[0], np.float64)
    return Box(out_mid - out_rad, out_mid + out_rad)


@_rule("BatchNormalization")
def _batch_normalization(ctx: _Context) -> Result:
    """Inference form: a per-channel affine map with constant coefficients."""
    x = ctx.full(0)
    values = [ctx.constant(index) for index in range(1, 5)]
    if x is None or x.low.ndim < 2 or any(item is None for item in values):
        return None
    if len([name for name in ctx.node.output if name]) > 1:
        return None  # training mode
    scale, bias, mean, var = (np.asarray(item, dtype=np.float64) for item in values)
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    channel = (1, -1) + (1,) * (x.low.ndim - 2)
    factor = (scale / np.sqrt(var + epsilon)).reshape(channel)
    offset = (bias - mean * scale / np.sqrt(var + epsilon)).reshape(channel)
    scaled = _product(x, Box(factor, factor))
    return Box(scaled.low + offset, scaled.high + offset)


# -- Softmax -------------------------------------------------------------------


@_rule("Softmax", "LogSoftmax")
def _softmax(ctx: _Context) -> Result:
    """Exact per element: x_i at its bound, every other x_j at the opposite
    one."""
    x = ctx.full(0)
    if x is None or x.low.ndim == 0:
        return None
    rank = x.low.ndim
    axis = int(ctx.attribute("axis", -1 if ctx.opset >= 13 else 1))  # type: ignore[arg-type]
    if not -rank <= axis < rank:
        return None
    axis %= rank
    shape = x.low.shape
    if ctx.opset < 13:
        # The trailing axes from ``axis`` on form one axis.
        flat = (int(np.prod(shape[:axis])), int(np.prod(shape[axis:])))
        low, high = x.low.reshape(flat), x.high.reshape(flat)
        axis = 1
    else:
        low, high = x.low, x.high
    log_low = low - _log_sum_with(low, high, axis)
    log_high = high - _log_sum_with(high, low, axis)
    log_low, log_high = log_low.reshape(shape), log_high.reshape(shape)
    if ctx.node.op_type == "LogSoftmax":
        return Box(log_low, np.minimum(log_high, 0.0))
    return Box(np.exp(log_low), np.minimum(np.exp(log_high), 1.0))


def _log_sum_with(own: np.ndarray, others: np.ndarray, axis: int) -> np.ndarray:
    """Per element i: log(exp(own_i) + sum over j != i of exp(others_j))."""
    shift = np.max(np.maximum(own, others), axis=axis, keepdims=True)
    total = np.sum(np.exp(others - shift), axis=axis, keepdims=True)
    rest = np.maximum(total - np.exp(others - shift), 0.0)
    return shift + np.log(np.exp(own - shift) + rest)


# -- helpers -------------------------------------------------------------------


def reduced_count(
    shape: tuple[int | str | None, ...], axis: int, opset: int
) -> int | None:
    """The number of elements a Softmax or LogSoftmax sums over: the axis
    from opset 13 on, the trailing axes from ``axis`` before."""
    rank = len(shape)
    if not -rank <= axis < rank:
        return None
    axis = axis + rank if axis < 0 else axis
    count = 1
    for dim in shape[axis:] if opset < 13 else shape[axis : axis + 1]:
        if not isinstance(dim, int) or dim <= 0:
            return None
        count *= dim
    return count
