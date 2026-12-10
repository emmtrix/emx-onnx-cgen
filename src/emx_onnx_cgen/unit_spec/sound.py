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
Pow, Sin, Cos, LayerNormalization and Attention have rules of their own;
the quantized MatMul and Conv ops dequantize, multiply in midpoint-radius
form and quantize again.
Other rules have modules of their own: the ops of ONNX Runtime exports
(``sound_contrib.py``), comparisons, logic and the ops that build masks
and indices (``sound_logic.py``), the activations that are not monotone
(``sound_activations.py``), the normalizations over groups of elements
(``sound_normalization.py``), the reductions that are not monotone, Hardmax
and CumProd (``sound_reductions.py``), the resampling ops
(``sound_spatial.py``), the quantized ops of ONNX Runtime
(``sound_quantized.py``), the recurrent ops (``sound_recurrent.py``) and
the experimental ops of the first opsets (``sound_experimental.py``).

A tensor whose shape is unknown keeps one interval for all elements (a box
of rank 0), as long as the ops keep their values within it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import onnx
from onnx import helper, numpy_helper
from shared.scalar_functions import onnx_scalar_functions

from .attributes import elem_type_name
from .coverage import EVERY_ATTRIBUTE, NodeAttributes, RuleRegistry
from .boxes import FLOAT_MAX, FLOAT_TYPES, Bound, Box, NodeContext, node_evaluator
from .zonotope import Zonotope, ZonotopePropagation

Result = Box | Sequence[Box | None] | None
Rule = Callable[[NodeContext], Result]
_RULES: RuleRegistry[Rule] = RuleRegistry("interval rule")


def _rule(
    *op_types: str, attributes: Iterable[str] | None, domain: str = ""
) -> Callable[[Rule], Rule]:
    """Register a rule for ``op_types`` of ``domain``, which handles
    ``attributes`` (``coverage.py``)."""

    def register(rule: Rule) -> Rule:
        _RULES.add(op_types, rule, attributes=attributes, domain=domain)
        return rule

    return register


def supported_ops() -> tuple[str, ...]:
    """The ops that interval propagation supports, with their domain unless
    it is the default one (``com.microsoft.FastGelu``)."""
    return tuple(
        sorted(f"{domain}.{op}" if domain else op for domain, op in _RULES.keys())
    )


def has_rule(op_type: str, domain: str) -> bool:
    return _RULES.registration(domain, op_type) is not None


def rule_gap(
    op_type: str,
    domain: str,
    opset: int | None,
    attributes: Mapping[str, object],
    inputs: Sequence[str] = (),
) -> str | None:
    """Why the interval rule for a node does not cover it (``coverage.py``)."""
    return _RULES.gap(op_type, domain, opset, attributes, inputs)


def sound_bounds(
    graph: onnx.GraphProto,
    inputs: Mapping[str, Bound],
    constants: Mapping[str, np.ndarray],
    shapes: Mapping[str, tuple[int | str | None, ...]],
    elem_types: Mapping[str, str | None],
    opset: int,
    *,
    zonotopes: bool = True,
) -> dict[str, Bound]:
    """The bound of every tensor of ``graph`` that follows from ``inputs``,
    including the constants (their exact min/max). With ``zonotopes``, the
    intersection of the interval and the zonotope bound (``zonotope.py``)."""
    boxes: dict[str, Box] = {
        name: Box.interval(low, high) for name, (low, high) in inputs.items()
    }
    propagation = ZonotopePropagation(graph) if zonotopes else None
    if propagation is not None:
        for name, box in boxes.items():
            propagation.add_input(
                name, box, _static(shapes.get(name)), elem_types.get(name)
            )
    for name, values in constants.items():
        box = _constant_box(values)
        if box is not None:
            boxes[name] = box
    subgraphs = Subgraphs(elem_types, opset)
    _propagate(graph, boxes, constants, shapes, elem_types, subgraphs, propagation)
    bounds = {name: box.hull() for name, box in boxes.items()}
    for name, box in subgraphs.bounds.items():
        low, high = box.hull()
        if name in bounds:
            low, high = min(low, bounds[name][0]), max(high, bounds[name][1])
        bounds[name] = (low, high)
    return bounds


def _propagate(
    graph: onnx.GraphProto,
    boxes: dict[str, Box],
    constants: Mapping[str, np.ndarray],
    shapes: Mapping[str, tuple[int | str | None, ...]],
    elem_types: Mapping[str, str | None],
    subgraphs: Subgraphs,
    propagation: ZonotopePropagation | None = None,
) -> None:
    """Adds the boxes of the outputs of the nodes of ``graph`` to ``boxes``."""
    opset = subgraphs.opset
    for node in graph.node:
        if not node.output or all(name in boxes for name in node.output if name):
            if propagation is not None:
                propagation.release(node)
            continue
        context = NodeContext(
            node, boxes, constants, shapes, elem_types, opset, subgraphs
        )
        with np.errstate(all="ignore"):
            rule = _RULES.lookup(
                node.op_type, node.domain, opset, NodeAttributes(node), node.input
            )
            results = _apply(rule, context)
            zonotope_results = (
                _apply(propagation.apply, context) if propagation is not None else []
            )
        for index, name in enumerate(node.output):
            if not name or name in boxes:
                continue
            box = results[index] if index < len(results) else None
            zonotope = (
                zonotope_results[index] if index < len(zonotope_results) else None
            )
            if zonotope is not None:
                box = (
                    zonotope.box()
                    if box is None
                    else _intersection(box, zonotope.box())
                )
            if box is None:
                continue
            box = _typed(_shaped(box, _static(shapes.get(name))), elem_types.get(name))
            if box is None:
                continue
            boxes[name] = box
            if propagation is not None:
                propagation.store(
                    name, zonotope, box, elem_types.get(name), _static(shapes.get(name))
                )
        if propagation is not None:
            propagation.release(node)


@dataclass(frozen=True)
class SubgraphRun:
    """The boxes after one run of a subgraph: those of the enclosing scopes
    and those of the subgraph's own tensors (``local``)."""

    boxes: Mapping[str, Box]
    shapes: Mapping[str, tuple[int | str | None, ...]]
    local: frozenset[str]
    # The tensors of the subgraphs of its nodes that their rules recorded.
    nested: Mapping[str, Box]

    def full(self, name: str) -> Box | None:
        """The box of ``name`` with one interval per element of its static
        shape; one interval for all elements where the shape is unknown."""
        box = self.boxes.get(name)
        shape = _static(self.shapes.get(name))
        if box is None or box.low.shape == shape:
            return box
        if shape is not None:
            try:
                return Box(
                    np.broadcast_to(box.low, shape), np.broadcast_to(box.high, shape)
                )
            except ValueError:
                return None
        return Box.interval(*box.hull())

    def tensors(self) -> dict[str, Box]:
        """The boxes of the tensors of the subgraph, nested ones included."""
        return {**self.nested, **{name: self.boxes[name] for name in self.local}}


class Subgraphs:
    """Runs the subgraphs of If, Loop and Scan on boxes, for their rules
    (``sound_control.py``), and keeps the bounds of the subgraphs' tensors
    that a rule confirms (``record``): a rule that gives up on a loop has
    seen only some of its iterations. What the rules of a subgraph's nodes
    record belongs to that run of the subgraph (``SubgraphRun.nested``), so
    that it counts only where the enclosing rule records the run."""

    def __init__(self, elem_types: Mapping[str, str | None], opset: int) -> None:
        self.elem_types = elem_types
        self.opset = opset
        self.bounds: dict[str, Box] = {}
        self._scopes: list[dict[str, Box]] = []

    def run(
        self,
        graph: onnx.GraphProto,
        ctx: NodeContext,
        inputs: Mapping[str, tuple[Box, tuple[int, ...] | None]],
        constants: Mapping[str, np.ndarray] | None = None,
    ) -> SubgraphRun:
        """``graph`` within the scope of ``ctx``'s node, its inputs bound by
        ``inputs`` (a box and its shape each) or ``constants``."""
        constants = constants or {}
        boxes = dict(ctx.boxes)
        values = dict(ctx.constants)
        shapes, elem_types = _local_types(graph, ctx.shapes, ctx.elem_types)
        for name, (box, shape) in inputs.items():
            boxes[name] = box
            shapes[name] = shape  # type: ignore[assignment]
        local_values = [
            (init.name, numpy_helper.to_array(init)) for init in graph.initializer
        ]
        local_values += _constant_nodes(graph)
        for name, value in [*constants.items(), *local_values]:
            values[name] = value
            shapes[name] = tuple(value.shape)
            box = _constant_box(value)
            if box is not None:
                boxes[name] = box
        outer = set(ctx.boxes) - set(inputs) - set(constants)
        self._scopes.append({})
        try:
            _propagate(graph, boxes, values, shapes, elem_types, self)
        finally:
            nested = self._scopes.pop()
        local = frozenset(name for name in boxes if name not in outer)
        return SubgraphRun(boxes, shapes, local, nested)

    def record(self, bounds: Mapping[str, Box]) -> None:
        target = self._scopes[-1] if self._scopes else self.bounds
        for name, box in bounds.items():
            known = target.get(name)
            target[name] = box if known is None else join(known, box)


def _local_types(
    graph: onnx.GraphProto,
    shapes: Mapping[str, tuple[int | str | None, ...]],
    elem_types: Mapping[str, str | None],
) -> tuple[dict, dict]:
    """The shapes and types of the enclosing scopes, with those of the
    tensors of ``graph`` from its own value infos: two sibling subgraphs
    may give one name to tensors of different shapes."""
    local_shapes, local_types = dict(shapes), dict(elem_types)
    for node in graph.node:
        for name in node.output:
            local_shapes.pop(name, None)
            local_types.pop(name, None)
    for info in (*graph.input, *graph.output, *graph.value_info):
        local_shapes.pop(info.name, None)
        local_types.pop(info.name, None)
        if not info.type.HasField("tensor_type"):
            continue
        tensor_type = info.type.tensor_type
        if tensor_type.elem_type:
            local_types[info.name] = elem_type_name(tensor_type.elem_type)
        if tensor_type.HasField("shape"):
            local_shapes[info.name] = tuple(
                dim.dim_value if dim.HasField("dim_value") else None
                for dim in tensor_type.shape.dim
            )
    return local_shapes, local_types


_CONSTANT_ATTRIBUTES = {
    "value_float": np.float32,
    "value_floats": np.float32,
    "value_int": np.int64,
    "value_ints": np.int64,
}


def _constant_nodes(graph: onnx.GraphProto) -> list[tuple[str, np.ndarray]]:
    """The numeric values of the Constant nodes of a subgraph (the main
    graph's are among the constants of the model)."""
    values = []
    for node in graph.node:
        if node.op_type != "Constant" or node.domain not in ("", "ai.onnx"):
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                values.append((node.output[0], numpy_helper.to_array(attr.t)))
            elif attr.name in _CONSTANT_ATTRIBUTES:
                value = np.asarray(
                    helper.get_attribute_value(attr), _CONSTANT_ATTRIBUTES[attr.name]
                )
                values.append((node.output[0], value))
    return values


def join(a: Box, b: Box) -> Box:
    """The union of two boxes: per element where their shapes match, else
    one interval."""
    if a.low.shape == b.low.shape:
        return Box(np.minimum(a.low, b.low), np.maximum(a.high, b.high))
    (a_low, a_high), (b_low, b_high) = a.hull(), b.hull()
    return Box.interval(min(a_low, b_low), max(a_high, b_high))


def _apply(rule: Callable | None, context: NodeContext) -> list:
    """The rule's result per output; none for a rule that fails."""
    if rule is None:
        return []
    try:
        result = rule(context)
    except Exception:  # noqa: BLE001 - a failed rule gives no bound
        # An op the evaluation does not cover (e.g. a broadcast the shapes
        # do not allow, or an attribute onnx.reference does not implement):
        # no bound, as for an op without a rule.
        return []
    if result is None:
        return []
    if isinstance(result, (Box, Zonotope)):
        return [result]
    return list(result)


def _intersection(a: Box, b: Box) -> Box:
    """Both bounds hold, so they overlap; where float rounding of two tight
    bounds crosses them, their union."""
    low, high = np.maximum(a.low, b.low), np.minimum(a.high, b.high)
    crossed = low > high
    if np.any(crossed):
        low = np.where(crossed, np.minimum(a.low, b.low), low)
        high = np.where(crossed, np.maximum(a.high, b.high), high)
    return Box(low, high)


def _static(shape: tuple[int | str | None, ...] | None) -> tuple[int, ...] | None:
    if shape is None or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
        return None
    return tuple(shape)  # type: ignore[arg-type]


def _shaped(box: Box, shape: tuple[int, ...] | None) -> Box:
    """``box`` in the shape of its tensor where it has its elements in
    another shape: onnx.reference gives some rank-0 results as ``(1,)``.
    Only axes of extent 1 may differ, so the elements keep their order."""
    if shape is None or box.low.shape == shape or box.high.shape != box.low.shape:
        return box
    if [dim for dim in box.low.shape if dim != 1] != [dim for dim in shape if dim != 1]:
        return box
    return Box(box.low.reshape(shape), box.high.reshape(shape))


def _constant_box(values: np.ndarray) -> Box | None:
    if values.dtype == np.bool_:
        values = values.view(np.uint8)  # 0 and 1, not copied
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
    value is infinite, so a bound beyond them does not hold. An empty
    tensor has no values to bound."""
    if box.low.size == 0 or box.high.size == 0 or not box.is_finite():
        return None
    if elem_type is None or elem_type in FLOAT_TYPES:
        low, high = box.hull()
        largest = FLOAT_MAX.get(elem_type or "float", FLOAT_MAX["float"])
        return box if -largest <= low and high <= largest else None
    if elem_type == "bool":
        # Every value is 0 or 1, whatever the rule.
        return Box(
            np.clip(np.floor(box.low), 0.0, 1.0), np.clip(np.ceil(box.high), 0.0, 1.0)
        )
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


def _scalar_signs() -> dict[str, Mapping[int, int] | None]:
    """The elementwise ops of a scalar function that is monotone in every
    argument (``ScalarFunction.monotonicity``)."""
    signs: dict[str, Mapping[int, int] | None] = {}
    for op_type, function in onnx_scalar_functions().items():
        monotonicity = function.monotonicity
        if monotonicity is None:
            continue
        # An increasing binary function folds increasingly over any number
        # of inputs (Sum, Max).
        increasing = len(monotonicity) > 1 and set(monotonicity) == {1}
        signs[op_type] = None if increasing else dict(enumerate(monotonicity))
    return signs


_SCALAR_SIGNS = _scalar_signs()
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
            "CenterCropPad",
            "ReverseSequence",
            "Compress",
            "Split",
            "ReduceMax",
            "ReduceMin",
            "ReduceMean",
            "ReduceSum",
            "ReduceLogSum",
            "ReduceLogSumExp",
            "CumSum",
            # Each output element is a sum of input elements.
            "Col2Im",
            "MaxPool",
            "AveragePool",
            "GlobalMaxPool",
            "GlobalAveragePool",
            "Clip",
            "Cast",
        ),
        _INCREASING_FIRST,
    ),
    # Every input is a data input.
    "Concat": None,
    "Where": {1: 1, 2: 1},
    # Each element is the off or the on value of input 2.
    "OneHot": {2: 1},
    **_SCALAR_SIGNS,
}
# Increasing only for these attribute values.
_NON_NEGATIVE_ATTRIBUTES = {
    "LeakyRelu": ("alpha", 0.01),
    "Elu": ("alpha", 1.0),
    "HardSigmoid": ("alpha", 0.2),
    # alpha 0 divides by zero: no finite bound.
    "Celu": ("alpha", 1.0),
    # Steps up from 0 to alpha at alpha.
    "ThresholdedRelu": ("alpha", 1.0),
}
# Increasing in input 0 for a constant positive scale (input 1) and a
# constant zero point; QuantizeLinear rounds and saturates, both monotone.
_POSITIVE_SCALE = ("QuantizeLinear", "DequantizeLinear")
# onnx.reference implements them from opset 19 on, which kept the integer
# semantics of the earlier versions and added float8 and block quantization.
_EVALUATION_OPSET = dict.fromkeys(_POSITIVE_SCALE, 19)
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
        "ReverseSequence",
        "Compress",
        "OneHot",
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


# onnx.reference evaluates the node with all its attributes; the attributes
# that would make an op decreasing are checked below.
@_rule(
    *_MONOTONE,
    *_NON_NEGATIVE_ATTRIBUTES,
    *_POSITIVE_SCALE,
    "Selu",
    "Shrink",
    "Dropout",
    attributes=EVERY_ATTRIBUTE,
)
def _monotone(ctx: NodeContext) -> Result:
    op_type = ctx.node.op_type
    if op_type in _POSITIVE_SCALE:
        scale = ctx.constant(1)
        if scale is None or not np.all(np.asarray(scale, np.float64) > 0):
            return None
    if op_type in _NON_NEGATIVE_ATTRIBUTES:
        name, default = _NON_NEGATIVE_ATTRIBUTES[op_type]
        if float(ctx.attribute(name, default)) < 0:  # type: ignore[arg-type]
            return None
    if op_type == "Selu" and (
        float(ctx.attribute("alpha", 1.0)) < 0  # type: ignore[arg-type]
        or float(ctx.attribute("gamma", 1.0)) < 0  # type: ignore[arg-type]
    ):
        return None
    if op_type == "Shrink" and float(ctx.attribute("bias", 0.0)) > float(  # type: ignore[arg-type]
        ctx.attribute("lambd", 0.5)  # type: ignore[arg-type]
    ):
        # The steps at -lambd and lambd go down for a bias above lambd.
        return None
    if op_type == "Dropout":
        return _dropout(ctx)
    if op_type == "Where" and ctx.constant(0) is None:
        return _where(ctx)
    if op_type == "Cast" and ctx.output_type() == "bool":
        return _nonzero(ctx.box(0))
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
        if op_type == "DequantizeLinear":
            low, high = _in_type(low, high, ctx.elem_types.get(ctx.name(index)))
        else:
            low, high = np.asarray(low, np.float64), np.asarray(high, np.float64)
        feeds_low[ctx.name(index)] = np.ascontiguousarray(low)
        feeds_high[ctx.name(index)] = np.ascontiguousarray(high)
    evaluator = node_evaluator(ctx, max(ctx.opset, _EVALUATION_OPSET.get(op_type, 0)))
    lows = evaluator.run(None, feeds_low)
    highs = evaluator.run(None, feeds_high)
    results: list[Box | None] = []
    for low, high in zip(lows, highs):
        low, high = np.asarray(low, np.float64), np.asarray(high, np.float64)
        results.append(Box(np.minimum(low, high), np.maximum(low, high)))
    if op_type in ("MaxPool",):
        return results[:1]  # the indices output is not a value
    if op_type == "QuantizeLinear":
        return _one_step_wider(results[0], ctx.output_type())
    return results


def _one_step_wider(box: Box | None, elem_type: str | None) -> Box | None:
    """The evaluation divides in float64; a float32 division can round a
    quotient near .5 to the other integer, one step away (saturation keeps
    the limits of the type)."""
    if box is None:
        return None
    try:
        limits = np.iinfo(np.dtype(elem_type or ""))
    except (TypeError, ValueError):  # float8 and 4-bit types
        return None
    return Box(
        np.clip(box.low - 1, limits.min, limits.max),
        np.clip(box.high + 1, limits.min, limits.max),
    )


_ELEMENTWISE = frozenset(
    {
        *_SCALAR_SIGNS,
        "Identity",
        "Clip",
        "Cast",
        "Where",
        "LeakyRelu",
        "Elu",
        "HardSigmoid",
        "Selu",
        "Celu",
        "ThresholdedRelu",
        "Shrink",
    }
)


def _cast_is_monotone(ctx: NodeContext) -> bool:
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


def _in_type(
    low: np.ndarray, high: np.ndarray, elem_type: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Bounds of an integer input in its type, which DequantizeLinear
    requires, within the type's limits (no value lies beyond them). Other
    ops get float64: integer arithmetic would wrap around, and ``_typed``
    drops such bounds instead."""
    try:
        dtype = np.dtype(elem_type or "")
    except TypeError:
        dtype = np.dtype(np.float64)
    if not np.issubdtype(dtype, np.integer):
        return np.asarray(low, np.float64), np.asarray(high, np.float64)
    limits = np.iinfo(dtype)
    low = np.clip(np.ceil(low), limits.min, limits.max)
    high = np.clip(np.floor(high), limits.min, limits.max)
    return low.astype(dtype), high.astype(dtype)


def _hull(ctx: NodeContext, signs: Mapping[int, int]) -> Box | None:
    """One interval over the data inputs, for outputs that are their values."""
    boxes = [ctx.box(index) for index in signs if ctx.name(index)]
    if not boxes or any(box is None for box in boxes):
        return None
    hulls = [box.hull() for box in boxes if box is not None]
    return Box.interval(min(h[0] for h in hulls), max(h[1] for h in hulls))


def _where(ctx: NodeContext) -> Result:
    """The bound of the input the condition picks where its bound decides
    it (``[1..1]`` or ``[0..0]``), else of both."""
    condition, x, y = ctx.box(0), ctx.box(1), ctx.box(2)
    if condition is None or x is None or y is None:
        return _hull(ctx, {1: 1, 2: 1})
    true, false = condition.low >= 1, condition.high <= 0
    return Box(
        np.where(true, x.low, np.where(false, y.low, np.minimum(x.low, y.low))),
        np.where(true, x.high, np.where(false, y.high, np.maximum(x.high, y.high))),
    )


def _nonzero(box: Box | None) -> Box | None:
    """Cast to bool: true where no value within the bounds is zero, false
    where all are."""
    if box is None:
        return None
    zero = (box.low == 0) & (box.high == 0)
    return Box(
        np.asarray((box.low > 0) | (box.high < 0), np.float64),
        np.asarray(~zero, np.float64),
    )


def _dropout(ctx: NodeContext) -> Result:
    """The identity in inference mode; training mode scales the output."""
    if ctx.name(2):
        training = ctx.constant(2)
        if training is None or training.size != 1 or bool(training.reshape(-1)[0]):
            return None
    return [ctx.box(0)]


# -- arithmetic ----------------------------------------------------------------


@_rule("Mul", attributes=())
def _mul(ctx: NodeContext) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    if a is None or b is None:
        return None
    if ctx.name(0) == ctx.name(1):
        # x * x: the same element twice, a square (never negative).
        return _square(a)
    return _product(a, b)


@_rule("Div", attributes=())
def _div(ctx: NodeContext) -> Result:
    a, b = ctx.box(0), ctx.box(1)
    # Integer division truncates: the quotient may leave the real interval.
    if a is None or b is None or ctx.output_type() not in FLOAT_TYPES:
        return None
    if np.any((b.low <= 0) & (b.high >= 0)):
        return None
    return _product(a, Box(1.0 / b.high, 1.0 / b.low))


@_rule("Reciprocal", attributes=())
def _reciprocal(ctx: NodeContext) -> Result:
    box = ctx.box(0)
    if box is None or np.any((box.low <= 0) & (box.high >= 0)):
        return None
    return Box(1.0 / box.high, 1.0 / box.low)


@_rule("Abs", attributes=())
def _abs(ctx: NodeContext) -> Result:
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


@_rule("Pow", attributes=())
def _pow(ctx: NodeContext) -> Result:
    """x ** p for a constant exponent: monotone in x on either side of 0, so
    the extremes lie at the bounds or at 0; an odd negative power is
    unbounded around 0, a fractional one undefined below it."""
    base, exponent = ctx.box(0), ctx.constant(1)
    if base is None or exponent is None or ctx.output_type() not in FLOAT_TYPES:
        return None
    power = np.asarray(exponent, np.float64)
    integral = power == np.round(power)
    if np.any(~integral & (base.low < 0)):
        return None
    candidates = [np.power(base.low, power), np.power(base.high, power)]
    spans_zero = (base.low <= 0) & (base.high >= 0)
    candidates.append(np.where(spans_zero, np.power(0.0, power), candidates[0]))
    low = np.minimum.reduce(candidates)
    high = np.maximum.reduce(candidates)
    odd_negative = integral & (power < 0) & (np.abs(power) % 2 == 1)
    low = np.where(odd_negative & spans_zero, -np.inf, low)
    return Box(low, high)


# Per op: where the function has its maximum and its minimum, modulo 2 pi.
_PERIODIC = {"Sin": (np.sin, np.pi / 2), "Cos": (np.cos, 0.0)}


@_rule(*_PERIODIC, attributes=())
def _periodic(ctx: NodeContext) -> Result:
    """The values at the bounds, and 1 or -1 where a maximum or minimum of
    the period lies between them."""
    box = ctx.box(0)
    if box is None:
        return None
    function, top = _PERIODIC[ctx.node.op_type]
    at_low, at_high = function(box.low), function(box.high)
    low, high = np.minimum(at_low, at_high), np.maximum(at_low, at_high)
    high = np.where(_reaches(box, top), 1.0, high)
    low = np.where(_reaches(box, top + np.pi), -1.0, low)
    return Box(low, high)


def _reaches(box: Box, phase: float) -> np.ndarray:
    """Whether ``phase + 2 pi k`` lies within the bounds for some k."""
    turn = 2 * np.pi
    first = phase + turn * np.ceil((box.low - phase) / turn)
    return (first <= box.high) | (box.high - box.low >= turn)


# -- linear ops ----------------------------------------------------------------


@_rule("MatMul", attributes=())
def _matmul(ctx: NodeContext) -> Result:
    a, b = ctx.full(0), ctx.full(1)
    if a is None or b is None or a.low.ndim == 0 or b.low.ndim == 0:
        return None
    return _interval_matmul(a, b)


# broadcast (before opset 7): C broadcasts as numpy does, which the rule
# does for any value.
@_rule("Gemm", attributes=("alpha", "beta", "transA", "transB", "broadcast"))
def _gemm(ctx: NodeContext) -> Result:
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


@_rule("Conv", attributes=EVERY_ATTRIBUTE)  # evaluated as a Conv
def _conv(ctx: NodeContext) -> Result:
    """Exact per element: the weights are constants, padding adds zeros."""
    x, weights = ctx.full(0), ctx.constant(1)
    bias = ctx.constant(2) if ctx.name(2) else None
    if x is None or weights is None or (ctx.name(2) and bias is None):
        return None
    return _conv_box(ctx, x, weights, bias)


def _conv_box(
    ctx: NodeContext,
    x: Box,
    weights: np.ndarray,
    bias: np.ndarray | None,
    op_type: str = "Conv",
) -> Box | None:
    """A Conv (or ConvTranspose) with the attributes of the node (also
    ConvInteger and QLinearConv, which share them), in midpoint-radius
    form."""
    if x.low.ndim < 3:
        return None
    inputs = ["x", "w", "b"] if bias is not None else ["x", "w"]
    node = helper.make_node(op_type, inputs, ["y"])
    node.attribute.extend(ctx.node.attribute)
    evaluator = node_evaluator(replace(ctx, node=node))
    mid, rad = x.mid_rad()
    weights = np.asarray(weights, np.float64)
    feeds = {"x": mid, "w": weights}
    if bias is not None:
        feeds["b"] = np.asarray(bias, np.float64)
    out_mid = np.asarray(evaluator.run(None, feeds)[0], np.float64)
    feeds = {"x": rad, "w": np.abs(weights)}
    if bias is not None:
        feeds["b"] = np.zeros(bias.shape)
    out_rad = np.asarray(evaluator.run(None, feeds)[0], np.float64)
    return Box(out_mid - out_rad, out_mid + out_rad)


# -- quantized MatMul and Conv ---------------------------------------------------


@_rule("MatMulInteger", attributes=())
def _matmul_integer(ctx: NodeContext) -> Result:
    """``(a - a_zero_point) @ (b - b_zero_point)``; the zero points may be
    computed (DynamicQuantizeLinear)."""
    a = _shifted(ctx, 0, 2, per_row=True)
    b = _shifted(ctx, 1, 3, per_row=False)
    if a is None or b is None or a.low.ndim == 0 or b.low.ndim == 0:
        return None
    return _interval_matmul(a, b)


@_rule("QLinearMatMul", attributes=())
def _qlinear_matmul(ctx: NodeContext) -> Result:
    a = _dequantized(ctx, 0, 1, 2, per_row=True)
    b = _dequantized(ctx, 3, 4, 5, per_row=False)
    if a is None or b is None or a.low.ndim == 0 or b.low.ndim == 0:
        return None
    return _requantized(ctx, _interval_matmul(a, b), 6, 7)


@_rule("ConvInteger", attributes=EVERY_ATTRIBUTE)  # evaluated as a Conv
def _conv_integer(ctx: NodeContext) -> Result:
    x = _shifted(ctx, 0, 2, per_row=False)
    weights = _constant_weights(ctx, 1, 3)
    if x is None or weights is None:
        return None
    return _conv_box(ctx, x, weights, None)


@_rule("QLinearConv", attributes=EVERY_ATTRIBUTE)  # evaluated as a Conv
def _qlinear_conv(ctx: NodeContext) -> Result:
    x = _dequantized(ctx, 0, 1, 2, per_row=False)
    weights = _constant_weights(ctx, 3, 5)
    x_scale, w_scale = _positive(ctx, 1), _positive(ctx, 4)
    if x is None or weights is None or x_scale is None or w_scale is None:
        return None
    w_scale = _per_channel(w_scale, weights.ndim)
    bias = None
    if ctx.name(8):
        bias = ctx.constant(8)
        if bias is None:
            return None
        bias = np.asarray(bias, np.float64) * x_scale * w_scale.reshape(-1)
    real = _conv_box(ctx, x, weights * w_scale, bias)
    return None if real is None else _requantized(ctx, real, 6, 7)


@_rule("DynamicQuantizeLinear", attributes=())
def _dynamic_quantize_linear(ctx: NodeContext) -> Result:
    """y and its zero point are uint8. The scale is
    ``(max(0, max x) - min(0, min x)) / 255``: the largest element is at
    least the largest lower bound, the smallest at most the smallest upper
    bound."""
    x = ctx.box(0)
    if x is None:
        return None
    largest = (float(np.max(x.low)), float(np.max(x.high)))
    smallest = (float(np.min(x.low)), float(np.min(x.high)))
    spread = (
        max(0.0, largest[0]) - min(0.0, smallest[1]),
        max(0.0, largest[1]) - min(0.0, smallest[0]),
    )
    if smallest[0] >= 0:
        zero_point = Box.interval(0, 0)
    elif largest[1] <= 0:
        zero_point = Box.interval(255, 255)
    else:
        zero_point = Box.interval(0, 255)
    return [
        Box.interval(0, 255),
        Box.interval(spread[0] / 255, spread[1] / 255),
        zero_point,
    ]


def _shifted(ctx: NodeContext, index: int, zero_index: int, *, per_row: bool):
    """Input ``index`` minus its zero point, in float64 (integer arithmetic
    would wrap around). A 1-D zero point of the first factor of a matrix
    product is per row."""
    box = ctx.full(index)
    if box is None:
        return None
    low = np.asarray(box.low, np.float64)
    # Constant weights: one float64 copy for both bounds.
    high = low if box.high is box.low else np.asarray(box.high, np.float64)
    if not ctx.name(zero_index):
        return Box(low, high)
    zero = ctx.box(zero_index)
    if zero is None:
        return None
    zero_low = np.asarray(zero.low, np.float64)
    zero_high = np.asarray(zero.high, np.float64)
    if per_row and zero_low.ndim == 1 and low.ndim >= 2:
        zero_low, zero_high = zero_low.reshape(-1, 1), zero_high.reshape(-1, 1)
    return Box(low - zero_high, high - zero_low)


def _dequantized(
    ctx: NodeContext, index: int, scale_index: int, zero_index: int, *, per_row: bool
) -> Box | None:
    """``(x - zero_point) * scale`` for a constant positive scale."""
    shifted = _shifted(ctx, index, zero_index, per_row=per_row)
    scale = _positive(ctx, scale_index)
    if shifted is None or scale is None:
        return None
    if per_row and scale.ndim == 1 and shifted.low.ndim >= 2:
        scale = scale.reshape(-1, 1)
    return Box(shifted.low * scale, shifted.high * scale)


def _constant_weights(
    ctx: NodeContext, index: int, zero_index: int
) -> np.ndarray | None:
    """Constant Conv weights minus their (per output channel) zero point."""
    weights = ctx.constant(index)
    if weights is None:
        return None
    weights = np.asarray(weights, np.float64)
    if not ctx.name(zero_index):
        return weights
    zero = ctx.constant(zero_index)
    if zero is None:
        return None
    return weights - _per_channel(np.asarray(zero, np.float64), weights.ndim)


def _per_channel(values: np.ndarray, rank: int) -> np.ndarray:
    """A 1-D parameter along the output channels of Conv weights."""
    return values.reshape((-1,) + (1,) * (rank - 1)) if values.ndim == 1 else values


def _positive(ctx: NodeContext, index: int) -> np.ndarray | None:
    scale = ctx.constant(index)
    if scale is None:
        return None
    scale = np.asarray(scale, np.float64)
    return scale if np.all(scale > 0) else None


def _requantized(
    ctx: NodeContext, real: Box, scale_index: int, zero_index: int
) -> Box | None:
    """``saturate(round(real / scale) + zero_point)`` to the output type,
    one step wider for the rounding of the kernel's float arithmetic."""
    scale = _positive(ctx, scale_index)
    zero = ctx.constant(zero_index) if ctx.name(zero_index) else np.zeros(())
    if scale is None or zero is None:
        return None
    zero = np.asarray(zero, np.float64)
    low = np.rint(real.low / scale) + zero
    high = np.rint(real.high / scale) + zero
    return _one_step_wider(Box(low, high), ctx.output_type())


# Inference form only: training_mode = 1 normalizes with the batch
# statistics, spatial = 0 (before opset 9) per element.
@_rule("BatchNormalization", attributes=("epsilon", "momentum"))
def _batch_normalization(ctx: NodeContext) -> Result:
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


@_rule("Softmax", "LogSoftmax", attributes=("axis",))
def _softmax(ctx: NodeContext) -> Result:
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


# -- normalization and attention -------------------------------------------------


@_rule("LayerNormalization", attributes=("axis", "epsilon", "stash_type"))
def _layer_normalization(ctx: NodeContext) -> Result:
    x = ctx.full(0)
    scale = ctx.box(1)
    bias = ctx.box(2) if ctx.name(2) else None
    if x is None or scale is None or (ctx.name(2) and bias is None):
        return None
    axis = int(ctx.attribute("axis", -1))  # type: ignore[arg-type]
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    return layer_normalized(x, axis, epsilon, scale, bias)


def layer_normalized(
    x: Box, axis: int, epsilon: float, scale: Box, bias: Box | None
) -> list[Box] | None:
    """The bounds of LayerNormalization of ``x`` over the axes from ``axis``
    on: Y, Mean and InvStdDev.

    Per element, ``d = x_i - mean`` from the box exactly; since the
    variance is at least ``d**2 / (n - 1)``, the normalized value is at most
    ``g(|d|) = |d| / sqrt(d**2 / (n - 1) + epsilon)`` in magnitude, with the
    sign of d (and below sqrt(n - 1))."""
    rank = x.low.ndim
    if rank == 0 or not -rank <= axis < rank:
        return None
    axis %= rank
    shape = x.low.shape
    count = int(np.prod(shape[axis:]))
    if count == 0:
        return None
    rows = (int(np.prod(shape[:axis])), count)
    low, high = x.low.reshape(rows), x.high.reshape(rows)
    sum_low = low.sum(axis=1, keepdims=True)
    sum_high = high.sum(axis=1, keepdims=True)
    d_low, d_high = deviation_from_mean(low, high)
    normalized = Box(
        -_normalized_magnitude(np.maximum(-d_low, 0.0), count, epsilon),
        _normalized_magnitude(np.maximum(d_high, 0.0), count, epsilon),
    )
    normalized = Box(normalized.low.reshape(shape), normalized.high.reshape(shape))
    y = _product(normalized, scale)
    if bias is not None:
        y = Box(y.low + bias.low, y.high + bias.high)
    stats_shape = shape[:axis] + (1,) * (rank - axis)
    mean = Box(
        (sum_low / count).reshape(stats_shape), (sum_high / count).reshape(stats_shape)
    )
    # Popoviciu: the variance is at most a quarter of the squared range.
    spread = high.max(axis=1, keepdims=True) - low.min(axis=1, keepdims=True)
    largest_variance = (spread / 2) ** 2
    inverse = Box(
        (1.0 / np.sqrt(largest_variance + epsilon)).reshape(stats_shape),
        np.full(stats_shape, 1.0 / np.sqrt(epsilon) if epsilon > 0 else np.inf),
    )
    return [y, mean, inverse]


def deviation_from_mean(
    low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The exact bounds of ``x_i - mean`` per element of rows (the last
    axis) with the bounds ``low`` and ``high``."""
    count = low.shape[-1]
    sum_low = low.sum(axis=-1, keepdims=True)
    sum_high = high.sum(axis=-1, keepdims=True)
    share = 1.0 - 1.0 / count
    # x_i - mean = (1 - 1/n) x_i - (sum of the other elements) / n
    return (
        share * low - (sum_high - high) / count,
        share * high - (sum_low - low) / count,
    )


def _normalized_magnitude(distance: np.ndarray, count: int, epsilon: float):
    """The largest |x_i - mean| / sqrt(variance + epsilon) for a distance
    from the mean of at most ``distance``."""
    if count == 1:
        return np.zeros_like(distance)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = distance / np.sqrt(distance**2 / (count - 1) + epsilon)
    return np.where(distance > 0, np.minimum(value, np.sqrt(count - 1)), 0.0)


# Inputs of Attention that can mask every key of a query row, whose output
# row is then 0: attn_mask and nonpad_kv_seqlen.
_ATTENTION_MASKS = (3, 6)


# The output is a convex combination of the values for any scaling, softcap,
# precision and causal mask; qk_matmul_output_mode selects output 3, which
# the rule does not bound.
@_rule("Attention", attributes=EVERY_ATTRIBUTE)
def _attention(ctx: NodeContext) -> Result:
    """The softmax weights are a convex combination: each output element
    lies within the values of its head and column over all keys (and 0 for
    a fully masked row). The present key/value are the concatenations."""
    q_shape = ctx.static_shape(0)
    if q_shape is None or len(q_shape) not in (3, 4):
        return None
    if len(q_shape) == 4:
        q_heads, q_length, kv_heads = q_shape[1], q_shape[2], None
    else:
        q_heads, q_length = int(ctx.attribute("q_num_heads", 0)), q_shape[1]  # type: ignore[arg-type]
        kv_heads = int(ctx.attribute("kv_num_heads", 0))  # type: ignore[arg-type]
        if q_heads <= 0 or kv_heads <= 0:
            return None
    keys, values = (_cache(ctx, index, kv_heads) for index in (1, 2))
    if values is None or q_heads % values.low.shape[1]:
        return [None, keys, values]
    group = q_heads // values.low.shape[1]
    low = np.repeat(values.low.min(axis=2, keepdims=True), group, axis=1)
    high = np.repeat(values.high.max(axis=2, keepdims=True), group, axis=1)
    windows = [
        ctx.attribute(name, -1) for name in ("left_window_size", "right_window_size")
    ]
    if any(ctx.name(index) for index in _ATTENTION_MASKS) or any(
        int(size) >= 0
        for size in windows  # type: ignore[call-overload]
    ):
        low, high = np.minimum(low, 0.0), np.maximum(high, 0.0)
    y_shape = (low.shape[0], q_heads, q_length, low.shape[3])
    low, high = np.broadcast_to(low, y_shape), np.broadcast_to(high, y_shape)
    if len(q_shape) == 3:
        low, high = _merge_heads(low), _merge_heads(high)
    return [Box(low, high), keys, values]


def _cache(ctx: NodeContext, index: int, heads: int | None) -> Box | None:
    """K or V (input 1 or 2) as (batch, heads, length, size), after its past
    (input 4 or 5); ``heads`` splits a 3-D input."""
    box = ctx.full(index)
    if box is None:
        return None
    if heads is not None:
        box = _heads(box, heads)
    elif box.low.ndim != 4:
        return None
    if box is None or not ctx.name(index + 3):
        return box
    past = ctx.full(index + 3)
    if past is None or past.low.ndim != 4:
        return None
    return Box(
        np.concatenate([past.low, box.low], axis=2),
        np.concatenate([past.high, box.high], axis=2),
    )


def _heads(box: Box, heads: int) -> Box | None:
    """(batch, length, heads * size) as (batch, heads, length, size)."""
    if box.low.ndim != 3 or box.low.shape[2] % heads:
        return None
    batch, length, hidden = box.low.shape
    split = (batch, length, heads, hidden // heads)
    return Box(
        box.low.reshape(split).transpose(0, 2, 1, 3),
        box.high.reshape(split).transpose(0, 2, 1, 3),
    )


def _merge_heads(values: np.ndarray) -> np.ndarray:
    batch, heads, length, size = values.shape
    return values.transpose(0, 2, 1, 3).reshape(batch, length, heads * size)


# The rules of the other modules register themselves.
from . import (  # noqa: E402, F401
    sound_activations,
    sound_contrib,
    sound_control,
    sound_experimental,
    sound_logic,
    sound_normalization,
    sound_quantized,
    sound_recurrent,
    sound_reductions,
    sound_spatial,
)
