"""Zonotope bounds of the tensors of a model (affine arithmetic, DeepZ).

A zonotope keeps every element as an affine form ``c + sum_i g_i * e_i`` of
noise symbols ``e_i`` in ``[-1..1]``: one symbol per element of the graph
inputs, and new ones where an op is not affine. Elements that depend on the
same inputs keep that dependency, so ``x - x`` is 0 and a layer that mixes
the elements does not add up their widths as interval propagation does.

Affine ops are exact: the data movement ops (Reshape, Transpose, Gather,
Slice, Concat, Pad, ...), Add, Sub, Sum, Mean, Neg, BatchNormalization,
and MatMul, Gemm, Conv, AveragePool and the reductions ReduceSum and
ReduceMean where the weights are constants. Mul and MatMul of two
zonotopes, Softmax and the nonlinear unary ops get a relaxation: an affine
form plus a new symbol per element for the error. Relu takes the
minimal-area band of DeepZ, the monotone smooth ops (Sigmoid, Tanh, Exp,
...) the slope of their smallest derivative over the input bounds.

``sound.sound_bounds`` runs this next to interval propagation and keeps the
intersection of both bounds; an op without a zonotope rule continues from
its interval bound, with a new symbol per element. A zonotope is kept only
while its generators fit into ``MAX_GENERATOR_ENTRIES``: beyond, the
smallest generators are merged into a box (order reduction), and tensors
with more elements than that allows (images) keep their interval bounds.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from typing import Callable, Iterable, Sequence

import numpy as np
import onnx

from .boxes import FLOAT_TYPES, Box, NodeContext, node_evaluator
from .coverage import EVERY_ATTRIBUTE, NodeAttributes, RuleRegistry
from .normalized_bounds import normalized_bounds

# Generators (symbols x elements) of one tensor, about 32 MB in float64.
MAX_GENERATOR_ENTRIES = 4_000_000
# A rule may build generators this many times larger before order reduction.
_TEMPORARY_FACTOR = 4
# Multiplications for the coefficients of every pair of symbols of a MatMul
# of two zonotopes; beyond, a looser bound per element of the inner axis.
_PAIR_OPERATIONS = 2**28


class _TooLarge(Exception):
    """The generators of a result would exceed the budget."""


def _reserve(rows: int, shape: tuple[int, ...]) -> None:
    """Raise before allocating generators beyond the budget."""
    if rows * int(np.prod(shape)) > _TEMPORARY_FACTOR * MAX_GENERATOR_ENTRIES:
        raise _TooLarge


@dataclass(frozen=True)
class Zonotope:
    center: np.ndarray
    # The noise symbols the generators belong to, sorted and unique.
    ids: np.ndarray
    # One generator per symbol: shape (len(ids), *center.shape).
    gens: np.ndarray

    @staticmethod
    def constant(values: np.ndarray) -> Zonotope:
        center = np.asarray(values, dtype=np.float64)
        return Zonotope(center, _NO_IDS, np.zeros((0, *center.shape)))

    @property
    def shape(self) -> tuple[int, ...]:
        return self.center.shape

    def radius(self) -> np.ndarray:
        return np.abs(self.gens).sum(axis=0)

    def box(self) -> Box:
        radius = self.radius()
        return Box(self.center - radius, self.center + radius)

    def affine(self, scale: np.ndarray | float, offset: np.ndarray | float) -> Zonotope:
        """``scale * z + offset``, elementwise with broadcasting."""
        center = self.center * scale + offset
        _reserve(len(self.ids), center.shape)
        gens = _expanded(self.gens, center.shape) * scale
        return Zonotope(center, self.ids, np.ascontiguousarray(gens))


def _expanded(gens: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Generators broadcast to ``shape``, the symbol axis kept in front."""
    rank = gens.ndim - 1
    aligned = gens.reshape(gens.shape[0], *(1,) * (len(shape) - rank), *gens.shape[1:])
    return np.broadcast_to(aligned, (gens.shape[0], *shape))


_NO_IDS = np.zeros(0, dtype=np.int64)


class _Symbols:
    """Hands out new noise symbols."""

    def __init__(self) -> None:
        self._next = 0

    def take(self, count: int) -> np.ndarray:
        ids = np.arange(self._next, self._next + count, dtype=np.int64)
        self._next += count
        return ids


def _align(zonotopes: Sequence[Zonotope]) -> tuple[np.ndarray, list[np.ndarray]]:
    """The union of the symbols, and every generator matrix over it."""
    ids = reduce(np.union1d, [z.ids for z in zonotopes], _NO_IDS).astype(np.int64)
    result = []
    for z in zonotopes:
        if np.array_equal(z.ids, ids):
            result.append(z.gens)
            continue
        _reserve(len(ids), z.shape)
        gens = np.zeros((len(ids), *z.shape))
        gens[np.searchsorted(ids, z.ids)] = z.gens
        result.append(gens)
    return ids, result


def _with_noise(
    center: np.ndarray,
    ids: np.ndarray,
    gens: np.ndarray,
    radius: np.ndarray,
    symbols: _Symbols,
) -> Zonotope:
    """The affine form plus a new symbol of ``radius`` per element."""
    radius = np.broadcast_to(radius, center.shape)
    positions = np.flatnonzero(radius > 0)
    if positions.size == 0:
        return Zonotope(center, ids, gens)
    _reserve(len(ids) + positions.size, center.shape)
    new = np.zeros((positions.size, center.size))
    new[np.arange(positions.size), positions] = radius.reshape(-1)[positions]
    return Zonotope(
        center,
        np.concatenate([ids, symbols.take(positions.size)]),
        np.concatenate([gens, new.reshape(positions.size, *center.shape)]),
    )


def _from_box(box: Box, symbols: _Symbols) -> Zonotope:
    mid, rad = box.mid_rad()
    mid = np.asarray(mid, dtype=np.float64)
    return _with_noise(mid, _NO_IDS, np.zeros((0, *mid.shape)), rad, symbols)


def _fit(z: Zonotope, symbols: _Symbols) -> Zonotope | None:
    """Order reduction: within the budget, the largest generators stay and
    the others become a box with one new symbol per element."""
    size = max(z.center.size, 1)
    if len(z.ids) * size <= MAX_GENERATOR_ENTRIES:
        return z
    keep = MAX_GENERATOR_ENTRIES // size - size
    if keep < 0:
        return None
    flat = np.abs(z.gens.reshape(len(z.ids), -1))
    order = np.argsort(-flat.sum(axis=1), kind="stable")
    kept = np.sort(order[:keep])
    rest = np.ones(len(z.ids), dtype=bool)
    rest[kept] = False
    radius = flat[rest].sum(axis=0).reshape(z.shape)
    return _with_noise(z.center, z.ids[kept], z.gens[kept], radius, symbols)


# -- propagation -------------------------------------------------------------


class ZonotopePropagation:
    """The zonotopes of the tensors of one graph, while they are needed."""

    def __init__(self, graph: onnx.GraphProto) -> None:
        self._symbols = _Symbols()
        self._zonotopes: dict[str, Zonotope] = {}
        self._uses = Counter(name for node in graph.node for name in node.input)

    def add_input(
        self,
        name: str,
        box: Box,
        shape: tuple[int, ...] | None,
        elem_type: str | None,
    ) -> None:
        if shape is None or elem_type not in FLOAT_TYPES:
            return
        try:
            full = Box(
                np.broadcast_to(box.low, shape), np.broadcast_to(box.high, shape)
            )
        except ValueError:
            return
        self._store_box(name, full)

    def apply(self, ctx: NodeContext) -> list[Zonotope | None]:
        """The zonotope of each output of the node, where a rule gives one."""
        node = ctx.node
        rule = _RULES.lookup(
            node.op_type, node.domain, ctx.opset, NodeAttributes(node), node.input
        )
        if rule is None or ctx.output_type() not in (None, *FLOAT_TYPES):
            return []
        try:
            result = rule(_ZContext(ctx, self))
        except _TooLarge:
            return []
        if result is None:
            return []
        return [result] if isinstance(result, Zonotope) else list(result)

    def store(
        self,
        name: str,
        zonotope: Zonotope | None,
        box: Box,
        elem_type: str | None,
        shape: tuple[int, ...] | None,
    ) -> None:
        """Keep the zonotope of a node output; without one, the box with a
        new symbol per element."""
        if elem_type not in (None, *FLOAT_TYPES) or self._uses[name] == 0:
            return
        if zonotope is None:
            if shape is None:
                if box.low.ndim == 0 and box.high.ndim == 0:
                    return  # unknown shape: one interval for all elements
            elif box.low.shape != shape or box.high.shape != shape:
                # A box of a lower rank or with extents 1 (a rule's result
                # broadcasts like the op) holds for the elements it
                # broadcasts to.
                try:
                    box = Box(
                        np.broadcast_to(box.low, shape),
                        np.broadcast_to(box.high, shape),
                    )
                except ValueError:
                    return
            self._store_box(name, box)
            return
        self._store(name, zonotope)

    def release(self, node: onnx.NodeProto) -> None:
        """Drop the zonotopes the node was the last reader of."""
        for name in node.input:
            self._uses[name] -= 1
            if self._uses[name] <= 0:
                self._zonotopes.pop(name, None)

    def get(self, name: str) -> Zonotope | None:
        return self._zonotopes.get(name)

    def _store_box(self, name: str, box: Box) -> None:
        size = int(np.prod(np.shape(box.low)))
        if size * size > MAX_GENERATOR_ENTRIES:
            return  # too many elements: the interval bound only
        try:
            self._store(name, _from_box(box, self._symbols))
        except _TooLarge:
            pass  # too many elements: the interval bound only

    def _store(self, name: str, zonotope: Zonotope) -> None:
        fitted = _fit(zonotope, self._symbols)
        if fitted is not None:
            self._zonotopes[name] = fitted

    @property
    def symbols(self) -> _Symbols:
        return self._symbols


@dataclass(frozen=True)
class _ZContext:
    ctx: NodeContext
    propagation: ZonotopePropagation

    def zonotope(self, index: int) -> Zonotope | None:
        name = self.ctx.name(index)
        if not name:
            return None
        stored = self.propagation.get(name)
        if stored is not None:
            return stored
        values = self.ctx.constant(index)
        if values is None or not np.issubdtype(np.asarray(values).dtype, np.number):
            return None
        return Zonotope.constant(values)

    def bounds(self, index: int, z: Zonotope) -> tuple[np.ndarray, np.ndarray]:
        """The tighter of the zonotope's and the interval bound of an input."""
        box = z.box()
        interval = self.ctx.box(index)
        if interval is None:
            return box.low, box.high
        return np.maximum(box.low, interval.low), np.minimum(box.high, interval.high)

    @property
    def symbols(self) -> _Symbols:
        return self.propagation.symbols


Result = Zonotope | Sequence[Zonotope | None] | None
_Rule = Callable[[_ZContext], Result]
_RULES: RuleRegistry[_Rule] = RuleRegistry("zonotope rule")


def _rule(*op_types: str, attributes: Iterable[str] | None) -> Callable[[_Rule], _Rule]:
    """Register a rule for ``op_types``, which handles ``attributes``
    (``coverage.py``)."""

    def register(rule: _Rule) -> _Rule:
        _RULES.add(op_types, rule, attributes=attributes)
        return rule

    return register


def supported_ops() -> tuple[str, ...]:
    """The ops (default domain) with a zonotope rule."""
    return tuple(sorted(op for _, op in _RULES.keys()))


# -- data movement -------------------------------------------------------------

# Ops whose outputs copy elements of their data inputs (or a constant, for
# Pad), selected by constants; value: the data inputs, None for all.
_MOVEMENT: dict[str, tuple[int, ...] | None] = {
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
        ),
        (0,),
    ),
    "Concat": None,
    "Where": (1, 2),
}


@_rule(*_MOVEMENT, attributes=EVERY_ATTRIBUTE)  # evaluated
def _movement(zc: _ZContext) -> Result:
    """The op applied to the centers, and to the element numbers of the
    data inputs: an output element then names the element it copies, whose
    generators it takes."""
    ctx = zc.ctx
    node = ctx.node
    data = _MOVEMENT[node.op_type]
    indices = range(len(node.input)) if data is None else data
    data_names = list(dict.fromkeys(ctx.name(i) for i in indices if ctx.name(i)))
    others = [i for i, name in enumerate(node.input) if name and name not in data_names]
    constants = {node.input[i]: ctx.constant(i) for i in others}
    if any(value is None for value in constants.values()):
        return None
    if node.op_type == "Pad" and ctx.opset < 11 and ctx.attribute("value", 0.0):
        return None  # the padding value is an attribute: no element number 0
    zonotopes = [zc.zonotope(list(node.input).index(name)) for name in data_names]
    if any(z is None for z in zonotopes):
        return None
    present = [z for z in zonotopes if z is not None]
    ids, gens = _align(present)
    evaluator = node_evaluator(ctx)
    centers = evaluator.run(
        None, {**constants, **{n: z.center for n, z in zip(data_names, present)}}
    )
    numbers: dict[str, np.ndarray] = {}
    offset = 0
    for name, z in zip(data_names, present):
        numbers[name] = (offset + 1 + np.arange(z.center.size)).reshape(z.shape)
        offset += z.center.size
    number_feeds = {
        **constants,
        **{n: v.astype(np.float64) for n, v in numbers.items()},
    }
    if node.op_type == "Pad" and len(node.input) > 2 and node.input[2]:
        # Padded elements get number 0 (no generator); their value comes
        # from the centers.
        number_feeds[node.input[2]] = np.zeros_like(constants[node.input[2]])
    copied = evaluator.run(None, number_feeds)
    flat = np.concatenate(
        [g.reshape(len(ids), int(np.prod(g.shape[1:]))) for g in gens], axis=1
    )
    flat = np.concatenate([np.zeros((len(ids), 1)), flat], axis=1)
    results = []
    for center, number in zip(centers, copied):
        center = np.asarray(center, dtype=np.float64)
        number = np.rint(np.asarray(number, dtype=np.float64)).astype(np.int64)
        if number.shape != center.shape:
            return None
        _reserve(len(ids), center.shape)
        results.append(
            Zonotope(
                center,
                ids,
                flat[:, number.reshape(-1)].reshape(len(ids), *center.shape),
            )
        )
    return results


# -- affine elementwise ops ------------------------------------------------------


def _add(terms: Sequence[tuple[Zonotope, float]]) -> Zonotope:
    """The weighted sum, with broadcasting."""
    shape = np.broadcast_shapes(*(z.shape for z, _ in terms))
    ids, gens = _align([z for z, _ in terms])
    center = np.zeros(shape)
    _reserve(len(ids), shape)
    total = np.zeros((len(ids), *shape))
    for (z, weight), g in zip(terms, gens):
        center = center + weight * z.center
        total = total + weight * _expanded(g, shape)
    return Zonotope(center, ids, total)


@_rule("Add", "Sub", "Sum", "Mean", attributes=())
def _sum(zc: _ZContext) -> Result:
    node = zc.ctx.node
    zonotopes = [zc.zonotope(i) for i in range(len(node.input))]
    if not zonotopes or any(z is None for z in zonotopes):
        return None
    present = [z for z in zonotopes if z is not None]
    if node.op_type == "Sub":
        weights = [1.0, -1.0]
    elif node.op_type == "Mean":
        weights = [1.0 / len(present)] * len(present)
    else:
        weights = [1.0] * len(present)
    return _add(list(zip(present, weights)))


@_rule("Neg", attributes=())
def _neg(zc: _ZContext) -> Result:
    z = zc.zonotope(0)
    return None if z is None else z.affine(-1.0, 0.0)


@_rule("Mul", attributes=())
def _mul(zc: _ZContext) -> Result:
    a, b = zc.zonotope(0), zc.zonotope(1)
    if a is None or b is None:
        return None
    if len(b.ids) == 0:
        return a.affine(b.center, 0.0)
    if len(a.ids) == 0:
        return b.affine(a.center, 0.0)
    if zc.ctx.name(0) == zc.ctx.name(1):
        return _square(a, zc.symbols)
    return _product(a, b, zc.symbols)


def _product(a: Zonotope, b: Zonotope, symbols: _Symbols) -> Zonotope:
    """a * b: the affine part exactly; the product of the two noise parts
    (``_noise_product``) as a new symbol."""
    linear = _add([(b.affine(a.center, 0.0), 1.0), (a.affine(b.center, 0.0), 1.0)])
    center = linear.center - a.center * b.center
    _, (a_gens, b_gens) = _align([a, b])
    a_gens, b_gens = _expanded(a_gens, center.shape), _expanded(b_gens, center.shape)
    shift, error = _noise_product(
        a_gens * b_gens,
        a.radius() * b.radius(),
        (np.abs(a_gens) * np.abs(b_gens)).sum(axis=0),
    )
    return _with_noise(center + shift, linear.ids, linear.gens, error, symbols)


def _noise_product(
    same: np.ndarray, all_pairs: np.ndarray, same_magnitude: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint and radius of the product of two noise parts,
    ``sum over p, r of x_p * y_r * e_p * e_r``: the terms of one symbol
    (``e_p**2`` in ``[0..1]``) lie between 0 and their coefficient ``same``
    (per symbol), the others within +- their magnitude, ``all_pairs`` (the
    product of the radii) minus ``same_magnitude``."""
    low = np.minimum(same, 0.0).sum(axis=0)
    high = np.maximum(same, 0.0).sum(axis=0)
    cross = np.maximum(all_pairs - same_magnitude, 0.0)
    return (low + high) / 2, (high - low) / 2 + cross


def _square(z: Zonotope, symbols: _Symbols) -> Zonotope:
    """z * z: the noise part squared lies in ``[0..radius**2]``."""
    radius = z.radius()
    linear = z.affine(2.0 * z.center, 0.0)
    center = linear.center - z.center**2 + radius**2 / 2
    return _with_noise(center, linear.ids, linear.gens, radius**2 / 2, symbols)


@_rule("Div", attributes=())
def _div(zc: _ZContext) -> Result:
    # Integer division truncates: not affine.
    if zc.ctx.output_type() not in FLOAT_TYPES:
        return None
    a, divisor = zc.zonotope(0), zc.ctx.constant(1)
    if a is None or divisor is None:
        return None
    divisor = np.asarray(divisor, dtype=np.float64)
    if np.any(divisor == 0):
        return None
    return a.affine(1.0 / divisor, 0.0)


# Inference form only, as the interval rule.
@_rule("BatchNormalization", attributes=("epsilon", "momentum"))
def _batch_normalization(zc: _ZContext) -> Result:
    ctx = zc.ctx
    x = zc.zonotope(0)
    values = [ctx.constant(index) for index in range(1, 5)]
    if x is None or len(x.shape) < 2 or any(item is None for item in values):
        return None
    if len([name for name in ctx.node.output if name]) > 1:
        return None  # training mode
    scale, bias, mean, var = (np.asarray(item, dtype=np.float64) for item in values)
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    channel = (1, -1) + (1,) * (len(x.shape) - 2)
    factor = scale / np.sqrt(var + epsilon)
    return x.affine(factor.reshape(channel), (bias - mean * factor).reshape(channel))


# Float types in order of precision: a cast to one at least as wide is exact.
_FLOAT_WIDTH = {"bfloat16": 0, "float16": 0, "float": 1, "double": 2}


@_rule("LayerNormalization", attributes=("axis", "epsilon", "stash_type"))
def _layer_normalization(zc: _ZContext) -> Result:
    """``d = x - mean`` exactly; the variance, the mean of ``d * d``, gets
    the square's relaxation (and at most a quarter of the squared range of
    x, Popoviciu); ``1 / sqrt(variance + epsilon)``, decreasing and convex,
    the band of its largest slope; Y is ``d`` times it, scaled and shifted
    by the constant scale and bias. With a variance that can be close to 0
    the band is wide: where the normalized values are not narrower in total
    than their interval bound, the outputs keep their interval bounds, as a
    wide zonotope would widen the bounds of the ops behind it."""
    ctx = zc.ctx
    x = zc.zonotope(0)
    scale = ctx.constant(1)
    bias = ctx.constant(2) if ctx.name(2) else np.zeros(())
    if x is None or not x.center.size or scale is None or bias is None:
        return None
    rank = len(x.shape)
    axis = int(ctx.attribute("axis", -1))  # type: ignore[call-overload]
    if not -rank <= axis < rank:
        return None
    axes = tuple(range(axis % rank, rank))
    epsilon = float(ctx.attribute("epsilon", 1e-5))  # type: ignore[arg-type]
    mean = _mean(x, axes)
    deviation = _add([(x, 1.0), (mean, -1.0)])
    variance = _mean(_square(deviation, zc.symbols), axes)
    low, high = zc.bounds(0, x)
    low, high = np.broadcast_to(low, x.shape), np.broadcast_to(high, x.shape)
    spread = high.max(axis=axes, keepdims=True) - low.min(axis=axes, keepdims=True)
    v_box = variance.box()
    v_low = np.maximum(v_box.low, 0.0) + epsilon
    v_high = np.minimum(v_box.high, (spread / 2) ** 2) + epsilon
    if not np.all(v_low > 0):
        return None
    inverse = _band(
        variance.affine(1.0, epsilon),
        v_low,
        v_high,
        lambda v: 1.0 / np.sqrt(v),
        -0.5 * v_high**-1.5,
        zc.symbols,
    )
    if inverse is None:
        return None
    normalized = _product(deviation, inverse, zc.symbols)
    bound_low, bound_high = normalized_bounds(low, high, axes[0], epsilon)
    if 2 * normalized.radius().sum() >= np.sum(bound_high - bound_low):
        return None
    scale, bias = np.asarray(scale, np.float64), np.asarray(bias, np.float64)
    return [normalized.affine(scale, bias), mean, inverse]


def _mean(z: Zonotope, axes: tuple[int, ...]) -> Zonotope:
    return Zonotope(
        z.center.mean(axis=axes, keepdims=True),
        z.ids,
        z.gens.mean(axis=tuple(axis + 1 for axis in axes), keepdims=True),
    )


# Only casts between float types that keep every value: the rounding and
# saturation attributes of a narrowing cast do not apply.
@_rule("Cast", attributes=EVERY_ATTRIBUTE)
def _cast(zc: _ZContext) -> Result:
    """Exact between float types when the target keeps every value; a
    narrowing cast rounds, which the interval rule's bound includes."""
    source = zc.ctx.elem_types.get(zc.ctx.name(0))
    target = zc.ctx.output_type()
    if source not in _FLOAT_WIDTH or target not in _FLOAT_WIDTH:
        return None
    if source != target and _FLOAT_WIDTH[target] <= _FLOAT_WIDTH[source]:
        return None
    return zc.zonotope(0)


# Not in training: the ratio and the seed have no effect.
@_rule("Dropout", attributes=("ratio", "seed"))
def _dropout(zc: _ZContext) -> Result:
    ctx = zc.ctx
    if ctx.name(2):
        training = ctx.constant(2)
        if training is None or training.size != 1 or bool(training.reshape(-1)[0]):
            return None
    return [zc.zonotope(0)]


# -- linear ops with constant weights -------------------------------------------


def _checked(center: np.ndarray, ids: np.ndarray, gens: np.ndarray) -> Zonotope | None:
    """None if broadcasting moved the symbol axis."""
    if gens.shape != (len(ids), *center.shape):
        return None
    return Zonotope(center, ids, gens)


@_rule("MatMul", attributes=())
def _matmul(zc: _ZContext) -> Result:
    a, b = zc.zonotope(0), zc.zonotope(1)
    if a is None or b is None or not a.shape or not b.shape:
        return None
    if len(b.ids) == 0:
        return _right_product(a, b.center)
    if len(a.ids) == 0 and a.center.ndim == 2 and b.center.ndim == 2:
        return _left_product(a.center, b)
    return _bilinear(a, b, zc.symbols)


def _bilinear(a: Zonotope, b: Zonotope, symbols: _Symbols) -> Zonotope | None:
    """``a @ b`` of two zonotopes: the affine part exactly; per output
    element, the sum of the products of the two noise parts
    (``_noise_product``) as a new symbol."""
    if a.center.ndim < 2 or b.center.ndim < 2:
        return None
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a_shape, b_shape = (*batch, *a.shape[-2:]), (*batch, *b.shape[-2:])
    center = np.matmul(a.center, b.center)
    ids, (a_gens, b_gens) = _align([a, b])
    for shape in (a_shape, b_shape, center.shape):
        _reserve(len(ids), shape)
    a_gens, b_gens = _expanded(a_gens, a_shape), _expanded(b_gens, b_shape)
    gens = np.matmul(a.center, b_gens) + np.matmul(a_gens, b.center)
    same = np.matmul(a_gens, b_gens)
    pairs_size = len(ids) ** 2 * center.size
    if (
        pairs_size <= MAX_GENERATOR_ENTRIES
        and pairs_size * a.shape[-1] <= _PAIR_OPERATIONS
    ):
        # The coefficient of every pair of symbols, summed over k first.
        pairs = np.matmul(a_gens[:, None], b_gens[None, :])
        all_pairs = np.abs(pairs).sum(axis=(0, 1))
        same_magnitude = np.abs(same).sum(axis=0)
    else:
        all_pairs = np.matmul(a.radius(), b.radius())
        same_magnitude = np.matmul(np.abs(a_gens), np.abs(b_gens)).sum(axis=0)
    shift, error = _noise_product(same, all_pairs, same_magnitude)
    return _with_noise(center + shift, ids, gens, error, symbols)


def _left_product(weights: np.ndarray, b: Zonotope) -> Zonotope | None:
    """``weights @ b`` for 2-D operands."""
    center = weights @ b.center
    _reserve(len(b.ids), center.shape)
    return _checked(center, b.ids, np.matmul(weights, b.gens))


def _right_product(a: Zonotope, weights: np.ndarray) -> Zonotope | None:
    center = np.matmul(a.center, weights)
    _reserve(len(a.ids), center.shape)
    return _checked(center, a.ids, np.matmul(a.gens, weights))


@_rule("Gemm", attributes=("alpha", "beta", "transA", "transB", "broadcast"))
def _gemm(zc: _ZContext) -> Result:
    ctx = zc.ctx
    a, b = zc.zonotope(0), zc.zonotope(1)
    if a is None or b is None or len(a.shape) != 2 or len(b.shape) != 2:
        return None
    if ctx.attribute("transA", 0):
        a = Zonotope(a.center.T, a.ids, a.gens.transpose(0, 2, 1))
    if ctx.attribute("transB", 0):
        b = Zonotope(b.center.T, b.ids, b.gens.transpose(0, 2, 1))
    if len(b.ids) == 0:
        product = _right_product(a, b.center)
    elif len(a.ids) == 0:
        product = _left_product(a.center, b)
    else:
        product = _bilinear(a, b, zc.symbols)
    if product is None:
        return None
    alpha = float(ctx.attribute("alpha", 1.0))  # type: ignore[arg-type]
    beta = float(ctx.attribute("beta", 1.0))  # type: ignore[arg-type]
    terms = [(product, alpha)]
    if ctx.name(2) and beta != 0:
        c = zc.zonotope(2)
        if c is None:
            return None
        terms.append((c, beta))
    return _add(terms)


@_rule(
    "Conv", "AveragePool", "GlobalAveragePool", attributes=EVERY_ATTRIBUTE
)  # evaluated
def _batched(zc: _ZContext) -> Result:
    """Linear in input 0 (the weights are constants; Conv's bias is added to
    the center only): the generators go through the op as a batch."""
    ctx = zc.ctx
    x = zc.zonotope(0)
    if x is None or len(x.shape) < 3:
        return None
    names = [name for name in ctx.node.input if name]
    constants = {name: ctx.constant(i) for i, name in enumerate(ctx.node.input) if i}
    if any(constants.get(name) is None for name in names[1:]):
        return None
    weights = {
        name: np.asarray(value, np.float64)
        for name, value in constants.items()
        if value is not None
    }
    evaluator = node_evaluator(ctx)
    center = np.asarray(
        evaluator.run(None, {names[0]: x.center, **weights})[0], np.float64
    )
    if len(x.ids) == 0:
        return Zonotope(center, x.ids, np.zeros((0, *center.shape)))
    _reserve(len(x.ids), center.shape)
    batch = x.gens.reshape(len(x.ids) * x.shape[0], *x.shape[1:])
    if ctx.node.op_type == "Conv" and len(names) > 2:
        weights[names[2]] = np.zeros_like(weights[names[2]])
    gens = np.asarray(evaluator.run(None, {names[0]: batch, **weights})[0], np.float64)
    return _checked(center, x.ids, gens.reshape(len(x.ids), *center.shape))


@_rule(
    "ReduceSum", "ReduceMean", attributes=("axes", "keepdims", "noop_with_empty_axes")
)
def _reduce(zc: _ZContext) -> Result:
    ctx = zc.ctx
    x = zc.zonotope(0)
    if x is None:
        return None
    rank = len(x.shape)
    axes_input = ctx.name(1)
    if axes_input:
        axes_value = ctx.constant(1)
        if axes_value is None:
            return None
        axes = [int(axis) for axis in np.asarray(axes_value).reshape(-1)]
    else:
        axes = list(ctx.attribute("axes", []))  # type: ignore[call-overload]
    if not axes:
        if ctx.attribute("noop_with_empty_axes", 0):
            return x
        axes = list(range(rank))
    if any(not -rank <= axis < rank for axis in axes):
        return None
    axes = sorted({axis % rank for axis in axes})
    keepdims = bool(ctx.attribute("keepdims", 1))
    function = np.sum if ctx.node.op_type == "ReduceSum" else np.mean
    center = function(x.center, axis=tuple(axes), keepdims=keepdims)
    gens = function(x.gens, axis=tuple(axis + 1 for axis in axes), keepdims=keepdims)
    return _checked(np.asarray(center, np.float64), x.ids, np.asarray(gens))


# -- nonlinear elementwise ops ------------------------------------------------------


def _relaxed(
    z: Zonotope,
    slope: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    symbols: _Symbols,
) -> Zonotope:
    """``slope * z`` plus the band ``[low..high]`` as a new symbol."""
    scaled = z.affine(slope, 0.0)
    middle = (low + high) / 2
    return _with_noise(
        scaled.center + middle,
        scaled.ids,
        scaled.gens,
        np.maximum((high - low) / 2, 0.0),
        symbols,
    )


def _band(
    z: Zonotope,
    low: np.ndarray,
    high: np.ndarray,
    function: Callable[[np.ndarray], np.ndarray],
    slope: np.ndarray,
    symbols: _Symbols,
) -> Zonotope | None:
    """``function(z)`` for a ``slope`` that makes ``function(x) - slope * x``
    monotone over ``[low..high]``: it lies between its values at the bounds."""
    rest = (function(low) - slope * low, function(high) - slope * high)
    if not all(np.all(np.isfinite(values)) for values in rest):
        return None
    return _relaxed(z, slope, np.minimum(*rest), np.maximum(*rest), symbols)


def _relu(
    z: Zonotope, low: np.ndarray, high: np.ndarray, symbols: _Symbols
) -> Zonotope:
    """DeepZ: identity above 0, zero below; across 0 the band between
    ``slope * x`` and the chord, ``slope = high / (high - low)``."""
    low = np.broadcast_to(low, z.shape)
    high = np.broadcast_to(high, z.shape)
    crossing = (low < 0) & (high > 0)
    width = np.where(crossing, high - low, 1.0)
    slope = np.where(high <= 0, 0.0, np.where(low >= 0, 1.0, high / width))
    top = np.where(crossing, -slope * low, 0.0)
    return _relaxed(z, slope, np.zeros(z.shape), top, symbols)


@_rule("Relu", "LeakyRelu", attributes=("alpha",))
def _relu_rule(zc: _ZContext) -> Result:
    z = zc.zonotope(0)
    if z is None:
        return None
    low, high = zc.bounds(0, z)
    relu = _relu(z, low, high, zc.symbols)
    if zc.ctx.node.op_type == "Relu":
        return relu
    alpha = float(zc.ctx.attribute("alpha", 0.01))  # type: ignore[arg-type]
    if not 0.0 <= alpha <= 1.0:
        return None
    # alpha * x + (1 - alpha) * relu(x)
    return _add([(z, alpha), (relu, 1.0 - alpha)])


def _maximum(
    x: Zonotope, bounds_x: tuple, y: Zonotope, bounds_y: tuple, symbols: _Symbols
) -> Zonotope:
    """max(x, y) = y + relu(x - y)."""
    difference = _add([(x, 1.0), (y, -1.0)])
    box = difference.box()
    low = np.maximum(box.low, bounds_x[0] - bounds_y[1])
    high = np.minimum(box.high, bounds_x[1] - bounds_y[0])
    return _add([(y, 1.0), (_relu(difference, low, high, symbols), 1.0)])


def _negated(z: Zonotope, bounds: tuple) -> tuple[Zonotope, tuple]:
    return z.affine(-1.0, 0.0), (-bounds[1], -bounds[0])


@_rule("Max", "Min", attributes=())
def _max_min(zc: _ZContext) -> Result:
    node = zc.ctx.node
    zonotopes = [zc.zonotope(i) for i in range(len(node.input))]
    if not zonotopes or any(z is None for z in zonotopes):
        return None
    sign = 1.0 if node.op_type == "Max" else -1.0
    items = []
    for index, z in enumerate(zonotopes):
        assert z is not None
        bounds = zc.bounds(index, z)
        items.append((z, bounds) if sign > 0 else _negated(z, bounds))
    result, bounds = items[0]
    for z, other in items[1:]:
        result = _maximum(z, other, result, bounds, zc.symbols)
        box = result.box()
        bounds = (
            np.maximum(box.low, np.maximum(bounds[0], other[0])),
            np.minimum(box.high, np.maximum(bounds[1], other[1])),
        )
    return result if sign > 0 else result.affine(-1.0, 0.0)


@_rule("Clip", attributes=("min", "max"))
def _clip(zc: _ZContext) -> Result:
    """max(x, a) = a + relu(x - a), min(y, b) = b - relu(b - y)."""
    ctx = zc.ctx
    z = zc.zonotope(0)
    if z is None:
        return None
    low, high = zc.bounds(0, z)
    limits = []
    for index, attribute in ((1, "min"), (2, "max")):
        if ctx.name(index):
            value = ctx.constant(index)
            if value is None:
                return None
            limits.append(np.asarray(value, np.float64))
        elif ctx.opset < 11 and attribute in {a.name for a in ctx.node.attribute}:
            limits.append(np.asarray(ctx.attribute(attribute, 0.0), np.float64))
        else:
            limits.append(None)
    minimum, maximum = limits
    if minimum is not None:
        shifted = z.affine(1.0, -minimum)
        z = _relu(shifted, low - minimum, high - minimum, zc.symbols).affine(
            1.0, minimum
        )
        low, high = np.maximum(low, minimum), np.maximum(high, minimum)
    if maximum is not None:
        shifted = z.affine(-1.0, maximum)
        relu = _relu(shifted, maximum - high, maximum - low, zc.symbols)
        z = relu.affine(-1.0, maximum)
    return z


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _at_ends(derivative: Callable[[np.ndarray], np.ndarray]):
    """The smallest derivative of a function whose derivative falls with
    the distance from 0: at one of the bounds."""
    return lambda low, high: np.minimum(derivative(low), derivative(high))


_erf = np.vectorize(math.erf, otypes=[np.float64])


# Increasing smooth functions: the function and the smallest value of its
# derivative over [low..high].
_SMOOTH: dict[
    str,
    tuple[
        Callable[[np.ndarray], np.ndarray],
        Callable[[np.ndarray, np.ndarray], np.ndarray],
    ],
] = {
    "Sigmoid": (_sigmoid, _at_ends(lambda x: _sigmoid(x) * (1 - _sigmoid(x)))),
    "Tanh": (np.tanh, _at_ends(lambda x: 1 - np.tanh(x) ** 2)),
    "Atan": (np.arctan, _at_ends(lambda x: 1 / (1 + x**2))),
    "Asinh": (np.arcsinh, _at_ends(lambda x: 1 / np.sqrt(1 + x**2))),
    "Softsign": (
        lambda x: x / (1 + np.abs(x)),
        _at_ends(lambda x: 1 / (1 + np.abs(x)) ** 2),
    ),
    "Exp": (np.exp, lambda low, high: np.exp(low)),
    "Softplus": (lambda x: np.logaddexp(0.0, x), lambda low, high: _sigmoid(low)),
    "Erf": (_erf, _at_ends(lambda x: 2 / math.sqrt(math.pi) * np.exp(-(x**2)))),
    "Sinh": (
        np.sinh,
        lambda low, high: np.where(
            (low <= 0) & (high >= 0), 1.0, np.minimum(np.cosh(low), np.cosh(high))
        ),
    ),
    "Log": (np.log, lambda low, high: 1 / high),
    "Sqrt": (
        np.sqrt,
        lambda low, high: np.where(
            high > 0, 0.5 / np.sqrt(np.maximum(high, 1e-300)), 0.0
        ),
    ),
}
_DOMAIN_LOW = {"Log": 0.0, "Sqrt": 0.0}


@_rule(*_SMOOTH, attributes=())
def _smooth(zc: _ZContext) -> Result:
    """With ``slope`` at most the derivative, ``f(x) - slope * x`` is
    increasing over the bounds, so it lies between its values at them."""
    op_type = zc.ctx.node.op_type
    z = zc.zonotope(0)
    if z is None:
        return None
    low, high = zc.bounds(0, z)
    domain = _DOMAIN_LOW.get(op_type)
    if domain is not None and (
        np.any(low < domain) or (op_type == "Log" and np.any(low <= 0))
    ):
        return None
    function, smallest_derivative = _SMOOTH[op_type]
    slope = np.maximum(smallest_derivative(low, high), 0.0)
    return _band(z, low, high, function, slope, zc.symbols)


@_rule("Pow", attributes=())
def _pow(zc: _ZContext) -> Result:
    """x ** p for a constant scalar p: a square exactly as Mul; otherwise
    where x ** p is monotone over the bounds (x >= 0, or an odd power), with
    the slope of its derivative's bound that keeps ``f - slope * x``
    monotone."""
    exponent = zc.ctx.constant(1)
    z = zc.zonotope(0)
    if z is None or exponent is None or np.asarray(exponent).size != 1:
        return None
    if zc.ctx.output_type() not in FLOAT_TYPES:
        return None
    power = float(np.asarray(exponent).reshape(-1)[0])
    if power == 0.0:
        return Zonotope.constant(np.ones(z.shape))
    if power == 1.0:
        return z
    if power == 2.0:
        return _square(z, zc.symbols)
    low, high = zc.bounds(0, z)
    low, high = np.broadcast_to(low, z.shape), np.broadcast_to(high, z.shape)
    odd = power == round(power) and round(power) % 2 == 1
    if power <= 0 or not odd:
        if np.any(low < 0) or (power < 0 and np.any(low <= 0)):
            return None

    def derivative(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return power * np.power(x, power - 1)

    if power > 0:
        # Increasing; the derivative is smallest at a bound, or 0 at 0.
        slope = np.minimum(derivative(low), derivative(high))
        slope = np.where((low < 0) & (high > 0), 0.0, slope)
    else:
        # Decreasing on x > 0; the derivative is largest at the upper bound.
        slope = derivative(high)
    return _band(z, low, high, lambda x: np.power(x, power), slope, zc.symbols)


def _sum_of_exp_differences(
    center: np.ndarray, gens: np.ndarray, low: np.ndarray, high: np.ndarray
) -> tuple[np.ndarray, ...]:
    """``s_i = sum_j exp(x_j - x_i)`` over the last axis: its center,
    generators, error radius (the bands of exp, one new symbol per s_i) and
    its bounds."""
    # d[..., i, j] = x_j - x_i
    d_center = center[..., None, :] - center[..., :, None]
    d_low = low[..., None, :] - high[..., :, None]
    d_high = high[..., None, :] - low[..., :, None]
    diagonal = np.arange(center.shape[-1])
    d_low[..., diagonal, diagonal] = 0.0  # x_i - x_i
    d_high[..., diagonal, diagonal] = 0.0
    if gens.shape[0] * d_center.size <= MAX_GENERATOR_ENTRIES:
        d_radius = np.abs(gens[..., None, :] - gens[..., :, None]).sum(axis=0)
        d_low = np.maximum(d_low, d_center - d_radius)
        d_high = np.minimum(d_high, d_center + d_radius)
    slope = np.exp(d_low)
    rest_low, rest_high = np.exp(d_low) - slope * d_low, np.exp(d_high) - slope * d_high
    _reserve(gens.shape[0], center.shape)
    s_center = (slope * d_center).sum(axis=-1) + ((rest_low + rest_high) / 2).sum(-1)
    s_gens = np.einsum("...ij,k...j->k...i", slope, gens) - gens * slope.sum(axis=-1)
    s_error = ((rest_high - rest_low) / 2).sum(axis=-1)
    s_radius = np.abs(s_gens).sum(axis=0) + s_error
    s_low = np.maximum(np.exp(d_low).sum(axis=-1), s_center - s_radius)
    s_high = np.minimum(np.exp(d_high).sum(axis=-1), s_center + s_radius)
    return s_center, s_gens, s_error, s_low, s_high


@_rule("Softmax", "LogSoftmax", attributes=("axis",))
def _softmax(zc: _ZContext) -> Result:
    """softmax(x)_i = 1 / s_i and log_softmax(x)_i = -log(s_i) with
    ``s_i = sum_j exp(x_j - x_i)``: the differences are affine, exp gets the
    band of its smallest slope (whose errors add up per s_i, one new symbol
    each), and 1/s and -log(s), both decreasing and convex, the band of
    their largest slope over the bounds of s."""
    ctx = zc.ctx
    z = zc.zonotope(0)
    if z is None or not z.shape:
        return None
    shape = z.shape
    rank = len(shape)
    axis = int(ctx.attribute("axis", -1 if ctx.opset >= 13 else 1))  # type: ignore[arg-type]
    if not -rank <= axis < rank:
        return None
    axis %= rank
    low, high = zc.bounds(0, z)
    low, high = np.broadcast_to(low, shape), np.broadcast_to(high, shape)
    center, gens = z.center, z.gens
    if ctx.opset < 13:
        # The trailing axes from ``axis`` on form one axis.
        flat = (int(np.prod(shape[:axis])), int(np.prod(shape[axis:])))
        center, low, high = (values.reshape(flat) for values in (center, low, high))
        gens = gens.reshape(len(z.ids), *flat)
        axis = 1
    center, low, high = (np.moveaxis(v, axis, -1) for v in (center, low, high))
    gens = np.moveaxis(gens, axis + 1, -1)
    s_center, s_gens, s_error, s_low, s_high = _sum_of_exp_differences(
        center, gens, low, high
    )
    if ctx.node.op_type == "Softmax":
        function, f_slope = (lambda s: 1.0 / s), -1.0 / s_high**2
    else:
        function, f_slope = (lambda s: -np.log(s)), -1.0 / s_high
    # Decreasing: the rest is largest at the lower bound.
    rest_top = function(s_low) - f_slope * s_low
    rest_bottom = function(s_high) - f_slope * s_high
    y_center = f_slope * s_center + (rest_top + rest_bottom) / 2
    y_error = np.abs(f_slope) * s_error + np.maximum((rest_top - rest_bottom) / 2, 0.0)
    y_gens = f_slope * s_gens
    if not all(np.all(np.isfinite(v)) for v in (y_center, y_error, y_gens)):
        return None
    y_gens = np.moveaxis(y_gens, -1, axis + 1)
    y_center = np.moveaxis(y_center, -1, axis)
    y_error = np.moveaxis(y_error, -1, axis)
    y_gens = y_gens.reshape(len(z.ids), *shape)
    return _with_noise(
        y_center.reshape(shape), z.ids, y_gens, y_error.reshape(shape), zc.symbols
    )
