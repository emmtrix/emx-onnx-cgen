"""Equivalence classes: where the function that reads a value changes its
behavior.

A class rule belongs to the op that reads a tensor and the input it reads
it as (Relu input 0 changes at 0, Clip input 0 at its min and max), or to a
scalar helper and its parameter (``exp`` where the result overflows, becomes
subnormal or rounds to 0). A rule returns boundaries; ``split_classes``
splits the range of a parameter (or its specified classes) there. The
classes of one boundary are one step of the class grid apart (the last
printed digit), so test values land on both sides of it. A boundary outside
a class leaves it whole; a range with one class left has no ``Classes:``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .coverage import RuleRegistry
from .metadata import Interval
from .onnx_spec import OnnxNode
from .ranges import PRECISION, ValueRange

# Places of a boundary beyond which it is rounded (away from its class).
_MAX_PLACES = 12


@dataclass(frozen=True)
class Boundary:
    """The lower class ends at ``lower_end``, the upper one starts at
    ``upper_start``; None is one step of the class grid from the other."""

    lower_end: Decimal | None
    upper_start: Decimal | None
    reason: str

    def ends(self, step: Decimal) -> tuple[Decimal, Decimal]:
        if self.lower_end is None:
            assert self.upper_start is not None
            return self.upper_start - step, self.upper_start
        if self.upper_start is None:
            return self.lower_end, self.lower_end + step
        return self.lower_end, self.upper_start


def starts_upper(value: Decimal, reason: str) -> Boundary:
    """``value`` behaves like the values above it."""
    return Boundary(None, value, reason)


def ends_lower(value: Decimal, reason: str) -> Boundary:
    """``value`` behaves like the values below it."""
    return Boundary(value, None, reason)


@dataclass(frozen=True)
class ClassInput:
    """An input of a node, and the single value of its constant inputs."""

    node: OnnxNode
    index: int
    # The value of a constant input with one value, else None.
    constant: Callable[[int], Decimal | None]
    # The element type of the input, as in ONNX ("float").
    elem_type: str | None = None

    def attribute(self, name: str) -> object:
        return self.node.attributes.get(name)


OpRule = Callable[[ClassInput], Sequence[Boundary]]
# Per op: the rule of each input it has one for.
_OP_RULES: RuleRegistry[Mapping[int, OpRule]] = RuleRegistry("class rule")
_HELPER_RULES: dict[tuple[str, int], tuple[Boundary, ...]] = {}


def register_class_rule(
    op_type: str,
    *,
    attributes: Iterable[str] | None,
    inputs: Sequence[int] = (0,),
    domain: str = "",
) -> Callable[[OpRule], OpRule]:
    """Register the rule of ``inputs`` of ``op_type``, which handles
    ``attributes`` (``coverage.py``)."""

    def register(rule: OpRule) -> OpRule:
        rules = dict.fromkeys(inputs, rule)
        _OP_RULES.add((op_type,), rules, attributes=attributes, domain=domain)
        return rule

    return register


def op_boundaries(data: ClassInput) -> tuple[Boundary, ...]:
    node = data.node
    rules = _OP_RULES.lookup(
        node.op_type, node.domain, node.opset, node.attributes, node.inputs
    )
    rule = rules.get(data.index) if rules is not None else None
    return tuple(rule(data)) if rule is not None else ()


def helper_boundaries(helper: str, position: int) -> tuple[Boundary, ...]:
    return _HELPER_RULES.get((helper, position), ())


def split_classes(
    value_range: ValueRange, boundaries: Sequence[Boundary]
) -> tuple[ValueRange, tuple[str, ...]]:
    """The range with its classes split at the boundaries, and the reasons
    of the boundaries that split a class. Without a split, the range is
    returned unchanged; with one, its bounds and all classes are spelled
    with the places of the finest number among them."""
    with localcontext() as context:
        # Bounds up to ~1.8e308 (a float64 bound, Clip's default limits)
        # at the finest places of the grid.
        context.prec = PRECISION
        return _split(value_range, boundaries)


def _split(
    value_range: ValueRange, boundaries: Sequence[Boundary]
) -> tuple[ValueRange, tuple[str, ...]]:
    low, high = _bounds(value_range.text)
    classes = [_bounds(item.text) for item in value_range.classes] or [(low, high)]
    places = max(_places(number) for pair in [(low, high), *classes] for number in pair)
    for boundary in boundaries:
        for value in (boundary.lower_end, boundary.upper_start):
            if value is not None:
                places = max(places, min(_places(value), _MAX_PLACES))
    step = Decimal(1).scaleb(-places)
    reasons: list[str] = []
    for boundary in _ordered(boundaries, places):
        lower_end, upper_start = boundary.ends(step)
        split: list[tuple[Decimal, Decimal]] = []
        for class_low, class_high in classes:
            if class_low <= lower_end and upper_start <= class_high:
                split += [(class_low, lower_end), (upper_start, class_high)]
                if boundary.reason not in reasons:
                    reasons.append(boundary.reason)
            else:
                split.append((class_low, class_high))
        classes = split
    if not reasons:
        return value_range, ()
    return (
        replace(
            value_range,
            text=_interval_text(low, high, places),
            classes=tuple(
                Interval(_interval_text(a, b, places), float(a), float(b))
                for a, b in classes
            ),
        ),
        tuple(reasons),
    )


def _ordered(boundaries: Sequence[Boundary], places: int) -> list[Boundary]:
    """Rounded to the grid away from their class, without duplicates, in
    ascending order."""
    grid = Decimal(1).scaleb(-places)
    rounded = {}
    for item in boundaries:
        lower_end = (
            None
            if item.lower_end is None
            else item.lower_end.quantize(grid, rounding=ROUND_FLOOR)
        )
        upper_start = (
            None
            if item.upper_start is None
            else item.upper_start.quantize(grid, rounding=ROUND_CEILING)
        )
        rounded.setdefault(
            (lower_end, upper_start),
            replace(item, lower_end=lower_end, upper_start=upper_start),
        )
    return sorted(
        rounded.values(),
        key=lambda item: (
            item.lower_end if item.lower_end is not None else item.upper_start
        ),
    )


def _bounds(text: str) -> tuple[Decimal, Decimal]:
    low, high = text.strip().strip("[]").split("..")
    return Decimal(low.strip()), Decimal(high.strip())


def _places(value: Decimal) -> int:
    exponent = value.as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _interval_text(low: Decimal, high: Decimal, places: int) -> str:
    grid = Decimal(1).scaleb(-places)
    return f"[{_text(low.quantize(grid))}..{_text(high.quantize(grid))}]"


def _text(value: Decimal) -> str:
    return f"{abs(value) if value == 0 else value:f}"


def _float32(value: object) -> Decimal | None:
    """An attribute in its shortest float32 spelling."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return Decimal(str(np.float32(value)))


# -- rules --------------------------------------------------------------------


@register_class_rule("Relu", attributes=())
def _relu(data: ClassInput) -> Sequence[Boundary]:
    return [starts_upper(Decimal(0), "Relu outputs 0 below 0")]


@register_class_rule("LeakyRelu", attributes=("alpha",))
def _leaky_relu(data: ClassInput) -> Sequence[Boundary]:
    return [starts_upper(Decimal(0), "LeakyRelu multiplies by alpha below 0")]


@register_class_rule("PRelu", attributes=())
def _prelu(data: ClassInput) -> Sequence[Boundary]:
    return [starts_upper(Decimal(0), "PRelu multiplies by slope below 0")]


@register_class_rule("Abs", attributes=())
def _abs(data: ClassInput) -> Sequence[Boundary]:
    return [starts_upper(Decimal(0), "Abs negates below 0")]


@register_class_rule("ThresholdedRelu", attributes=("alpha",))
def _thresholded_relu(data: ClassInput) -> Sequence[Boundary]:
    alpha = _float32(data.attribute("alpha"))
    if alpha is None:
        return []
    return [ends_lower(alpha, f"ThresholdedRelu outputs 0 up to alpha = {alpha}")]


@register_class_rule("Clip", attributes=("min", "max"))
def _clip(data: ClassInput) -> Sequence[Boundary]:
    if data.node.opset is not None and data.node.opset < 11:
        low = _float32(data.attribute("min"))
        high = _float32(data.attribute("max"))
    else:
        low, high = data.constant(1), data.constant(2)
    boundaries = []
    if low is not None:
        boundaries.append(starts_upper(low, f"Clip outputs min below min = {low}"))
    if high is not None:
        boundaries.append(ends_lower(high, f"Clip outputs max above max = {high}"))
    return boundaries


# The last value with four places below each saturation limit and the first
# one above, as for exp. The exact limits:
# Sigmoid rounds to 1 from ln(2^(p+1) - 1) on, to 0 up to -ln(2^t - 1), and
# Tanh to 1 from ln(2^(p+2) - 1) / 2 on, with p the significand bits and 2^-t
# half the smallest subnormal value (float: p = 24, t = 150).
_SATURATION = {
    "float": {
        "sigmoid_one": ("17.3286", "17.3287"),
        "sigmoid_zero": ("-103.9721", "-103.9720"),
        "tanh_one": ("9.0109", "9.0110"),
    },
    "double": {
        "sigmoid_one": ("37.4299", "37.4300"),
        "sigmoid_zero": ("-745.1333", "-745.1332"),
        "tanh_one": ("19.0615", "19.0616"),
    },
}


def _sigmoid_limits(elem_type: str | None) -> list[Boundary]:
    name = "Sigmoid"
    limits = _SATURATION.get(elem_type or "")
    if limits is None:
        return []
    zero_below, zero_above = limits["sigmoid_zero"]
    one_below, one_above = limits["sigmoid_one"]
    return [
        Boundary(
            Decimal(zero_below),
            Decimal(zero_above),
            f"{name} rounds to 0 up to {zero_below}",
        ),
        Boundary(
            Decimal(one_below),
            Decimal(one_above),
            f"{name} rounds to 1 from {one_above} on",
        ),
    ]


def _tanh_limits(name: str, elem_type: str | None) -> list[Boundary]:
    limits = _SATURATION.get(elem_type or "")
    if limits is None:
        return []
    below, above = limits["tanh_one"]
    return [
        Boundary(
            -Decimal(above), -Decimal(below), f"{name} rounds to -1 up to -{above}"
        ),
        Boundary(Decimal(below), Decimal(above), f"{name} rounds to 1 from {above} on"),
    ]


def _log_limits(name: str) -> list[Boundary]:
    return [
        starts_upper(Decimal(0), f"{name} returns NaN below 0"),
        ends_lower(Decimal(0), f"{name} returns -inf at 0"),
    ]


def _sqrt_limits(name: str) -> list[Boundary]:
    return [starts_upper(Decimal(0), f"{name} returns NaN below 0")]


@register_class_rule("Sigmoid", attributes=())
def _sigmoid(data: ClassInput) -> Sequence[Boundary]:
    return _sigmoid_limits(data.elem_type)


@register_class_rule("Tanh", attributes=())
def _tanh(data: ClassInput) -> Sequence[Boundary]:
    return _tanh_limits("Tanh", data.elem_type)


@register_class_rule("Log", attributes=())
def _log(data: ClassInput) -> Sequence[Boundary]:
    return _log_limits("Log")


@register_class_rule("Sqrt", attributes=())
def _sqrt(data: ClassInput) -> Sequence[Boundary]:
    return _sqrt_limits("Sqrt")


def _register_helper(
    names: Sequence[str], position: int, boundaries: Sequence[Boundary]
) -> None:
    for name in names:
        _HELPER_RULES[(name, position)] = tuple(boundaries)


for _type in ("f32", "f64", "f16", "bf16", "i8", "i16", "i32", "i64"):
    _register_helper(
        [f"ref_scalar_{_type}_relu"],
        0,
        [starts_upper(Decimal(0), "relu returns 0 below 0")],
    )
    _register_helper(
        [f"ref_scalar_{_type}_abs"],
        0,
        [starts_upper(Decimal(0), "abs negates below 0")],
    )
for _type in ("f32", "f64", "f16", "bf16"):
    _register_helper([f"ref_scalar_{_type}_log"], 0, _log_limits("log"))
    _register_helper([f"ref_scalar_{_type}_sqrt"], 0, _sqrt_limits("sqrt"))
for _type, _elem_type in (("f32", "float"), ("f64", "double")):
    _register_helper([f"ref_scalar_{_type}_tanh"], 0, _tanh_limits("tanh", _elem_type))


def _sigmoid_helper_limits(
    one: tuple[str, str], zero: tuple[str, str]
) -> list[Boundary]:
    """The sigmoid helper computes 1 / (1 + exp(-a)) in its type
    (``helper_templates``): 1 once 1 + exp(-a) rounds to 1, 0 once exp(-a)
    overflows; four places from the limit as for exp."""
    return [
        Boundary(
            Decimal(zero[0]),
            Decimal(zero[1]),
            f"sigmoid returns 0 up to {zero[0]} (exp(-a) overflows)",
        ),
        Boundary(
            Decimal(one[0]),
            Decimal(one[1]),
            f"sigmoid returns 1 from {one[1]} on (1 + exp(-a) rounds to 1)",
        ),
    ]


# 24 ln 2 = 16.6355323, ln(FLT_MAX) = 88.7228391
_register_helper(
    ["ref_scalar_f32_sigmoid"],
    0,
    _sigmoid_helper_limits(("16.6355", "16.6356"), ("-88.7229", "-88.7228")),
)
# 53 ln 2 = 36.7368006, ln(DBL_MAX) = 709.7827129
_register_helper(
    ["ref_scalar_f64_sigmoid"],
    0,
    _sigmoid_helper_limits(("36.7368", "36.7369"), ("-709.7828", "-709.7827")),
)


def _exp_limits(
    zero: tuple[str, str], subnormal: tuple[str, str], overflow: tuple[str, str]
) -> list[Boundary]:
    """At the limits of exp; each pair is the last value below and the first
    above the limit, four places apart so that both stay on their side
    after rounding to the parameter type."""
    texts = (
        "exp returns 0 up to {0}, a subnormal value from {1}",
        "exp returns a subnormal value up to {0}, a normal one from {1}",
        "exp returns a finite value up to {0}, inf from {1}",
    )
    return [
        Boundary(Decimal(below), Decimal(above), text.format(below, above))
        for text, (below, above) in zip(texts, (zero, subnormal, overflow))
    ]


# ln(2^-150) = -103.9720771, ln(2^-126) = -87.3365448, ln(FLT_MAX) = 88.7228391
_register_helper(
    ["ref_scalar_f32_exp"],
    0,
    _exp_limits(
        ("-103.9721", "-103.9720"), ("-87.3366", "-87.3365"), ("88.7228", "88.7229")
    ),
)
# ln(2^-1075) = -745.1332191, ln(2^-1022) = -708.3964185, ln(DBL_MAX) = 709.7827129
_register_helper(
    ["ref_scalar_f64_exp"],
    0,
    _exp_limits(
        ("-745.1333", "-745.1332"), ("-708.3965", "-708.3964"), ("709.7827", "709.7828")
    ),
)
