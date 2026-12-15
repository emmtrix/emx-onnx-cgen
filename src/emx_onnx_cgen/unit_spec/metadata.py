"""Spec metadata of an ONNX model (``com.emmtrix.spec.*`` keys).

The model owner states in the model what the compiler cannot know: the
operating range of the graph inputs, class labels, units, preconditions,
links to system requirements. Values are in the constraint notation of
test tools already and are passed through after a syntax check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

import onnx

from ..errors import UnitSpecError

SPEC_PREFIX = "com.emmtrix.spec."

MODEL_KEYS = frozenset(
    {"id_prefix", "title", "class_labels", "reference_tolerance_abs", "satisfies"}
)
VALUE_KEYS = frozenset(
    {
        "range",
        "classes",
        "class_names",
        "class_labels",
        "units",
        "precondition",
        "range_rationale",
        "layout",
        "invariant",
    }
)

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_INTERVAL_RE = re.compile(rf"^\[\s*({_NUMBER})\s*\.\.\s*({_NUMBER})\s*\]$")


@dataclass(frozen=True)
class Interval:
    """A closed interval as written, with its bounds as numbers."""

    text: str
    low: float
    high: float


def spec_props(
    props: Iterable[onnx.StringStringEntryProto],
    allowed: frozenset[str],
    owner: str,
) -> dict[str, str]:
    """The spec keys of ``metadata_props``, without the prefix.

    An unknown key under the prefix is an error, so that a typo does not
    silently drop a range.
    """
    values: dict[str, str] = {}
    for prop in props:
        if not prop.key.startswith(SPEC_PREFIX):
            continue
        key = prop.key[len(SPEC_PREFIX) :]
        if key not in allowed:
            raise UnitSpecError(
                f"Unknown spec metadata key {prop.key!r} on {owner}. "
                f"Hint: known keys are {', '.join(sorted(allowed))}"
            )
        values[key] = prop.value.strip()
    return values


def parse_interval(text: str, *, key: str, owner: str) -> Interval:
    match = _INTERVAL_RE.match(text.strip())
    if match is None:
        raise UnitSpecError(
            f"Spec metadata {SPEC_PREFIX}{key} of {owner}: {text!r} is no "
            "interval. Hint: write [low..high], e.g. [-1.5..2.0]"
        )
    low, high = float(match[1]), float(match[2])
    if low > high:
        raise UnitSpecError(
            f"Spec metadata {SPEC_PREFIX}{key} of {owner}: the interval "
            f"{text!r} is empty (low > high). Hint: swap the bounds"
        )
    return Interval(text=text.strip(), low=low, high=high)


def parse_classes(
    text: str, value_range: Interval | None, *, owner: str
) -> tuple[Interval, ...]:
    """Classes ``[a..b], [c..d]``: ordered, disjoint and inside the range."""
    parts = re.findall(r"\[[^\]]*\]", text)
    rest = re.sub(r"\[[^\]]*\]", "", text).replace(",", "").strip()
    if not parts or rest:
        raise UnitSpecError(
            f"Spec metadata {SPEC_PREFIX}classes of {owner}: {text!r} is no "
            "list of intervals. Hint: write [a..b], [c..d]"
        )
    classes = tuple(parse_interval(part, key="classes", owner=owner) for part in parts)
    for previous, current in zip(classes, classes[1:]):
        if current.low <= previous.high:
            raise UnitSpecError(
                f"Spec metadata {SPEC_PREFIX}classes of {owner}: classes must "
                f"be ordered and disjoint, but {previous.text} and "
                f"{current.text} are not. Hint: list the classes in ascending "
                "order without overlap"
            )
    if value_range is not None and (
        classes[0].low < value_range.low or classes[-1].high > value_range.high
    ):
        raise UnitSpecError(
            f"Spec metadata {SPEC_PREFIX}classes of {owner}: the classes "
            f"{text!r} leave the range {value_range.text}. Hint: widen "
            f"{SPEC_PREFIX}range or narrow the classes"
        )
    return classes


def parse_class_labels(text: str) -> tuple[tuple[int, str], ...]:
    """``0=rest, 1=motion``: the output indices with their labels."""
    labels = []
    for entry in (item.strip() for item in text.split(",")):
        number, _, label = entry.partition("=")
        if not re.fullmatch(r"-?\d+", number.strip()) or not label.strip():
            raise UnitSpecError(
                f"Spec metadata {SPEC_PREFIX}class_labels: {entry!r} is no "
                "label. Hint: write index=name pairs, e.g. 0=rest, 1=motion"
            )
        labels.append((int(number), label.strip()))
    return tuple(labels)


@dataclass(frozen=True)
class ValueMetadata:
    """The spec metadata of one graph input or output."""

    value_range: Interval | None = None
    classes: tuple[Interval, ...] = ()
    class_names: str | None = None
    # The meaning of the indices of an output (`0=rest, 1=motion`), as the
    # model key of the same name.
    class_labels: str | None = None
    units: str | None = None
    precondition: str | None = None
    range_rationale: str | None = None
    layout: str | None = None
    invariant: str | None = None

    @classmethod
    def from_props(cls, props: Mapping[str, str], owner: str) -> ValueMetadata:
        value_range = (
            parse_interval(props["range"], key="range", owner=owner)
            if "range" in props
            else None
        )
        classes = (
            parse_classes(props["classes"], value_range, owner=owner)
            if "classes" in props
            else ()
        )
        if classes and value_range is None:
            raise UnitSpecError(
                f"Spec metadata of {owner}: {SPEC_PREFIX}classes needs "
                f"{SPEC_PREFIX}range. Hint: add {SPEC_PREFIX}range to {owner}"
            )
        return cls(
            value_range=value_range,
            classes=classes,
            class_names=props.get("class_names"),
            class_labels=props.get("class_labels"),
            units=props.get("units"),
            precondition=props.get("precondition"),
            range_rationale=props.get("range_rationale"),
            layout=props.get("layout"),
            invariant=props.get("invariant"),
        )
