"""Value ranges of tensors and their spelling in a constraint.

A test tool steps through a range by the last printed digit, so all numbers
of one constraint get the same number of decimals, and a narrow span gets
more decimals until it has at least ``MIN_STEPS`` steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from typing import Sequence

import numpy as np

from .metadata import Interval

# Strongest first: a shared function's parameter gets the weakest source
# of its callers.
RANGE_SOURCES = ("specified", "initializer", "sound", "derived")
WEIGHT_DECIMALS = 2
SOUND_DECIMALS = 1
MIN_STEPS = 10
_MAX_DECIMALS = 12
# Digits for quantizing any float to _MAX_DECIMALS places (max ~1.8e308).
PRECISION = 400


@dataclass(frozen=True)
class ValueRange:
    text: str
    low: float
    high: float
    source: str
    classes: tuple[Interval, ...] = ()

    def constraint(self, units: str | None) -> str:
        """``Range: [lo..hi]; Classes: [a..b], [c..d] Units: u``"""
        text = f"Range: {self.text}"
        if len(self.classes) > 1:
            text += "; Classes: " + ", ".join(item.text for item in self.classes)
        if units:
            text += f" Units: {units}"
        return text


def specified_range(interval: Interval, classes: Sequence[Interval]) -> ValueRange:
    return ValueRange(
        text=interval.text,
        low=interval.low,
        high=interval.high,
        source="specified",
        classes=tuple(classes),
    )


def exact_range(values: np.ndarray, *, source: str) -> ValueRange | None:
    """min/max of ``values``, rounded outward; None without finite values."""
    if values.size == 0:
        return None
    if values.dtype == np.bool_:
        values = values.astype(np.int64)
    if np.issubdtype(values.dtype, np.integer):
        low, high = int(values.min()), int(values.max())
        return ValueRange(f"[{low}..{high}]", float(low), float(high), source)
    if not np.issubdtype(values.dtype, np.floating):
        return None
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    # The shortest spelling of the element type: a float32 bound read back as
    # float32 is the same value again.
    low = Decimal(_shortest(float(finite.min()), finite.dtype))
    high = Decimal(_shortest(float(finite.max()), finite.dtype))
    if low == high:
        # A fixed value (e.g. a scale): exact, not rounded.
        text = _decimal_text(low)
        return ValueRange(f"[{text}..{text}]", float(low), float(high), source)
    return outward_range(low, high, WEIGHT_DECIMALS, source)


def sound_range(
    low: float, high: float, *, integer: bool, dtype: np.dtype | None = None
) -> ValueRange:
    """A bound by interval propagation (``sound``), rounded outward."""
    if low == high:
        # One value (e.g. a constant mask): exact, in the shortest spelling
        # of the element type.
        text = _decimal_text(
            Decimal(_shortest(float(low), dtype or np.dtype(np.float64))).normalize()
        )
        return ValueRange(f"[{text}..{text}]", float(low), float(high), "sound")
    if integer:
        low_int, high_int = math.floor(low), math.ceil(high)
        return ValueRange(
            f"[{low_int}..{high_int}]", float(low_int), float(high_int), "sound"
        )
    return outward_range(low, high, SOUND_DECIMALS, "sound")


def derived_range(low: float, high: float, decimals: int) -> ValueRange:
    """A range computed from other ranges, rounded outward; a single value
    (a constant argument) exactly."""
    if low == high:
        text = _decimal_text(Decimal(repr(float(low))).normalize())
        return ValueRange(f"[{text}..{text}]", float(low), float(high), "derived")
    return outward_range(
        Decimal(repr(float(low))), Decimal(repr(float(high))), decimals, "derived"
    )


def outward_range(
    low: float | Decimal, high: float | Decimal, decimals: int, source: str
) -> ValueRange:
    low = low if isinstance(low, Decimal) else Decimal(repr(low))
    high = high if isinstance(high, Decimal) else Decimal(repr(high))
    # A bound spelled with more decimals (an exact single value) does not
    # set the step: the loop runs at least once.
    with localcontext() as context:
        context.prec = PRECISION
        for places in range(min(decimals, _MAX_DECIMALS), _MAX_DECIMALS + 1):
            step = Decimal(1).scaleb(-places)
            low_dec = low.quantize(step, rounding=ROUND_FLOOR)
            high_dec = high.quantize(step, rounding=ROUND_CEILING)
            if (high_dec - low_dec) / step >= MIN_STEPS:
                break
    text = f"[{_decimal_text(low_dec)}..{_decimal_text(high_dec)}]"
    return ValueRange(text, float(low_dec), float(high_dec), source)


def union_range(ranges: Sequence[ValueRange]) -> ValueRange:
    """The range of a parameter that several callers pass different tensors."""
    first = ranges[0]
    source = max(
        (item.source for item in ranges), key=lambda name: RANGE_SOURCES.index(name)
    )
    if all(item.text == first.text for item in ranges):
        classes = (
            first.classes
            if all(item.classes == first.classes for item in ranges)
            else ()
        )
        return ValueRange(first.text, first.low, first.high, source, classes)
    low = min(item.low for item in ranges)
    high = max(item.high for item in ranges)
    if all(_is_integer_text(item.text) for item in ranges):
        return ValueRange(f"[{int(low)}..{int(high)}]", low, high, source)
    # The step of the spans; a single exact value (e.g. 0.1234567) does not
    # make the union finer.
    spans = [item for item in ranges if item.low != item.high]
    decimals = max((decimal_places(item.text) for item in spans), default=0)
    return outward_range(low, high, decimals, source)


def _shortest(value: float, dtype: np.dtype) -> str:
    if dtype == np.float32:
        return str(np.float32(value))
    return repr(value)


def _decimal_text(value: Decimal) -> str:
    if value == 0:
        value = abs(value)
    return f"{value:f}"


def _is_integer_text(text: str) -> bool:
    return "." not in text.replace("..", "") and "e" not in text.lower()


def decimal_places(text: str) -> int:
    places = 0
    for bound in text.strip("[]").split(".."):
        if "." in bound:
            places = max(places, len(bound.split(".")[1]))
    return places
