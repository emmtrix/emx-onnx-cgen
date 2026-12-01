"""Operators whose result jumps when an input moves by a rounding error.

A float difference of one ULP in front of such an operator is harmless for
the operator itself, but it can move a value across a rounding or decision
boundary: a quantized integer changes by one, a comparison flips, another
index wins. Everything behind the operator then differs, although no kernel
computes anything wrong. Verification uses this registry to tell these jumps
apart from kernel errors.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sensitivity:
    reason: str
    # How far an integer output may move at a rounding tie (0: not at all)
    integer_tie_tolerance: int = 0


_ROUNDING = Sensitivity("rounds to an integer", integer_tie_tolerance=1)
_QUANTIZING = Sensitivity("quantizes: rounds x / scale", integer_tie_tolerance=1)
_REQUANTIZING = Sensitivity("requantizes its result", integer_tie_tolerance=1)
_SELECTING = Sensitivity("selects by comparing values; close values can swap")
_COMPARING = Sensitivity("compares; the result flips when the inputs are close")

SENSITIVE_OPS: dict[tuple[str, str], Sensitivity] = {
    ("", "Round"): _ROUNDING,
    ("", "Floor"): _ROUNDING,
    ("", "Ceil"): _ROUNDING,
    # Tolerated only for a float input (local_verification._is_rounding_tie)
    ("", "Cast"): Sensitivity(
        "float to integer conversion truncates", integer_tie_tolerance=1
    ),
    ("", "QuantizeLinear"): _QUANTIZING,
    ("", "DynamicQuantizeLinear"): Sensitivity(
        "quantizes with a scale from the input's range: rounds x / scale",
        integer_tie_tolerance=1,
    ),
    ("", "QLinearConv"): _REQUANTIZING,
    ("", "QLinearMatMul"): _REQUANTIZING,
    ("com.microsoft", "QGemm"): _REQUANTIZING,
    ("com.microsoft", "QLinearAdd"): _REQUANTIZING,
    ("com.microsoft", "QLinearMul"): _REQUANTIZING,
    ("com.microsoft", "QLinearSoftmax"): _REQUANTIZING,
    ("", "ArgMax"): _SELECTING,
    ("", "ArgMin"): _SELECTING,
    ("", "TopK"): _SELECTING,
    ("", "Hardmax"): _SELECTING,
    ("", "Greater"): _COMPARING,
    ("", "GreaterOrEqual"): _COMPARING,
    ("", "Less"): _COMPARING,
    ("", "LessOrEqual"): _COMPARING,
    ("", "Equal"): _COMPARING,
}


def sensitivity(op_type: str, domain: str | None = "") -> Sensitivity | None:
    """The sensitivity of an operator, or None if small errors stay small.

    The default domain may come as "", "ai.onnx" or None (IR nodes).
    """
    key_domain = "" if domain in (None, "ai.onnx") else domain
    return SENSITIVE_OPS.get((key_domain, op_type))
