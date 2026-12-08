"""Requirements of the scalar helpers (``ref_scalar_<type>_<function>``).

The helpers have no ONNX node; their requirement is the mathematical
definition emx gives them, stated here independently of the code that
generates them (``shared/scalar_functions.py``). Only the float and double
helpers have a definition; the others keep a generic requirement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HELPER_RE = re.compile(r"^ref_scalar_(?P<type>[a-z0-9]+?)_(?P<function>[a-z0-9_]+)$")
# Helper type -> (C type, suffix of the C99 <math.h> functions).
_C_TYPES = {"f32": ("float", "f"), "f64": ("double", "")}

# Functions of C99 <math.h>: helper function -> C99 base name.
_LIBM_UNARY = {
    "abs": "fabs",
    "acos": "acos",
    "asin": "asin",
    "atan": "atan",
    "ceil": "ceil",
    "cos": "cos",
    "cosh": "cosh",
    "erf": "erf",
    "exp": "exp",
    "floor": "floor",
    "log": "log",
    "sin": "sin",
    "sinh": "sinh",
    "sqrt": "sqrt",
    "tan": "tan",
    "tanh": "tanh",
}
_LIBM_BINARY = {
    "atan2": "atan2",
    "fmax": "fmax",
    "fmin": "fmin",
    "fmod": "fmod",
    "hypot": "hypot",
    "maximum": "fmax",
    "minimum": "fmin",
    "pow": "pow",
}
_OPERATORS = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


@dataclass(frozen=True)
class HelperText:
    text: str
    # False: no definition, the requirement is generic.
    defined: bool


def helper_requirement(name: str, params: tuple[str, ...]) -> HelperText:
    match = _HELPER_RE.match(name)
    c_type = _C_TYPES.get(match["type"]) if match else None
    if match is None or c_type is None:
        return _generic(name)
    function = match["function"]
    type_name, suffix = c_type
    args = ", ".join(params)
    if function in _LIBM_UNARY and len(params) == 1:
        c99 = _LIBM_UNARY[function] + suffix
        return HelperText(
            f"{name}({args}) shall return {c99}({args}) as C99 <math.h> "
            f"defines it for {type_name}, including its special values.",
            True,
        )
    if function in _LIBM_BINARY and len(params) == 2:
        c99 = _LIBM_BINARY[function] + suffix
        text = (
            f"{name}({args}) shall return {c99}({args}) as C99 <math.h> "
            f"defines it for {type_name}, including its special values"
        )
        if _LIBM_BINARY[function] in ("fmax", "fmin"):
            larger = "larger" if _LIBM_BINARY[function] == "fmax" else "smaller"
            text += f" (the {larger} argument; if one argument is NaN, the other)"
        return HelperText(text + ".", True)
    if function in _OPERATORS and len(params) == 2:
        return HelperText(
            f"{name}({args}) shall return {params[0]} {_OPERATORS[function]} "
            f"{params[1]}, the IEEE 754 operation in {type_name} (round to "
            "nearest even).",
            True,
        )
    single = params[0] if len(params) == 1 else None
    definitions = {
        "neg": f"-{single}, {single} with the sign flipped (also for 0 and NaN)",
        "relu": (
            f"0 if {single} < 0, else {single} (NaN and -0.0 are returned unchanged)"
        ),
        "reciprocal": f"1 / {single} in {type_name} arithmetic",
        "sigmoid": (
            f"1 / (1 + exp{suffix}(-{single})) in {type_name} arithmetic, "
            f"with exp{suffix} of C99 <math.h>"
        ),
    }
    if single is not None and function in definitions:
        return HelperText(
            f"{name}({single}) shall return {definitions[function]}.", True
        )
    return _generic(name)


def _generic(name: str) -> HelperText:
    return HelperText(
        f"{name} implements the scalar function its name gives for its "
        "parameter type, as emx-onnx-cgen defines it in its scalar function "
        "registry. The spec has no definition of it yet.",
        False,
    )
