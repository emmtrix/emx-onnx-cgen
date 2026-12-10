"""Requirements of the scalar helpers (``ref_scalar_<type>_<function>``).

The helpers have no ONNX node; their requirement is the mathematical
definition emx gives them, stated here independently of the code that
generates them (``shared/scalar_functions.py``). The floating-point helpers
(float, double, float16, bfloat16), the integer helpers of the fixed-width
types and the logical bool helpers have a definition for the functions
below; the others keep a generic requirement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HELPER_RE = re.compile(r"^ref_scalar_(?P<type>[a-z0-9]+?)_(?P<function>[a-z0-9_]+)$")


@dataclass(frozen=True)
class _FloatType:
    # Type of the parameters and the result.
    c_type: str
    # Type the helper computes in, and the suffix of its <math.h> functions.
    math_type: str
    suffix: str

    def rounding(self) -> str:
        """The sentence on the rounding of a result computed in math_type."""
        if self.c_type == self.math_type:
            return ""
        return (
            f" The helper computes in {self.math_type} and rounds the result to "
            f"{self.c_type} (round to nearest even)."
        )


_FLOAT_TYPES = {
    "f32": _FloatType("float", "float", "f"),
    "f64": _FloatType("double", "double", ""),
    "f16": _FloatType("_Float16", "double", ""),
    "bf16": _FloatType("__bf16", "double", ""),
}
# Integer helper type -> (bits, signed). _BitInt(2) and _BitInt(4) are not
# promoted to int, so their arithmetic differs; they stay generic.
_INT_TYPES = {
    "i8": (8, True),
    "i16": (16, True),
    "i32": (32, True),
    "i64": (64, True),
    "u8": (8, False),
    "u16": (16, False),
    "u32": (32, False),
    "u64": (64, False),
}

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
_BOOL_FUNCTIONS = {
    ("logical_and", 2): "a && b, true if both are true",
    ("logical_or", 2): "a || b, true if at least one is true",
    ("logical_xor", 2): "true if exactly one of a and b is true",
    ("logical_not", 1): "!a, true if a is false",
}


@dataclass(frozen=True)
class HelperText:
    text: str
    # False: no definition, the requirement is generic.
    defined: bool


def helper_requirement(name: str, params: tuple[str, ...]) -> HelperText:
    match = _HELPER_RE.match(name)
    if match is None:
        return _generic(name)
    type_name, function = match["type"], match["function"]
    text = None
    if type_name in _FLOAT_TYPES:
        text = _float_text(name, _FLOAT_TYPES[type_name], function, params)
    elif type_name in _INT_TYPES:
        bits, signed = _INT_TYPES[type_name]
        text = _int_text(name, bits, signed, function, params)
    elif type_name == "bool":
        definition = _BOOL_FUNCTIONS.get((function, len(params)))
        if definition is not None:
            text = f"{name}({', '.join(params)}) shall return {definition}."
    return HelperText(text, True) if text is not None else _generic(name)


def _float_text(
    name: str, float_type: _FloatType, function: str, params: tuple[str, ...]
) -> str | None:
    args = ", ".join(params)
    suffix = float_type.suffix
    math_type = float_type.math_type
    rounding = float_type.rounding()
    if function in _LIBM_UNARY and len(params) == 1:
        c99 = _LIBM_UNARY[function] + suffix
        return (
            f"{name}({args}) shall return {c99}({args}) as C99 <math.h> "
            f"defines it for {math_type}, including its special values.{rounding}"
        )
    if function in _LIBM_BINARY and len(params) == 2:
        c99 = _LIBM_BINARY[function] + suffix
        text = (
            f"{name}({args}) shall return {c99}({args}) as C99 <math.h> "
            f"defines it for {math_type}, including its special values"
        )
        if _LIBM_BINARY[function] in ("fmax", "fmin"):
            larger = "larger" if _LIBM_BINARY[function] == "fmax" else "smaller"
            text += f" (the {larger} argument; if one argument is NaN, the other)"
        return text + "." + rounding
    if function in ("max_or_nan", "min_or_nan") and len(params) == 2:
        first, second = params
        larger = "larger" if function == "max_or_nan" else "smaller"
        return (
            f"{name}({args}) shall return NaN if {first} or {second} is NaN; "
            f"otherwise the {larger} of {first} and {second}, and {first} if "
            "they compare equal (as -0.0 and +0.0 do)."
        )
    if function in _OPERATORS and len(params) == 2:
        # A result of +, -, * or / computed in a type with more than twice
        # the precision and then rounded equals the operation in c_type.
        return (
            f"{name}({args}) shall return {params[0]} {_OPERATORS[function]} "
            f"{params[1]}, the IEEE 754 operation in {float_type.c_type} (round "
            "to nearest even)."
        )
    if len(params) != 1:
        return None
    single = params[0]
    exact = {
        "neg": f"-{single}, {single} with the sign flipped (also for 0 and NaN)",
        "relu": (
            f"0 if {single} < 0, else {single} (NaN and -0.0 are returned unchanged)"
        ),
    }
    if function in exact:
        return f"{name}({single}) shall return {exact[function]}."
    computed = {
        "reciprocal": f"1 / {single} in {math_type} arithmetic",
        "sigmoid": (
            f"1 / (1 + exp{suffix}(-{single})) in {math_type} arithmetic, "
            f"with exp{suffix} of C99 <math.h>"
        ),
    }
    if function in computed:
        return f"{name}({single}) shall return {computed[function]}.{rounding}"
    return None


def _int_text(
    name: str, bits: int, signed: bool, function: str, params: tuple[str, ...]
) -> str | None:
    c_type = f"{'' if signed else 'u'}int{bits}_t"
    minimum = f"INT{bits}_MIN"
    if len(params) == 2:
        first, second = params
        call = f"{name}({first}, {second})"
        if function in ("maximum", "minimum", "max_or_nan", "min_or_nan"):
            larger = "larger" if function in ("maximum", "max_or_nan") else "smaller"
            return f"{call} shall return the {larger} of {first} and {second}."
        if function not in ("add", "sub", "mul"):
            return None
        expression = f"{first} {_OPERATORS[function]} {second}"
        if not signed:
            return f"{call} shall return {expression} modulo 2^{bits}."
        if bits < 32:
            return (
                f"{call} shall return {expression}, computed in int and "
                f"converted to {c_type}: a result outside the range of {c_type} "
                f"wraps modulo 2^{bits} (C99 leaves this conversion "
                "implementation-defined; two's-complement compilers wrap)."
            )
        return (
            f"{call} shall return {expression}. Precondition: the result lies "
            f"in the range of {c_type}; C leaves a signed overflow undefined."
        )
    if len(params) != 1:
        return None
    single = params[0]
    call = f"{name}({single})"
    if signed:
        definitions = {
            "neg": (
                f"-{single}; for {single} = {minimum} it returns {minimum} "
                "(the negation wraps)"
            ),
            "abs": (
                f"the absolute value of {single}; for {single} = {minimum} it "
                f"returns {minimum}, which has no positive counterpart"
            ),
            "relu": f"{single} if {single} > 0, else 0",
        }
    else:
        definitions = {
            "neg": f"-{single} modulo 2^{bits}",
            "abs": single,
            "relu": single,
        }
    if function in definitions:
        return f"{call} shall return {definitions[function]}."
    return None


def _generic(name: str) -> HelperText:
    return HelperText(
        f"{name} implements the scalar function its name gives for its "
        "parameter type, as emx-onnx-cgen defines it in its scalar function "
        "registry. The spec has no definition of it yet.",
        False,
    )
