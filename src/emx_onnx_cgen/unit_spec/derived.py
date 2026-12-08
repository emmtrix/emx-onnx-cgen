"""Ranges of the arguments of the scalar helpers, derived per calling op.

A rule states what a node function of an ONNX op passes to a helper, from
the ranges of the node's inputs. It follows the ONNX semantics of the op
and the way emx's kernel for it calls the helper (checked against the
generated code in ``tests/test_unit_spec_ranges.py``): e.g. Softmax calls
``exp(x - max(x))`` with ``max(x)`` over the reduced axes, so the argument
lies in ``[lo - hi..0]``. A helper argument gets a range only if every call
of every caller has a rule and inputs with a range.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .sound import Bound

_HELPER_RE = re.compile(r"^ref_scalar_[a-z0-9]+?_(?P<function>[a-z0-9_]+)$")

# Elementwise ops whose kernel calls one helper on each element of input 0;
# value: the helper function (before the ``__<parameters>`` suffix).
_UNARY = {
    "Abs": "abs",
    "Acos": "acos",
    "Acosh": "acosh",
    "Asin": "asin",
    "Asinh": "asinh",
    "Atan": "atan",
    "Atanh": "atanh",
    "Ceil": "ceil",
    "Cos": "cos",
    "Cosh": "cosh",
    "Elu": "elu",
    "Erf": "erf",
    "Exp": "exp",
    "Floor": "floor",
    "Gelu": "gelu",
    "HardSigmoid": "hardsigmoid",
    "HardSwish": "hardswish",
    "LeakyRelu": "leaky_relu",
    "Log": "log",
    "Mish": "mish",
    "Neg": "neg",
    "Reciprocal": "reciprocal",
    "Relu": "relu",
    "Round": "nearbyint",
    "Selu": "selu",
    "Sigmoid": "sigmoid",
    "Sign": "sign",
    "Sin": "sin",
    "Sinh": "sinh",
    "Softplus": "softplus",
    "Softsign": "softsign",
    "Sqrt": "sqrt",
    "Tan": "tan",
    "Tanh": "tanh",
}
# Elementwise ops whose kernel calls one helper on input 0 and input 1.
_BINARY = {
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "Pow": "pow",
    "Mod": "fmod",
}
# Variadic ops that fold their inputs with a helper (acc, input k).
_VARIADIC = {"Max": "maximum", "Min": "minimum"}


@dataclass(frozen=True)
class CallSite:
    """One call of a node function, as a derivation rule sees it."""

    op_type: str
    # The bound of each ONNX input of the node, None if unknown.
    inputs: tuple[Bound | None, ...]
    # Elements a Softmax/LogSoftmax reduces over, None if unknown.
    reduced_count: int | None = None


@dataclass(frozen=True)
class Derivation:
    # The bound of each helper parameter.
    bounds: tuple[Bound, ...]
    # How the caller computes the arguments, for the spec text.
    reason: str


def helper_function(helper: str) -> str | None:
    """``exp`` for ``ref_scalar_f32_exp``, ``elu`` for ``ref_scalar_f32_elu__1``."""
    match = _HELPER_RE.match(helper)
    return match["function"].split("__")[0] if match else None


def derive(helper: str, param_count: int, site: CallSite) -> Derivation | None:
    """The argument bounds of ``helper`` in one call of an op; None if no
    rule covers it or an input bound is missing."""
    function = helper_function(helper)
    op_type = site.op_type
    if function is None:
        return None
    if _UNARY.get(op_type) == function and param_count == 1:
        x = _input(site, 0)
        return None if x is None else Derivation((x,), f"input 0 of {op_type}")
    if _BINARY.get(op_type) == function and param_count == 2:
        a, b = _input(site, 0), _input(site, 1)
        if a is None or b is None:
            return None
        return Derivation((a, b), f"input 0 and input 1 of {op_type}")
    if _VARIADIC.get(op_type) == function and param_count == 2:
        bounds = [_input(site, index) for index in range(len(site.inputs))]
        if not bounds or any(bound is None for bound in bounds):
            return None
        both = hull([bound for bound in bounds if bound is not None])
        return Derivation(
            (both, both), f"inputs of {op_type} and their running {function}"
        )
    if op_type in ("Softmax", "LogSoftmax"):
        return _softmax(function, param_count, site)
    return None


def has_rule(helper: str, param_count: int, op_type: str) -> bool:
    """Whether a rule covers the arguments ``op_type`` passes to ``helper``."""
    function = helper_function(helper)
    if function is None:
        return False
    if op_type in ("Softmax", "LogSoftmax"):
        return (function, param_count) in (("maximum", 2), ("exp", 1)) or (
            op_type == "LogSoftmax" and (function, param_count) == ("log", 1)
        )
    tables = ((_UNARY, 1), (_BINARY, 2), (_VARIADIC, 2))
    return any(
        table.get(op_type) == function and param_count == count
        for table, count in tables
    )


def _softmax(function: str, param_count: int, site: CallSite) -> Derivation | None:
    x = _input(site, 0)
    if x is None:
        return None
    op_type = site.op_type
    if function == "maximum" and param_count == 2:
        return Derivation((x, x), f"input 0 of {op_type} and its running maximum")
    if function == "exp" and param_count == 1:
        return Derivation(
            ((x[0] - x[1], 0.0),),
            f"x - max(x) over the {op_type} axis, for x of input 0",
        )
    if function == "log" and param_count == 1 and op_type == "LogSoftmax":
        count = site.reduced_count
        if count is None:
            return None
        # sum(exp(x - max(x))) has one term exp(0) = 1 and count terms <= 1.
        return Derivation(
            ((1.0, float(count)),),
            f"the sum of exp(x - max(x)) over the {count} elements of the "
            f"{op_type} axis",
        )
    return None


def _input(site: CallSite, index: int) -> Bound | None:
    return site.inputs[index] if index < len(site.inputs) else None


def hull(bounds: Sequence[Bound]) -> Bound:
    return min(bound[0] for bound in bounds), max(bound[1] for bound in bounds)
