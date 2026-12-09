"""Which nodes a rule of the unit specification covers.

The rules (interval and zonotope propagation, requirement templates,
equivalence classes) are written from the ONNX operator specification and
kept apart from the kernels, so that a kernel and its specification do not
share a misreading of an attribute. So that a new attribute or input of an
op does not go unnoticed either, a rule declares what it was written for:

* the attributes it handles, for any value (``EVERY_ATTRIBUTE``: all of
  them, for a rule that evaluates the node with ``onnx.reference``);
  every other attribute only with its schema default;
* for the default domain, the schema version of the op it follows
  (``REVIEWED_VERSIONS``, shared by all rules of the op): a newer version may
  add attributes, inputs or change the semantics.

A node outside of this gets nothing from the rule (no bound, the generic
requirement, no classes), as if the op had no rule.
``tests/test_unit_spec_coverage.py`` fails when the installed onnx has a newer
version of an op with a rule: raising the onnx pin shows the rules to review.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, Iterable, Iterator, Mapping, Sequence, TypeVar

import onnx

from .attributes import attribute_json

R = TypeVar("R")

EVERY_ATTRIBUTE = None
# Attributes without effect on the values (an optimization hint of opset 1).
_WITHOUT_EFFECT = frozenset({"consumed_inputs"})


@dataclass(frozen=True)
class Registration(Generic[R]):
    rule: R
    # None: every attribute (EVERY_ATTRIBUTE).
    attributes: frozenset[str] | None


class RuleRegistry(Generic[R]):
    """The rules of one kind, by domain and op type, with what they cover."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[tuple[str, str], Registration[R]] = {}

    def add(
        self,
        op_types: Sequence[str],
        rule: R,
        *,
        attributes: Iterable[str] | None,
        domain: str = "",
    ) -> None:
        handled = None if attributes is None else frozenset(attributes)
        for op_type in op_types:
            key = (_domain(domain), op_type)
            if key in self._entries:
                raise ValueError(f"{self.kind} for {op_type} exists")
            self._entries[key] = Registration(rule, handled)

    def registration(self, domain: str, op_type: str) -> Registration[R] | None:
        return self._entries.get((_domain(domain), op_type))

    def keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._entries))

    def lookup(
        self,
        op_type: str,
        domain: str,
        opset: int | None,
        attributes: Mapping[str, object],
    ) -> R | None:
        """The rule for a node, if it covers the node."""
        registration = self.registration(domain, op_type)
        if registration is None or uncovered(
            op_type, domain, opset, attributes, registration.attributes
        ):
            return None
        return registration.rule

    def gap(
        self,
        op_type: str,
        domain: str,
        opset: int | None,
        attributes: Mapping[str, object],
    ) -> str | None:
        """Why the rule for a node does not cover it; None if it does or
        there is no rule."""
        registration = self.registration(domain, op_type)
        if registration is None:
            return None
        return uncovered(op_type, domain, opset, attributes, registration.attributes)


class NodeAttributes(Mapping[str, object]):
    """The attributes a node sets, as JSON-compatible values, converted
    when read (a tensor attribute may be large)."""

    def __init__(self, node: onnx.NodeProto) -> None:
        self._attributes = {attr.name: attr for attr in node.attribute}

    def __getitem__(self, name: str) -> object:
        return attribute_json(self._attributes[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._attributes)

    def __len__(self) -> int:
        return len(self._attributes)


def uncovered(
    op_type: str,
    domain: str,
    opset: int | None,
    attributes: Mapping[str, object],
    handled: frozenset[str] | None,
) -> str | None:
    """Why a rule that handles ``handled`` does not cover the node; None if
    it does. ``attributes`` may include the schema defaults."""
    domain = _domain(domain)
    schema = schema_of(op_type, domain, opset)
    if domain == "":
        if schema is None:
            return f"onnx has no schema of {op_type} for opset {opset}"
        reviewed = REVIEWED_VERSIONS.get(op_type)
        if reviewed is None:
            return f"no schema version of {op_type} was reviewed for the rule"
        if schema.since_version > reviewed:
            return (
                f"the node is {op_type}-{schema.since_version}, the rule "
                f"follows {op_type}-{reviewed}"
            )
    if handled is None:
        return None
    for name in sorted(attributes):
        if name in handled or name in _WITHOUT_EFFECT:
            continue
        if schema is not None and name in schema.attributes:
            default = schema.attributes[name].default_value
            if (
                default.type != onnx.AttributeProto.UNDEFINED
                and attribute_json(default) == attributes[name]
            ):
                continue
        return f"the rule does not handle the attribute {name} = {attributes[name]}"
    return None


@lru_cache(maxsize=None)
def schema_of(
    op_type: str, domain: str, opset: int | None
) -> onnx.defs.OpSchema | None:
    try:
        if opset is None:
            return onnx.defs.get_schema(op_type, _domain(domain))
        return onnx.defs.get_schema(op_type, opset, _domain(domain))
    except onnx.defs.SchemaError:
        return None


def _domain(domain: str) -> str:
    return "" if domain == "ai.onnx" else domain


# Per default-domain op with a rule: the latest schema version its rules
# were checked against.
REVIEWED_VERSIONS: dict[str, int] = {
    "Abs": 13,
    "Add": 14,
    "Asinh": 22,
    "Atan": 22,
    "Attention": 25,
    "AveragePool": 22,
    "BatchNormalization": 15,
    "Cast": 28,
    "Ceil": 13,
    "Clip": 13,
    "Concat": 13,
    "Conv": 22,
    "ConvInteger": 10,
    "Cos": 22,
    "CumSum": 14,
    "DepthToSpace": 28,
    "DequantizeLinear": 28,
    "Div": 14,
    "Dropout": 22,
    "DynamicQuantizeLinear": 11,
    "Elu": 22,
    "Erf": 13,
    "Exp": 13,
    "Expand": 13,
    "Flatten": 25,
    "Floor": 13,
    "Gather": 13,
    "GatherElements": 13,
    "GatherND": 13,
    "Gemm": 13,
    "GlobalAveragePool": 22,
    "GlobalMaxPool": 22,
    "HardSigmoid": 22,
    "Identity": 25,
    "LayerNormalization": 17,
    "LeakyRelu": 16,
    "Log": 13,
    "LogSoftmax": 13,
    "MatMul": 13,
    "MatMulInteger": 10,
    "Max": 13,
    "MaxPool": 22,
    "Mean": 13,
    "Min": 13,
    "Mul": 14,
    "Neg": 13,
    "PRelu": 16,
    "Pad": 25,
    "Pow": 15,
    "QLinearConv": 10,
    "QLinearMatMul": 21,
    "QuantizeLinear": 28,
    "Reciprocal": 13,
    "ReduceMax": 20,
    "ReduceMean": 18,
    "ReduceMin": 20,
    "ReduceSum": 13,
    "Relu": 14,
    "Reshape": 25,
    "Round": 22,
    "Selu": 22,
    "Sigmoid": 13,
    "Sin": 22,
    "Sinh": 22,
    "Slice": 13,
    "Softmax": 13,
    "Softplus": 22,
    "Softsign": 22,
    "SpaceToDepth": 28,
    "Split": 18,
    "Sqrt": 13,
    "Squeeze": 25,
    "Sub": 14,
    "Sum": 13,
    "Tanh": 13,
    "ThresholdedRelu": 22,
    "Tile": 13,
    "Transpose": 25,
    "Unsqueeze": 25,
    "Where": 16,
}
