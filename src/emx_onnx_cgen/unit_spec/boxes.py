"""Boxes (an interval per element) and what a bound rule sees of a node."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

import numpy as np
import onnx
from onnx import TypeProto, helper

if TYPE_CHECKING:
    from .sound import Subgraphs

Bound = tuple[float, float]
FLOAT_TYPES = frozenset({"float", "double", "float16", "bfloat16"})
FLOAT_MAX = {
    "float": float(np.finfo(np.float32).max),
    "double": float(np.finfo(np.float64).max),
    "float16": float(np.finfo(np.float16).max),
    "bfloat16": 3.3895313892515355e38,
}


@dataclass(frozen=True)
class Box:
    """Lower and upper bound per element; rank 0 bounds every element."""

    low: np.ndarray
    high: np.ndarray

    @staticmethod
    def point(values: np.ndarray) -> Box:
        """The values as both bounds, not copied: a model's constants can be
        large, and the rules compute in float64 anyway."""
        return Box(values, values)

    @staticmethod
    def interval(low: float, high: float) -> Box:
        return Box(np.asarray(low, dtype=np.float64), np.asarray(high, np.float64))

    def hull(self) -> Bound:
        return float(np.min(self.low)), float(np.max(self.high))

    def mid_rad(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.low + self.high) / 2, (self.high - self.low) / 2

    def is_finite(self) -> bool:
        return bool(np.isfinite(self.low).all() and np.isfinite(self.high).all())


_NO_PRODUCERS: Mapping[str, onnx.NodeProto] = MappingProxyType({})


@dataclass(frozen=True)
class NodeContext:
    node: onnx.NodeProto
    boxes: Mapping[str, Box]
    constants: Mapping[str, np.ndarray]
    shapes: Mapping[str, tuple[int | str | None, ...]]
    elem_types: Mapping[str, str | None]
    opset: int
    # Runs the subgraphs of If, Loop and Scan.
    subgraphs: Subgraphs | None = None
    # The node that computes each tensor of the graph and its scopes.
    producers: Mapping[str, onnx.NodeProto] = _NO_PRODUCERS

    def name(self, index: int) -> str:
        return self.node.input[index] if index < len(self.node.input) else ""

    def box(self, index: int) -> Box | None:
        name = self.name(index)
        return self.boxes.get(name) if name else None

    def full(self, index: int) -> Box | None:
        """The box of an input, with one interval per element where the
        shape is known, else one interval for all elements: a rule's box of
        a lower rank (it broadcasts like the op) does not tell which axes of
        the input it stands for."""
        box = self.box(index)
        shape = self.static_shape(index)
        if box is None or box.low.shape == shape:
            return box
        if shape is None:
            if box.low.ndim == 0 and box.high.ndim == 0:
                return box
            return Box.interval(*box.hull())
        try:
            return Box(
                np.broadcast_to(box.low, shape), np.broadcast_to(box.high, shape)
            )
        except ValueError:
            return None

    def constant(self, index: int) -> np.ndarray | None:
        name = self.name(index)
        return self.constants.get(name) if name else None

    def static_shape(self, index: int) -> tuple[int, ...] | None:
        """The shape of an input where it is known (a constant has the
        shape of its value)."""
        shape = self.shapes.get(self.name(index))
        constant = self.constant(index)
        if shape is None and constant is not None:
            return tuple(constant.shape)
        if shape is None or not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            return None
        return tuple(shape)  # type: ignore[arg-type]

    def attribute(self, name: str, default: object) -> object:
        for attr in self.node.attribute:
            if attr.name == name:
                return helper.get_attribute_value(attr)
        return default

    def output_type(self) -> str | None:
        return self.elem_types.get(self.node.output[0])

    def rows_sum_to_one(self, index: int) -> bool:
        """Whether input ``index`` is the output of a Softmax over its last
        axis: non-negative weights that add up to 1 along that axis."""
        producer = self.producers.get(self.name(index))
        if producer is None or producer.op_type != "Softmax":
            return False
        if producer.domain not in ("", "ai.onnx"):
            return False
        shape = self.static_shape(index)
        if not shape:
            return False
        axis = -1 if self.opset >= 13 else 1
        for attr in producer.attribute:
            if attr.name == "axis":
                axis = int(helper.get_attribute_value(attr))
        return -len(shape) <= axis < len(shape) and axis % len(shape) == len(shape) - 1


def node_evaluator(ctx: NodeContext, opset: int | None = None):
    """The node alone as a model of the graph's opset (or ``opset``), for
    onnx.reference."""
    from onnx.reference import ReferenceEvaluator

    node = ctx.node
    graph = helper.make_graph(
        [node],
        "node",
        [helper.make_value_info(name, TypeProto()) for name in node.input if name],
        [helper.make_value_info(name, TypeProto()) for name in node.output if name],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", opset or ctx.opset)],
        ir_version=8,
    )
    return ReferenceEvaluator(model)
