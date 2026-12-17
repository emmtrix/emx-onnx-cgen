"""Classifier goals of the reference vectors (``emx-onnx-cgen vectors``).

A model is a classifier if a graph output is a Softmax over its last axis
and the output or the model names its classes (``class_labels``). For such
a model the vectors also cover every class the candidates reach with a
clear decision, the numeric edges of the probabilities and the boundaries
between the classes. A decision is clear if the largest probability exceeds
the second one by more than twice the tolerance: only then does the C code
decide the same, whatever it rounds. Format: ``docs/reference-vectors.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import onnx

from .errors import ReferenceVectorError
from .unit_spec.metadata import (
    MODEL_KEYS,
    SPEC_PREFIX,
    VALUE_KEYS,
    parse_class_labels,
    spec_props,
)
from .vector_selection import Goals

# Bisection steps on the segment between two candidates: the boundary
# point is then within 2**-30 of the segment from the boundary.
BISECTION_STEPS = 30

NUMERIC_EDGES = ("a subnormal probability", "a zero probability", "a near tie")


@dataclass(frozen=True)
class Classification:
    argmax: int
    label: str | None
    # The largest probability minus the second one.
    margin: np.float32
    clear: bool


@dataclass(frozen=True)
class Classifier:
    output_index: int
    output_name: str
    classes: int
    labels: dict[int, str]
    # Twice the tolerance.
    threshold: float

    def class_name(self, index: int) -> str:
        return self.labels.get(index, str(index))

    def classify(self, probabilities: np.ndarray) -> Classification:
        flat = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        # A stable sort keeps the first of equal probabilities first, as
        # argmax does.
        order = np.argsort(-flat, kind="stable")
        top = int(order[0])
        margin = np.float32(flat[order[0]] - flat[order[1]])
        return Classification(
            argmax=top,
            label=self.labels.get(top),
            margin=margin,
            clear=bool(margin > self.threshold),
        )

    @staticmethod
    def saturated(probabilities: np.ndarray) -> bool:
        """Every probability is exactly 0 or 1: the output says nothing but
        the class."""
        flat = np.asarray(probabilities).reshape(-1)
        return bool(np.all((flat == 0) | (flat == 1)))

    def goals(self, probabilities: list[np.ndarray]) -> Goals:
        """Every class with a clear decision and the numeric edges, per
        candidate."""
        flat = np.stack(
            [np.asarray(p, dtype=np.float32).reshape(-1) for p in probabilities]
        )
        decisions = [self.classify(row) for row in flat]
        names = [f"class {self.class_name(index)}" for index in range(self.classes)]
        rows = [
            np.array([d.clear and d.argmax == index for d in decisions], dtype=bool)
            for index in range(self.classes)
        ]
        tiny = np.finfo(np.float32).tiny
        rows.append(np.any((flat > 0) & (flat < tiny), axis=1))
        rows.append(np.any(flat == 0, axis=1))
        rows.append(np.array([d.margin <= self.threshold for d in decisions]))
        names.extend(NUMERIC_EDGES)
        hits = np.array(rows, dtype=bool).reshape(len(rows), len(probabilities))
        return Goals(names, hits)


def find_classifier(model: onnx.ModelProto, tolerance: float) -> Classifier | None:
    """The first graph output that is a Softmax over its last axis and has
    class labels, else None."""
    model_labels = spec_props(model.metadata_props, MODEL_KEYS, "the model").get(
        "class_labels"
    )
    producers = {output: node for node in model.graph.node for output in node.output}
    opset = next(
        (
            entry.version
            for entry in model.opset_import
            if entry.domain in ("", "ai.onnx")
        ),
        0,
    )
    for index, value in enumerate(model.graph.output):
        owner = f"graph output {value.name!r}"
        labels = (
            spec_props(value.metadata_props, VALUE_KEYS, owner).get("class_labels")
            or model_labels
        )
        node = producers.get(value.name)
        dims = value.type.tensor_type.shape.dim
        if not labels or node is None or not dims:
            continue
        if any(not dim.HasField("dim_value") for dim in dims):
            continue
        shape = [dim.dim_value for dim in dims]
        classes = shape[-1]
        if classes < 2 or int(np.prod(shape[:-1])) != 1:
            continue
        if not _softmax_over_last_axis(node, opset, shape):
            continue
        parsed = dict(parse_class_labels(labels))
        outside = [number for number in parsed if not 0 <= number < classes]
        if outside:
            raise ReferenceVectorError(
                f"Spec metadata {SPEC_PREFIX}class_labels names the index "
                f"{outside[0]}, but {owner} has {classes} classes. Hint: number "
                f"the labels from 0 to {classes - 1}"
            )
        return Classifier(
            output_index=index,
            output_name=value.name,
            classes=classes,
            labels=parsed,
            threshold=2 * tolerance,
        )
    return None


def _softmax_over_last_axis(node: onnx.NodeProto, opset: int, shape: list[int]) -> bool:
    if node.op_type != "Softmax" or node.domain not in ("", "ai.onnx"):
        return False
    rank = len(shape)
    axis = next(
        (attr.i for attr in node.attribute if attr.name == "axis"),
        -1 if opset >= 13 else 1,
    )
    axis = axis + rank if axis < 0 else axis
    if not 0 <= axis < rank:
        return False
    if opset >= 13:
        return axis == rank - 1
    # Before opset 13 Softmax runs over the axes from `axis` on, flattened:
    # over the classes only if the axes between have extent 1.
    return all(dim == 1 for dim in shape[axis:-1])


# The values of the graph inputs by name.
Values = dict[str, np.ndarray]


@dataclass(frozen=True)
class Boundary:
    values: Values
    reason: str


def boundaries(
    classifier: Classifier,
    candidates: list[tuple[str, Values, np.ndarray]],
    probabilities: Callable[[Values], np.ndarray],
    bounds: dict[str, tuple[np.generic, np.generic]],
    limit: int,
) -> list[Boundary]:
    """Per pair of classes, the point where the decision leaves the first
    class on the segment between the first candidates (``id, values,
    probabilities``) with a clear decision for each of them; at most
    ``limit`` pairs, in the order of the classes. ``probabilities(values)``
    runs the model; ``bounds`` are the lowest and highest value of each
    input."""
    first: dict[int, tuple[str, Values]] = {}
    for candidate_id, values, output in candidates:
        decision = classifier.classify(output)
        if decision.clear and decision.argmax not in first:
            first[decision.argmax] = (candidate_id, values)
    found = []
    for one in sorted(first):
        for other in sorted(first):
            if other <= one:
                continue
            if len(found) == limit:
                return found
            (one_id, start), (other_id, end) = first[one], first[other]
            point = _bisect(classifier, one, start, end, probabilities, bounds)
            found.append(
                Boundary(
                    values=point,
                    reason=(
                        f"boundary: where the decision leaves class "
                        f"{classifier.class_name(one)} on the segment from "
                        f"{one_id} to {other_id} (class "
                        f"{classifier.class_name(other)})"
                    ),
                )
            )
    return found


def _bisect(
    classifier: Classifier,
    inside: int,
    start: Values,
    end: Values,
    probabilities: Callable[[Values], np.ndarray],
    bounds: dict[str, tuple[np.generic, np.generic]],
) -> Values:
    def point(t: float) -> Values:
        values = {}
        for name, low_end in start.items():
            wide = low_end.astype(np.float64)
            moved = wide + t * (end[name].astype(np.float64) - wide)
            if low_end.dtype.kind in "iu":
                low, high = bounds[name]
                values[name] = np.clip(np.rint(moved), low, high).astype(low_end.dtype)
            else:
                values[name] = np.clip(moved.astype(np.float32), *bounds[name])
        return values

    lower, upper = 0.0, 1.0
    for _ in range(BISECTION_STEPS):
        middle = (lower + upper) / 2
        if classifier.classify(probabilities(point(middle))).argmax == inside:
            lower = middle
        else:
            upper = middle
    return point(lower)
