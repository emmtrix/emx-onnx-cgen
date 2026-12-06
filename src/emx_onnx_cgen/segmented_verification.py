"""Segmented verification: the reference takes the generated values only at
rounding-sensitive nodes.

Local verification checks every node on its own and so cannot see a kernel
that stays within the tolerance at each node but drifts over many. Global
verification sees such a drift, but a value that a rounding-sensitive node
(``DynamicQuantizeLinear``, ``ArgMax``, ...) rounds the other way makes
everything behind it differ.

Segmented verification cuts the graph at the rounding-sensitive nodes. The
reference runs the segments between them as one model and reads the outputs
of a cut node from the generated code, so a flipped rounding does not travel
on. It compares the inputs of the cut nodes and the model outputs, where the
differences of a whole segment add up, and checks each cut node on its own
(as local verification does, with its rounding-tie tolerance).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import helper

from .local_verification import (
    CompareFn,
    LocalVerification,
    SkippedNode,
    is_float_dtype,
    value_info_for,
    verify_locally,
)
from .onnxruntime_utils import make_deterministic_session_options
from .sensitive_ops import sensitivity


@dataclass(frozen=True)
class TensorResult:
    name: str
    # The node that computes the tensor in the reference segment
    producer: str
    op_type: str
    metric_kind: str
    max_value: float
    failed: bool


@dataclass
class SegmentedVerification:
    cut_nodes: int
    tensors: list[TensorResult] = field(default_factory=list)
    nodes: LocalVerification = field(default_factory=LocalVerification)
    # Rounding-sensitive nodes ONNX Runtime could not check on their own;
    # they stay in their segment instead of passing on unchecked values.
    kept: list[SkippedNode] = field(default_factory=list)

    @property
    def failures(self) -> list[TensorResult]:
        return [result for result in self.tensors if result.failed]

    @property
    def failed(self) -> bool:
        return bool(self.failures or self.nodes.failures)

    def max_of(self, metric_kind: str) -> float:
        """The largest difference of a kind, leaving out tolerated nodes."""
        return max(
            [r.max_value for r in self.tensors if r.metric_kind == metric_kind]
            + [self.nodes.max_of(metric_kind)],
            default=0,
        )


@dataclass(frozen=True)
class _Segments:
    model: onnx.ModelProto
    cut_indices: frozenset[int]
    # Tensors computed by the segments: inputs of cut nodes, model outputs
    compared: tuple[str, ...]


def verify_segmented(
    model: onnx.ModelProto,
    inputs: Mapping[str, Any],
    actual: Mapping[str, np.ndarray],
    compare: CompareFn,
    *,
    output_names: Sequence[str],
) -> SegmentedVerification:
    """Run the segments of `model` between its rounding-sensitive nodes.

    `inputs` are the graph inputs the generated code ran with, `actual` the
    tensors it computed (graph outputs and intermediate values), and
    `output_names` the outputs of the original model.
    """

    names = [node.name or f"node_{i}" for i, node in enumerate(model.graph.node)]
    kept: list[SkippedNode] = []
    while True:
        segments = _cut_at_sensitive_nodes(
            model, actual, output_names, keep={names.index(k.node_name) for k in kept}
        )
        reference = dict(zip(segments.compared, _run(segments, inputs, actual)))
        nodes = verify_locally(
            model,
            {**inputs, **reference},
            actual,
            compare,
            select=lambda index, _node: index in segments.cut_indices,
        )
        if not nodes.skipped:
            break
        kept += nodes.skipped
    producers = {
        name: (names[index], node.op_type)
        for index, node in enumerate(model.graph.node)
        for name in node.output
        if name
    }
    result = SegmentedVerification(
        cut_nodes=len(segments.cut_indices), nodes=nodes, kept=kept
    )
    for name in segments.compared:
        generated = actual.get(name)
        expected = reference[name]
        if not isinstance(generated, np.ndarray) or not isinstance(
            expected, np.ndarray
        ):
            continue
        metric_kind, max_value, failed = compare(generated, expected, name)
        producer, op_type = producers.get(name, ("", ""))
        result.tensors.append(
            TensorResult(name, producer, op_type, metric_kind, max_value, failed)
        )
    return result


def _cut_at_sensitive_nodes(
    model: onnx.ModelProto,
    actual: Mapping[str, np.ndarray],
    output_names: Sequence[str],
    *,
    keep: set[int],
) -> _Segments:
    """The model without its cut nodes; their outputs become graph inputs.

    A rounding-sensitive node is cut only if the generated code computed all
    of its outputs (a folded constant stays in the segment) and it is not in
    `keep`.
    """

    graph = model.graph
    cut = frozenset(
        index
        for index, node in enumerate(graph.node)
        if index not in keep and _is_cut(model, node, actual)
    )
    cut_outputs = [
        name for index in sorted(cut) for name in graph.node[index].output if name
    ]
    sources = {value.name for value in graph.input}
    sources.update(init.name for init in graph.initializer)
    sources.update(cut_outputs)
    compared: list[str] = []
    for index in sorted(cut):
        for name in graph.node[index].input:
            if name and name not in sources and name not in compared:
                compared.append(name)
    compared += [
        name for name in output_names if name not in sources and name not in compared
    ]

    segment = onnx.ModelProto()
    segment.CopyFrom(model)
    del segment.graph.node[:]
    segment.graph.node.extend(
        node for index, node in enumerate(graph.node) if index not in cut
    )
    segment.graph.input.extend(
        value_info_for(name, actual[name]) for name in cut_outputs
    )
    cut_names = set(cut_outputs)
    kept_info = [info for info in graph.value_info if info.name not in cut_names]
    del segment.graph.value_info[:]
    segment.graph.value_info.extend(kept_info)
    typed_outputs = {value.name: value for value in graph.output}
    del segment.graph.output[:]
    segment.graph.output.extend(
        typed_outputs.get(name, onnx.ValueInfoProto(name=name)) for name in compared
    )
    return _Segments(segment, cut, tuple(compared))


def _is_cut(
    model: onnx.ModelProto,
    node: onnx.NodeProto,
    actual: Mapping[str, np.ndarray],
) -> bool:
    if sensitivity(node.op_type, node.domain) is None:
        return False
    outputs = [name for name in node.output if name]
    if not outputs or not all(isinstance(actual.get(n), np.ndarray) for n in outputs):
        return False
    if node.op_type == "Cast":  # only a Cast from a float rounds
        dtype = _dtype_of(model, node.input[0], actual)
        return dtype is not None and is_float_dtype(dtype)
    return True


def _dtype_of(
    model: onnx.ModelProto, name: str, actual: Mapping[str, np.ndarray]
) -> np.dtype | None:
    value = actual.get(name)
    if isinstance(value, np.ndarray):
        return value.dtype
    graph = model.graph
    for info in (*graph.input, *graph.value_info, *graph.output):
        if info.name == name and info.type.HasField("tensor_type"):
            return _np_dtype(info.type.tensor_type.elem_type)
    for init in graph.initializer:
        if init.name == name:
            return _np_dtype(init.data_type)
    return None


def _np_dtype(elem_type: int) -> np.dtype | None:
    if elem_type == onnx.TensorProto.UNDEFINED:
        return None
    return helper.tensor_dtype_to_np_dtype(elem_type)


def _run(
    segments: _Segments,
    inputs: Mapping[str, Any],
    actual: Mapping[str, np.ndarray],
) -> list[Any]:
    if not segments.compared:
        return []
    import onnxruntime as ort

    options = make_deterministic_session_options(ort)
    options.log_severity_level = 3
    session = ort.InferenceSession(
        segments.model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    graph = segments.model.graph
    feeds = {
        value.name: inputs[value.name] if value.name in inputs else actual[value.name]
        for value in graph.input
        if value.name in inputs or value.name in actual
    }
    return list(session.run(list(segments.compared), feeds))
