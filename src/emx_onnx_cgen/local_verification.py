"""Local verification: every node against ONNX Runtime on the generated inputs.

The global comparison runs the whole model in the reference runtime and
compares the outputs. A small difference early in the graph (a float rounding
in a Softmax, say) can grow through the following nodes, and in quantized
models one ``DynamicQuantizeLinear`` that rounds the other way changes an
integer by one and shifts everything behind it. The global comparison then
fails although every kernel is correct.

The local verification runs each node on its own in ONNX Runtime, fed with
the values the generated code computed for the node's inputs, and compares
only that node's outputs. A difference that comes from earlier nodes does not
count again; a kernel that computes something else does.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

from .onnxruntime_utils import make_deterministic_session_options
from shared.ulp import machine_eps, supports_ulp

from .sensitive_ops import sensitivity

# (actual, reference, output name) -> (metric kind "ulp"/"abs", max, failed)
CompareFn = Callable[[np.ndarray, np.ndarray, str], tuple[str, float, bool]]
# (index in the graph, node) -> whether to check the node
SelectFn = Callable[[int, onnx.NodeProto], bool]


@dataclass(frozen=True)
class LocalOutputResult:
    node_name: str
    op_type: str
    output_name: str
    metric_kind: str
    max_value: float
    failed: bool
    # Why a difference above the tolerance is accepted: "rounding tie" (an
    # integer output of a rounding-sensitive op within its tie tolerance,
    # sensitive_ops.py) or "accumulation order" (a MatMul within the error
    # bound of its dot products). Reported, not counted as a failure.
    tolerated: str = ""


@dataclass(frozen=True)
class SkippedNode:
    node_name: str
    op_type: str
    reason: str


@dataclass
class LocalVerification:
    outputs: list[LocalOutputResult] = field(default_factory=list)
    skipped: list[SkippedNode] = field(default_factory=list)

    @property
    def failures(self) -> list[LocalOutputResult]:
        return [result for result in self.outputs if result.failed]

    @property
    def tolerated(self) -> list[LocalOutputResult]:
        return [result for result in self.outputs if result.tolerated]

    @property
    def checked_nodes(self) -> int:
        return len({result.node_name for result in self.outputs})

    def max_of(self, metric_kind: str) -> float:
        """The largest difference of a kind, leaving out tolerated outputs."""
        return max(
            (
                r.max_value
                for r in self.outputs
                if r.metric_kind == metric_kind and not r.tolerated
            ),
            default=0,
        )


def _subgraph_free_names(node: onnx.NodeProto) -> list[str]:
    """Names a node's subgraphs read from the enclosing graph."""

    free: list[str] = []

    def visit(graph: onnx.GraphProto, outer_defined: set[str]) -> None:
        defined = set(outer_defined)
        defined.update(value.name for value in graph.input)
        defined.update(init.name for init in graph.initializer)
        for inner in graph.node:
            for name in inner.input:
                if name and name not in defined and name not in free:
                    free.append(name)
            for attribute in inner.attribute:
                for subgraph in _attribute_graphs(attribute):
                    visit(subgraph, defined)
            defined.update(name for name in inner.output if name)

    for attribute in node.attribute:
        for subgraph in _attribute_graphs(attribute):
            visit(subgraph, set())
    return free


def _attribute_graphs(attribute: onnx.AttributeProto) -> Iterable[onnx.GraphProto]:
    if attribute.type == onnx.AttributeProto.GRAPH:
        yield attribute.g
    elif attribute.type == onnx.AttributeProto.GRAPHS:
        yield from attribute.graphs


def value_info_for(name: str, value: np.ndarray) -> onnx.ValueInfoProto:
    if value.dtype.kind in "OSU":
        elem_type = onnx.TensorProto.STRING
    else:
        elem_type = onnx.helper.np_dtype_to_tensor_dtype(value.dtype)
    return onnx.helper.make_tensor_value_info(name, elem_type, list(value.shape))


class _NodeRunner:
    """Runs single nodes of `model` in ONNX Runtime."""

    def __init__(self, model: onnx.ModelProto) -> None:
        import onnxruntime as ort

        self._ort = ort
        self._model = model
        self._options = make_deterministic_session_options(ort)
        self._options.log_severity_level = 3

    def run(
        self,
        node: onnx.NodeProto,
        feeds: Mapping[str, np.ndarray],
        initializers: Mapping[str, onnx.TensorProto],
    ) -> list[Any]:
        """ORT outputs of `node`: arrays, or sequences/maps for such outputs."""
        graph = onnx.helper.make_graph(
            [node],
            "local",
            [value_info_for(name, value) for name, value in feeds.items()],
            [onnx.ValueInfoProto(name=name) for name in node.output if name],
            initializer=list(initializers.values()),
        )
        single = onnx.helper.make_model(
            graph,
            opset_imports=list(self._model.opset_import),
            ir_version=self._model.ir_version,
            functions=list(self._model.functions),
        )
        session = self._ort.InferenceSession(
            single.SerializeToString(),
            sess_options=self._options,
            providers=["CPUExecutionProvider"],
        )
        return list(session.run(None, dict(feeds)))


def verify_locally(
    model: onnx.ModelProto,
    inputs: Mapping[str, Any],
    actual: Mapping[str, np.ndarray],
    compare: CompareFn,
    *,
    select: SelectFn | None = None,
) -> LocalVerification:
    """Check every top-level node of `model` on the values in `actual`.

    `inputs` are the graph inputs the generated code ran with, `actual` the
    tensors it computed (graph outputs and intermediate values). A node input
    that the generated code did not compute (e.g. a folded constant) comes
    from the local run of its producer, or from `inputs` if the producer is
    not selected. `select` limits the check to some nodes.
    """

    runner = _NodeRunner(model)
    initializers = {init.name: init for init in model.graph.initializer}
    values: dict[str, Any] = dict(inputs)
    result = LocalVerification()
    for index, node in enumerate(model.graph.node):
        if select is not None and not select(index, node):
            continue
        node_name = node.name or f"node_{index}"
        names = [name for name in node.input if name]
        names += [name for name in _subgraph_free_names(node) if name not in names]
        feeds: dict[str, np.ndarray] = {}
        node_initializers: dict[str, onnx.TensorProto] = {}
        missing = None
        for name in names:
            if name in initializers:
                node_initializers[name] = initializers[name]
            elif name in actual:
                feeds[name] = actual[name]
            elif isinstance(values.get(name), np.ndarray):
                feeds[name] = values[name]
            else:
                missing = name
                break
        if missing is not None:
            result.skipped.append(
                SkippedNode(node_name, node.op_type, f"no value for input {missing}")
            )
            continue
        try:
            outputs = runner.run(node, feeds, node_initializers)
        except Exception as exc:  # ORT rejects some nodes on their own
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else "error"
            result.skipped.append(SkippedNode(node_name, node.op_type, reason))
            continue
        for output_name, reference in zip(
            [name for name in node.output if name], outputs
        ):
            values[output_name] = reference
            generated = actual.get(output_name)
            if not isinstance(generated, np.ndarray) or not isinstance(
                reference, np.ndarray
            ):
                continue
            metric_kind, max_value, failed = compare(generated, reference, output_name)
            tolerated = ""
            if failed:
                tolerated = _tolerated(
                    node,
                    [_input_array(n, feeds, node_initializers) for n in node.input],
                    generated,
                    reference,
                    metric_kind,
                    max_value,
                )
            result.outputs.append(
                LocalOutputResult(
                    node_name,
                    node.op_type,
                    output_name,
                    metric_kind,
                    max_value,
                    failed and not tolerated,
                    tolerated,
                )
            )
    return result


def _input_array(
    name: str,
    feeds: Mapping[str, np.ndarray],
    initializers: Mapping[str, onnx.TensorProto],
) -> np.ndarray | None:
    if name in feeds:
        return feeds[name]
    if name in initializers:
        return numpy_helper.to_array(initializers[name])
    return None


def _tolerated(
    node: onnx.NodeProto,
    inputs: list[np.ndarray | None],
    generated: np.ndarray,
    reference: np.ndarray,
    metric_kind: str,
    max_value: float,
) -> str:
    """Why a difference above the tolerance is no kernel error, or ""."""
    if _is_rounding_tie(node, inputs, generated, metric_kind, max_value):
        return "rounding tie"
    if _within_accumulation_bound(node, inputs, generated, reference):
        return "accumulation order"
    return ""


def _is_rounding_tie(
    node: onnx.NodeProto,
    inputs: list[np.ndarray | None],
    generated: np.ndarray,
    metric_kind: str,
    max_value: float,
) -> bool:
    """An integer output of a rounding-sensitive op off by its tie tolerance.

    The inputs are the same on both sides, but a kernel may compute x / scale
    in another order than ONNX Runtime and round a value that lies on a .5
    boundary the other way.
    """
    if metric_kind != "abs" or not np.issubdtype(generated.dtype, np.integer):
        return False
    if node.op_type == "Cast" and not (
        inputs and inputs[0] is not None and is_float_dtype(inputs[0].dtype)
    ):
        return False  # an integer-to-integer Cast does not round
    op = sensitivity(node.op_type, node.domain)
    return op is not None and max_value <= op.integer_tie_tolerance


def _within_accumulation_bound(
    node: onnx.NodeProto,
    inputs: list[np.ndarray | None],
    generated: np.ndarray,
    reference: np.ndarray,
) -> bool:
    """A float MatMul whose difference fits the error bound of its sums.

    Summing K products in another order changes the result by up to about
    K * eps * sum(|a_k * b_k|) per element. Near zero that is many ULP,
    although both results are equally good.
    """
    if node.op_type != "MatMul" or node.domain not in ("", "ai.onnx"):
        return False
    if len(inputs) != 2:
        return False
    a, b = inputs
    if a is None or b is None or not supports_ulp(generated.dtype) or a.ndim < 1:
        return False
    magnitude = np.matmul(np.abs(a.astype(np.float64)), np.abs(b.astype(np.float64)))
    bound = a.shape[-1] * machine_eps(generated.dtype) * magnitude
    diff = np.abs(generated.astype(np.float64) - reference.astype(np.float64))
    return diff.shape == bound.shape and bool(np.all(diff <= bound))


def is_float_dtype(dtype: np.dtype) -> bool:
    """numpy floats and bfloat16 (ml_dtypes, no np.floating)."""
    return np.issubdtype(dtype, np.floating) or supports_ulp(dtype)
