"""Choice of the runtime that computes the reference outputs for ``verify``.

ONNX defines the operators of its own domains, and its reference
implementation (``onnx.reference``) is the normative one for them: the backend
test outputs are generated with it. Operators of other domains, such as
``com.microsoft``, are defined by the runtime that implements them, so ONNX
Runtime is the reference there. ``auto`` follows that rule per model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import onnx

from .determinism import deterministic_reference_runtime
from .onnxruntime_utils import make_deterministic_session_options

ONNX_RUNTIME = "onnxruntime"
ONNX_REFERENCE = "onnx-reference"
AUTO = "auto"
RUNTIME_CHOICES = (AUTO, ONNX_RUNTIME, ONNX_REFERENCE)

# Domains whose operators the ONNX specification defines.
ONNX_DOMAINS = frozenset({"", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training"})


@dataclass(frozen=True)
class RuntimeChoice:
    """Runtime that computes the reference outputs, and why it was chosen.

    ``fallback`` runs instead if ``runtime`` fails on the model, e.g. because
    ``onnx.reference`` does not implement one of its operators.
    """

    runtime: str
    note: str | None = None
    fallback: str | None = None


def _subgraphs(node: onnx.NodeProto) -> Iterator[onnx.GraphProto]:
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            yield attr.g
        elif attr.type == onnx.AttributeProto.GRAPHS:
            yield from attr.graphs


def non_onnx_domains(model: onnx.ModelProto) -> tuple[str, ...]:
    """Domains of the operators the model uses that ONNX does not define.

    Subgraphs and the bodies of model-local functions are included; a call of a
    model-local function counts by the operators in its body, not by the
    function's own domain.
    """
    functions = {
        (function.domain, function.name): function for function in model.functions
    }
    domains: set[str] = set()
    visited_functions: set[tuple[str, str]] = set()

    def visit(nodes: Iterable[onnx.NodeProto]) -> None:
        for node in nodes:
            key = (node.domain, node.op_type)
            function = functions.get(key)
            if function is not None:
                if key not in visited_functions:
                    visited_functions.add(key)
                    visit(function.node)
            elif node.domain not in ONNX_DOMAINS:
                domains.add(node.domain)
            for graph in _subgraphs(node):
                visit(graph.node)

    visit(model.graph.node)
    return tuple(sorted(domains))


def select_runtime(requested: str, model: onnx.ModelProto) -> RuntimeChoice:
    """Resolve ``--runtime`` for ``model``.

    ``onnx-reference`` cannot run operators outside the ONNX domains, so such a
    model runs in ONNX Runtime with either setting. ``auto`` falls back to
    ONNX Runtime if the reference implementation fails on the model; an
    explicit ``onnx-reference`` reports the failure instead.
    """
    if requested == ONNX_RUNTIME:
        return RuntimeChoice(ONNX_RUNTIME)
    if requested not in (AUTO, ONNX_REFERENCE):
        raise ValueError(f"Unknown runtime {requested!r}")
    domains = non_onnx_domains(model)
    if domains:
        reason = "auto selected" if requested == AUTO else "switching to"
        return RuntimeChoice(
            ONNX_RUNTIME,
            f"Runtime: {reason} onnxruntime for domains not defined by ONNX: "
            f"{', '.join(domains)}",
        )
    if requested == AUTO:
        return RuntimeChoice(
            ONNX_REFERENCE,
            "Runtime: auto selected onnx-reference (all operators are ONNX operators)",
            fallback=ONNX_RUNTIME,
        )
    return RuntimeChoice(ONNX_REFERENCE)


# ``run(output_names, feed)`` as ``InferenceSession.run`` and
# ``ReferenceEvaluator.run`` take it; None means every output.
ReferenceRun = Callable[[Sequence[str] | None, dict[str, Any]], Sequence[Any]]


@contextmanager
def reference_session(runtime: str, model: onnx.ModelProto) -> Iterator[ReferenceRun]:
    """A session of ``runtime`` (``onnxruntime`` or ``onnx-reference``) on
    ``model``; ``onnx.reference`` runs single-threaded so that its sums are
    reproducible."""
    if runtime == ONNX_RUNTIME:
        import onnxruntime as ort

        session = ort.InferenceSession(
            model.SerializeToString(),
            sess_options=make_deterministic_session_options(ort),
            providers=["CPUExecutionProvider"],
        )
        yield session.run
        return
    from onnx.reference import ReferenceEvaluator

    with deterministic_reference_runtime():
        yield ReferenceEvaluator(model).run


def runtime_version(runtime: str) -> str:
    """The version of the package that implements ``runtime``."""
    if runtime == ONNX_RUNTIME:
        import onnxruntime as ort

        return ort.__version__
    return onnx.__version__
