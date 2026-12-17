"""Reference vectors of the model function (``emx-onnx-cgen vectors``).

Inputs of the model function in the specified range with the outputs that
the reference runtime of ``verify`` computes for them. The file depends on
the ONNX model only: the compiler runs in-process for the C names of the
parameters, but no C compiler runs. Format: ``docs/reference-vectors.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import onnx

from .binding_manifest import FunctionBinding, ParamBinding
from .compiler import Compiler, CompilerOptions
from .errors import ReferenceVectorError
from .real_inputs import GraphInput, RealInputs, load_real_inputs
from .unit_spec.builder import id_prefix
from .unit_spec.metadata import (
    MODEL_KEYS,
    SPEC_PREFIX,
    VALUE_KEYS,
    Interval,
    ValueMetadata,
    parse_interval,
    spec_props,
)
from .vector_classifier import Classifier, Values, boundaries, find_classifier
from .vector_selection import (
    Selection,
    SelectionOptions,
    VectorFinds,
    check_selection_options,
    select_vectors,
)
from .verification_runtime import (
    AUTO,
    reference_session,
    runtime_version,
    select_runtime,
)

try:
    from ._version import __version__
except ImportError:  # a source checkout without setuptools-scm
    __version__ = "unknown"

FORMAT = "emx-onnx-cgen-reference-vectors"
FORMAT_VERSION = 1

_T = TypeVar("_T")


@dataclass(frozen=True)
class VectorOptions:
    # C name of the model function, as compile --model-name.
    model_name: str = "model"
    # --spec-id-prefix, for the ID of the requirement that states the
    # tolerance.
    id_prefix: str | None = None
    runtime: str = AUTO
    # Number of random candidates besides the edge vectors.
    count: int = 64
    seed: int = 0
    # The selection (vector_selection.py); max_faults 0 writes every
    # candidate.
    max_faults: int = 2000
    min_hits: int = 1
    fault_delta: float = 0.01
    # --real: a file or directory of real inputs, of which at most real_count are
    # candidates; per class of a classifier the first real_per_class with a
    # clear decision are always selected.
    real: Path | None = None
    real_count: int = 64
    real_per_class: int = 1
    # --range and --tolerance, for a model without the spec metadata.
    value_range: str | None = None
    tolerance: str | None = None


@dataclass(frozen=True)
class ReferenceVectors:
    document: dict[str, Any]
    # Which runtime computed the outputs, and why (for the CLI).
    notes: tuple[str, ...]

    @property
    def vector_count(self) -> int:
        return len(self.document["vectors"])

    def to_json(self) -> str:
        return render_vector_file(self.document)


@dataclass(frozen=True)
class _Candidate:
    id: str
    reason: str
    # By graph input name.
    values: Values
    # Always selected: the edge vectors and the real inputs per class.
    fixed: bool = False


@dataclass(frozen=True)
class _Input:
    value: onnx.ValueInfoProto
    shape: tuple[int, ...]
    value_range: Interval
    classes: tuple[Interval, ...]
    class_names: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.value.name

    def spec(self) -> GraphInput:
        return GraphInput(self.name, self.shape, self.value_range)

    def bounds(self) -> tuple[np.float32, np.float32]:
        """The lowest and highest float32 inside the range."""
        low, high = self.value_range.low, self.value_range.high
        return _inside(low, low, high), _inside(high, low, high)


def build_reference_vectors(
    model_path: Path, options: VectorOptions
) -> ReferenceVectors:
    if options.count < 0:
        raise ReferenceVectorError(f"--count {options.count} is negative")
    if options.seed < 0:
        raise ReferenceVectorError(f"--seed {options.seed} is negative")
    if options.real_count < 0:
        raise ReferenceVectorError(f"--real-count {options.real_count} is negative")
    if options.real_per_class < 0:
        raise ReferenceVectorError(
            f"--real-per-class {options.real_per_class} is negative"
        )
    check_selection_options(_selection_options(options, 0.0))
    model_bytes = model_path.read_bytes()
    # onnx.load reads external data relative to the model file.
    model = onnx.load(str(model_path))
    model_meta = spec_props(model.metadata_props, MODEL_KEYS, "the model")
    tolerance, requirement = _tolerance(model_meta, options)
    graph_inputs = _graph_inputs(model, options)
    function = _model_function(model, options.model_name)
    input_params = [_param(function, "input", item.name) for item in graph_inputs]
    output_params = [
        _param(function, "output", value.name) for value in model.graph.output
    ]
    _check_params(function, [*input_params, *output_params])
    classifier = find_classifier(model, float(tolerance))
    real = (
        None
        if options.real is None
        else load_real_inputs(
            options.real,
            [item.spec() for item in graph_inputs],
            options.real_count,
            options.seed,
        )
    )
    candidates = [*_candidates(graph_inputs, options), *_real_candidates(real)]
    runtime, notes, pool = _with_runtime(
        model,
        options.runtime,
        lambda runtime: _pool(
            runtime,
            model,
            graph_inputs,
            candidates,
            classifier,
            _selection_options(options, float(tolerance)),
            options.count,
            options.real_per_class,
        ),
    )
    candidates, outputs, selection = pool.candidates, pool.outputs, pool.selection
    output_shapes = _output_shapes(outputs)
    chosen = range(len(candidates)) if selection is None else selection.chosen
    if real is not None:
        notes = (
            *notes,
            f"Real inputs: {len(real.used)} of {real.samples} samples of "
            f"{real.file} ({real.outside} outside the range), {pool.fixed_real} "
            "always selected",
        )
    if classifier is not None:
        classifier_param = output_params[classifier.output_index].name
        notes = (*notes, pool.classifier_note(classifier, classifier_param))
    if selection is not None:
        notes = (*notes, selection.note())
        if real is not None:
            selection.report["real"] = {**real.report(), "fixed": pool.fixed_real}
        if classifier is not None:
            selection.report["classifier"] = {
                "output": classifier_param,
                "classes": classifier.classes,
                "saturated": pool.saturated,
                "boundaries": pool.boundaries,
                "goals": selection.report.pop("classifier_goals"),
            }
    document = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "model": {
            "file": model_path.name,
            "sha256": hashlib.sha256(model_bytes).hexdigest(),
        },
        "function": function.name,
        "parameters": [
            *(
                _input_entry(param, item)
                for param, item in zip(input_params, graph_inputs)
            ),
            *(
                _output_entry(param, shape)
                for param, shape in zip(output_params, output_shapes)
            ),
        ],
        "reference": {"runtime": runtime, "version": runtime_version(runtime)},
        "tolerance": {"abs": tolerance, "requirement": requirement},
        "generator": {
            "program": "emx-onnx-cgen",
            "version": __version__,
            "seed": options.seed,
            "count": options.count,
            "max_faults": options.max_faults,
            "min_hits": options.min_hits,
            "fault_delta": options.fault_delta,
            "real": None
            if real is None
            else {
                "file": real.file,
                "sha256": real.sha256,
                "count": options.real_count,
                "per_class": options.real_per_class,
            },
        },
        "selection": None if selection is None else selection.report,
        "vectors": [
            _vector_entry(
                candidates[index],
                None if selection is None else selection.finds[index],
                {
                    param.name: candidates[index].values[item.name]
                    for param, item in zip(input_params, graph_inputs)
                },
                {
                    param.name: output
                    for param, output in zip(output_params, outputs[index])
                },
                None
                if classifier is None
                else _classification(
                    classifier,
                    output_params[classifier.output_index].name,
                    outputs[index][classifier.output_index],
                ),
            )
            for index in chosen
        ],
    }
    return ReferenceVectors(document, notes)


def _selection_options(options: VectorOptions, tolerance: float) -> SelectionOptions:
    return SelectionOptions(
        tolerance=tolerance,
        max_faults=options.max_faults,
        min_hits=options.min_hits,
        fault_delta=options.fault_delta,
        seed=options.seed,
    )


def _vector_entry(
    candidate: _Candidate,
    finds: VectorFinds | None,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
    classification: dict[str, Any] | None,
) -> dict[str, Any]:
    reason = candidate.reason
    if finds is not None:
        reason = f"{reason}; {finds.sentence()}"
    return {
        "id": candidate.id,
        "selected_for": reason,
        "finds": None if finds is None else finds.to_json(),
        "classification": classification,
        "inputs": {name: _values(values) for name, values in inputs.items()},
        "outputs": {name: _values(values) for name, values in outputs.items()},
    }


def _classification(
    classifier: Classifier, param: str, probabilities: np.ndarray
) -> dict[str, Any]:
    decision = classifier.classify(probabilities)
    return {
        "output": param,
        "argmax": decision.argmax,
        "label": decision.label,
        "margin": float32_decimal(decision.margin),
        "clear": decision.clear,
    }


# -- the candidate pool ---------------------------------------------------------


@dataclass(frozen=True)
class _Pool:
    candidates: list[_Candidate]
    outputs: list[list[np.ndarray]]
    selection: Selection | None
    # Random candidates of a classifier dropped as saturated, the boundary
    # candidates added and the real inputs always selected.
    saturated: int = 0
    boundaries: int = 0
    fixed_real: int = 0

    def classifier_note(self, classifier: Classifier, param: str) -> str:
        return (
            f"Classifier: {param} with {classifier.classes} classes; dropped "
            f"{self.saturated} saturated candidates, added {self.boundaries} "
            "boundary candidates"
        )


def _pool(
    runtime: str,
    model: onnx.ModelProto,
    graph_inputs: list[_Input],
    candidates: list[_Candidate],
    classifier: Classifier | None,
    options: SelectionOptions,
    boundary_limit: int,
    real_per_class: int,
) -> _Pool:
    """The candidates with their outputs and the selection from them; for a
    classifier at most ``boundary_limit`` boundary candidates and per class
    ``real_per_class`` real inputs always selected."""
    outputs = _run(runtime, model, candidates)
    saturated = added = fixed_real = 0
    if classifier is not None:
        index = classifier.output_index
        keep = [
            position
            for position, candidate in enumerate(candidates)
            if not candidate.id.startswith("GEN-")
            or not classifier.saturated(outputs[position][index])
        ]
        saturated = len(candidates) - len(keep)
        candidates = [candidates[position] for position in keep]
        outputs = [outputs[position] for position in keep]
        candidates = _fix_real(candidates, outputs, classifier, real_per_class)
        fixed_real = sum(
            1
            for candidate in candidates
            if candidate.fixed and candidate.id.startswith("REAL-")
        )
        extra = _boundary_candidates(
            runtime,
            model,
            graph_inputs,
            classifier,
            candidates,
            outputs,
            boundary_limit,
        )
        added = len(extra)
        candidates = [*candidates, *extra]
        outputs = [*outputs, *_run(runtime, model, extra)]
    selection = None
    if options.max_faults:
        selection = select_vectors(
            model,
            {
                item.name: np.stack(
                    [candidate.values[item.name] for candidate in candidates]
                )
                for item in graph_inputs
            },
            np.array([candidate.fixed for candidate in candidates], dtype=bool),
            lambda probe: reference_session(runtime, probe),
            options,
            classifier=(
                None
                if classifier is None
                else classifier.goals(
                    [output[classifier.output_index] for output in outputs]
                )
            ),
        )
    return _Pool(candidates, outputs, selection, saturated, added, fixed_real)


def _real_candidates(real: RealInputs | None) -> list[_Candidate]:
    if real is None:
        return []
    return [
        _Candidate(
            id=f"REAL-{sample.number:03d}",
            reason=f"real: sample {sample.number} of {real.samples} in {real.file}",
            values=sample.values,
        )
        for sample in real.used
    ]


def _fix_real(
    candidates: list[_Candidate],
    outputs: list[list[np.ndarray]],
    classifier: Classifier,
    per_class: int,
) -> list[_Candidate]:
    """Per class, the first ``per_class`` real inputs with a clear decision
    are always selected."""
    taken: dict[int, int] = {}
    fixed = []
    for candidate, output in zip(candidates, outputs):
        decision = classifier.classify(output[classifier.output_index])
        if (
            candidate.id.startswith("REAL-")
            and decision.clear
            and taken.get(decision.argmax, 0) < per_class
        ):
            taken[decision.argmax] = taken.get(decision.argmax, 0) + 1
            candidate = replace(
                candidate,
                fixed=True,
                reason=(
                    f"{candidate.reason}, a real input with a clear decision "
                    f"for class {classifier.class_name(decision.argmax)}"
                ),
            )
        fixed.append(candidate)
    return fixed


def _boundary_candidates(
    runtime: str,
    model: onnx.ModelProto,
    graph_inputs: list[_Input],
    classifier: Classifier,
    candidates: list[_Candidate],
    outputs: list[list[np.ndarray]],
    limit: int,
) -> list[_Candidate]:
    with reference_session(runtime, model) as run:

        def probabilities(values: Values) -> np.ndarray:
            (result,) = run([classifier.output_name], values)
            return np.asarray(result)

        found = boundaries(
            classifier,
            [
                (candidate.id, candidate.values, output[classifier.output_index])
                for candidate, output in zip(candidates, outputs)
            ],
            probabilities,
            {item.name: item.bounds() for item in graph_inputs},
            limit,
        )
    return [
        _Candidate(
            id=f"BOUNDARY-{number:03d}", reason=boundary.reason, values=boundary.values
        )
        for number, boundary in enumerate(found, 1)
    ]


# -- spec metadata ------------------------------------------------------------


def _tolerance(
    model_meta: dict[str, str], options: VectorOptions
) -> tuple[str, str | None]:
    """The tolerance as written, and the requirement that states it."""
    stated = model_meta.get("reference_tolerance_abs")
    if stated and options.tolerance is not None:
        raise ReferenceVectorError(
            f"--tolerance {options.tolerance}: the model states "
            f"{SPEC_PREFIX}reference_tolerance_abs = {stated}. Hint: drop "
            "--tolerance, or change the model metadata"
        )
    text = stated or options.tolerance
    if not text:
        raise ReferenceVectorError(
            f"The model has no {SPEC_PREFIX}reference_tolerance_abs. Hint: "
            "add the key to the model metadata, or pass --tolerance"
        )
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ReferenceVectorError(
            f"Tolerance {text!r} is no finite non-negative number. Hint: "
            "write it as a decimal, e.g. 1e-4"
        )
    if not stated:
        return text, None
    prefix = id_prefix(options.id_prefix, model_meta, options.model_name)
    return text, f"REQ-{prefix}-API-002"


def _graph_inputs(model: onnx.ModelProto, options: VectorOptions) -> list[_Input]:
    """The graph inputs without a value; ``--range`` is the range of those
    that state none."""
    initializers = {init.name for init in model.graph.initializer}
    values = [value for value in model.graph.input if value.name not in initializers]
    if not values:
        raise ReferenceVectorError("The model has no graph input to give values to")
    stated = [_stated_range(value) for value in values]
    if options.value_range is not None and all(stated):
        if len(values) == 1:
            raise ReferenceVectorError(
                f"--range {options.value_range}: graph input {values[0].name!r} "
                f"states {SPEC_PREFIX}range = {stated[0]}. Hint: drop --range, "
                "or change the model metadata"
            )
        raise ReferenceVectorError(
            f"--range {options.value_range}: every graph input states its "
            f"{SPEC_PREFIX}range. Hint: drop --range, or change the model metadata"
        )
    return [_graph_input(value, options) for value in values]


def _stated_range(value: onnx.ValueInfoProto) -> str | None:
    owner = f"graph input {value.name!r}"
    meta = ValueMetadata.from_props(
        spec_props(value.metadata_props, VALUE_KEYS, owner), owner
    )
    return None if meta.value_range is None else meta.value_range.text


def _graph_input(value: onnx.ValueInfoProto, options: VectorOptions) -> _Input:
    owner = f"graph input {value.name!r}"
    tensor_type = value.type.tensor_type
    if (
        not value.type.HasField("tensor_type")
        or tensor_type.elem_type != onnx.TensorProto.FLOAT
    ):
        raise ReferenceVectorError(
            f"vectors supports float32 inputs for now; {owner} is not float32"
        )
    shape = _static_shape(value, owner)
    meta = ValueMetadata.from_props(
        spec_props(value.metadata_props, VALUE_KEYS, owner), owner
    )
    if meta.value_range is not None:
        value_range = meta.value_range
    elif options.value_range is not None:
        value_range = parse_interval(options.value_range, key="range", owner="--range")
    else:
        raise ReferenceVectorError(
            f"{owner} has no {SPEC_PREFIX}range. Hint: add the key to the "
            "graph input (IR version 10 or later), or pass --range [low..high]"
        )
    names = tuple(
        name.strip() for name in (meta.class_names or "").split(",") if name.strip()
    )
    return _Input(
        value=value,
        shape=shape,
        value_range=value_range,
        classes=meta.classes,
        class_names=names if len(names) == len(meta.classes) else (),
    )


def _static_shape(value: onnx.ValueInfoProto, owner: str) -> tuple[int, ...]:
    dims = value.type.tensor_type.shape.dim
    if not value.type.tensor_type.HasField("shape") or any(
        not dim.HasField("dim_value") for dim in dims
    ):
        raise ReferenceVectorError(
            f"vectors supports static shapes for now; {owner} has a dynamic "
            "or unknown dimension. Hint: export the model with static shapes"
        )
    return tuple(dim.dim_value for dim in dims)


# -- C names ------------------------------------------------------------------


def _model_function(model: onnx.ModelProto, model_name: str) -> FunctionBinding:
    compiled = Compiler(CompilerOptions(model_name=model_name)).compile_with_binding(
        model
    )
    binding = compiled.binding
    return binding.function(binding.model_function)


def _param(function: FunctionBinding, role: str, tensor: str) -> ParamBinding:
    for param in function.params:
        if param.carries == "tensor" and param.role == role and param.tensor == tensor:
            return param
    raise ReferenceVectorError(
        f"The model function {function.name} has no parameter for the graph "
        f"{role} {tensor!r}"
    )


def _check_params(function: FunctionBinding, used: list[ParamBinding]) -> None:
    others = [param.name for param in function.params if param not in used]
    if others:
        raise ReferenceVectorError(
            f"vectors supports a model function with only its graph inputs and "
            f"outputs as parameters for now; {function.name} also has "
            f"{', '.join(others)}"
        )


# -- candidates ---------------------------------------------------------------


def _inside(value: float, low: float, high: float) -> np.float32:
    """The float32 nearest to ``value`` within ``[low, high]``."""
    result = np.float32(value)
    if result < low:
        result = np.nextafter(result, np.float32(np.inf))
    if result > high:
        result = np.nextafter(result, np.float32(-np.inf))
    return np.float32(result)


def _uniform(
    rng: np.random.Generator, interval: Interval, shape: tuple[int, ...]
) -> np.ndarray:
    low = _inside(interval.low, interval.low, interval.high)
    high = _inside(interval.high, interval.low, interval.high)
    values = rng.uniform(interval.low, interval.high, size=shape)
    return np.clip(values.astype(np.float32), low, high)


def _class_label(graph_input: _Input, index: int) -> str:
    interval = graph_input.classes[index].text
    if graph_input.class_names:
        return f"class {graph_input.class_names[index]} {interval}"
    return f"class {interval}"


def _candidates(inputs: list[_Input], options: VectorOptions) -> list[_Candidate]:
    """The edge vectors, then ``options.count`` random candidates."""
    candidates: list[_Candidate] = []
    seen: set[tuple[float, ...]] = set()
    for elements, reason in _edges(inputs):
        key = tuple(float(elements[item.name]) for item in inputs)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            _Candidate(
                id=f"EDGE-{len(candidates) + 1:03d}",
                reason=reason,
                values={
                    item.name: np.full(item.shape, elements[item.name], np.float32)
                    for item in inputs
                },
                fixed=True,
            )
        )
    rng = np.random.default_rng(options.seed)
    # Per input: uniform over the range, uniform over each class, and per
    # element a random class, in turn.
    kinds = {
        item.name: [
            "range",
            *range(len(item.classes)),
            *(["mixed"] if item.classes else []),
        ]
        for item in inputs
    }
    single = len(inputs) == 1
    for number in range(options.count):
        values: Values = {}
        parts = []
        for item in inputs:
            kind = kinds[item.name][number % len(kinds[item.name])]
            every = _every(item, single)
            if kind == "range":
                values[item.name] = _uniform(rng, item.value_range, item.shape)
                parts.append(f"{every} uniform over the range {item.value_range.text}")
            elif kind == "mixed":
                values[item.name] = _mixed(rng, item)
                parts.append(f"{every} uniform over a random class")
            else:
                values[item.name] = _uniform(rng, item.classes[kind], item.shape)
                parts.append(f"{every} uniform over {_class_label(item, kind)}")
        candidates.append(
            _Candidate(
                id=f"GEN-{number + 1:03d}",
                reason="random: " + ", ".join(parts),
                values=values,
            )
        )
    return candidates


def _every(item: _Input, single: bool) -> str:
    return "every element" if single else f"every element of {item.name}"


def _edges(inputs: list[_Input]) -> list[tuple[dict[str, np.float32], str]]:
    """The element of each input per edge vector, and why: every input at 0
    (or the midpoint of its range), at the lower and at the upper bound of
    its range; then one input at the bounds of each of its classes, the
    others as in the first edge."""
    single = len(inputs) == 1
    base: dict[str, np.float32] = {}
    parts = []
    for item in inputs:
        low, high = item.value_range.low, item.value_range.high
        if low <= 0.0 <= high:
            base[item.name] = _inside(0.0, low, high)
            parts.append(f"{_every(item, single)} 0")
        else:
            base[item.name] = _inside((low + high) / 2, low, high)
            parts.append(
                f"{_every(item, single)} at the midpoint of {item.value_range.text}"
            )
    edges = [(base, "edge: " + ", ".join(parts))]
    for side in ("lower", "upper"):
        edges.append(
            (
                {
                    item.name: item.bounds()[0 if side == "lower" else 1]
                    for item in inputs
                },
                "edge: "
                + ", ".join(
                    f"{_every(item, single)} at the {side} bound of the range "
                    f"{item.value_range.text}"
                    for item in inputs
                ),
            )
        )
    others = "" if single else ", the other inputs as in EDGE-001"
    for item in inputs:
        low, high = item.value_range.low, item.value_range.high
        for index, interval in enumerate(item.classes):
            label = _class_label(item, index)
            for side, bound in (("lower", interval.low), ("upper", interval.high)):
                edges.append(
                    (
                        {**base, item.name: _inside(bound, low, high)},
                        f"edge: {_every(item, single)} at the {side} bound of "
                        f"{label}{others}",
                    )
                )
    return edges


def _mixed(rng: np.random.Generator, graph_input: _Input) -> np.ndarray:
    shape = graph_input.shape
    choice = rng.integers(len(graph_input.classes), size=shape)
    values = np.empty(shape, dtype=np.float32)
    for index, interval in enumerate(graph_input.classes):
        drawn = _uniform(rng, interval, shape)
        values[choice == index] = drawn[choice == index]
    return values


# -- reference outputs ----------------------------------------------------------


def _with_runtime(
    model: onnx.ModelProto, requested: str, compute: Callable[[str], _T]
) -> tuple[str, tuple[str, ...], _T]:
    """``compute(runtime)`` with the runtime of ``verify``, and with its
    fallback if that fails."""
    choice = select_runtime(requested, model)
    notes = [choice.note] if choice.note else []
    runtime = choice.runtime
    try:
        return runtime, tuple(notes), compute(runtime)
    except ReferenceVectorError:
        raise
    except Exception as exc:
        if choice.fallback is None:
            raise ReferenceVectorError(f"{runtime} failed on the model: {exc}") from exc
        notes.append(f"Runtime: {runtime} failed, falling back to {choice.fallback}")
        runtime = choice.fallback
    try:
        return runtime, tuple(notes), compute(runtime)
    except ReferenceVectorError:
        raise
    except Exception as exc:
        raise ReferenceVectorError(f"{runtime} failed on the model: {exc}") from exc


def _run(
    runtime: str, model: onnx.ModelProto, candidates: list[_Candidate]
) -> list[list[np.ndarray]]:
    outputs = []
    with reference_session(runtime, model) as run:
        for candidate in candidates:
            results = [np.asarray(value) for value in run(None, candidate.values)]
            for value, result in zip(model.graph.output, results):
                if result.dtype != np.float32:
                    raise ReferenceVectorError(
                        f"vectors supports float32 outputs for now; graph "
                        f"output {value.name!r} is {result.dtype}"
                    )
            outputs.append(results)
    return outputs


def _output_shapes(outputs: list[list[np.ndarray]]) -> list[tuple[int, ...]]:
    shapes = [tuple(result.shape) for result in outputs[0]] if outputs else []
    for vector in outputs:
        if [tuple(result.shape) for result in vector] != shapes:
            raise ReferenceVectorError(
                "The shapes of the outputs differ between vectors. Hint: export "
                "the model with static shapes"
            )
    return shapes


# -- the file -----------------------------------------------------------------


def _input_entry(param: ParamBinding, graph_input: _Input) -> dict[str, Any]:
    return {
        "name": param.name,
        "direction": "in",
        "onnx_tensor": graph_input.name,
        "dtype": "float32",
        "shape": list(graph_input.shape),
        "range": graph_input.value_range.text,
        "classes": ", ".join(interval.text for interval in graph_input.classes) or None,
    }


def _output_entry(param: ParamBinding, shape: tuple[int, ...]) -> dict[str, Any]:
    return {
        "name": param.name,
        "direction": "out",
        "onnx_tensor": param.tensor,
        "dtype": "float32",
        "shape": list(shape),
    }


def float32_hex(value: float) -> str:
    """The exact value as a C hexadecimal floating constant (without the
    ``f`` suffix): ``0x1.99999ap-4``, ``-0x1p+0``, ``0x0p+0``."""
    number = float(np.float32(value))
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    if number == 0.0:
        return "-0x0p+0" if math.copysign(1.0, number) < 0 else "0x0p+0"
    mantissa, exponent = number.hex().split("p")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}p{exponent}"


def float32_decimal(value: float) -> str:
    """The value with 9 significant digits, enough to read back the same
    float32."""
    number = float(np.float32(value))
    if math.isnan(number):
        return "nan"
    return f"{number:.9g}"


def _values(array: np.ndarray) -> dict[str, list[str]]:
    flat = np.asarray(array, dtype=np.float32).reshape(-1)
    return {
        "hex": [float32_hex(value) for value in flat],
        "decimal": [float32_decimal(value) for value in flat],
    }


def render_vector_file(document: dict[str, Any]) -> str:
    """The file as indented JSON, with each list of numbers or strings (the
    values of a tensor, a shape) on one line."""
    return _render(document, 0) + "\n"


def _render(node: Any, depth: int) -> str:
    inner = "  " * (depth + 1)
    if isinstance(node, dict) and node:
        items = (
            f"{inner}{json.dumps(key, ensure_ascii=False)}: {_render(value, depth + 1)}"
            for key, value in node.items()
        )
    elif isinstance(node, list) and any(
        isinstance(value, (dict, list)) for value in node
    ):
        items = (f"{inner}{_render(value, depth + 1)}" for value in node)
    else:
        return json.dumps(node, ensure_ascii=False)
    open_, close = ("{", "}") if isinstance(node, dict) else ("[", "]")
    return f"{open_}\n" + ",\n".join(items) + f"\n{'  ' * depth}{close}"


# -- reading the file and checking values against it (verify --vectors) ------


@dataclass(frozen=True)
class Vector:
    id: str
    # By ONNX tensor name, in the shape of the parameter.
    inputs: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]


@dataclass(frozen=True)
class VectorFile:
    model_sha256: str
    tolerance_text: str
    tolerance: float
    vectors: tuple[Vector, ...]


def load_vector_file(path: Path) -> VectorFile:
    """Read a vector file written by ``vectors``."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReferenceVectorError(
            f"Cannot read the vector file {path}: {exc}"
        ) from exc
    try:
        return _vector_file(document)
    except (KeyError, TypeError, ValueError) as exc:
        raise ReferenceVectorError(
            f"The vector file {path} is malformed ({type(exc).__name__}: {exc}). "
            "Hint: write it again with emx-onnx-cgen vectors"
        ) from exc


def _vector_file(document: dict[str, Any]) -> VectorFile:
    if document.get("format") != FORMAT:
        raise ValueError(f"format is {document.get('format')!r}, not {FORMAT!r}")
    if document.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"format_version {document.get('format_version')!r} is not supported "
            f"(this version reads {FORMAT_VERSION})"
        )
    params = {param["name"]: param for param in document["parameters"]}
    tolerance_text = str(document["tolerance"]["abs"])
    vectors = []
    for vector in document["vectors"]:
        vectors.append(
            Vector(
                id=str(vector["id"]),
                inputs=_tensors(vector["inputs"], params, "in"),
                outputs=_tensors(vector["outputs"], params, "out"),
            )
        )
    tolerance = float(tolerance_text)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance {tolerance_text!r} is no finite number >= 0")
    return VectorFile(
        model_sha256=str(document["model"]["sha256"]),
        tolerance_text=tolerance_text,
        tolerance=tolerance,
        vectors=tuple(vectors),
    )


def _tensors(
    values: dict[str, Any], params: dict[str, Any], direction: str
) -> dict[str, np.ndarray]:
    tensors = {}
    for name, param in params.items():
        if param["direction"] != direction:
            continue
        if param["dtype"] != "float32":
            raise ValueError(f"parameter {name} has dtype {param['dtype']}")
        entry = values[name]
        exact = np.array([_parse_hex(text) for text in entry["hex"]], np.float32)
        decimal = np.array([float(text) for text in entry["decimal"]], np.float32)
        if not np.array_equal(exact, decimal, equal_nan=True):
            raise ValueError(f"the hex and decimal values of {name} differ")
        shape = tuple(int(dim) for dim in param["shape"])
        tensors[str(param["onnx_tensor"])] = exact.reshape(shape)
    return tensors


def _parse_hex(text: str) -> float:
    if text in ("inf", "-inf", "nan"):
        return float(text)
    return float.fromhex(text)


@dataclass(frozen=True)
class Deviation:
    vector: str
    tensor: str
    index: int
    expected: float
    actual: float

    @property
    def diff(self) -> float:
        return abs(self.actual - self.expected)

    def format(self) -> str:
        return (
            f"{self.vector} {self.tensor}[{self.index}]: expected "
            f"{float32_decimal(self.expected)}, got {float32_decimal(self.actual)}"
        )


@dataclass
class VectorComparison:
    """The values of the C code against the expected values of the file."""

    tolerance: float
    values: int = 0
    bit_identical: int = 0
    outside: list[Deviation] = field(default_factory=list)
    worst: Deviation | None = None

    def add(
        self, vector: str, tensor: str, expected: np.ndarray, actual: np.ndarray
    ) -> None:
        expected_flat = expected.reshape(-1).astype(np.float32)
        actual_flat = actual.reshape(-1).astype(np.float32)
        for index, (want, got) in enumerate(zip(expected_flat, actual_flat)):
            self.values += 1
            same = want.tobytes() == got.tobytes() or (np.isnan(want) and np.isnan(got))
            if same:
                self.bit_identical += 1
                continue
            deviation = Deviation(vector, tensor, index, float(want), float(got))
            diff = deviation.diff
            # NaN or an infinity against another value never matches.
            if math.isnan(diff) or diff == math.inf:
                diff = math.inf
            if self.worst is None or diff > self._diff(self.worst):
                self.worst = deviation
            if not diff <= self.tolerance:
                self.outside.append(deviation)

    @staticmethod
    def _diff(deviation: Deviation) -> float:
        diff = deviation.diff
        return math.inf if math.isnan(diff) else diff

    @property
    def max_diff(self) -> float:
        return 0.0 if self.worst is None else self._diff(self.worst)
