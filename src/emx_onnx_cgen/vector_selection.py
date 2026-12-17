"""Selection of reference vectors by seeded faults (``emx-onnx-cgen vectors``).

Every element of a float initializer of the main graph, scaled by
``1 + delta`` one at a time, is a fault; the sign of every element at the
input of a Relu is a further goal. A candidate finds a fault if an output
element of the faulty model differs from the fault-free one by more than
twice the tolerance: the C code may deviate from the reference by the
tolerance on either side, so only then does a test with this candidate fail
for the faulty C code whatever the rounding of its compiler. The selection
takes the candidates greedily until every goal that the candidates reach is
reached by ``min_hits`` of them and then drops every vector the others
cover. Format of the report: ``docs/reference-vectors.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import onnx
from onnx import numpy_helper

from .errors import ReferenceVectorError
from .verification_runtime import ReferenceRun

BATCH_DIM = "emx_vectors_batch"


@dataclass(frozen=True)
class SelectionOptions:
    tolerance: float
    # At most this many faults of each kind and Relu states are goals (a
    # seeded sample above); 0 turns the selection off.
    max_faults: int = 2000
    min_hits: int = 1
    fault_delta: float = 0.01
    seed: int = 0


@dataclass(frozen=True)
class VectorFinds:
    faults: int
    relu_states: int
    # The goals that no other selected vector reaches.
    only: tuple[str, ...]
    # None for a model that is no classifier (vector_classifier.py).
    classifier_goals: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "faults": self.faults,
            "relu_states": self.relu_states,
            "classifier_goals": self.classifier_goals,
            "only": list(self.only),
        }

    def sentence(self) -> str:
        if self.classifier_goals is None:
            counts = f"{self.faults} seeded faults and {self.relu_states} Relu states"
        else:
            counts = (
                f"{self.faults} seeded faults, {self.relu_states} Relu states and "
                f"{self.classifier_goals} classifier goals"
            )
        return f"finds {counts}, {len(self.only)} of them no other vector finds"


@dataclass(frozen=True)
class Selection:
    # Indices into the candidates, in candidate order.
    chosen: tuple[int, ...]
    finds: dict[int, VectorFinds]
    report: dict[str, Any]

    def note(self) -> str:
        faults = self.report["faults"]
        states = self.report["relu_states"]
        return (
            f"Selection: {len(self.chosen)} of {self.report['candidates']} "
            f"candidates find {faults['found']} of {faults['detectable']} "
            f"detectable faults and reach {states['reached']} of "
            f"{states['reachable']} reachable Relu states"
        )


SessionFactory = Callable[[onnx.ModelProto], Any]


@dataclass(frozen=True)
class _FaultKind:
    label: str
    apply: Callable[[np.float32], np.float32]


@dataclass(frozen=True)
class _Position:
    tensor: str
    index: int
    shape: tuple[int, ...]

    def name(self) -> str:
        return f"{self.tensor}{_subscript(self.index, self.shape)}"


@dataclass(frozen=True)
class Goals:
    names: list[str]
    # hits[goal, candidate]
    hits: np.ndarray


def select_vectors(
    model: onnx.ModelProto,
    candidates: dict[str, np.ndarray],
    fixed: np.ndarray,
    session: SessionFactory,
    options: SelectionOptions,
    classifier: Goals | None = None,
) -> Selection:
    """Select from ``candidates`` (the values of each graph input, stacked
    along a new leading axis); the candidates where ``fixed`` is set are
    always selected. ``session(model)`` is a
    context manager that yields ``run(output_names, feed)`` of the reference
    runtime. ``classifier`` are further goals of a classifier."""
    weights = {
        init.name: numpy_helper.to_array(init)
        for init in model.graph.initializer
        if init.data_type == onnx.TensorProto.FLOAT
    }
    relu_inputs = _relu_inputs(model)
    probe = _Probe(model, candidates, weights, relu_inputs, session)
    with probe:
        nominal = probe.nominal
        outputs = len(model.graph.output)
        kinds = [
            _FaultKind(
                f"scaled by (1 + {options.fault_delta:g})",
                lambda w: np.float32(w * np.float32(1 + options.fault_delta)),
            ),
            _FaultKind(
                f"scaled by (1 + {options.fault_delta / 10:g})",
                lambda w: np.float32(w * np.float32(1 + options.fault_delta / 10)),
            ),
            _FaultKind("negated", lambda w: np.float32(-w)),
        ]
        positions = _positions(weights)
        sample = _sample(len(positions), options.max_faults, options.seed, 1)
        fault_reports = []
        fault_goals = []
        for kind in kinds:
            goals, stats = _fault_goals(
                probe,
                weights,
                [positions[i] for i in sample],
                kind,
                nominal[:outputs],
                2 * options.tolerance,
            )
            stats = {"kind": kind.label, "positions": len(positions), **stats}
            fault_goals.append(goals)
            fault_reports.append(stats)
    count = fixed.shape[0]
    states, state_count = _relu_states(relu_inputs, nominal[outputs:], count, options)
    goal_sets = [fault_goals[0], states]
    if classifier is not None:
        goal_sets.append(classifier)
    chosen = _greedy(goal_sets, fixed, options.min_hits)
    selected = np.zeros(count, dtype=bool)
    selected[list(chosen)] = True
    report: dict[str, Any] = {
        "candidates": int(count),
        "selected": len(chosen),
        "min_hits": options.min_hits,
        "detection": (
            "an output element differs from the fault-free output by more "
            "than twice the tolerance"
        ),
        "faults": _found(fault_reports[0], fault_goals[0], selected),
        "relu_states": {"states": state_count, **_reached(states, selected)},
        "hold_out": [
            _found(stats, goals, selected)
            for stats, goals in zip(fault_reports[1:], fault_goals[1:])
        ],
    }
    if classifier is not None:
        report["classifier_goals"] = [
            {
                "goal": name,
                "reachable": bool(hits.any()),
                "reached": bool(hits[selected].any()),
            }
            for name, hits in zip(classifier.names, classifier.hits)
        ]
    finds = {
        index: _vector_finds(index, fault_goals[0], states, classifier, selected)
        for index in chosen
    }
    return Selection(chosen=chosen, finds=finds, report=report)


# -- running the model --------------------------------------------------------


class _Probe:
    """The model with its float initializers as graph inputs and the inputs
    of its Relu nodes as further outputs, run on all candidates: in one
    batch if every graph input has a leading dimension of 1 and the batch
    gives the outputs of the single runs, else once per candidate."""

    def __init__(
        self,
        model: onnx.ModelProto,
        candidates: dict[str, np.ndarray],
        weights: dict[str, np.ndarray],
        relu_inputs: list[str],
        session: SessionFactory,
    ) -> None:
        self._candidates = candidates
        self._count = next(iter(candidates.values())).shape[0]
        self._weights = weights
        self._outputs = [value.name for value in model.graph.output]
        self._model = _probe_model(model, list(candidates), weights, relu_inputs)
        self._session = session(self._model)
        self._run: ReferenceRun | None = None
        self._batched = False
        self.nominal: list[np.ndarray] = []

    def __enter__(self) -> _Probe:
        # The runtime has run the model already; what fails here is the
        # model with its weights as inputs, and another runtime is no help.
        try:
            self._run = self._session.__enter__()
        except Exception as exc:
            raise self._error(exc) from exc
        try:
            single = self._single(self._weights)
        except Exception as exc:
            self._session.__exit__(None, None, None)
            raise self._error(exc) from exc
        batched = self._batch(single)
        self._batched = batched is not None
        self.nominal = single if batched is None else batched
        return self

    @staticmethod
    def _error(exc: Exception) -> ReferenceVectorError:
        return ReferenceVectorError(
            "The selection cannot run the model with its float initializers "
            f"as graph inputs: {exc}. Hint: --max-faults 0 writes the "
            "vectors without a selection"
        )

    def __exit__(self, *exc_info: Any) -> None:
        self._session.__exit__(*exc_info)

    def run_outputs(self, weights: dict[str, np.ndarray]) -> list[np.ndarray]:
        """The model outputs for every candidate, stacked along a new
        leading axis."""
        if not self._batched:
            return self._single(weights, self._outputs)
        return self._run_batch(weights, self._outputs)

    def _run_batch(
        self, weights: dict[str, np.ndarray], names: list[str] | None = None
    ) -> list[np.ndarray]:
        assert self._run is not None
        batch = {
            name: values.reshape((values.shape[0], *values.shape[2:]))
            for name, values in self._candidates.items()
        }
        results = self._run(names, {**batch, **weights})
        return [np.expand_dims(np.asarray(result), 1) for result in results]

    def _single(
        self, weights: dict[str, np.ndarray], names: list[str] | None = None
    ) -> list[np.ndarray]:
        assert self._run is not None
        per_candidate = [
            [
                np.asarray(result)
                for result in self._run(
                    names,
                    {
                        **{
                            name: values[index]
                            for name, values in self._candidates.items()
                        },
                        **weights,
                    },
                )
            ]
            for index in range(self._count)
        ]
        return [np.stack(results) for results in zip(*per_candidate)]

    def _batch(self, single: list[np.ndarray]) -> list[np.ndarray] | None:
        """The fault-free outputs of one batch run, if they are the outputs
        of the single runs."""
        if any(
            values.ndim < 2 or values.shape[1] != 1
            for values in self._candidates.values()
        ):
            return None
        if any(result.ndim < 2 or result.shape[1] != 1 for result in single):
            return None
        try:
            batched = self._run_batch(self._weights)
        except Exception:
            return None
        if [r.shape for r in batched] != [r.shape for r in single]:
            return None
        # A batch that mixes the candidates (a Reshape to a fixed shape)
        # differs by far more than the rounding of a batched sum.
        if not all(
            np.allclose(b, s, rtol=1e-4, atol=1e-6, equal_nan=True)
            for b, s in zip(batched, single)
        ):
            return None
        return batched


def _probe_model(
    model: onnx.ModelProto,
    input_names: list[str],
    weights: dict[str, np.ndarray],
    relu_inputs: list[str],
) -> onnx.ModelProto:
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    graph = probe.graph
    kept = [init for init in graph.initializer if init.name not in weights]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    declared = {value.name for value in graph.input}
    for name, array in weights.items():
        if name not in declared:
            graph.input.append(
                onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, list(array.shape)
                )
            )
    # The leading dimension becomes free for the batch; the intermediate
    # shapes are stated for a batch of 1.
    for value in [
        *(value for value in graph.input if value.name in input_names),
        *graph.output,
    ]:
        dims = value.type.tensor_type.shape.dim
        if len(dims) and dims[0].HasField("dim_value") and dims[0].dim_value == 1:
            dims[0].dim_param = BATCH_DIM
    del graph.value_info[:]
    for name in relu_inputs:
        graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        )
    return probe


def _relu_inputs(model: onnx.ModelProto) -> list[str]:
    """The float inputs of the Relu nodes of the main graph that are neither
    graph inputs nor graph outputs."""
    try:
        inferred = onnx.shape_inference.infer_shapes(model).graph
    except Exception:
        return []
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in [*inferred.value_info, *inferred.input, *inferred.output]
    }
    excluded = {value.name for value in [*model.graph.input, *model.graph.output]}
    names: list[str] = []
    for node in model.graph.node:
        if node.op_type != "Relu" or node.domain not in ("", "ai.onnx"):
            continue
        name = node.input[0]
        if (
            types.get(name) == onnx.TensorProto.FLOAT
            and name not in excluded
            and name not in names
        ):
            names.append(name)
    return names


# -- goals --------------------------------------------------------------------


def _positions(weights: dict[str, np.ndarray]) -> list[_Position]:
    return [
        _Position(name, index, tuple(array.shape))
        for name, array in weights.items()
        for index in range(array.size)
    ]


def _sample(count: int, limit: int, seed: int, stream: int) -> list[int]:
    if count <= limit:
        return list(range(count))
    rng = np.random.default_rng([seed, stream])
    return sorted(int(i) for i in rng.choice(count, size=limit, replace=False))


def _fault_goals(
    probe: _Probe,
    weights: dict[str, np.ndarray],
    positions: list[_Position],
    kind: _FaultKind,
    nominal: list[np.ndarray],
    threshold: float,
) -> tuple[Goals, dict[str, Any]]:
    names: list[str] = []
    rows: list[np.ndarray] = []
    unchanged = failed = 0
    for position in positions:
        original = weights[position.tensor]
        flat = original.reshape(-1)
        faulty_value = kind.apply(flat[position.index])
        if faulty_value.tobytes() == flat[position.index].tobytes():
            unchanged += 1
            continue
        faulty = flat.copy()
        faulty[position.index] = faulty_value
        try:
            outputs = probe.run_outputs(
                {**weights, position.tensor: faulty.reshape(original.shape)}
            )
        except Exception:
            failed += 1
            continue
        if [o.shape for o in outputs[: len(nominal)]] != [n.shape for n in nominal]:
            failed += 1
            continue
        names.append(f"{position.name()} {kind.label}")
        rows.append(_detected(outputs[: len(nominal)], nominal, threshold))
    count = len(nominal[0]) if nominal else 0
    hits = np.array(rows, dtype=bool).reshape(len(rows), count)
    stats = {
        "seeded": len(positions),
        "unchanged": unchanged,
        "failed": failed,
    }
    return Goals(names, hits), stats


def _detected(
    outputs: list[np.ndarray], nominal: list[np.ndarray], threshold: float
) -> np.ndarray:
    """Per candidate: does an output element differ by more than
    ``threshold``? NaN matches only NaN, an infinity only itself."""
    found = np.zeros(nominal[0].shape[0], dtype=bool)
    for faulty, clean in zip(outputs, nominal):
        faulty = faulty.reshape(faulty.shape[0], -1).astype(np.float64)
        clean = clean.reshape(clean.shape[0], -1).astype(np.float64)
        with np.errstate(invalid="ignore"):
            equal = (faulty == clean) | (np.isnan(faulty) & np.isnan(clean))
            within = np.abs(faulty - clean) <= threshold
        found |= np.any(~equal & ~within, axis=1)
    return found


def _relu_states(
    relu_inputs: list[str],
    probes: list[np.ndarray],
    candidates: int,
    options: SelectionOptions,
) -> tuple[Goals, int]:
    """Both signs of every element at the input of a Relu, a sample of at
    most ``max_faults``, and the number of all states."""
    # State 2 * k is element k > 0, 2 * k + 1 element k < 0, over the
    # elements of all Relu inputs in turn.
    tensors = [
        (name, values.shape[1:], values.reshape(values.shape[0], -1))
        for name, values in zip(relu_inputs, probes)
    ]
    starts = np.cumsum([0, *(2 * flat.shape[1] for _, _, flat in tensors)])
    total = int(starts[-1])
    names: list[str] = []
    rows: list[np.ndarray] = []
    for state in _sample(total, options.max_faults, options.seed, 2):
        tensor = int(np.searchsorted(starts, state, side="right")) - 1
        name, shape, flat = tensors[tensor]
        index, negative = divmod(state - int(starts[tensor]), 2)
        names.append(f"{name}{_subscript(index, shape)} {'<' if negative else '>'} 0")
        rows.append(flat[:, index] < 0 if negative else flat[:, index] > 0)
    hits = np.array(rows, dtype=bool).reshape(len(rows), candidates)
    return Goals(names, hits), total


def _subscript(index: int, shape: tuple[int, ...]) -> str:
    if not shape:
        return ""
    return "[" + ", ".join(str(int(i)) for i in np.unravel_index(index, shape)) + "]"


# -- selection ----------------------------------------------------------------


def _greedy(
    goal_sets: list[Goals], fixed: np.ndarray, min_hits: int
) -> tuple[int, ...]:
    count = fixed.shape[0]
    hits = np.concatenate(
        [goals.hits.reshape(-1, count) for goals in goal_sets], axis=0
    )
    need = np.minimum(hits.sum(axis=1), min_hits)
    selected = np.zeros(count, dtype=bool)
    selected |= fixed
    covered = hits[:, selected].sum(axis=1)
    picks: list[int] = []
    while True:
        open_goals = covered < need
        if not open_goals.any():
            break
        score = hits[open_goals].sum(axis=0)
        score[selected] = -1
        best = int(np.argmax(score))
        if score[best] <= 0:
            raise ReferenceVectorError(
                "The selection found no candidate for an open goal (internal error)"
            )
        selected[best] = True
        covered += hits[:, best]
        picks.append(best)
    # Minimality: the last picks add the fewest goals, so they go first.
    for pick in reversed(picks):
        if np.all(covered - hits[:, pick] >= need):
            selected[pick] = False
            covered -= hits[:, pick]
    return tuple(int(i) for i in np.flatnonzero(selected))


def _found(stats: dict[str, Any], goals: Goals, selected: np.ndarray) -> dict[str, Any]:
    detectable = goals.hits.any(axis=1)
    found = goals.hits[:, selected].any(axis=1)
    return {
        **stats,
        "detectable": int(detectable.sum()),
        "found": int((found & detectable).sum()),
    }


def _reached(goals: Goals, selected: np.ndarray) -> dict[str, Any]:
    reachable = goals.hits.any(axis=1)
    reached = goals.hits[:, selected].any(axis=1)
    return {
        "goals": len(goals.names),
        "reachable": int(reachable.sum()),
        "reached": int(reached.sum()),
    }


def _vector_finds(
    index: int,
    faults: Goals,
    states: Goals,
    classifier: Goals | None,
    selected: np.ndarray,
) -> VectorFinds:
    only: list[str] = []
    for goals in (faults, states, *([classifier] if classifier is not None else [])):
        mine = goals.hits[:, index]
        others = goals.hits[:, selected].sum(axis=1) - mine
        only.extend(
            name
            for name, hit, other in zip(goals.names, mine, others)
            if hit and other == 0
        )
    return VectorFinds(
        faults=int(faults.hits[:, index].sum()),
        relu_states=int(states.hits[:, index].sum()),
        only=tuple(only),
        classifier_goals=(
            None if classifier is None else int(classifier.hits[:, index].sum())
        ),
    )


def check_selection_options(options: SelectionOptions) -> None:
    if options.max_faults < 0:
        raise ReferenceVectorError(f"--max-faults {options.max_faults} is negative")
    if options.min_hits < 1:
        raise ReferenceVectorError(f"--min-hits {options.min_hits} is less than 1")
    if not math.isfinite(options.fault_delta) or options.fault_delta == 0:
        raise ReferenceVectorError(
            f"--fault-delta {options.fault_delta:g} is no finite non-zero number"
        )
