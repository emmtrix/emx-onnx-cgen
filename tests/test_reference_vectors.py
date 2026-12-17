"""Reference vectors of the model function (``emx-onnx-cgen vectors``)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
from google.protobuf import text_format
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from emx_onnx_cgen import cli
from emx_onnx_cgen.errors import ReferenceVectorError
from emx_onnx_cgen.reference_vectors import (
    VectorOptions,
    build_reference_vectors,
    float32_decimal,
    float32_hex,
)

SPEC = "com.emmtrix.spec."


def _meta(container, **values: str) -> None:
    for key, value in values.items():
        entry = container.metadata_props.add()
        entry.key = SPEC + key
        entry.value = value


def _mlp(
    *,
    input_meta: dict[str, str] | None = None,
    tolerance: str | None = "1e-5",
    classes: int = 2,
) -> onnx.ModelProto:
    """Gemm, Relu, Gemm and Softmax over three features and two classes."""
    rng = np.random.default_rng(0)

    def weight(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
        return numpy_helper.from_array(
            rng.standard_normal(shape).astype(np.float32), name
        )

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Gemm", ["features", "w1", "b1"], ["h"], transB=1),
                helper.make_node("Relu", ["h"], ["r"]),
                helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
                helper.make_node("Softmax", ["logits"], ["probabilities"]),
            ],
            "mlp",
            [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3])],
            [
                helper.make_tensor_value_info(
                    "probabilities", TensorProto.FLOAT, [1, classes]
                )
            ],
            [
                weight("w1", (4, 3)),
                weight("b1", (4,)),
                weight("w2", (classes, 4)),
                weight("b2", (classes,)),
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
        ir_version=10,
    )
    if tolerance is not None:
        _meta(model, id_prefix="MLP", reference_tolerance_abs=tolerance)
    _meta(
        model.graph.input[0],
        **(
            input_meta
            if input_meta is not None
            else {
                "range": "[-4.0..4.0]",
                "classes": "[-4.0..-3.1], [-3.0..3.0], [3.1..4.0]",
                "class_names": "low, typical, high",
            }
        ),
    )
    return model


def _save(model: onnx.ModelProto, tmp_path: Path) -> Path:
    path = tmp_path / "mlp.onnx"
    onnx.save_model(model, path)
    return path


def _float32(text: str) -> np.float32:
    return np.float32(float.fromhex(text) if "0x" in text else float(text))


def _array(values: dict[str, list[str]], shape: list[int]) -> np.ndarray:
    hex_values = np.array([_float32(text) for text in values["hex"]], np.float32)
    decimal_values = np.array(
        [_float32(text) for text in values["decimal"]], np.float32
    )
    np.testing.assert_array_equal(hex_values, decimal_values)
    return hex_values.reshape(shape)


def test_cli_writes_the_vector_file(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    exit_code = cli.main(
        [
            "vectors",
            str(model_path),
            "--model-name",
            "mlp",
            "--count",
            "6",
            "--max-faults",
            "0",
        ]
    )
    assert exit_code == 0
    document = json.loads((tmp_path / "mlp_vectors.json").read_text("utf-8"))
    assert document["format"] == "emx-onnx-cgen-reference-vectors"
    assert document["format_version"] == 1
    assert document["model"] == {
        "file": "mlp.onnx",
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    assert document["function"] == "mlp"
    assert [
        (param["name"], param["direction"], param["shape"])
        for param in document["parameters"]
    ] == [("features", "in", [1, 3]), ("probabilities", "out", [1, 2])]
    assert document["parameters"][0]["range"] == "[-4.0..4.0]"
    assert document["reference"] == {
        "runtime": "onnx-reference",
        "version": onnx.__version__,
    }
    assert document["tolerance"] == {"abs": "1e-5", "requirement": "REQ-MLP-API-002"}
    assert document["generator"] == {
        "program": "emx-onnx-cgen",
        "version": document["generator"]["version"],
        "seed": 0,
        "count": 6,
        "max_faults": 0,
        "min_hits": 1,
        "fault_delta": 0.01,
        "input_dim": [],
        "real": None,
    }
    assert document["selection"] is None
    ids = [vector["id"] for vector in document["vectors"]]
    assert ids == [f"EDGE-{n:03d}" for n in range(1, 8)] + [
        f"GEN-{n:03d}" for n in range(1, 7)
    ]
    assert all(vector["finds"] is None for vector in document["vectors"])


def test_expected_outputs_are_the_reference_outputs(tmp_path: Path) -> None:
    model = _mlp()
    vectors = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="mlp", count=8)
    ).document
    evaluator = ReferenceEvaluator(model)
    for vector in vectors["vectors"]:
        features = _array(vector["inputs"]["features"], [1, 3])
        assert np.all((features >= -4.0) & (features <= 4.0))
        (expected,) = evaluator.run(None, {"features": features})
        actual = _array(vector["outputs"]["probabilities"], [1, 2])
        np.testing.assert_array_equal(actual, expected)


def test_edge_vectors_hit_the_range_and_class_bounds(tmp_path: Path) -> None:
    vectors = build_reference_vectors(
        _save(_mlp(), tmp_path), VectorOptions(model_name="mlp", count=0)
    ).document["vectors"]
    firsts = [float(vector["inputs"]["features"]["decimal"][0]) for vector in vectors]
    # -4.0 is the range bound and the lower bound of class low: once.
    assert firsts == pytest.approx([0.0, -4.0, 4.0, -3.1, -3.0, 3.0, 3.1])
    for vector in vectors:
        values = vector["inputs"]["features"]["hex"]
        assert len(set(values)) == 1


def test_same_seed_gives_the_same_file(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    options = VectorOptions(model_name="mlp", count=5, seed=7)
    first = build_reference_vectors(model_path, options).to_json()
    assert build_reference_vectors(model_path, options).to_json() == first
    other = VectorOptions(model_name="mlp", count=5, seed=8)
    assert build_reference_vectors(model_path, other).to_json() != first


def test_range_and_tolerance_options_for_a_model_without_metadata(
    tmp_path: Path,
) -> None:
    model_path = _save(_mlp(input_meta={}, tolerance=None), tmp_path)
    document = build_reference_vectors(
        model_path,
        VectorOptions(
            model_name="mlp", count=4, value_range="[0.5..2.0]", tolerance="1e-4"
        ),
    ).document
    assert document["tolerance"] == {"abs": "1e-4", "requirement": None}
    assert document["parameters"][0]["classes"] is None
    first = document["vectors"][0]
    assert first["selected_for"].startswith(
        "edge: every element at the midpoint of [0.5..2.0]; finds "
    )
    for vector in document["vectors"]:
        features = _array(vector["inputs"]["features"], [1, 3])
        assert np.all((features >= 0.5) & (features <= 2.0))


@pytest.mark.parametrize(
    ("model_kwargs", "options", "message"),
    [
        ({"tolerance": None}, {}, "reference_tolerance_abs"),
        ({"input_meta": {}}, {}, "has no com.emmtrix.spec.range"),
        ({}, {"tolerance": "1e-3"}, "the model states"),
        ({}, {"value_range": "[0..1]"}, "states com.emmtrix.spec.range"),
        ({"tolerance": "abc"}, {}, "no finite non-negative number"),
    ],
)
def test_metadata_errors(
    tmp_path: Path,
    model_kwargs: dict[str, object],
    options: dict[str, object],
    message: str,
) -> None:
    model_path = _save(_mlp(**model_kwargs), tmp_path)
    with pytest.raises(ReferenceVectorError, match=message):
        build_reference_vectors(model_path, VectorOptions(model_name="mlp", **options))


def test_dynamic_input_is_rejected(tmp_path: Path) -> None:
    model = _mlp()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    with pytest.raises(ReferenceVectorError, match="static shapes"):
        build_reference_vectors(_save(model, tmp_path), VectorOptions(model_name="mlp"))


def test_cli_reports_errors(tmp_path: Path) -> None:
    model_path = _save(_mlp(tolerance=None), tmp_path)
    assert cli.main(["vectors", str(model_path)]) == 1
    assert not (tmp_path / "mlp_vectors.json").exists()


# -- selection by seeded faults ---------------------------------------------


def _with_fixed_reshape(model: onnx.ModelProto) -> onnx.ModelProto:
    """The MLP behind a Reshape to the fixed shape [1, 3]: the candidates
    cannot run in one batch."""
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1, 3], np.int64), "shape13")
    )
    model.graph.node.insert(
        0, helper.make_node("Reshape", ["features", "shape13"], ["reshaped"])
    )
    model.graph.node[1].input[0] = "reshaped"
    return model


def _goals(
    model: onnx.ModelProto, vectors: list[dict], tolerance: float
) -> dict[str, set[str]]:
    """Per weight fault (scaled by 1.01) and Relu state of the MLP, the
    vectors that find it, computed one vector at a time."""
    inputs = {
        vector["id"]: _array(vector["inputs"]["features"], [1, 3]) for vector in vectors
    }
    clean = ReferenceEvaluator(model)
    goals: dict[str, set[str]] = {}
    for vector_id, features in inputs.items():
        (hidden,) = clean.run(["h"], {"features": features})
        for index, value in enumerate(hidden.reshape(-1)):
            if value != 0:
                goal = f"h[0, {index}] {'>' if value > 0 else '<'} 0"
                goals.setdefault(goal, set()).add(vector_id)
    expected = {
        vector["id"]: _array(vector["outputs"]["probabilities"], [1, 2])
        for vector in vectors
    }
    for position, init in enumerate(model.graph.initializer):
        weights = numpy_helper.to_array(init)
        for index in range(weights.size):
            faulty = weights.copy().reshape(-1)
            faulty[index] *= np.float32(1.01)
            changed = onnx.ModelProto()
            changed.CopyFrom(model)
            changed.graph.initializer[position].CopyFrom(
                numpy_helper.from_array(faulty.reshape(weights.shape), init.name)
            )
            evaluator = ReferenceEvaluator(changed)
            for vector_id, features in inputs.items():
                (output,) = evaluator.run(None, {"features": features})
                if np.max(np.abs(output - expected[vector_id])) > 2 * tolerance:
                    goals.setdefault(f"{init.name}[{index}]", set()).add(vector_id)
    return goals


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("min_hits", [1, 2])
def test_selection_finds_every_detectable_fault(
    tmp_path: Path, batched: bool, min_hits: int
) -> None:
    model = _mlp() if batched else _with_fixed_reshape(_mlp())
    model_path = _save(model, tmp_path)
    pool = build_reference_vectors(
        model_path, VectorOptions(model_name="mlp", count=24, max_faults=0)
    ).document["vectors"]
    document = build_reference_vectors(
        model_path, VectorOptions(model_name="mlp", count=24, min_hits=min_hits)
    ).document
    selected = document["vectors"]
    # The selected vectors are candidates of the pool, with their outputs.
    by_id = {vector["id"]: vector for vector in pool}
    for vector in selected:
        assert vector["inputs"] == by_id[vector["id"]]["inputs"]
        assert vector["outputs"] == by_id[vector["id"]]["outputs"]
    assert [vector["id"] for vector in selected][:7] == [
        f"EDGE-{n:03d}" for n in range(1, 8)
    ]
    pool_goals = _goals(model, pool, 1e-5)
    selected_ids = {vector["id"] for vector in selected}
    for goal, finders in pool_goals.items():
        assert len(finders & selected_ids) >= min(min_hits, len(finders)), goal
    # No random vector can be dropped: each one is needed for some goal.
    for vector in selected[7:]:
        others = selected_ids - {vector["id"]}
        assert any(
            vector["id"] in finders
            and len(finders & others) < min(min_hits, len(finders))
            for finders in pool_goals.values()
        ), vector["id"]
    report = document["selection"]
    faults = sum(1 for goal in pool_goals if not goal.startswith("h["))
    assert report["faults"]["positions"] == 26
    assert report["faults"]["detectable"] == faults
    assert report["faults"]["found"] == faults
    assert report["relu_states"]["reached"] == len(pool_goals) - faults
    assert report["candidates"] == len(pool)
    assert report["selected"] == len(selected)
    assert [entry["kind"] for entry in report["hold_out"]] == [
        "scaled by (1 + 0.001)",
        "negated",
    ]
    for entry in report["hold_out"]:
        assert 0 <= entry["found"] <= entry["detectable"] <= entry["seeded"]


def test_selected_for_names_what_a_vector_finds(tmp_path: Path) -> None:
    document = build_reference_vectors(
        _save(_mlp(), tmp_path), VectorOptions(model_name="mlp", count=24)
    ).document
    for vector in document["vectors"]:
        finds = vector["finds"]
        assert vector["selected_for"].endswith(
            f"; finds {finds['faults']} seeded faults and {finds['relu_states']} "
            f"Relu states, {len(finds['only'])} of them no other vector finds"
        )
    only = [name for vector in document["vectors"] for name in vector["finds"]["only"]]
    assert len(only) == len(set(only))
    # Every random vector is there for a goal that only it reaches.
    assert all(vector["finds"]["only"] for vector in document["vectors"][7:])
    assert any(name.endswith(" scaled by (1 + 0.01)") for name in only)


def test_fault_sample(tmp_path: Path) -> None:
    report = build_reference_vectors(
        _save(_mlp(), tmp_path),
        VectorOptions(model_name="mlp", count=8, max_faults=10),
    ).document["selection"]
    assert report["faults"]["positions"] == 26
    assert report["faults"]["seeded"] == 10
    assert report["relu_states"]["states"] == 8
    assert report["relu_states"]["goals"] == 8


def test_cli_passes_the_selection_options(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    exit_code = cli.main(
        [
            "vectors",
            str(model_path),
            "--model-name",
            "mlp",
            "--count",
            "8",
            "--max-faults",
            "10",
            "--min-hits",
            "2",
            "--fault-delta",
            "0.05",
        ]
    )
    assert exit_code == 0
    document = json.loads((tmp_path / "mlp_vectors.json").read_text("utf-8"))
    generator = document["generator"]
    assert (generator["max_faults"], generator["min_hits"]) == (10, 2)
    assert generator["fault_delta"] == 0.05
    report = document["selection"]
    assert report["min_hits"] == 2
    assert report["faults"]["kind"] == "scaled by (1 + 0.05)"
    assert report["faults"]["seeded"] == 10


def test_selection_reports_a_model_it_cannot_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from emx_onnx_cgen import vector_selection

    def broken(*args: object, **kwargs: object) -> onnx.ModelProto:
        model = _mlp()
        model.graph.node[0].op_type = "NoSuchOp"
        return model

    monkeypatch.setattr(vector_selection, "_probe_model", broken)
    with pytest.raises(ReferenceVectorError, match="--max-faults 0"):
        build_reference_vectors(
            _save(_mlp(), tmp_path), VectorOptions(model_name="mlp", count=2)
        )


def test_selection_without_relu(tmp_path: Path) -> None:
    model = _mlp()
    model.graph.node[1].op_type = "Tanh"
    document = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="mlp", count=8)
    ).document
    report = document["selection"]
    assert report["relu_states"] == {
        "states": 0,
        "goals": 0,
        "reachable": 0,
        "reached": 0,
    }
    assert report["faults"]["found"] == report["faults"]["detectable"] > 0
    assert all(vector["finds"]["relu_states"] == 0 for vector in document["vectors"])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_faults": -1}, "--max-faults -1 is negative"),
        ({"min_hits": 0}, "--min-hits 0 is less than 1"),
        ({"fault_delta": 0.0}, "--fault-delta 0 is no finite non-zero number"),
        ({"seed": -1}, "--seed -1 is negative"),
    ],
)
def test_selection_option_errors(
    tmp_path: Path, options: dict[str, object], message: str
) -> None:
    with pytest.raises(ReferenceVectorError, match=message):
        build_reference_vectors(
            _save(_mlp(), tmp_path), VectorOptions(model_name="mlp", **options)
        )


# -- classifiers ----------------------------------------------------------------


def _classifier(classes: int = 3, labels: str | None = None) -> onnx.ModelProto:
    model = _mlp(classes=classes)
    names = ["rest", "motion", "fall", "other"][:classes]
    _meta(
        model,
        class_labels=labels
        or ", ".join(f"{index}={name}" for index, name in enumerate(names)),
    )
    return model


def test_classifier_vectors(tmp_path: Path) -> None:
    model = _classifier()
    document = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="mlp", count=24)
    ).document
    report = document["selection"]["classifier"]
    assert {key: report[key] for key in ("output", "classes")} == {
        "output": "probabilities",
        "classes": 3,
    }
    goals = {goal["goal"]: goal for goal in report["goals"]}
    assert list(goals) == [
        "class rest",
        "class motion",
        "class fall",
        "a subnormal probability",
        "a zero probability",
        "a near tie",
    ]
    reachable = [name for name, goal in goals.items() if goal["reachable"]]
    assert all(goals[name]["reached"] for name in reachable)
    classes = sum(1 for name in reachable if name.startswith("class "))
    assert classes >= 2
    # One boundary per pair of reachable classes.
    assert report["boundaries"] == classes * (classes - 1) // 2
    evaluator = ReferenceEvaluator(model)
    labels = ["rest", "motion", "fall"]
    for vector in document["vectors"]:
        features = _array(vector["inputs"]["features"], [1, 3])
        assert np.all((features >= -4.0) & (features <= 4.0))
        (probabilities,) = evaluator.run(None, {"features": features})
        flat = probabilities.reshape(-1)
        top, second = np.sort(flat)[::-1][:2]
        margin = np.float32(top - second)
        assert vector["classification"] == {
            "output": "probabilities",
            "argmax": int(np.argmax(flat)),
            "label": labels[int(np.argmax(flat))],
            "margin": float32_decimal(margin),
            "clear": bool(margin > 2e-5),
        }
        assert vector["finds"]["classifier_goals"] is not None
        if vector["id"].startswith("BOUNDARY-"):
            assert not vector["classification"]["clear"]
            assert vector["selected_for"].startswith(
                "boundary: where the decision leaves class "
            )


def test_saturated_candidates_are_dropped(tmp_path: Path) -> None:
    model = _classifier(classes=2)
    # Large logits: most random candidates give exactly 0 and 1.
    for init in model.graph.initializer:
        if init.name == "w2":
            init.CopyFrom(
                numpy_helper.from_array(numpy_helper.to_array(init) * 100, "w2")
            )
    document = build_reference_vectors(
        _save(model, tmp_path),
        VectorOptions(model_name="mlp", count=24, max_faults=0),
    ).document
    assert document["selection"] is None
    random = [v for v in document["vectors"] if not v["id"].startswith("EDGE-")]
    gen_ids = [v["id"] for v in random if v["id"].startswith("GEN-")]
    assert len(gen_ids) < 24
    for vector in random:
        values = {float(text) for text in vector["outputs"]["probabilities"]["decimal"]}
        assert not values <= {0.0, 1.0}, vector["id"]


def test_classifier_goals_of_the_numeric_edges() -> None:
    from emx_onnx_cgen.vector_classifier import Classifier

    classifier = Classifier(
        output_index=0,
        output_name="p",
        classes=3,
        labels={0: "a", 2: "c"},
        threshold=2e-5,
    )
    tiny = np.finfo(np.float32).tiny
    probabilities = [
        np.array([[0.7, 0.2, 0.1]], np.float32),
        np.array([[1.0 - tiny, tiny / 2, 0.0]], np.float32),
        np.array([[0.3, 0.3, 0.4 - 1e-6]], np.float32),
    ]
    goals = classifier.goals(probabilities)
    assert goals.names == [
        "class a",
        "class 1",
        "class c",
        "a subnormal probability",
        "a zero probability",
        "a near tie",
    ]
    assert goals.hits.tolist() == [
        [True, True, False],
        [False, False, False],
        [False, False, True],
        [False, True, False],
        [False, True, False],
        [False, False, False],
    ]
    tie = classifier.goals([np.array([[0.5, 0.5, 0.0]], np.float32)])
    assert tie.hits[:, 0].tolist() == [False, False, False, False, True, True]


def test_model_without_class_labels_is_no_classifier(tmp_path: Path) -> None:
    document = build_reference_vectors(
        _save(_mlp(), tmp_path), VectorOptions(model_name="mlp", count=4)
    ).document
    assert "classifier" not in document["selection"]
    for vector in document["vectors"]:
        assert vector["classification"] is None
        assert vector["finds"]["classifier_goals"] is None
        assert not vector["id"].startswith("BOUNDARY-")


@pytest.mark.parametrize(
    ("shape", "axis", "opset", "classifier"),
    [
        ([1, 3], None, 17, True),
        ([3], 0, 17, True),
        ([1, 1, 3], 1, 17, False),
        ([1, 1, 3], -1, 17, True),
        ([1, 1, 3], 1, 11, True),
        ([1, 3], 0, 17, False),
    ],
)
def test_softmax_over_the_last_axis(
    shape: list[int], axis: int | None, opset: int, classifier: bool
) -> None:
    from emx_onnx_cgen.vector_classifier import find_classifier

    attributes = {} if axis is None else {"axis": axis}
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Softmax", ["x"], ["p"], **attributes)],
            "softmax",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [helper.make_tensor_value_info("p", TensorProto.FLOAT, shape)],
        ),
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    _meta(model, class_labels="0=a, 1=b, 2=c")
    assert (find_classifier(model, 1e-5) is not None) == classifier


def test_boundaries_are_limited() -> None:
    from emx_onnx_cgen.vector_classifier import Classifier, boundaries

    classifier = Classifier(0, "p", 3, {}, 2e-5)

    def probabilities(values: dict[str, np.ndarray]) -> np.ndarray:
        logits = np.array([-abs(values["x"][0] - c) for c in (0.0, 1.0, 2.0)])
        return np.exp(logits * 50) / np.exp(logits * 50).sum()

    candidates = [
        (f"C{c}", {"x": np.array([c], np.float32)}, None) for c in (0.0, 1.0, 2.0)
    ]
    candidates = [(i, v, probabilities(v)) for i, v, _ in candidates]
    bounds = {"x": (np.float32(0.0), np.float32(2.0))}
    found = boundaries(classifier, candidates, probabilities, bounds, 10)
    assert len(found) == 3
    assert abs(float(found[0].values["x"][0]) - 0.5) < 1e-6
    limited = boundaries(classifier, candidates, probabilities, bounds, 2)
    assert [b.reason for b in limited] == [b.reason for b in found[:2]]


@pytest.mark.parametrize("labels", ["--1=a", "1.5=a", "0="])
def test_malformed_class_labels(tmp_path: Path, labels: str) -> None:
    from emx_onnx_cgen.errors import UnitSpecError

    model = _classifier(classes=2, labels=labels)
    with pytest.raises(UnitSpecError, match="is no label"):
        build_reference_vectors(
            _save(model, tmp_path), VectorOptions(model_name="mlp", count=2)
        )


def test_class_labels_outside_the_output(tmp_path: Path) -> None:
    model = _classifier(classes=2, labels="0=rest, 2=fall")
    with pytest.raises(ReferenceVectorError, match="names the index 2"):
        build_reference_vectors(
            _save(model, tmp_path), VectorOptions(model_name="mlp", count=2)
        )


# -- real inputs ------------------------------------------------------------------


def _real_file(tmp_path: Path, samples: np.ndarray, name: str = "features") -> Path:
    path = tmp_path / "real.npz"
    np.savez(path, **{name: samples})
    return path


def test_real_inputs_of_a_classifier(tmp_path: Path) -> None:
    model_path = _save(_classifier(), tmp_path)
    samples = np.random.default_rng(5).normal(0, 2.5, (40, 3)).astype(np.float32)
    real_path = _real_file(tmp_path, samples)
    document = build_reference_vectors(
        model_path,
        VectorOptions(model_name="mlp", count=8, real=real_path, real_count=100),
    ).document
    inside = np.all(np.abs(samples) <= 4.0, axis=1)
    assert document["generator"]["real"] == {
        "file": "real.npz",
        "sha256": hashlib.sha256(real_path.read_bytes()).hexdigest(),
        "count": 100,
        "per_class": 1,
    }
    report = document["selection"]["real"]
    assert report == {
        "file": "real.npz",
        "samples": 40,
        "outside": int(np.count_nonzero(~inside)),
        "used": int(np.count_nonzero(inside)),
        "fixed": report["fixed"],
    }
    real = [v for v in document["vectors"] if v["id"].startswith("REAL-")]
    for vector in real:
        number = int(vector["id"].removeprefix("REAL-"))
        assert inside[number - 1]
        np.testing.assert_array_equal(
            _array(vector["inputs"]["features"], [1, 3]), samples[number - 1 : number]
        )
    # Per class the first real input with a clear decision, in file order.
    evaluator = ReferenceEvaluator(_classifier())
    first: dict[int, int] = {}
    for number, sample in enumerate(samples, 1):
        if not inside[number - 1]:
            continue
        (probabilities,) = evaluator.run(None, {"features": sample[None]})
        flat = np.sort(probabilities.reshape(-1))[::-1]
        if np.float32(flat[0] - flat[1]) > 2e-5:
            first.setdefault(int(np.argmax(probabilities)), number)
    fixed = [
        v for v in real if ", a real input with a clear decision" in v["selected_for"]
    ]
    assert sorted(int(v["id"].removeprefix("REAL-")) for v in fixed) == sorted(
        first.values()
    )
    assert report["fixed"] == len(first) >= 2


def test_real_inputs_without_selection(tmp_path: Path) -> None:
    model_path = _save(_mlp(input_meta={"range": "[-4.0..0.1]"}), tmp_path)
    samples = np.array(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [np.nan, 0.0, 0.0], [-1.0, -2.0, 0.05]],
        np.float32,
    )
    # A leading batch dimension of 1 may be kept or left out.
    for array in (samples, samples[:, None, :]):
        document = build_reference_vectors(
            model_path,
            VectorOptions(
                model_name="mlp",
                count=0,
                max_faults=0,
                real=_real_file(tmp_path, array, name="arr_0"),
            ),
        ).document
        ids = [v["id"] for v in document["vectors"] if v["id"].startswith("REAL-")]
        # 0.1f is above 0.1, NaN is outside every range.
        assert ids == ["REAL-001", "REAL-004"]
        assert (
            document["vectors"][-1]["selected_for"] == "real: sample 4 of 4 in real.npz"
        )


def test_real_count_samples_in_file_order(tmp_path: Path) -> None:
    samples = np.random.default_rng(1).uniform(-1, 1, (30, 3)).astype(np.float32)
    document = build_reference_vectors(
        _save(_mlp(), tmp_path),
        VectorOptions(
            model_name="mlp",
            count=0,
            max_faults=0,
            real=_real_file(tmp_path, samples),
            real_count=5,
        ),
    ).document
    ids = [v["id"] for v in document["vectors"] if v["id"].startswith("REAL-")]
    assert len(ids) == 5
    assert ids == sorted(ids)


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({"a": np.zeros((2, 3)), "b": np.zeros((2, 3))}, "have no array 'features'"),
        (
            {"features": np.zeros((2, 4))},
            r"have the shape \(2, 4\), not \(samples, 1, 3\) or \(samples, 3\)",
        ),
        ({"features": np.array([["a", "b", "c"]])}, "not numbers"),
    ],
)
def test_real_input_errors(
    tmp_path: Path, arrays: dict[str, np.ndarray], message: str
) -> None:
    path = tmp_path / "real.npz"
    np.savez(path, **arrays)
    with pytest.raises(ReferenceVectorError, match=message):
        build_reference_vectors(
            _save(_mlp(), tmp_path),
            VectorOptions(model_name="mlp", count=0, real=path),
        )


def test_real_inputs_from_an_npy_file(tmp_path: Path) -> None:
    path = tmp_path / "real.npy"
    np.save(path, np.full((2, 3), 0.25, np.float32))
    document = build_reference_vectors(
        _save(_mlp(), tmp_path),
        VectorOptions(model_name="mlp", count=0, max_faults=0, real=path),
    ).document
    assert [v["id"] for v in document["vectors"]][-2:] == ["REAL-001", "REAL-002"]
    assert document["generator"]["real"]["file"] == "real.npy"


def test_unreadable_real_inputs(tmp_path: Path) -> None:
    path = tmp_path / "real.npz"
    path.write_text("no archive", encoding="utf-8")
    with pytest.raises(ReferenceVectorError, match="Cannot read the real inputs"):
        build_reference_vectors(
            _save(_mlp(), tmp_path),
            VectorOptions(model_name="mlp", count=0, real=path),
        )


@pytest.mark.parametrize("suffix", [".pb", ".pbtxt"])
def test_real_inputs_from_an_onnx_tensor(tmp_path: Path, suffix: str) -> None:
    tensor = numpy_helper.from_array(
        np.array([[0.25, 0.5, 0.75], [9.0, 0.0, 0.0]], np.float32), "features"
    )
    path = tmp_path / f"real{suffix}"
    if suffix == ".pb":
        path.write_bytes(tensor.SerializeToString())
    else:
        path.write_text(text_format.MessageToString(tensor), encoding="utf-8")
    document = build_reference_vectors(
        _save(_mlp(), tmp_path),
        VectorOptions(model_name="mlp", count=0, max_faults=0, real=path),
    ).document
    real = [v for v in document["vectors"] if v["id"].startswith("REAL-")]
    # The second sample is outside the range [-1..1].
    assert [v["id"] for v in real] == ["REAL-001"]
    assert real[0]["inputs"]["features"]["decimal"] == ["0.25", "0.5", "0.75"]
    assert document["generator"]["real"]["file"] == f"real{suffix}"
    assert (
        document["generator"]["real"]["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )


def test_real_inputs_from_test_data_sets(tmp_path: Path) -> None:
    data = tmp_path / "data"
    for number, value in ((10, 0.5), (2, 0.25)):
        data_set = data / f"test_data_set_{number}"
        data_set.mkdir(parents=True)
        tensor = numpy_helper.from_array(np.full((1, 3), value, np.float32), "features")
        (data_set / "input_0.pb").write_bytes(tensor.SerializeToString())
    (data / "test_data_set_2" / "output_0.pb").write_bytes(b"ignored")
    document = build_reference_vectors(
        _save(_mlp(), tmp_path),
        VectorOptions(model_name="mlp", count=0, max_faults=0, real=data),
    ).document
    real = [v for v in document["vectors"] if v["id"].startswith("REAL-")]
    # The sets in the order of their numbers: 2 before 10.
    assert [v["inputs"]["features"]["decimal"][0] for v in real] == ["0.25", "0.5"]
    assert real[1]["selected_for"] == "real: sample 2 of 2 in data"


def test_real_inputs_from_one_test_data_set(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    tensor = numpy_helper.from_array(np.full((3,), 0.5, np.float32), "x")
    (data / "input_0.pbtxt").write_text(
        text_format.MessageToString(tensor), encoding="utf-8"
    )
    document = build_reference_vectors(
        _save(_mlp(), tmp_path),
        VectorOptions(model_name="mlp", count=0, max_faults=0, real=data),
    ).document
    assert document["vectors"][-1]["selected_for"] == "real: sample 1 of 1 in data"


@pytest.mark.parametrize(
    ("write", "message"),
    [
        (
            lambda d: (d / "x.txt").write_text("", encoding="utf-8"),
            "have no input_\\*.pb or input_\\*.pbtxt",
        ),
        (
            lambda d: (d / "input_0.pbtxt").write_text("dims: x", encoding="utf-8"),
            "Cannot read the real inputs .* as an ONNX tensor",
        ),
        (
            lambda d: (d / "input_0.pbtxt").write_text(
                "dims: 3 data_type: 99", encoding="utf-8"
            ),
            "Cannot read the real inputs .* as an ONNX tensor",
        ),
        (
            lambda d: (d / "input_0.pbtxt").write_text(
                "dims: 3 data_type: 1 data_location: EXTERNAL "
                'external_data { key: "location" value: "values.bin" }',
                encoding="utf-8",
            ),
            "the values are in an external file",
        ),
        (
            lambda d: (d / "input_0.pb").write_bytes(
                numpy_helper.from_array(
                    np.zeros((2, 3), np.float32), "features"
                ).SerializeToString()
            ),
            r"has the shape \(2, 3\), not \(1, 3\) or \(3,\)",
        ),
    ],
)
def test_real_test_data_errors(tmp_path: Path, write, message: str) -> None:
    data = tmp_path / "data"
    data.mkdir()
    write(data)
    with pytest.raises(ReferenceVectorError, match=message):
        build_reference_vectors(
            _save(_mlp(), tmp_path),
            VectorOptions(model_name="mlp", count=0, real=data),
        )


def test_cli_real_inputs(tmp_path: Path) -> None:
    _save(_mlp(), tmp_path)
    _real_file(tmp_path, np.zeros((3, 1, 3), np.float32) + 0.5)
    exit_code = cli.main(
        [
            "vectors",
            "-B",
            str(tmp_path),
            "mlp.onnx",
            "--model-name",
            "mlp",
            "--count",
            "2",
            "--max-faults",
            "0",
            "--real",
            "real.npz",
            "--real-count",
            "2",
            "--real-per-class",
            "0",
        ]
    )
    assert exit_code == 0
    document = json.loads((tmp_path / "mlp_vectors.json").read_text("utf-8"))
    assert document["generator"]["real"]["count"] == 2
    assert document["generator"]["real"]["per_class"] == 0
    real = [v["id"] for v in document["vectors"] if v["id"].startswith("REAL-")]
    assert len(real) == 2


@pytest.mark.parametrize(
    ("value", "hex_text", "decimal"),
    [
        (0.0, "0x0p+0", "0"),
        (-0.0, "-0x0p+0", "-0"),
        (1.0, "0x1p+0", "1"),
        (-2.5, "-0x1.4p+1", "-2.5"),
        (0.1, "0x1.99999ap-4", "0.100000001"),
        (1e-45, "0x1p-149", "1.40129846e-45"),
        (float("inf"), "inf", "inf"),
        (float("-inf"), "-inf", "-inf"),
        (float("nan"), "nan", "nan"),
    ],
)
def test_value_formats(value: float, hex_text: str, decimal: str) -> None:
    assert float32_hex(value) == hex_text
    assert float32_decimal(value) == decimal


def _verify(model_path: Path, vector_path: Path, *extra: str) -> cli.CliResult:
    return cli.run_cli_command(
        ["verify", str(model_path), "--vectors", str(vector_path), *extra]
    )


def _write_vectors(model_path: Path, count: int = 4) -> Path:
    vector_path = model_path.with_name("mlp_vectors.json")
    vectors = build_reference_vectors(
        model_path, VectorOptions(model_name="mlp", count=count, max_faults=0)
    )
    vector_path.write_text(vectors.to_json(), encoding="utf-8")
    return vector_path


def test_verify_vectors_passes_for_the_generated_c(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    result = _verify(model_path, _write_vectors(model_path))
    assert result.exit_code == 0, result.result
    assert result.result.startswith("OK (vectors: 11, tolerance 1e-5")
    assert result.verification_mode == "Data/Data"


def test_verify_vectors_fails_for_a_wrong_expected_value(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    vector_path = _write_vectors(model_path)
    document = json.loads(vector_path.read_text("utf-8"))
    values = document["vectors"][3]["outputs"]["probabilities"]
    wrong = np.float32(_float32(values["hex"][0]) + np.float32(1e-3))
    values["hex"][0] = float32_hex(wrong)
    values["decimal"][0] = float32_decimal(wrong)
    vector_path.write_text(json.dumps(document), encoding="utf-8")
    result = _verify(model_path, vector_path)
    assert result.exit_code == 1
    assert "1 of 22 values outside the tolerance 1e-5" in result.result
    assert "EDGE-004 probabilities[0]" in result.result


def test_verify_vectors_rejects_a_file_of_another_model(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    vector_path = _write_vectors(model_path)
    other = _mlp(tolerance="1e-4")
    onnx.save_model(other, model_path)
    result = _verify(model_path, vector_path)
    assert result.exit_code == 1
    assert "belongs to another model" in result.result


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda document: document.update(format="other"), "format is 'other'"),
        (
            lambda document: document.update(format_version=2),
            "format_version 2 is not supported",
        ),
        (
            lambda document: document["vectors"][0]["inputs"]["features"][
                "decimal"
            ].__setitem__(0, "1"),
            "hex and decimal values of features differ",
        ),
        (
            lambda document: document["tolerance"].update(abs="-1"),
            "tolerance '-1' is no finite number >= 0",
        ),
    ],
)
def test_verify_vectors_rejects_a_malformed_file(
    tmp_path: Path, change, message: str
) -> None:
    model_path = _save(_mlp(), tmp_path)
    vector_path = _write_vectors(model_path)
    document = json.loads(vector_path.read_text("utf-8"))
    change(document)
    vector_path.write_text(json.dumps(document), encoding="utf-8")
    result = _verify(model_path, vector_path)
    assert result.exit_code == 1
    assert message in result.result


def test_verify_vectors_conflicts_with_test_data(tmp_path: Path) -> None:
    model_path = _save(_mlp(), tmp_path)
    result = _verify(
        model_path, _write_vectors(model_path), "--test-data-dir", str(tmp_path)
    )
    assert result.exit_code == 1
    assert "--vectors cannot be combined with --test-data-dir" in result.result


# -- several graph inputs -------------------------------------------------------


def _two_inputs(*, gain_meta: bool = True) -> onnx.ModelProto:
    """A classifier over two inputs: features [1, 3] with classes and gain
    [1, 2] in [0.5..2.0]."""
    rng = np.random.default_rng(1)

    def weight(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
        return numpy_helper.from_array(
            rng.standard_normal(shape).astype(np.float32), name
        )

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Gemm", ["features", "w1", "b1"], ["h"], transB=1),
                helper.make_node("MatMul", ["gain", "w3"], ["g"]),
                helper.make_node("Add", ["h", "g"], ["s"]),
                helper.make_node("Relu", ["s"], ["r"]),
                helper.make_node("Gemm", ["r", "w2", "b2"], ["logits"], transB=1),
                helper.make_node("Softmax", ["logits"], ["probabilities"]),
            ],
            "two_inputs",
            [
                helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3]),
                helper.make_tensor_value_info("gain", TensorProto.FLOAT, [1, 2]),
            ],
            [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 2])],
            [
                weight("w1", (4, 3)),
                weight("b1", (4,)),
                weight("w3", (2, 4)),
                weight("w2", (2, 4)),
                weight("b2", (2,)),
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
        ir_version=10,
    )
    _meta(
        model,
        id_prefix="TWO",
        reference_tolerance_abs="1e-5",
        class_labels="0=rest, 1=motion",
    )
    _meta(
        model.graph.input[0],
        range="[-4.0..4.0]",
        classes="[-4.0..-0.1], [0.0..4.0]",
    )
    if gain_meta:
        _meta(model.graph.input[1], range="[0.5..2.0]")
    return model


def _input_values(vector: dict, shapes: dict[str, list[int]]) -> dict[str, np.ndarray]:
    return {
        name: _array(vector["inputs"][name], shape) for name, shape in shapes.items()
    }


def test_several_inputs(tmp_path: Path) -> None:
    model = _two_inputs()
    document = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="two", count=8)
    ).document
    params = [
        (p["name"], p["direction"], p.get("range")) for p in document["parameters"]
    ]
    assert params[:2] == [
        ("features", "in", "[-4.0..4.0]"),
        ("gain", "in", "[0.5..2.0]"),
    ]
    shapes = {"features": [1, 3], "gain": [1, 2]}
    reference = ReferenceEvaluator(model)
    for vector in document["vectors"]:
        inputs = _input_values(vector, shapes)
        assert np.all(inputs["gain"] >= 0.5) and np.all(inputs["gain"] <= 2.0)
        (expected,) = reference.run(None, inputs)
        np.testing.assert_array_equal(
            _array(vector["outputs"]["probabilities"], [1, 2]), expected
        )
    edges = build_reference_vectors(
        _save(model, tmp_path),
        VectorOptions(model_name="two", count=0, max_faults=0),
    ).document["vectors"]
    reasons = {vector["id"]: vector["selected_for"] for vector in edges}
    assert reasons["EDGE-001"] == (
        "edge: every element of features 0, every element of gain at the "
        "midpoint of [0.5..2.0]"
    )
    assert reasons["EDGE-002"] == (
        "edge: every element of features at the lower bound of the range "
        "[-4.0..4.0], every element of gain at the lower bound of the range "
        "[0.5..2.0]"
    )
    class_edge = next(
        v for v in edges if "bound of class [-4.0..-0.1]" in v["selected_for"]
    )
    assert class_edge["selected_for"].endswith("the other inputs as in EDGE-001")
    assert _input_values(class_edge, shapes)["gain"].tolist() == [[1.25, 1.25]]


def test_range_option_for_inputs_without_a_range(tmp_path: Path) -> None:
    document = build_reference_vectors(
        _save(_two_inputs(gain_meta=False), tmp_path),
        VectorOptions(model_name="two", count=2, max_faults=0, value_range="[0..1]"),
    ).document
    assert [p["range"] for p in document["parameters"][:2]] == [
        "[-4.0..4.0]",
        "[0..1]",
    ]
    with pytest.raises(ReferenceVectorError, match="every graph input states"):
        build_reference_vectors(
            _save(_two_inputs(), tmp_path),
            VectorOptions(model_name="two", value_range="[0..1]"),
        )


def test_real_inputs_for_several_inputs(tmp_path: Path) -> None:
    features = np.full((3, 1, 3), 0.5, np.float32)
    gain = np.array([[1.0, 1.0], [3.0, 1.0], [0.5, 2.0]], np.float32)
    path = tmp_path / "real.npz"
    np.savez(path, features=features, gain=gain)
    document = build_reference_vectors(
        _save(_two_inputs(), tmp_path),
        VectorOptions(model_name="two", count=0, max_faults=0, real=path),
    ).document
    real = [v for v in document["vectors"] if v["id"].startswith("REAL-")]
    # Sample 2 has a gain outside [0.5..2.0].
    assert [v["id"] for v in real] == ["REAL-001", "REAL-003"]
    assert real[1]["inputs"]["gain"]["decimal"] == ["0.5", "2"]

    data = tmp_path / "data"
    for number in range(2):
        data_set = data / f"test_data_set_{number}"
        data_set.mkdir(parents=True)
        for index, array in enumerate((features[number], gain[number])):
            tensor = numpy_helper.from_array(array)
            (data_set / f"input_{index}.pb").write_bytes(tensor.SerializeToString())
    document = build_reference_vectors(
        _save(_two_inputs(), tmp_path),
        VectorOptions(model_name="two", count=0, max_faults=0, real=data),
    ).document
    assert [v["id"] for v in document["vectors"] if v["id"].startswith("REAL-")] == [
        "REAL-001"
    ]


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({"features": np.zeros((2, 3))}, "have no array 'gain'"),
        (
            {"features": np.zeros((2, 3)), "gain": np.ones((3, 2))},
            r"different numbers of samples per graph input \(features: 2, gain: 3\)",
        ),
    ],
)
def test_real_input_errors_for_several_inputs(
    tmp_path: Path, arrays: dict[str, np.ndarray], message: str
) -> None:
    path = tmp_path / "real.npz"
    np.savez(path, **arrays)
    with pytest.raises(ReferenceVectorError, match=message):
        build_reference_vectors(
            _save(_two_inputs(), tmp_path),
            VectorOptions(model_name="two", count=0, real=path),
        )


def test_verify_vectors_with_several_inputs(tmp_path: Path) -> None:
    model_path = _save(_two_inputs(), tmp_path)
    vector_path = tmp_path / "two_vectors.json"
    vectors = build_reference_vectors(
        model_path, VectorOptions(model_name="model", count=4)
    )
    vector_path.write_text(vectors.to_json(), encoding="utf-8")
    result = _verify(model_path, vector_path)
    assert result.exit_code == 0, result.result
    assert result.result.startswith("OK (vectors: ")


# -- integer and quantized inputs -------------------------------------------------


def _quantized(*, input_type: int = TensorProto.UINT8) -> onnx.ModelProto:
    """An integer input `q` [1, 4], dequantized, and a float input `x` [1, 4]
    that only a QuantizeLinear reads (scale 0.05, zero point 3, int8); the
    outputs are float scores and their ArgMax (int64)."""
    rng = np.random.default_rng(2)
    integer_zero = np.array(128 if input_type == TensorProto.UINT8 else 0)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("DequantizeLinear", ["q", "qs", "qz"], ["dq"]),
                helper.make_node("QuantizeLinear", ["x", "xs", "xz"], ["xq"]),
                helper.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["dx"]),
                helper.make_node("Add", ["dq", "dx"], ["s"]),
                helper.make_node("Relu", ["s"], ["r"]),
                helper.make_node("MatMul", ["r", "w"], ["scores"]),
                helper.make_node("ArgMax", ["scores"], ["label"], axis=1),
            ],
            "quantized",
            [
                helper.make_tensor_value_info("q", input_type, [1, 4]),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            ],
            [
                helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3]),
                helper.make_tensor_value_info("label", TensorProto.INT64, [1, 1]),
            ],
            [
                numpy_helper.from_array(np.array(0.1, np.float32), "qs"),
                numpy_helper.from_array(
                    integer_zero.astype(helper.tensor_dtype_to_np_dtype(input_type)),
                    "qz",
                ),
                numpy_helper.from_array(np.array(0.05, np.float32), "xs"),
                numpy_helper.from_array(np.array(3, np.int8), "xz"),
                numpy_helper.from_array(
                    rng.standard_normal((4, 3)).astype(np.float32), "w"
                ),
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 19)],
        ir_version=10,
    )
    _meta(model, id_prefix="Q", reference_tolerance_abs="1e-5")
    return model


def test_integer_and_quantized_inputs(tmp_path: Path) -> None:
    model = _quantized()
    document = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="q", count=6)
    ).document
    params = {p["name"]: p for p in document["parameters"]}
    assert (params["q"]["dtype"], params["q"]["range"]) == ("uint8", "[0..255]")
    assert params["q"]["range_source"] == "type"
    # 0.05 * (-128 - 3) to 0.05 * (127 - 3), the float32 nearest to them.
    assert (params["x"]["range"], params["x"]["range_source"]) == (
        "[-6.55..6.2000003]",
        "quantization",
    )
    assert params["label"]["dtype"] == "int64"
    reference = ReferenceEvaluator(model)
    for vector in document["vectors"]:
        values = vector["inputs"]["q"]
        assert set(values) == {"decimal"}
        q = np.array([int(text) for text in values["decimal"]], np.uint8)
        x = _array(vector["inputs"]["x"], [1, 4])
        wide = x.astype(np.float64)
        assert np.all(wide >= -6.55) and np.all(wide <= 6.2000003)
        scores, label = reference.run(None, {"q": q.reshape(1, 4), "x": x})
        np.testing.assert_array_equal(
            _array(vector["outputs"]["scores"], [1, 3]), scores
        )
        assert vector["outputs"]["label"] == {"decimal": [str(int(label[0, 0]))]}
    edges = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="q", count=0, max_faults=0)
    ).document["vectors"]
    # q at 0 (also its lower bound) and at 255; x at 0 and at the float32
    # nearest to -6.55 and 6.2000003 inside the range.
    assert [
        (v["inputs"]["q"]["decimal"][0], v["inputs"]["x"]["decimal"][0]) for v in edges
    ] == [("0", "0"), ("0", "-6.54999971"), ("255", "6.20000029")]


def test_integer_class_edges_round_inward(tmp_path: Path) -> None:
    model = _quantized(input_type=TensorProto.INT8)
    _meta(model.graph.input[0], range="[-100..100]", classes="[-100..-0.5], [0.5..100]")
    _meta(model.graph.input[1], range="[-1.0..1.0]")
    edges = build_reference_vectors(
        _save(model, tmp_path), VectorOptions(model_name="q", count=0, max_faults=0)
    ).document["vectors"]
    firsts = {
        v["selected_for"].split(" of q ")[-1].split(",")[0]: v["inputs"]["q"][
            "decimal"
        ][0]
        for v in edges
        if "class" in v["selected_for"]
    }
    assert firsts == {
        "at the lower bound of class [-100..-0.5]": "-100",
        "at the upper bound of class [-100..-0.5]": "-1",
        "at the lower bound of class [0.5..100]": "1",
        "at the upper bound of class [0.5..100]": "100",
    }


@pytest.mark.parametrize(
    ("input_type", "meta", "message"),
    [
        (TensorProto.INT32, {}, "has no com.emmtrix.spec.range"),
        (TensorProto.INT8, {"range": "[-200..0]"}, "exceeds its type int8"),
        (
            TensorProto.INT8,
            {"range": "[-10..10]", "classes": "[0.2..0.8], [1..10]"},
            r"\[0.2..0.8\] of graph input 'q' holds no integer",
        ),
    ],
)
def test_integer_input_errors(
    tmp_path: Path, input_type: int, meta: dict[str, str], message: str
) -> None:
    model = _quantized(input_type=input_type)
    _meta(model.graph.input[0], **meta)
    with pytest.raises(ReferenceVectorError, match=message):
        build_reference_vectors(
            _save(model, tmp_path), VectorOptions(model_name="q", count=0)
        )


def test_real_integer_inputs(tmp_path: Path) -> None:
    path = tmp_path / "real.npz"
    np.savez(
        path,
        q=np.array([[1, 2, 3, 4], [300, 0, 0, 0], [5, 6, 7, 8]], np.int32),
        x=np.zeros((3, 4), np.float32),
    )
    document = build_reference_vectors(
        _save(_quantized(), tmp_path),
        VectorOptions(model_name="q", count=0, max_faults=0, real=path),
    ).document
    real = [v for v in document["vectors"] if v["id"].startswith("REAL-")]
    # 300 does not fit uint8 [0..255].
    assert [v["id"] for v in real] == ["REAL-001", "REAL-003"]
    assert real[1]["inputs"]["q"] == {"decimal": ["5", "6", "7", "8"]}
    np.savez(path, q=np.full((1, 4), 1.5), x=np.zeros((1, 4), np.float32))
    with pytest.raises(ReferenceVectorError, match="values with a fraction for 'q'"):
        build_reference_vectors(
            _save(_quantized(), tmp_path),
            VectorOptions(model_name="q", count=0, real=path),
        )


def test_verify_vectors_with_integer_values(tmp_path: Path) -> None:
    model_path = _save(_quantized(), tmp_path)
    vector_path = tmp_path / "q_vectors.json"
    vectors = build_reference_vectors(
        model_path, VectorOptions(model_name="model", count=4)
    )
    vector_path.write_text(vectors.to_json(), encoding="utf-8")
    result = _verify(model_path, vector_path)
    assert result.exit_code == 0, result.result
    document = json.loads(vector_path.read_text("utf-8"))
    label = document["vectors"][0]["outputs"]["label"]["decimal"]
    label[0] = str(int(label[0]) + 1)
    vector_path.write_text(json.dumps(document), encoding="utf-8")
    result = _verify(model_path, vector_path)
    assert result.exit_code == 1
    vector_id = document["vectors"][0]["id"]
    assert f"{vector_id} label[0]: expected {label[0]}, got " in result.result


# -- dynamic dimensions ---------------------------------------------------------------


def _dynamic_mlp(model: onnx.ModelProto | None = None) -> onnx.ModelProto:
    model = _mlp() if model is None else model
    for value in (model.graph.input[0], model.graph.output[0]):
        value.type.tensor_type.shape.dim[0].dim_param = "N"
    return model


def test_input_dim_pins_a_dynamic_input(tmp_path: Path) -> None:
    options = VectorOptions(model_name="mlp", count=6)
    static = build_reference_vectors(_save(_mlp(), tmp_path), options).document
    pinned = build_reference_vectors(
        _save(_dynamic_mlp(), tmp_path), replace(options, input_dims=("N=1",))
    ).document
    assert pinned["generator"]["input_dim"] == ["N=1"]
    assert static["generator"]["input_dim"] == []
    assert pinned["parameters"] == static["parameters"]
    assert pinned["vectors"] == static["vectors"]


def test_input_dim_keeps_a_classifier(tmp_path: Path) -> None:
    document = build_reference_vectors(
        _save(_dynamic_mlp(_classifier()), tmp_path),
        VectorOptions(model_name="mlp", count=6, input_dims=("N=1",)),
    ).document
    assert document["selection"]["classifier"]["classes"] == 3
    assert all(vector["classification"] for vector in document["vectors"])


@pytest.mark.parametrize(
    ("input_dims", "message"),
    [
        ((), "has a dynamic or unknown dimension. Hint: pin it with --input-dim"),
        (("N<=4",), "has a dynamic or unknown dimension"),
        (("N",), "Invalid --input-dim 'N'"),
        (("M=1",), "--input-dim M=1: no dynamic input dimension uses the parameter"),
    ],
)
def test_input_dim_errors(
    tmp_path: Path, input_dims: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ReferenceVectorError, match=re.escape(message)):
        build_reference_vectors(
            _save(_dynamic_mlp(), tmp_path),
            VectorOptions(model_name="mlp", input_dims=input_dims),
        )


def test_verify_vectors_with_input_dim(tmp_path: Path) -> None:
    model_path = _save(_dynamic_mlp(), tmp_path)
    vector_path = tmp_path / "mlp_vectors.json"
    vectors = build_reference_vectors(
        model_path,
        VectorOptions(model_name="model", count=4, max_faults=0, input_dims=("N=1",)),
    )
    vector_path.write_text(vectors.to_json(), encoding="utf-8")
    result = _verify(model_path, vector_path, "--input-dim", "N=1")
    assert result.exit_code == 0, result.result
    result = _verify(model_path, vector_path)
    assert result.exit_code == 1
    assert "has the shape ('N', 3). Hint: pass the --input-dim options" in (
        result.result
    )
