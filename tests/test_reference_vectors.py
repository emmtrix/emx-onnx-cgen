"""Reference vectors of the model function (``emx-onnx-cgen vectors``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import pytest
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
    *, input_meta: dict[str, str] | None = None, tolerance: str | None = "1e-5"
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
            [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 2])],
            [
                weight("w1", (4, 3)),
                weight("b1", (4,)),
                weight("w2", (2, 4)),
                weight("b2", (2,)),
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
        ["vectors", str(model_path), "--model-name", "mlp", "--count", "6"]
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
    assert document["generator"]["seed"] == 0
    assert document["selection"] is None
    ids = [vector["id"] for vector in document["vectors"]]
    assert ids == [f"EDGE-{n:03d}" for n in range(1, 8)] + [
        f"GEN-{n:03d}" for n in range(1, 7)
    ]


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
    assert first["selected_for"] == "edge: every element at the midpoint of [0.5..2.0]"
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
        model_path, VectorOptions(model_name="mlp", count=count)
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
