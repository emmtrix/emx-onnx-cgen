"""TfIdfVectorizer and TreeEnsemble sum into locals and write each output once."""

from __future__ import annotations

from typing import Any

import re
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions

_TREE_ENSEMBLE_MODEL = (
    "onnx-backend-test-data/node/test_ai_onnx_ml_tree_ensemble_set_membership/"
    "model.onnx"
)


def _tfidf_model(mode: str, weights: list[float] | None) -> onnx.ModelProto:
    attributes: dict[str, Any] = dict(
        mode=mode,
        min_gram_length=1,
        max_gram_length=2,
        max_skip_count=1,
        ngram_counts=[0, 3],
        # Two n-grams count into output 1, output 3 counts none.
        ngram_indexes=[0, 1, 2, 1, 4],
        pool_int64s=[2, 3, 5, 5, 6, 7, 8],
    )
    if weights is not None:
        attributes["weights"] = weights
    graph = helper.make_graph(
        [helper.make_node("TfIdfVectorizer", ["x"], ["y"], **attributes)],
        "tfidf",
        [helper.make_tensor_value_info("x", TensorProto.INT64, [2, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 5])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 9)], ir_version=10
    )


def _kernel(source: str, name: str) -> str:
    start = source.index(f"void {name}(")
    return source[source.index("{", start) : source.index("\n}\n", start)]


def _output_accesses(kernel: str) -> list[str]:
    """What follows each output access: "=" for a plain write."""

    return re.findall(r"\boutput(?:\[[^\]]*\])+\s*(=(?!=))?", kernel)


@pytest.mark.parametrize(
    ("mode", "weights"),
    [
        ("TF", None),
        ("IDF", None),
        ("TFIDF", [0.5, 2.0, 1.5, 3.0, 0.25]),
    ],
)
def test_tfidf_writes_every_output_once_and_matches_onnxruntime(
    tmp_path: Path, mode: str, weights: list[float] | None
) -> None:
    model = _tfidf_model(mode, weights)
    kernel = _kernel(
        Compiler(CompilerOptions(model_name="model")).compile(model),
        "node0_tfidfvectorizer",
    )
    assert _output_accesses(kernel) == ["="], kernel

    model_path = tmp_path / "model.onnx"
    onnx.save_model(model, model_path)
    result = cli.run_cli_command(
        ["verify", str(model_path), "--temp-dir-root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result


@pytest.mark.parametrize(
    ("threshold", "local_array"),
    [
        (1024, True),  # four float scores fit on the stack
        (4, False),  # one tree walk per target instead
    ],
)
def test_tree_ensemble_writes_every_output_once_and_matches_onnxruntime(
    tmp_path: Path, threshold: int, local_array: bool
) -> None:
    kernel = _kernel(
        Compiler(
            CompilerOptions(model_name="model", large_temp_threshold_bytes=threshold)
        ).compile(onnx.load(_TREE_ENSEMBLE_MODEL)),
        "node0_treeensemble",
    )
    assert ("scores[" in kernel) == local_array
    assert _output_accesses(kernel) == ["="], kernel

    result = cli.run_cli_command(
        [
            "verify",
            _TREE_ENSEMBLE_MODEL,
            "--temp-dir-root",
            str(tmp_path),
            "--large-temp-threshold",
            str(threshold),
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result


def test_tfidf_takes_the_dim_parameters_like_every_kernel() -> None:
    tfidf = helper.make_node(
        "TfIdfVectorizer",
        ["x"],
        ["y"],
        mode="TF",
        min_gram_length=1,
        max_gram_length=1,
        max_skip_count=0,
        ngram_counts=[0],
        ngram_indexes=[0, 1],
        pool_int64s=[2, 3],
    )
    graph = helper.make_graph(
        [tfidf, helper.make_node("Relu", ["z"], ["w"])],
        "tfidf_with_dim",
        [
            helper.make_tensor_value_info("x", TensorProto.INT64, [4]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT, ["N"]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, ["N"]),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10
    )
    source = Compiler(CompilerOptions(model_name="model")).compile(model)
    assert "void node0_tfidfvectorizer(int N, " in source
    assert "node0_tfidfvectorizer(N, x, y);" in source


def test_tfidf_rejects_a_negative_ngram_index() -> None:
    model = _tfidf_model("TF", None)
    attribute = next(
        a for a in model.graph.node[0].attribute if a.name == "ngram_indexes"
    )
    attribute.ints[:] = [0, 1, 2, -1, 4]
    with pytest.raises(Exception, match="ngram_indexes must be non-negative"):
        Compiler(CompilerOptions(model_name="model")).compile(model)
