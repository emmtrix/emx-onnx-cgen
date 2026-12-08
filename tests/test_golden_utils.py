"""The golden file helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from onnx import TensorProto, helper

from golden_utils import assert_golden, describe
from emx_onnx_cgen.compiler import Compiler


def _relu_model():
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "relu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])


def test_assert_golden_rejects_a_c_file_without_description(tmp_path: Path) -> None:
    generated = Compiler().compile(_relu_model())
    with pytest.raises(AssertionError, match="has no description"):
        assert_golden(generated, tmp_path / "relu.c")


def test_describe_puts_the_description_into_the_header() -> None:
    model = _relu_model()
    generated = Compiler().compile(describe(model, "Relu of two floats.\nSecond line."))
    assert " * Description:\n *   Relu of two floats.\n *   Second line.\n" in generated
    assert model.doc_string == ""
