from __future__ import annotations

import onnx
import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen.verification_runtime import (
    RuntimeChoice,
    non_onnx_domains,
    select_runtime,
)


def _model(
    nodes: list[onnx.NodeProto],
    *,
    functions: list[onnx.FunctionProto] | None = None,
    extra_opsets: list[tuple[str, int]] | None = None,
) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
    opsets = [helper.make_operatorsetid("", 18)]
    opsets += [helper.make_operatorsetid(d, v) for d, v in extra_opsets or []]
    return helper.make_model(
        helper.make_graph(nodes, "g", [x], [y]),
        opset_imports=opsets,
        functions=functions or [],
    )


def _relu() -> onnx.NodeProto:
    return helper.make_node("Relu", ["x"], ["y"])


def _contrib_gelu() -> onnx.NodeProto:
    return helper.make_node("Gelu", ["x"], ["y"], domain="com.microsoft")


def test_onnx_domains_only() -> None:
    model = _model([_relu()], extra_opsets=[("ai.onnx.ml", 3)])
    assert non_onnx_domains(model) == ()


def test_imported_but_unused_domain_does_not_count() -> None:
    model = _model([_relu()], extra_opsets=[("com.microsoft", 1)])
    assert non_onnx_domains(model) == ()


def test_contrib_operator_in_subgraph_counts() -> None:
    then_out = helper.make_tensor_value_info("t", TensorProto.FLOAT, [2])
    then_graph = helper.make_graph(
        [helper.make_node("Gelu", ["x"], ["t"], domain="com.microsoft")],
        "then",
        [],
        [then_out],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["e"])],
        "else",
        [],
        [helper.make_tensor_value_info("e", TensorProto.FLOAT, [2])],
    )
    node = helper.make_node(
        "If", ["cond"], ["y"], then_branch=then_graph, else_branch=else_graph
    )
    assert non_onnx_domains(_model([node])) == ("com.microsoft",)


def test_local_function_counts_by_its_body() -> None:
    body = [helper.make_node("Relu", ["a"], ["b"])]
    function = helper.make_function(
        "local", "MyRelu", ["a"], ["b"], body, [helper.make_operatorsetid("", 18)]
    )
    call = helper.make_node("MyRelu", ["x"], ["y"], domain="local")
    model = _model([call], functions=[function], extra_opsets=[("local", 1)])
    assert non_onnx_domains(model) == ()


def test_local_function_with_contrib_body_counts() -> None:
    body = [helper.make_node("Gelu", ["a"], ["b"], domain="com.microsoft")]
    function = helper.make_function(
        "local",
        "MyGelu",
        ["a"],
        ["b"],
        body,
        [helper.make_operatorsetid("com.microsoft", 1)],
    )
    call = helper.make_node("MyGelu", ["x"], ["y"], domain="local")
    model = _model([call], functions=[function], extra_opsets=[("local", 1)])
    assert non_onnx_domains(model) == ("com.microsoft",)


@pytest.mark.parametrize(
    ("requested", "node", "expected"),
    [
        ("auto", _relu(), "onnx-reference"),
        ("auto", _contrib_gelu(), "onnxruntime"),
        ("onnx-reference", _relu(), "onnx-reference"),
        ("onnx-reference", _contrib_gelu(), "onnxruntime"),
        ("onnxruntime", _relu(), "onnxruntime"),
        ("onnxruntime", _contrib_gelu(), "onnxruntime"),
    ],
)
def test_select_runtime(requested: str, node: onnx.NodeProto, expected: str) -> None:
    choice = select_runtime(requested, _model([node]))
    assert choice.runtime == expected


@pytest.mark.parametrize(
    ("requested", "node", "fallback"),
    [
        ("auto", _relu(), "onnxruntime"),
        ("auto", _contrib_gelu(), None),
        ("onnx-reference", _relu(), None),
        ("onnxruntime", _relu(), None),
    ],
)
def test_only_auto_falls_back(
    requested: str, node: onnx.NodeProto, fallback: str | None
) -> None:
    assert select_runtime(requested, _model([node])).fallback == fallback


def test_select_runtime_notes() -> None:
    assert select_runtime("onnxruntime", _model([_relu()])) == RuntimeChoice(
        "onnxruntime"
    )
    assert select_runtime("onnx-reference", _model([_relu()])) == RuntimeChoice(
        "onnx-reference"
    )
    auto_note = select_runtime("auto", _model([_contrib_gelu()])).note
    assert auto_note is not None and "com.microsoft" in auto_note
    assert select_runtime("auto", _model([_relu()])).note is not None


def test_select_runtime_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown runtime"):
        select_runtime("tvm", _model([_relu()]))
