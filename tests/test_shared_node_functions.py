"""Nodes with the same code share one node function (Granite's 28 Mamba layers)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.codegen.c_emitter import _share_node_functions
from emx_onnx_cgen.compiler import Compiler


def _repeated_layers_model() -> onnx.ModelProto:
    """Three identical ``Relu(x * w_i)`` layers and one different ``Sigmoid``."""

    nodes = []
    initializers = []
    current = "x"
    for layer in range(3):
        weight = f"w{layer}"
        initializers.append(
            numpy_helper.from_array(
                np.full((2, 3), layer + 1.0, dtype=np.float32), weight
            )
        )
        nodes.append(helper.make_node("Mul", [current, weight], [f"scaled{layer}"]))
        nodes.append(helper.make_node("Relu", [f"scaled{layer}"], [f"act{layer}"]))
        current = f"act{layer}"
    nodes.append(helper.make_node("Sigmoid", [current], ["y"]))
    graph = helper.make_graph(
        nodes,
        "repeated_layers",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    return model


def test_identical_nodes_call_one_function(tmp_path: Path) -> None:
    generated = Compiler().compile(_repeated_layers_model())

    definitions = re.findall(r"^EMX_NODE_FN void (\w+)\(", generated, re.MULTILINE)
    # Mul, Relu and Sigmoid: one function each for the seven nodes.
    assert len(definitions) == 3
    mul, relu = definitions[0], definitions[1]
    assert generated.count(f"    {mul}(") == 3
    assert generated.count(f"    {relu}(") == 3
    assert " * Shared by node 2\n * Shared by node 4\n" in generated
    verify_for_dims(_repeated_layers_model(), tmp_path, [{}])


def test_share_node_functions_ignores_comment_and_own_name() -> None:
    def function(index: int, name: str, body: str) -> str:
        return f"/*\n * Node {index}:\n */\nvoid {name}(float x[1]) {{\n{body}\n}}"

    rendered = [
        function(0, "node0_relu", "    node0_relu_helper(x);"),
        function(1, "node1_relu", "    node1_relu_helper(x);"),
        function(2, "node2_neg", "    x[0] = -x[0];"),
    ]
    functions, call_names = _share_node_functions(
        rendered,
        ["node0_relu", "node1_relu", "node2_neg"],
        ["0 (first)", "1 (second)", "2 (third)"],
    )

    assert call_names == ("node0_relu", "node0_relu", "node2_neg")
    assert len(functions) == 2
    assert functions[0].startswith(
        "/*\n * Node 0:\n * Shared by node 1 (second)\n */\n"
    )
    assert functions[1] == rendered[2]
