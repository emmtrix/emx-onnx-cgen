"""Nodes with the same code share one node function (Granite's 28 Mamba layers)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen import cli
from emx_onnx_cgen.codegen.c_emitter import _share_node_functions
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from golden_utils import assert_golden, describe

_GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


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
    # single-write: with multi-write, the Mul and Relu that update their
    # input in place are a variant of their own.
    generated = Compiler(CompilerOptions(tensor_views="single-write")).compile(
        _repeated_layers_model()
    )

    definitions = re.findall(r"^EMX_NODE_FN void (\w+)\(", generated, re.MULTILINE)
    # Mul, Relu and Sigmoid: one function each for the seven nodes.
    assert len(definitions) == 3
    mul, relu = definitions[0], definitions[1]
    assert generated.count(f"    {mul}(") == 3
    assert generated.count(f"    {relu}(") == 3
    # The shared function describes the kernel, each call names its node.
    assert (
        " * Shared by nodes 0, 2, 4\n * Named after node 0, the first of them\n"
        " * OpType: Mul\n"
    ) in generated
    assert f"    /* Node 2: Mul (act0, w1 -> scaled1) */\n    {mul}(" in generated
    assert "/* Node 6:" not in generated
    verify_for_dims(_repeated_layers_model(), tmp_path, [{}])


def test_share_node_functions_ignores_comment_and_own_name() -> None:
    def function(index: int, name: str, body: str) -> str:
        return f"/*\n * Node {index}:\n */\nvoid {name}(float x[1]) {{\n{body}\n}}"

    rendered = [
        function(0, "node0_relu", "    node0_relu_helper(x);"),
        function(1, "node1_relu", "    node1_relu_helper(x);"),
        function(2, "node2_neg", "    x[0] = -x[0];"),
    ]
    groups, call_names = _share_node_functions(
        rendered, ["node0_relu", "node1_relu", "node2_neg"]
    )

    assert groups == [[0, 1], [2]]
    assert call_names == ("node0_relu", "node0_relu", "node2_neg")


def test_shared_node_functions_golden(golden_description: str) -> None:
    """Three identical Relu(x * w_i) layers and one Sigmoid: the identical nodes share one
    function.
    """
    generated = Compiler().compile(
        describe(_repeated_layers_model(), golden_description)
    )
    assert_golden(generated, _GOLDEN_DIR / "shared_node_functions_model.c")


def test_no_share_node_functions_emits_one_function_per_node(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save(_repeated_layers_model(), model_path)
    output_path = tmp_path / "model.c"
    result = cli.run_cli_command(
        ["compile", str(model_path), str(output_path), "--share-node-functions", "off"]
    )
    assert result.exit_code == 0, result.result
    generated = result.generated
    assert generated is not None
    definitions = re.findall(r"^EMX_NODE_FN void (\w+)\(", generated, re.MULTILINE)
    assert len(definitions) == 7
    assert "Shared by nodes" not in generated
    assert "/* Node 2:" not in generated
    assert "share_node_functions: off" in generated
