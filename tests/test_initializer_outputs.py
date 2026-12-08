"""Initializers that are graph outputs are written to their output parameters."""

from __future__ import annotations

from pathlib import Path

import onnx
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from golden_utils import assert_golden, describe
from emx_onnx_cgen.compiler import Compiler, CompilerOptions


def _initializer_output_model(
    *, extra_initializer: str | None = None
) -> onnx.ModelProto:
    """`y = x + c` with the initializer `c` also a graph output."""
    initializers = [helper.make_tensor("c", TensorProto.FLOAT, [3], [1.0, 2.0, 3.0])]
    if extra_initializer is not None:
        initializers.append(
            helper.make_tensor(
                extra_initializer, TensorProto.FLOAT, [3], [4.0, 5.0, 6.0]
            )
        )
    nodes = [helper.make_node("Add", ["x", "c"], ["y"])]
    outputs = [
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [3]),
        helper.make_tensor_value_info("c", TensorProto.FLOAT, [3]),
    ]
    if extra_initializer is not None:
        nodes.append(helper.make_node("Mul", ["y", extra_initializer], ["z"]))
        outputs.append(helper.make_tensor_value_info("z", TensorProto.FLOAT, [3]))
    graph = helper.make_graph(
        nodes,
        "initializer_output",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
        outputs,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_initializer_output_with_consumer(
    tmp_path: Path, golden_description: str
) -> None:
    """An initializer that is a graph output and read by Add: an Identity node writes the
    output.
    """
    model = _initializer_output_model()
    generated = Compiler(CompilerOptions()).compile(describe(model, golden_description))
    assert "node0_materialize_output_0(weight1_c__const, c);" in generated
    assert "node1_add(x, weight1_c__const, y);" in generated
    assert_golden(
        generated, Path(__file__).parent / "golden" / "initializer_output_model.c"
    )
    verify_for_dims(model, tmp_path, [{}])


def test_initializer_output_renamed_past_existing_name(tmp_path: Path) -> None:
    model = _initializer_output_model(extra_initializer="c__const")
    generated = Compiler(CompilerOptions()).compile(model)
    assert "node0_materialize_output_0(weight1_c__const_1, c);" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_initializer_output_read_by_subgraph(tmp_path: Path) -> None:
    def branch(name: str, op_type: str) -> onnx.GraphProto:
        return helper.make_graph(
            [helper.make_node(op_type, ["x", "c"], [f"{name}_out"])],
            name,
            [],
            [helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [3])],
        )

    graph = helper.make_graph(
        [
            helper.make_node(
                "If",
                ["cond"],
                ["y"],
                then_branch=branch("then", "Add"),
                else_branch=branch("else", "Mul"),
            )
        ],
        "initializer_output_in_subgraph",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [3]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [3]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT, [3]),
        ],
        initializer=[helper.make_tensor("c", TensorProto.FLOAT, [3], [1.0, 2.0, 3.0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    verify_for_dims(model, tmp_path, [{}])
