"""Variadic and logical ops combine their inputs in a local, not in the output."""

from __future__ import annotations

import re
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions


def _model(op_type: str, input_count: int, elem_type: int) -> onnx.ModelProto:
    names = [f"x{index}" for index in range(input_count)]
    graph = helper.make_graph(
        [helper.make_node(op_type, names, ["y"])],
        op_type.lower(),
        [helper.make_tensor_value_info(name, elem_type, [2, 3]) for name in names],
        [helper.make_tensor_value_info("y", elem_type, [2, 3])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )


@pytest.mark.parametrize(
    ("op_type", "input_count", "elem_type"),
    [
        ("Sum", 3, TensorProto.FLOAT),
        ("Mean", 3, TensorProto.FLOAT),
        ("Max", 2, TensorProto.INT64),
        ("Min", 1, TensorProto.FLOAT),
        ("And", 2, TensorProto.BOOL),
        ("BitwiseXor", 2, TensorProto.INT32),
    ],
)
def test_the_output_is_only_written(
    op_type: str, input_count: int, elem_type: int
) -> None:
    source = Compiler(CompilerOptions(model_name="model")).compile(
        _model(op_type, input_count, elem_type)
    )
    start = source.index(f"void node0_{op_type.lower()}(")
    body = source[source.index("{", start) : source.index("\n}\n", start)]
    accesses = re.findall(r"output\[i0\]\[i1\]\s*(=(?!=))?", body)
    assert accesses == ["="], body


@pytest.mark.parametrize(
    ("op_type", "elem_type"),
    [("Mean", TensorProto.FLOAT16), ("Max", TensorProto.FLOAT)],
)
def test_three_inputs_match_onnxruntime(
    tmp_path: Path, op_type: str, elem_type: int
) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_model(op_type, 3, elem_type), model_path)
    result = cli.run_cli_command(
        ["verify", str(model_path), "--temp-dir-root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result
