"""Constants that only the lowering reads are not emitted."""

from __future__ import annotations

import re
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions


def _unsqueeze_add_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [
            helper.make_node("Unsqueeze", ["x", "unsqueeze_axes"], ["u"]),
            helper.make_node("Add", ["u", "bias"], ["out"]),
        ],
        "unsqueeze_add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])],
        initializer=[
            helper.make_tensor("unsqueeze_axes", TensorProto.INT64, [1], [0]),
            helper.make_tensor("bias", TensorProto.FLOAT, [1, 3], [1.0, 2.0, 3.0]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_constant_read_by_the_lowering_is_not_emitted(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_unsqueeze_add_model())
    assert re.search(r"weight\d+_unsqueeze_axes", generated) is None
    assert "weight1_bias" in generated
    verify_for_dims(_unsqueeze_add_model(), tmp_path, [{}])
