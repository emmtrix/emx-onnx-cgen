"""Softmax writes every output element once and keeps long axes off the stack."""

from __future__ import annotations

from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions


def _softmax_model(axis_size: int) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Softmax", ["x"], ["y"], axis=1)],
        "softmax",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, axis_size])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, axis_size])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10
    )


def _kernel(source: str) -> str:
    start = source.index("void node0_softmax(")
    return source[start : source.index("\n}\n", start)]


@pytest.mark.parametrize(
    ("axis_size", "threshold", "local_array"),
    [
        (256, 1024, True),  # 1024 bytes: fits the threshold
        (257, 1024, False),  # 1028 bytes: computed again
        (257, 0, True),  # threshold 0 keeps everything on the stack
    ],
)
def test_softmax_keeps_exp_on_the_stack_only_below_the_threshold(
    axis_size: int, threshold: int, local_array: bool
) -> None:
    source = Compiler(
        CompilerOptions(model_name="softmax", large_temp_threshold_bytes=threshold)
    ).compile(_softmax_model(axis_size))
    kernel = _kernel(source)
    assert ("exp_values" in kernel) == local_array
    # The output is only written, never read back.
    assert "output[i0][i1] = " in kernel
    assert "output[i0][i1] /=" not in kernel


def test_softmax_over_a_long_axis_matches_onnxruntime(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_softmax_model(300), model_path)
    result = cli.run_cli_command(
        ["verify", str(model_path), "--temp-dir-root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result
