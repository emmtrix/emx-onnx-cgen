"""Reduce ops whose axes are a graph input reduce into a local per output element."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions


def _model(
    op_type: str,
    keepdims: int,
    axes_count: int,
    input_shape: list[int],
    output_shape: list[int],
) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node(op_type, ["x", "axes"], ["y"], keepdims=keepdims)],
        op_type.lower(),
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [axes_count]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )


# The output shapes leave the axes open, so the kernel reads them at runtime.
@pytest.mark.parametrize(
    ("op_type", "keepdims", "axes", "input_shape", "output_shape"),
    [
        ("ReduceSum", 0, [1], [2, 2, 4], [2, 4]),
        ("ReduceMean", 0, [0], [2, 2, 4], [2, 4]),
        ("ReduceL2", 0, [-2], [2, 2, 4], [2, 4]),
        ("ReduceMax", 1, [1], [1, 2, 4], [1, 1, 4]),
        ("ReduceProd", 1, [0, -2], [1, 2, 4], [1, 1, 4]),
    ],
)
def test_runtime_axes_match_onnxruntime(
    tmp_path: Path,
    op_type: str,
    keepdims: int,
    axes: list[int],
    input_shape: list[int],
    output_shape: list[int],
) -> None:
    model = _model(op_type, keepdims, len(axes), input_shape, output_shape)
    kernel_start = (source := Compiler(CompilerOptions()).compile(model)).index(
        f"void node0_{op_type.lower()}("
    )
    kernel = source[kernel_start : source.index("\n}\n", kernel_start)]
    assert "reduce_mask" in kernel, kernel
    assert "out_ptr" not in kernel and "] = acc;" in kernel, kernel

    onnx.save(model, tmp_path / "model.onnx")
    data_dir = tmp_path / "test_data_set_0"
    data_dir.mkdir()
    for index, (name, value) in enumerate(
        [
            (
                "x",
                np.linspace(
                    -2.0, 3.0, int(np.prod(input_shape)), dtype=np.float32
                ).reshape(input_shape),
            ),
            ("axes", np.array(axes, dtype=np.int64)),
        ]
    ):
        tensor = numpy_helper.from_array(value, name)
        (data_dir / f"input_{index}.pb").write_bytes(tensor.SerializeToString())
    result = cli.run_cli_command(
        [
            "verify",
            "--model-base-dir",
            str(tmp_path),
            "model.onnx",
            "--test-data-dir",
            "test_data_set_0",
            "--test-data-inputs-only",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None and result.result.startswith("OK"), result.result
