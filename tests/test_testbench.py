from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from shared.scalar_types import ScalarType

from emx_onnx_cgen import cli
from emx_onnx_cgen.testbench import FileTestbenchInput, decode_testbench_array


def test_decode_testbench_array_parses_hex_for_bfloat16() -> None:
    dtype = ScalarType.BF16.np_dtype
    values = ["0x1.0p+0", "-0x1.8p+1", "0x1.2p+2"]

    decoded = decode_testbench_array(values, dtype)

    assert decoded.dtype == dtype
    np.testing.assert_allclose(
        decoded.astype(np.float32),
        np.array([1.0, -3.0, 4.5], dtype=np.float32),
        rtol=0.0,
        atol=1e-3,
    )


def test_decode_testbench_array_parses_hex_for_float8() -> None:
    dtype = ScalarType.F8E5M2.np_dtype
    values = ["0x1.0p-1", "0x1.cp+1", "inf", "nan"]

    decoded = decode_testbench_array(values, dtype)

    assert decoded.dtype == dtype
    np.testing.assert_allclose(
        decoded[:2].astype(np.float32),
        np.array([0.5, 3.5], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    assert np.isinf(decoded[2].astype(np.float32))
    assert np.isnan(decoded[3].astype(np.float32))


def _large_input_model() -> onnx.ModelProto:
    """``y = x + b`` with a runtime row count: x is large, b small; ``ids``
    is a large int64 input whose rows are a derived dim (``n + 1``)."""

    graph = helper.make_graph(
        [
            helper.make_node("Add", ["x", "b"], ["y"]),
            helper.make_node("Neg", ["ids"], ["neg_ids"]),
        ],
        "large_input",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 128]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [128]),
            helper.make_tensor_value_info("ids", TensorProto.INT64, ["n + 1", 128]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 128]),
            helper.make_tensor_value_info("neg_ids", TensorProto.INT64, ["n + 1", 128]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    return model


def test_verify_reads_large_inputs_from_the_input_file(tmp_path: Path) -> None:
    # x (40 x 128) and ids (41 x 128) go to testbench_inputs.bin, b stays a
    # literal.
    onnx.save(_large_input_model(), tmp_path / "model.onnx")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    inputs = {
        "x": rng.standard_normal((40, 128)).astype(np.float32),
        "b": rng.standard_normal(128).astype(np.float32),
        "ids": rng.integers(-1000, 1000, (41, 128), dtype=np.int64),
    }
    for index, (name, array) in enumerate(inputs.items()):
        (data_dir / f"input_{index}.pb").write_bytes(
            numpy_helper.from_array(array, name).SerializeToString()
        )
    work_dir = tmp_path / "work"
    result = cli.run_cli_command(
        [
            "verify",
            "--model-base-dir",
            str(tmp_path),
            "model.onnx",
            "--test-data-dir",
            "data",
            "--test-data-inputs-only",
            "--input-dim",
            "n<=64",
            "--temp-dir",
            str(work_dir),
            "--keep-temp-dir",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None and result.result.startswith("OK")
    generated = (work_dir / "model.c").read_text()
    assert "b_testbench_data" in generated
    assert "x_testbench_data" not in generated
    digest = FileTestbenchInput(inputs["x"]).digest()
    assert f"/* x: sha256 {digest} */" in generated
    assert "ids_testbench_data" not in generated
    assert (work_dir / "testbench_inputs.bin").stat().st_size == 40 * 128 * (
        4 + 8
    ) + 128 * 8


def test_file_input_suits_only_large_plain_arrays() -> None:
    assert FileTestbenchInput.suits(np.zeros(4096, dtype=np.float32))
    assert not FileTestbenchInput.suits(np.zeros(4095, dtype=np.float32))
    assert not FileTestbenchInput.suits(np.zeros(4096, dtype=np.float16))
    assert not FileTestbenchInput.suits([0.0] * 4096)
