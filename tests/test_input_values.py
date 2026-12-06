"""--input-value: pinning a graph input to a constant."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.input_values import apply_input_values, parse_input_values


def _keep_last_model() -> onnx.ModelProto:
    """y = x[:, -keep:] * 2 with keep a scalar input, as num_logits_to_keep."""

    zero = numpy_helper.from_array(np.array([0], dtype=np.int64), "zero")
    end = numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "end")
    one = numpy_helper.from_array(np.array([1], dtype=np.int64), "axis")
    two = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two")
    nodes = [
        helper.make_node("Neg", ["keep"], ["neg"]),
        helper.make_node("Unsqueeze", ["neg", "zero"], ["start"]),
        helper.make_node("Slice", ["x", "start", "end", "axis"], ["last"]),
        helper.make_node("Mul", ["last", "two"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "keep_last",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 6]),
            helper.make_tensor_value_info("keep", TensorProto.INT64, []),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, "keep"])],
        [zero, end, one, two],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def test_parse_input_values() -> None:
    assert parse_input_values(["keep=1", "w=[1, 2.5]"]) == {
        "keep": [1.0],
        "w": [1.0, 2.5],
    }
    for bad in ("keep", "keep=", "keep=x", "keep=[]"):
        with pytest.raises(ValueError):
            parse_input_values([bad])
    with pytest.raises(ValueError, match="more than once"):
        parse_input_values(["keep=1", "keep=2"])


def test_apply_pins_the_input_and_the_dims_named_after_it() -> None:
    model = _keep_last_model()
    apply_input_values(model, {"keep": [3]})
    (init,) = [i for i in model.graph.initializer if i.name == "keep"]
    assert numpy_helper.to_array(init).tolist() == 3
    output_dims = [
        d.dim_value if d.HasField("dim_value") else d.dim_param
        for d in model.graph.output[0].type.tensor_type.shape.dim
    ]
    assert output_dims == [2, 3]
    with pytest.raises(ValueError, match="already has a value"):
        apply_input_values(model, {"keep": [3]})
    with pytest.raises(ValueError, match="no model input"):
        apply_input_values(model, {"missing": [1]})
    with pytest.raises(ValueError, match="integer input needs integers"):
        apply_input_values(_keep_last_model(), {"keep": [1.5]})
    with pytest.raises(ValueError, match="1 values for shape"):
        apply_input_values(_keep_last_model(), {"x": [1.0]})
    named = _keep_last_model()
    named.graph.input[0].type.tensor_type.shape.dim[1].dim_param = "keep"
    with pytest.raises(ValueError, match="has a dim named 'keep'"):
        apply_input_values(named, {"keep": [2]})


def _write_inputs(directory: Path, arrays: dict[str, np.ndarray]) -> None:
    directory.mkdir(parents=True)
    for index, (name, array) in enumerate(arrays.items()):
        (directory / f"input_{index}.pb").write_bytes(
            numpy_helper.from_array(array, name).SerializeToString()
        )


def _verify(tmp_path: Path, data_dir: str, *extra: str) -> cli.CliResult:
    onnx.save(_keep_last_model(), tmp_path / "model.onnx")
    return cli.run_cli_command(
        [
            "verify",
            "--model-base-dir",
            str(tmp_path),
            "model.onnx",
            "--test-data-dir",
            data_dir,
            "--test-data-inputs-only",
            *extra,
        ]
    )


def test_verify_with_a_pinned_value_matches_onnxruntime(tmp_path: Path) -> None:
    x = np.arange(12, dtype=np.float32).reshape(2, 6)
    _write_inputs(tmp_path / "data", {"x": x, "keep": np.array(2, dtype=np.int64)})
    result = _verify(tmp_path, "data", "--input-value", "keep=2")
    assert result.exit_code == 0, result.result
    assert result.result is not None and result.result.startswith("OK")
    compiled = cli.run_cli_command(
        [
            "compile",
            str(tmp_path / "model.onnx"),
            str(tmp_path / "model.c"),
            "--input-value",
            "keep=2",
        ]
    )
    assert compiled.exit_code == 0, compiled.result
    # The pinned input is no parameter; the output has its static size.
    assert compiled.generated is not None
    assert "void model(const float x[restrict 2][6], float y[restrict 2][2])" in (
        compiled.generated
    )
    # Test data for the pinned input must hold the same value.
    mismatch = _verify(tmp_path, "data", "--input-value", "keep=3")
    assert mismatch.exit_code != 0
    assert mismatch.result is not None
    assert "constant value 3" in mismatch.result
