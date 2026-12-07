"""--verification local: every node against ONNX Runtime on the generated inputs."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.local_verification import verify_locally
from emx_onnx_cgen.sensitive_ops import sensitivity
from emx_onnx_cgen.verification import worst_ulp_diff


def _chain_model() -> onnx.ModelProto:
    """y = (x + b) * 2, with a Shape -> Reshape the generated code folds."""

    nodes = [
        helper.make_node("Add", ["x", "b"], ["sum"], name="add"),
        helper.make_node("Shape", ["sum"], ["shape"], name="shape"),
        helper.make_node("Reshape", ["sum", "shape"], ["same"], name="reshape"),
        helper.make_node("Mul", ["same", "two"], ["y"], name="mul"),
    ]
    graph = helper.make_graph(
        nodes,
        "chain",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        initializer=[
            numpy_helper.from_array(np.full((2, 3), 0.5, np.float32), "b"),
            numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def _compare(actual: np.ndarray, reference: np.ndarray, name: str):
    diff = float(np.max(np.abs(actual.astype(np.float64) - reference)))
    return "abs", diff, diff > 1e-6


def test_a_difference_counts_only_where_it_starts() -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    wrong_sum = x + 0.5 + 0.25  # the Add kernel is off by 0.25
    actual = {"sum": wrong_sum, "same": wrong_sum, "y": wrong_sum * 2}
    result = verify_locally(_chain_model(), {"x": x}, actual, _compare)
    # Reshape and Mul compute the right thing from what they got.
    assert [(r.node_name, r.failed) for r in result.outputs] == [
        ("add", True),
        ("reshape", False),
        ("mul", False),
    ]
    # Shape is not computed by the generated code: it runs, nothing to compare.
    assert not result.skipped


def test_an_input_the_generated_code_does_not_compute_comes_from_its_producer() -> None:
    x = np.ones((2, 3), np.float32)
    # Only the model output is known; "same" comes from the local Reshape run.
    result = verify_locally(_chain_model(), {"x": x}, {"y": (x + 0.5) * 2}, _compare)
    assert [(r.node_name, r.failed) for r in result.outputs] == [("mul", False)]


def test_verify_local_passes_on_a_correct_model(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_chain_model(), model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--temp-dir-root",
            str(tmp_path),
            "--verification",
            "local",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK (local: "), result.result


def _quantize_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"], name="q")],
        "quantize",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("q", TensorProto.UINT8, [4])],
        initializer=[
            numpy_helper.from_array(np.array(0.5, np.float32), "scale"),
            numpy_helper.from_array(np.array(10, np.uint8), "zero"),
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def _compare_exact(actual: np.ndarray, reference: np.ndarray, name: str):
    diff = int(np.max(np.abs(actual.astype(np.int64) - reference.astype(np.int64))))
    return "abs", diff, diff > 0


def test_a_rounding_tie_of_a_sensitive_op_is_no_failure() -> None:
    x = np.array([0.25, 1.0, 2.0, -1.0], np.float32)  # 0.25 / 0.5 is a tie
    expected = np.array([10, 12, 14, 8], np.uint8)
    off_by_one = expected + np.array([1, 0, 0, 0], np.uint8)
    result = verify_locally(
        _quantize_model(), {"x": x}, {"q": off_by_one}, _compare_exact
    )
    assert not result.failures
    assert [(t.node_name, t.max_value, t.tolerated) for t in result.tolerated] == [
        ("q", 1, "rounding tie")
    ]
    off_by_two = expected + np.array([2, 0, 0, 0], np.uint8)
    result = verify_locally(
        _quantize_model(), {"x": x}, {"q": off_by_two}, _compare_exact
    )
    assert [f.node_name for f in result.failures] == ["q"]
    assert not result.tolerated


def _matmul_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], ["c"], name="matmul")],
        "matmul",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [4, 1]),
        ],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 1])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def _compare_ulp(actual: np.ndarray, reference: np.ndarray, name: str):
    max_ulp, _ = worst_ulp_diff(actual, reference)
    return "ulp", max_ulp, max_ulp > 100


def test_a_matmul_within_its_accumulation_bound_is_no_failure() -> None:
    # 1000 + 1 - 1000 - 1: the exact sum is 0, so a summation order that
    # leaves 1e-6 is many ULP off, but far inside 4 * eps * 2002.
    inputs = {
        "a": np.array([[1000.0, 1.0, -1000.0, -1.0]], np.float32),
        "b": np.ones((4, 1), np.float32),
    }
    near = {"c": np.array([[1e-6]], np.float32)}
    result = verify_locally(_matmul_model(), inputs, near, _compare_ulp)
    assert not result.failures
    assert [t.tolerated for t in result.tolerated] == ["accumulation order"]
    wrong = {"c": np.array([[1.0]], np.float32)}
    result = verify_locally(_matmul_model(), inputs, wrong, _compare_ulp)
    assert [f.node_name for f in result.failures] == ["matmul"]


def test_sensitivity_knows_the_default_domain_in_every_spelling() -> None:
    # IR nodes keep the default domain as None.
    for domain in ("", "ai.onnx", None):
        assert sensitivity("DynamicQuantizeLinear", domain) is not None
    assert sensitivity("QGemm", "com.microsoft") is not None
    assert sensitivity("Add", None) is None


def _cast_model(source: int) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["y"], name="cast", to=TensorProto.INT32)],
        "cast",
        [helper.make_tensor_value_info("x", source, [3])],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [3])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def test_only_a_float_cast_can_have_a_rounding_tie() -> None:
    off_by_one = {"y": np.array([1, 2, 3], np.int32)}  # 0.999999 truncates to 0
    floats = {"x": np.array([0.999999, 2.0, 3.0], np.float32)}
    result = verify_locally(
        _cast_model(TensorProto.FLOAT), floats, off_by_one, _compare_exact
    )
    assert not result.failures
    ints = {"x": np.array([0, 2, 3], np.int64)}
    result = verify_locally(
        _cast_model(TensorProto.INT64), ints, off_by_one, _compare_exact
    )
    assert [f.node_name for f in result.failures] == ["cast"]


def test_per_node_accuracy_lists_failing_rounding_sensitive_nodes() -> None:
    from emx_onnx_cgen.cli import _report_per_node_accuracy
    from emx_onnx_cgen.onnx_import import import_onnx

    graph = import_onnx(_quantize_model())
    reporter = _Recorder()

    from shared.scalar_types import ScalarType

    q = np.array([10, 12, 14, 8], np.uint8)
    _report_per_node_accuracy(
        reporter,
        graph=graph,
        decoded_outputs={"q": (q + np.uint8(1), q)},
        output_dtypes={"q": ScalarType.U8},
        atol_eps=1.0,
        max_ulp_limit=100,
    )
    lines = reporter.lines
    assert any(line.startswith("Rounding-sensitive failing nodes") for line in lines)
    assert any("[QuantizeLinear] quantizes" in line for line in lines)


def test_a_failing_global_output_names_the_sensitive_nodes_before_it() -> None:
    from emx_onnx_cgen.cli import _report_sensitive_nodes_hint
    from emx_onnx_cgen.onnx_import import import_onnx

    # x -> QuantizeLinear -> Cast(uint8 -> int32) -> c: the integer Cast
    # does not round, so only the QuantizeLinear counts. "f" is unrelated.
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"], name="q"),
        helper.make_node("Cast", ["q"], ["c"], name="int_cast", to=TensorProto.INT32),
        helper.make_node("Cast", ["x"], ["f"], name="float_cast", to=TensorProto.INT32),
    ]
    graph = helper.make_graph(
        nodes,
        "hint",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [
            helper.make_tensor_value_info("c", TensorProto.INT32, [4]),
            helper.make_tensor_value_info("f", TensorProto.INT32, [4]),
        ],
        initializer=[
            numpy_helper.from_array(np.array(0.5, np.float32), "scale"),
            numpy_helper.from_array(np.array(10, np.uint8), "zero"),
        ],
    )
    ir = import_onnx(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
        )
    )
    reporter = _Recorder()
    _report_sensitive_nodes_hint(reporter, ir, "c")
    assert reporter.lines == [
        "1 rounding-sensitive node lies before output c (QuantizeLinear x1). "
        "The difference may be a rounding cascade rather than a kernel error; "
        "check with --verification segmented or local."
    ]
    reporter = _Recorder()
    _report_sensitive_nodes_hint(reporter, ir, "f", with_state_pairs=True)
    assert reporter.lines[0].startswith(
        "1 rounding-sensitive node lies before output f (Cast x1)"
    )
    assert reporter.lines[0].endswith(
        "--verification segmented or local (with --no-state-pairs)."
    )


class _Recorder(cli._VerifyReporter):
    def __init__(self) -> None:
        super().__init__(stream=io.StringIO(), color_mode="never")
        self.lines: list[str] = []

    def info(self, message: str) -> None:
        self.lines.append(message)

    def note(self, message: str) -> None:
        self.lines.append(message)

    def start_step(self, label: str) -> float:
        self.lines.append(label)
        return 0.0

    def step_fail(self, reason: str) -> None:
        self.lines.append(reason)

    def step_ok_detail(self, detail: str) -> None:
        self.lines.append(detail)


def test_bfloat16_gets_the_float_tolerances() -> None:
    import ml_dtypes

    from emx_onnx_cgen.local_verification import (
        _is_rounding_tie,
        _within_accumulation_bound,
    )

    bf16 = ml_dtypes.bfloat16
    matmul = helper.make_node("MatMul", ["a", "b"], ["c"])
    a = np.array([[100.0, 1.0, -100.0, -1.0]], bf16)
    b = np.ones((4, 1), bf16)
    near = np.array([[0.25]], bf16)  # far inside 4 * 2^-7 * 202
    exact = np.array([[0.0]], bf16)
    assert _within_accumulation_bound(matmul, [a, b], near, exact)
    assert not _within_accumulation_bound(
        matmul, [a, b], np.array([[8.0]], bf16), exact
    )
    cast = helper.make_node("Cast", ["x"], ["y"], to=TensorProto.INT32)
    x = np.array([0.5], bf16)
    assert _is_rounding_tie(cast, [x], np.array([1], np.int32), "abs", 1)
