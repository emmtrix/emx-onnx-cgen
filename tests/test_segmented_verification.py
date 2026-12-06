"""--verification segmented: the reference takes the generated values only at
rounding-sensitive nodes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.segmented_verification import verify_segmented


def _quantize_chain_model(cast_from: int = TensorProto.FLOAT) -> onnx.ModelProto:
    """y = Dequantize(Quantize(x + b)) * 2, and n = Cast(m) of an extra input."""

    nodes = [
        helper.make_node("Add", ["x", "b"], ["pre"], name="add"),
        helper.make_node("QuantizeLinear", ["pre", "scale", "zero"], ["q"], name="q"),
        helper.make_node(
            "DequantizeLinear", ["q", "scale", "zero"], ["deq"], name="deq"
        ),
        helper.make_node("Mul", ["deq", "two"], ["y"], name="mul"),
        helper.make_node("Cast", ["m"], ["n"], name="cast", to=TensorProto.INT32),
    ]
    graph = helper.make_graph(
        nodes,
        "quantize_chain",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("m", cast_from, [4]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("n", TensorProto.INT32, [4]),
        ],
        initializer=[
            numpy_helper.from_array(np.zeros(4, np.float32), "b"),
            numpy_helper.from_array(np.array(0.5, np.float32), "scale"),
            numpy_helper.from_array(np.array(10, np.uint8), "zero"),
            numpy_helper.from_array(np.array(2.0, np.float32), "two"),
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def _compare(actual: np.ndarray, reference: np.ndarray, name: str):
    diff = float(
        np.max(np.abs(actual.astype(np.float64) - reference.astype(np.float64)))
    )
    tolerance = 1e-6 if np.issubdtype(actual.dtype, np.floating) else 0
    return "abs", diff, diff > tolerance


_X = np.array([0.25, 1.0, 2.0, -1.0], np.float32)  # 0.25 / 0.5 is a tie
_M = np.array([1.5, -2.0, 3.0, 0.0], np.float32)


def _generated(q_offset: np.ndarray, pre_offset: float = 0.0):
    pre = _X + np.float32(pre_offset)
    q = np.array([10, 12, 14, 8], np.uint8) + q_offset.astype(np.uint8)
    deq = (q.astype(np.float32) - 10) * 0.5
    return {
        "pre": pre,
        "q": q,
        "deq": deq,
        "y": deq * 2,
        "n": _M.astype(np.int32),
    }


def _verify(actual, model=None, inputs=None):
    return verify_segmented(
        model or _quantize_chain_model(),
        inputs or {"x": _X, "m": _M},
        actual,
        _compare,
        output_names=["y", "n"],
    )


def test_a_rounding_that_flips_does_not_travel_on() -> None:
    result = _verify(_generated(np.array([1, 0, 0, 0])))
    # QuantizeLinear and the float Cast are cut and checked on their own.
    assert result.cut_nodes == 2
    assert [(r.name, r.producer, r.failed) for r in result.tensors] == [
        ("pre", "add", False),
        ("y", "mul", False),
    ]
    assert [(t.node_name, t.tolerated) for t in result.nodes.tolerated] == [
        ("q", "rounding tie")
    ]
    assert not result.failed


def test_a_difference_in_front_of_a_cut_node_is_found() -> None:
    result = _verify(_generated(np.zeros(4), pre_offset=0.01))
    assert [(r.name, r.producer, r.failed) for r in result.tensors] == [
        ("pre", "add", True),
        ("y", "mul", False),
    ]
    assert result.failed


def test_a_cut_node_that_computes_something_else_fails() -> None:
    result = _verify(_generated(np.array([0, 2, 0, 0])))
    assert [f.node_name for f in result.nodes.failures] == ["q"]
    assert not result.failures
    assert result.failed


def test_a_cut_node_the_generated_code_does_not_compute_stays_in_its_segment() -> None:
    actual = _generated(np.zeros(4))
    del actual["q"], actual["deq"]
    result = _verify(actual)
    assert result.cut_nodes == 1  # only the Cast
    assert [(r.name, r.failed) for r in result.tensors] == [("y", False)]


def test_only_a_float_cast_is_cut() -> None:
    model = _quantize_chain_model(cast_from=TensorProto.INT64)
    m = np.array([1, -2, 3, 0], np.int64)
    actual = _generated(np.zeros(4))
    actual["n"] = m.astype(np.int32)
    result = _verify(actual, model, {"x": _X, "m": m})
    assert result.cut_nodes == 1
    assert [r.name for r in result.tensors] == ["pre", "y", "n"]
    assert not result.failed


def test_verify_segmented_passes_on_a_correct_model(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_quantize_chain_model(), model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--temp-dir-root",
            str(tmp_path),
            "--verification",
            "segmented",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK (segmented: 2 cut nodes, 2 tensors"), (
        result.result
    )


def test_a_cut_node_that_cannot_be_checked_stays_in_its_segment(monkeypatch) -> None:
    from emx_onnx_cgen import local_verification

    run = local_verification._NodeRunner.run

    def run_all_but_q(self, node, feeds, initializers):
        if node.name == "q":
            raise RuntimeError("not runnable on its own")
        return run(self, node, feeds, initializers)

    monkeypatch.setattr(local_verification._NodeRunner, "run", run_all_but_q)
    # q is wrong; unchecked, it must not feed its value to the reference.
    result = _verify(_generated(np.array([0, 2, 0, 0])))
    assert [(k.node_name, k.reason) for k in result.kept] == [
        ("q", "not runnable on its own")
    ]
    assert result.cut_nodes == 1
    assert [(r.name, r.failed) for r in result.tensors] == [("y", True)]
