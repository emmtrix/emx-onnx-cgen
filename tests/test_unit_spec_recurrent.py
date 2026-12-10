"""Interval rules of LSTM, GRU and RNN (``sound_recurrent.py``), against
ONNX Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper
from unit_spec_bounds import checked_bounds

pytest.importorskip("onnxruntime")

_STEPS, _BATCH, _INPUT, _HIDDEN = 4, 2, 3, 5
_GATES = {"LSTM": 4, "GRU": 3, "RNN": 1}


def _weights(op_type: str, directions: int, scale: float = 0.5) -> dict:
    rng = np.random.default_rng(len(op_type) + directions)
    rows = _GATES[op_type] * _HIDDEN

    def uniform(*shape):
        return rng.uniform(-scale, scale, shape).astype(np.float32)

    return {
        "w": uniform(directions, rows, _INPUT),
        "r": uniform(directions, rows, _HIDDEN),
        "b": uniform(directions, 2 * rows),
    }


def _x(layout: int) -> dict:
    shape = (_BATCH, _STEPS, _INPUT) if layout else (_STEPS, _BATCH, _INPUT)
    return {"x": (shape, np.float32, -1.0, 2.0)}


def _outputs(op_type: str) -> list[str]:
    return ["y", "y_h", "y_c"] if op_type == "LSTM" else ["y", "y_h"]


@pytest.mark.parametrize("op_type", ["RNN", "GRU", "LSTM"])
@pytest.mark.parametrize("direction", ["forward", "reverse", "bidirectional"])
@pytest.mark.parametrize("layout", [0, 1])
def test_recurrent_ops(op_type, direction, layout) -> None:
    directions = 2 if direction == "bidirectional" else 1
    node = helper.make_node(
        op_type,
        ["x", "w", "r", "b"],
        _outputs(op_type),
        hidden_size=_HIDDEN,
        direction=direction,
        layout=layout,
    )
    # ONNX Runtime has no batch-first layout: onnx.reference checks it.
    bounds = checked_bounds(
        [node], _x(layout), _weights(op_type, directions), reference=bool(layout)
    )
    assert set(bounds) == set(_outputs(op_type))
    for name in ("y", "y_h"):
        assert -1.0 <= bounds[name][0] < bounds[name][1] <= 1.0


@pytest.mark.parametrize("linear_before_reset", [0, 1])
def test_gru_with_an_initial_state(linear_before_reset) -> None:
    node = helper.make_node(
        "GRU",
        ["x", "w", "r", "b", "", "h0"],
        ["y", "y_h"],
        hidden_size=_HIDDEN,
        linear_before_reset=linear_before_reset,
    )
    ranges = _x(0) | {"h0": ((1, _BATCH, _HIDDEN), np.float32, -3.0, 3.0)}
    bounds = checked_bounds([node], ranges, _weights("GRU", 1))
    # A convex combination of the candidate (within [-1, 1]) and the state.
    assert -3.0 <= bounds["y"][0] and bounds["y"][1] <= 3.0


@pytest.mark.parametrize(
    "attributes",
    [{}, {"input_forget": 1}, {"clip": 0.5}, {"clip": 0.5, "input_forget": 1}],
)
def test_lstm_with_peepholes_and_initial_states(attributes) -> None:
    rng = np.random.default_rng(3)
    constants = _weights("LSTM", 1) | {
        "p": rng.uniform(-0.5, 0.5, (1, 3 * _HIDDEN)).astype(np.float32)
    }
    node = helper.make_node(
        "LSTM",
        ["x", "w", "r", "b", "", "h0", "c0", "p"],
        ["y", "y_h", "y_c"],
        hidden_size=_HIDDEN,
        **attributes,
    )
    ranges = _x(0) | {
        "h0": ((1, _BATCH, _HIDDEN), np.float32, -1.0, 1.0),
        "c0": ((1, _BATCH, _HIDDEN), np.float32, -2.0, 2.0),
    }
    bounds = checked_bounds([node], ranges, constants)
    assert set(bounds) == {"y", "y_h", "y_c"}
    # |c| grows by at most 1 per step.
    assert -2.0 - _STEPS <= bounds["y_c"][0] and bounds["y_c"][1] <= 2.0 + _STEPS


@pytest.mark.parametrize("op_type", ["RNN", "GRU", "LSTM"])
@pytest.mark.parametrize("direction", ["forward", "bidirectional"])
def test_shorter_sequences(op_type, direction) -> None:
    directions = 2 if direction == "bidirectional" else 1
    node = helper.make_node(
        op_type,
        ["x", "w", "r", "b", "lengths"],
        _outputs(op_type),
        hidden_size=_HIDDEN,
        direction=direction,
    )
    ranges = _x(0) | {"lengths": ((_BATCH,), np.int32, 1.0, float(_STEPS))}
    bounds = checked_bounds([node], ranges, _weights(op_type, directions))
    assert set(bounds) == set(_outputs(op_type))


def test_full_constant_lengths_are_exact() -> None:
    weights = _weights("RNN", 1)
    with_lengths = helper.make_node(
        "RNN", ["x", "w", "r", "b", "lengths"], ["y", "y_h"], hidden_size=_HIDDEN
    )
    without = helper.make_node(
        "RNN", ["x", "w", "r", "b"], ["y", "y_h"], hidden_size=_HIDDEN
    )
    lengths = {"lengths": np.full(_BATCH, _STEPS, np.int32)}
    assert checked_bounds([with_lengths], _x(0), weights | lengths) == (
        checked_bounds([without], _x(0), weights)
    )


@pytest.mark.parametrize("activation", ["Relu", "Softsign", "Softplus", "Sigmoid"])
def test_rnn_activations(activation) -> None:
    node = helper.make_node(
        "RNN",
        ["x", "w", "r", "b"],
        ["y", "y_h"],
        hidden_size=_HIDDEN,
        activations=[activation],
    )
    bounds = checked_bounds([node], _x(0), _weights("RNN", 1))
    assert set(bounds) == {"y", "y_h"}


def test_activations_with_parameters_have_no_bound() -> None:
    node = helper.make_node(
        "RNN",
        ["x", "w", "r", "b"],
        ["y", "y_h"],
        hidden_size=_HIDDEN,
        activations=["LeakyRelu"],
    )
    assert checked_bounds([node], _x(0), _weights("RNN", 1)) == {}
