"""The convex combination behind a Softmax (interval rule of MatMul) and the
zonotope rule of LayerNormalization, against ONNX Runtime on sampled inputs
and on corners of the input box."""

from __future__ import annotations

import functools

import numpy as np
import pytest
import unit_spec_bounds
from onnx import helper
from unit_spec_bounds import checked_bounds

from emx_onnx_cgen.unit_spec.sound import sound_bounds

pytest.importorskip("onnxruntime")

# Column j of the values within [-1 + j, 2 + j].
_OFFSETS = {"offsets": np.arange(5, dtype=np.float32)}


def _attention(axis: int, weights_shape: tuple[int, ...]):
    nodes = [
        helper.make_node("Softmax", ["scores"], ["weights"], axis=axis),
        helper.make_node("Add", ["v_in", "offsets"], ["v"]),
        helper.make_node("MatMul", ["weights", "v"], ["mixed"]),
    ]
    ranges = {
        "scores": (weights_shape, np.float32, -5.0, 5.0),
        "v_in": ((4, 5), np.float32, -1.0, 2.0),
    }
    return nodes, ranges


@pytest.mark.parametrize("weights_shape", [(3, 4), (2, 3, 4), (4,)])
def test_softmax_weights_mix_within_the_hull_of_the_values(weights_shape) -> None:
    """Weights that add up to 1 over the keys: each output element within
    the values of its column, where the interval product gives up to 4
    times their range."""
    nodes, ranges = _attention(-1, weights_shape)
    bounds = checked_bounds(nodes, ranges, _OFFSETS, samples=60, vertices=20)
    assert bounds["mixed"] == (-1.0, 6.0)


def test_softmax_over_another_axis_is_no_convex_combination() -> None:
    nodes, ranges = _attention(0, (4, 4))
    bounds = checked_bounds(nodes, ranges, _OFFSETS, samples=60, vertices=20)
    assert bounds["mixed"][1] > 6.0


def _layer_normalization(offsets: np.ndarray):
    """x shifted by constant offsets per element, normalized and mixed by a
    MatMul with weights of both signs."""
    rng = np.random.default_rng(1)
    nodes = [
        helper.make_node("Add", ["x", "offsets"], ["shifted"]),
        helper.make_node(
            "LayerNormalization", ["shifted", "scale", "bias"], ["normalized"]
        ),
        helper.make_node("MatMul", ["normalized", "weights"], ["y"]),
    ]
    constants = {
        "offsets": offsets.astype(np.float32),
        "scale": np.full(8, 1.5, np.float32),
        "bias": np.linspace(-1, 1, 8).astype(np.float32),
        "weights": rng.standard_normal((8, 6)).astype(np.float32),
    }
    return nodes, {"x": ((3, 8), np.float32, -1.0, 1.0)}, constants


def _interval_bounds(monkeypatch, nodes, ranges, constants) -> dict:
    monkeypatch.setattr(
        unit_spec_bounds,
        "sound_bounds",
        functools.partial(sound_bounds, zonotopes=False),
    )
    return checked_bounds(nodes, ranges, constants)


def test_layer_normalization_with_a_variance_away_from_0(monkeypatch) -> None:
    """Offsets from -4 to 4: the variance is at least about 4, and the
    zonotope keeps the dependencies of the normalized values through the
    MatMul behind it."""
    nodes, ranges, constants = _layer_normalization(np.linspace(-4, 4, 8))
    bounds = checked_bounds(nodes, ranges, constants, samples=200, vertices=200)
    interval = _interval_bounds(monkeypatch, nodes, ranges, constants)
    width, interval_width = (high - low for low, high in (bounds["y"], interval["y"]))
    assert width < 0.8 * interval_width


def test_layer_normalization_with_a_variance_near_0_keeps_the_interval(
    monkeypatch,
) -> None:
    """Without offsets, the variance can be 0: the zonotope would be far
    wider than the interval bound of the normalized values, so the rule
    gives none, and nothing behind it widens."""
    nodes, ranges, constants = _layer_normalization(np.zeros(8))
    bounds = checked_bounds(nodes, ranges, constants, samples=200, vertices=200)
    interval = _interval_bounds(monkeypatch, nodes, ranges, constants)
    assert bounds["normalized"] == interval["normalized"]
    assert bounds["y"][1] - bounds["y"][0] <= interval["y"][1] - interval["y"][0]


@pytest.mark.parametrize("axis", [-1, 1])
def test_layer_normalization_outputs_mean_and_inverse(axis) -> None:
    nodes = [
        helper.make_node("Add", ["x", "offsets"], ["shifted"]),
        helper.make_node(
            "LayerNormalization",
            ["shifted", "scale"],
            ["normalized", "mean", "inverse"],
            axis=axis,
        ),
    ]
    constants = {
        "offsets": np.linspace(-4, 4, 8).reshape(2, 4).astype(np.float32),
        "scale": np.full((2, 4) if axis == 1 else 4, 0.5, np.float32),
    }
    ranges = {"x": ((3, 2, 4), np.float32, -1.0, 1.0)}
    bounds = checked_bounds(nodes, ranges, constants, samples=200, vertices=200)
    assert set(bounds) >= {"normalized", "mean", "inverse"}
