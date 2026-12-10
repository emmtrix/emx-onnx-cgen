"""Interval rules of the activations that are not monotone, the domain-
limited unary ops and InstanceNormalization and GroupNormalization
(``sound_activations.py``, ``sound_normalization.py``), against ONNX
Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper
from unit_spec_bounds import checked_bounds

pytest.importorskip("onnxruntime")


def _unary(op_type: str, low: float, high: float, **attributes):
    node = helper.make_node(op_type, ["x"], ["y"], **attributes)
    ranges = {"x": ((4, 8), np.float32, low, high)}
    return checked_bounds([node], ranges, samples=50).get("y")


@pytest.mark.parametrize("op_type", ["HardSwish", "Mish"])
@pytest.mark.parametrize(
    ("low", "high"), [(-4.0, 3.0), (-1.0, 2.0), (-6.0, -2.0), (0.5, 1.5)]
)
def test_valleys(op_type, low, high) -> None:
    bound = _unary(op_type, low, high)
    assert bound is not None


def test_hard_swish_minimum() -> None:
    assert _unary("HardSwish", -4.0, 4.0) == pytest.approx((-0.375, 4.0), abs=1e-9)


@pytest.mark.parametrize("alpha", [1.0, 2.5, 0.5, -1.5, 0.0])
def test_swish(alpha) -> None:
    node = helper.make_node("Swish", ["x"], ["y"], alpha=alpha)
    ranges = {"x": ((4, 8), np.float32, -5.0, 3.0)}
    # ONNX Runtime has no Swish yet.
    bounds = checked_bounds([node], ranges, opset=24, reference=True, samples=50)
    low, high = bounds["y"]
    assert low <= 0.0 <= high


@pytest.mark.parametrize(
    ("low", "high", "slope", "expected"),
    [
        (-2.0, 3.0, 0.25, (-0.5, 3.0)),
        (-2.0, 3.0, -0.5, (0.0, 3.0)),
        (-2.0, -1.0, -3.0, (3.0, 6.0)),
        (1.0, 2.0, 7.0, (1.0, 2.0)),
    ],
)
def test_prelu(low, high, slope, expected) -> None:
    node = helper.make_node("PRelu", ["x", "slope"], ["y"])
    ranges = {"x": ((2, 3, 4), np.float32, low, high)}
    constants = {"slope": np.full((3, 1), slope, np.float32)}
    assert checked_bounds([node], ranges, constants) == {"y": expected}


def test_prelu_with_a_slope_per_channel() -> None:
    node = helper.make_node("PRelu", ["x", "slope"], ["y"])
    ranges = {"x": ((2, 3, 4), np.float32, -2.0, 1.0)}
    constants = {"slope": np.array([[0.1], [-1.0], [2.0]], np.float32)}
    assert checked_bounds([node], ranges, constants) == {"y": (-4.0, 2.0)}


@pytest.mark.parametrize(
    ("op_type", "low", "high", "expected"),
    [
        ("Asin", -0.5, 1.0, (np.arcsin(-0.5), np.pi / 2)),
        ("Acos", -0.5, 1.0, (0.0, np.arccos(-0.5))),
        ("Atanh", -0.5, 0.25, (np.arctanh(-0.5), np.arctanh(0.25))),
        ("Acosh", 1.0, 3.0, (0.0, np.arccosh(3.0))),
        ("Sign", -2.0, 0.5, (-1.0, 1.0)),
        ("Sign", 0.5, 2.0, (1.0, 1.0)),
        ("Cosh", -1.0, 2.0, (1.0, np.cosh(2.0))),
        ("Cosh", 0.5, 2.0, (np.cosh(0.5), np.cosh(2.0))),
        ("Tan", -1.0, 1.5, (np.tan(-1.0), np.tan(1.5))),
        ("Tan", 2.0, 4.0, (np.tan(2.0), np.tan(4.0))),
    ],
)
def test_unary(op_type, low, high, expected) -> None:
    assert _unary(op_type, low, high) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("op_type", "low", "high"),
    [("Asin", -0.5, 1.5), ("Atanh", 0.0, 1.0), ("Acosh", 0.5, 2.0), ("Tan", 1.0, 2.0)],
)
def test_unary_beyond_its_domain_has_no_bound(op_type, low, high) -> None:
    node = helper.make_node(op_type, ["x"], ["y"])
    from emx_onnx_cgen.unit_spec.sound import sound_bounds

    graph = helper.make_graph([node], "g", [], [])
    bounds = sound_bounds(
        graph, {"x": (low, high)}, {}, {"x": (4,)}, {"x": "float", "y": "float"}, 22
    )
    assert "y" not in bounds


@pytest.mark.parametrize(
    ("op_type", "attributes", "expected"),
    [
        ("Celu", {"alpha": 0.5}, (0.5 * (np.exp(-4.0) - 1.0), 3.0)),
        ("ThresholdedRelu", {"alpha": 1.0}, (0.0, 3.0)),
        ("Shrink", {"lambd": 1.0, "bias": 0.5}, (-1.5, 2.5)),
    ],
)
def test_monotone_activations(op_type, attributes, expected) -> None:
    assert _unary(op_type, -2.0, 3.0, **attributes) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("op_type", "attributes"),
    [("ThresholdedRelu", {"alpha": -1.0}), ("Shrink", {"lambd": 0.5, "bias": 1.0})],
)
def test_activations_that_step_down_have_no_bound(op_type, attributes) -> None:
    assert _unary(op_type, -2.0, 3.0, **attributes) is None


def test_instance_normalization() -> None:
    node = helper.make_node(
        "InstanceNormalization", ["x", "scale", "bias"], ["y"], epsilon=1e-5
    )
    ranges = {
        "x": ((2, 3, 4, 5), np.float32, -1.0, 2.0),
        "scale": ((3,), np.float32, 0.5, 2.0),
    }
    constants = {"bias": np.array([0.0, 1.0, -1.0], np.float32)}
    low, high = checked_bounds([node], ranges, constants)["y"]
    # The normalized value stays below sqrt(n - 1) for n = 20 elements.
    assert -2.0 * np.sqrt(19) - 1.0 <= low and high <= 2.0 * np.sqrt(19) + 1.0


def test_group_normalization() -> None:
    node = helper.make_node(
        "GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2
    )
    ranges = {"x": ((2, 4, 3), np.float32, -1.0, 2.0)}
    constants = {
        "scale": np.array([1.0, 2.0, 0.5, -1.0], np.float32),
        "bias": np.array([0.0, 1.0, -1.0, 0.5], np.float32),
    }
    low, high = checked_bounds([node], ranges, constants, reference=True)["y"]
    # Groups of n = 6 elements: |normalized| < sqrt(5).
    assert -2.0 * np.sqrt(5) + 1.0 <= low and high <= 2.0 * np.sqrt(5) + 1.0


def test_group_normalization_18_scales_each_group() -> None:
    node = helper.make_node(
        "GroupNormalization", ["x", "scale", "bias"], ["y"], num_groups=2
    )
    ranges = {"x": ((2, 4, 3), np.float32, -1.0, 2.0)}
    constants = {
        "scale": np.array([0.5, -2.0], np.float32),
        "bias": np.array([3.0, -3.0], np.float32),
    }
    low, high = checked_bounds([node], ranges, constants, opset=18, reference=True)["y"]
    assert -2.0 * np.sqrt(5) - 3.0 <= low and high <= 2.0 * np.sqrt(5) + 3.0
