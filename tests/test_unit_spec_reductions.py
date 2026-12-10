"""Interval rules of the reductions that are not monotone, Hardmax and
CumProd (``sound_reductions.py``), ReduceLogSum and ReduceLogSumExp
(monotone), LRN and MeanVarianceNormalization (``sound_normalization.py``),
against ONNX Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper
from unit_spec_bounds import checked_bounds

from emx_onnx_cgen.unit_spec.sound import sound_bounds

pytest.importorskip("onnxruntime")

_RANGES = [(-2.0, 3.0), (1.0, 2.0), (-3.0, -1.0)]


def _reduce(op_type: str, low: float, high: float, axes, keepdims: int = 1):
    node = helper.make_node(op_type, ["x", "axes"], ["y"], keepdims=keepdims)
    ranges = {"x": ((2, 4, 3), np.float32, low, high)}
    constants = {"axes": np.asarray(axes, np.int64)}
    return checked_bounds([node], ranges, constants, opset=21).get("y")


@pytest.mark.parametrize("op_type", ["ReduceL1", "ReduceL2", "ReduceSumSquare"])
@pytest.mark.parametrize(("low", "high"), _RANGES)
@pytest.mark.parametrize(("axes", "keepdims"), [([1], 1), ([0, 2], 0), ([-1], 1)])
def test_magnitude_reductions(op_type, low, high, axes, keepdims) -> None:
    assert _reduce(op_type, low, high, axes, keepdims) is not None


def test_reduce_sum_square_is_exact() -> None:
    # Four elements in [-2..3]: from 0 (all zero) to 4 * 9.
    assert _reduce("ReduceSumSquare", -2.0, 3.0, [1]) == pytest.approx((0.0, 36.0))


def test_empty_axes_without_reduction_have_no_bound() -> None:
    node = helper.make_node("ReduceL2", ["x", "axes"], ["y"], noop_with_empty_axes=1)
    ranges = {"x": ((2, 3), np.float32, -1.0, 1.0)}
    constants = {"axes": np.zeros((0,), np.int64)}
    assert checked_bounds([node], ranges, constants) == {}


@pytest.mark.parametrize("op_type", ["ReduceLogSum", "ReduceLogSumExp"])
def test_logarithmic_reductions(op_type) -> None:
    assert _reduce(op_type, 0.5, 2.0, [1]) is not None


def test_log_sum_of_a_sign_change_has_no_bound() -> None:
    assert _reduce("ReduceLogSum", -1.0, 2.0, [1]) is None


@pytest.mark.parametrize(("low", "high"), _RANGES)
@pytest.mark.parametrize(("axes", "keepdims"), [([1], 1), ([0, 2], 0)])
def test_reduce_prod(low, high, axes, keepdims) -> None:
    assert _reduce("ReduceProd", low, high, axes, keepdims) is not None


def test_reduce_prod_is_exact() -> None:
    node = helper.make_node("ReduceProd", ["x", "axes"], ["y"], keepdims=0)
    ranges = {"x": ((3,), np.float32, -2.0, 3.0)}
    constants = {"axes": np.asarray([0], np.int64)}
    assert checked_bounds([node], ranges, constants) == {"y": (-18.0, 27.0)}


@pytest.mark.parametrize("exclusive", [0, 1])
@pytest.mark.parametrize("reverse", [0, 1])
@pytest.mark.parametrize(("low", "high"), _RANGES)
def test_cum_prod(exclusive, reverse, low, high) -> None:
    node = helper.make_node(
        "CumProd", ["x", "axis"], ["y"], exclusive=exclusive, reverse=reverse
    )
    ranges = {"x": ((2, 4), np.float32, low, high)}
    constants = {"axis": np.asarray(1, np.int64)}
    # ONNX Runtime has no CumProd yet.
    bounds = checked_bounds([node], ranges, constants, opset=26, reference=True)
    assert bounds["y"] is not None


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize(("low", "high"), _RANGES)
def test_hardmax(axis, low, high) -> None:
    node = helper.make_node("Hardmax", ["x"], ["y"], axis=axis)
    ranges = {"x": ((3, 4), np.float32, low, high)}
    assert checked_bounds([node], ranges) == {"y": (0.0, 1.0)}


@pytest.mark.parametrize(("index", "expected"), [(2, (1.0, 1.0)), (0, (0.0, 0.0))])
def test_hardmax_where_the_maximum_is_known(index, expected) -> None:
    nodes = [
        helper.make_node("Add", ["x", "offset"], ["shifted"]),
        helper.make_node("Hardmax", ["shifted"], ["hard"], axis=-1),
        helper.make_node("Gather", ["hard", "index"], ["y"], axis=1),
    ]
    ranges = {"x": ((2, 4), np.float32, 0.0, 1.0)}
    constants = {
        "offset": np.asarray([0.0, 0.0, 5.0, 0.0], np.float32),
        "index": np.asarray(index, np.int64),
    }
    assert checked_bounds(nodes, ranges, constants)["y"] == expected


@pytest.mark.parametrize("size", [1, 3, 4, 5])
@pytest.mark.parametrize("beta", [0.75, 0.3, 1.5])
@pytest.mark.parametrize(("low", "high"), [*_RANGES, (0.5, 40.0)])
def test_lrn(size, beta, low, high) -> None:
    node = helper.make_node(
        "LRN", ["x"], ["y"], size=size, alpha=0.5, beta=beta, bias=2.0
    )
    ranges = {"x": ((2, 6, 3, 3), np.float32, low, high)}
    # The vectorized power of ONNX Runtime's LRN is off by up to 3e-5, and
    # onnx.reference sums over the batch instead of the channels.
    bounds = checked_bounds(
        [node],
        ranges,
        samples=50,
        run=lambda feeds: [_lrn(feeds["x"], size, 0.5, beta, 2.0)],
    )
    assert bounds["y"] is not None


def _lrn(x: np.ndarray, size: int, alpha: float, beta: float, bias: float):
    """LRN as the ONNX specification states it, in float64."""
    squares = x.astype(np.float64) ** 2
    channels = x.shape[1]
    sums = np.zeros_like(squares)
    for channel in range(channels):
        begin = max(0, channel - (size - 1) // 2)
        end = min(channels - 1, channel + size // 2)
        sums[:, channel] = squares[:, begin : end + 1].sum(axis=1)
    return x / (bias + alpha / size * sums) ** beta


def test_lrn_with_default_coefficients_stays_close_to_the_input() -> None:
    node = helper.make_node("LRN", ["x"], ["y"], size=3)
    ranges = {"x": ((1, 4, 2, 2), np.float32, -2.0, 3.0)}
    low, high = checked_bounds([node], ranges)["y"]
    # alpha 1e-4 and bias 1: the denominator is nearly 1.
    assert low == pytest.approx(-2.0, rel=1e-3)
    assert high == pytest.approx(3.0, rel=1e-3)


@pytest.mark.parametrize("axes", [None, [1], [0, 1, 2, 3], [2, 3]])
@pytest.mark.parametrize(("low", "high"), _RANGES)
def test_mean_variance_normalization(axes, low, high) -> None:
    attributes = {} if axes is None else {"axes": axes}
    node = helper.make_node("MeanVarianceNormalization", ["x"], ["y"], **attributes)
    ranges = {"x": ((2, 3, 2, 2), np.float32, low, high)}
    reduced = (0, 2, 3) if axes is None else tuple(axes)
    bound = checked_bounds(
        [node],
        ranges,
        samples=50,
        run=lambda feeds: [_two_pass_normalization(feeds["x"], reduced)],
    )["y"]
    count = int(np.prod([(2, 3, 2, 2)[axis] for axis in reduced]))
    assert bound[1] <= np.sqrt(count - 1) + 1e-9


def _two_pass_normalization(x: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """MeanVarianceNormalization as emx computes it: the variance of the
    deviations from the mean. ONNX Runtime computes ``E[x**2] - E[x]**2``,
    which rounds below 0 for a constant input (NaN)."""
    mean = x.mean(axis=axes, keepdims=True)
    deviation = x - mean
    std = np.sqrt((deviation**2).mean(axis=axes, keepdims=True))
    return deviation / (std + np.float32(1e-9))


def test_reduce_prod_of_an_unknown_shape_has_no_bound() -> None:
    """One interval for all elements says nothing about their number."""
    node = helper.make_node("ReduceProd", ["x"], ["y"], keepdims=0)
    graph = helper.make_graph([node], "g", [], [])
    types = {"x": "float", "y": "float"}
    bounds = sound_bounds(graph, {"x": (-2.0, 3.0)}, {}, {}, types, 18)
    assert "y" not in bounds


def test_mean_variance_normalization_in_float16_has_no_bound() -> None:
    """Its epsilon 1e-9 rounds to 0: a constant input gives 0 / 0."""
    node = helper.make_node("MeanVarianceNormalization", ["x"], ["y"], axes=[1])
    graph = helper.make_graph([node], "g", [], [])
    shapes = {"x": (2, 3), "y": (2, 3)}
    types = {"x": "float16", "y": "float16"}
    bounds = sound_bounds(graph, {"x": (-2.0, 3.0)}, {}, shapes, types, 13)
    assert "y" not in bounds
