"""Interval rules of the resampling ops (``sound_spatial.py``) and of
LpNormalization (``sound_normalization.py``),
against ONNX Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper
from unit_spec_bounds import checked_bounds

pytest.importorskip("onnxruntime")

_IMAGE = {"x": ((1, 2, 3, 4), np.float32, -1.0, 2.0)}


@pytest.mark.parametrize(
    "attributes",
    [
        {"mode": "nearest"},
        {"mode": "linear"},
        {"mode": "linear", "coordinate_transformation_mode": "align_corners"},
        {"mode": "linear", "antialias": 1},
    ],
)
@pytest.mark.parametrize("scale", [2.0, 0.5])
def test_resize_stays_within_the_input(attributes, scale) -> None:
    node = helper.make_node("Resize", ["x", "", "scales"], ["y"], **attributes)
    constants = {"scales": np.array([1.0, 1.0, scale, scale], np.float32)}
    assert checked_bounds([node], _IMAGE, constants) == {"y": (-1.0, 2.0)}


def test_resize_by_computed_sizes_gives_the_hull() -> None:
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Mul", ["shape", "two"], ["sizes"]),
        helper.make_node("Resize", ["x", "", "", "sizes"], ["y"], mode="linear"),
    ]
    ranges = {"x": ((1, 2, 3, 4), np.float32, -1.0, 2.0)}
    constants = {"two": np.array([1, 1, 2, 2], np.int64)}
    bounds = checked_bounds(
        nodes, ranges, constants, types={"shape": np.int64, "sizes": np.int64}
    )
    assert bounds["y"] == (-1.0, 2.0)


def test_resize_crop_adds_the_extrapolation_value() -> None:
    node = helper.make_node(
        "Resize",
        ["x", "roi", "scales"],
        ["y"],
        mode="linear",
        coordinate_transformation_mode="tf_crop_and_resize",
        extrapolation_value=7.0,
    )
    constants = {
        "roi": np.array([0, 0, -0.5, -0.5, 1, 1, 1.5, 1.5], np.float32),
        "scales": np.array([1.0, 1.0, 2.0, 2.0], np.float32),
    }
    assert checked_bounds([node], _IMAGE, constants) == {"y": (-1.0, 7.0)}


def test_resize_cubic_has_no_bound() -> None:
    node = helper.make_node("Resize", ["x", "", "scales"], ["y"], mode="cubic")
    constants = {"scales": np.array([1.0, 1.0, 2.0, 2.0], np.float32)}
    assert checked_bounds([node], _IMAGE, constants) == {}


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"strides": [2, 2], "pads": [1, 0, 1, 0]},
        {"strides": [2, 1], "output_padding": [1, 0], "group": 2},
    ],
)
def test_conv_transpose(attributes) -> None:
    rng = np.random.default_rng(1)
    group = attributes.get("group", 1)
    constants = {
        "w": rng.uniform(-1, 1, (2, 3 // group if group == 1 else 1, 2, 2)).astype(
            np.float32
        ),
        "b": np.array([0.5, -0.5, 1.0], np.float32)[: 3 if group == 1 else 2],
    }
    node = helper.make_node("ConvTranspose", ["x", "w", "b"], ["y"], **attributes)
    bounds = checked_bounds([node], _IMAGE, constants)
    assert "y" in bounds


@pytest.mark.parametrize("p", [1, 2])
def test_lp_pool(p) -> None:
    node = helper.make_node(
        "LpPool", ["x"], ["y"], kernel_shape=[2, 2], pads=[1, 1, 1, 1], p=p
    )
    ranges = {"x": ((1, 2, 3, 4), np.float32, 0.5, 2.0)}
    low, high = checked_bounds([node], ranges)["y"]
    # A corner window holds one element, an inner one four.
    assert low == pytest.approx(0.5)
    assert high == pytest.approx(2.0 * 4 ** (1 / p))


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize(
    ("low", "high"), [(-1.0, 2.0), (0.5, 2.0), (-3.0, -1.0), (0.0, 1.0)]
)
def test_lp_normalization(p, low, high) -> None:
    node = helper.make_node("LpNormalization", ["x"], ["y"], axis=1, p=p)
    ranges = {"x": ((2, 4), np.float32, low, high)}
    y_low, y_high = checked_bounds([node], ranges, samples=50)["y"]
    assert -1.0 <= y_low <= y_high <= 1.0


def test_lp_normalization_of_one_sign() -> None:
    node = helper.make_node("LpNormalization", ["x"], ["y"], axis=-1)
    ranges = {"x": ((3, 4), np.float32, 1.0, 1.0)}
    # Four equal elements: each is 1 / sqrt(4).
    assert checked_bounds([node], ranges) == {"y": (0.5, 0.5)}


def test_a_box_of_lower_rank_for_an_unknown_shape_is_one_interval() -> None:
    """A rule's box of a lower rank than its tensor (it broadcasts like the
    op) does not tell which axes it stands for: a rule that reads it per
    element gets one interval for all elements, unless the shape is known
    or the input is a constant."""
    from emx_onnx_cgen.unit_spec.boxes import Box, NodeContext

    node = helper.make_node("Softmax", ["s", "c"], ["y"])
    box = Box(np.array([0.0, 5.0]), np.array([1.0, 6.0]))
    constant = np.array([[1.0, 2.0]], np.float32)
    boxes = {"s": box, "c": Box.point(constant)}

    def context(shapes):
        return NodeContext(node, boxes, {"c": constant}, shapes, {}, 21)

    unknown = context({}).full(0)
    assert (
        unknown is not None
        and unknown.low.shape == ()
        and unknown.hull()
        == (
            0.0,
            6.0,
        )
    )
    known = context({"s": (3, 2)}).full(0)
    assert known is not None and known.low.shape == (3, 2)
    assert context({}).full(1).low.shape == (1, 2)
