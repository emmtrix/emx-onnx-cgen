"""Interval rules of the resampling and sampling ops (``sound_spatial.py``)
and of LpNormalization (``sound_normalization.py``), against ONNX Runtime
(or onnx.reference) on sampled inputs and corners of the ranges."""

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


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"cubic_coeff_a": -0.5},
        {"exclude_outside": 1},
        {"exclude_outside": 1, "cubic_coeff_a": -0.5},
        {"coordinate_transformation_mode": "align_corners"},
        {"coordinate_transformation_mode": "asymmetric"},
        {"coordinate_transformation_mode": "pytorch_half_pixel"},
        {"coordinate_transformation_mode": "half_pixel_symmetric"},
        {"antialias": 1},
        {"antialias": 1, "exclude_outside": 1},
    ],
)
@pytest.mark.parametrize("scale", [2.0, 0.5, 3.0, 0.75])
def test_resize_cubic(attributes, scale) -> None:
    node = helper.make_node(
        "Resize", ["x", "", "scales"], ["y"], mode="cubic", **attributes
    )
    ranges = {"x": ((1, 2, 5, 6), np.float32, -1.0, 2.0)}
    constants = {"scales": np.array([1.0, 1.0, scale, scale], np.float32)}
    low, high = checked_bounds([node], ranges, constants, opset=19, vertices=200)["y"]
    # The negative weights reach beyond the input.
    assert low < -1.0 and high > 2.0


def test_resize_cubic_keeps_the_axes_of_scale_1() -> None:
    node = helper.make_node("Resize", ["x", "", "scales"], ["y"], mode="cubic")
    ranges = {"x": ((1, 2, 5, 6), np.float32, -1.0, 2.0)}
    constants = {"scales": np.array([1.0, 1.0, 1.0, 2.0], np.float32)}
    bound = checked_bounds([node], ranges, constants, vertices=200)["y"]
    # One resized axis: 0.1875 (plus the margin of the grid) of the width.
    assert bound == pytest.approx((-1.5925, 2.5925))


def test_resize_cubic_of_integers_rounds_outward() -> None:
    node = helper.make_node("Resize", ["x", "", "scales"], ["y"], mode="cubic")
    ranges = {"x": ((1, 1, 5, 6), np.uint8, 60, 150)}
    constants = {"scales": np.array([1.0, 1.0, 1.0, 2.0], np.float32)}
    # ONNX Runtime fails on a cubic Resize of uint8.
    bounds = checked_bounds(
        [node],
        ranges,
        constants,
        types={"y": np.uint8},
        reference=True,
        vertices=200,
    )
    # 0.1975 of the width 90 beyond either end, rounded outward.
    assert bounds["y"] == (42.0, 168.0)


def test_resize_cubic_by_sizes_and_crop() -> None:
    node = helper.make_node(
        "Resize",
        ["x", "roi", "", "sizes"],
        ["y"],
        mode="cubic",
        coordinate_transformation_mode="tf_crop_and_resize",
        extrapolation_value=9.0,
    )
    ranges = {"x": ((1, 2, 5, 6), np.float32, -1.0, 2.0)}
    constants = {
        "roi": np.array([0, 0, -0.5, 0.2, 1, 1, 1.2, 0.9], np.float32),
        "sizes": np.array([1, 2, 7, 4], np.int64),
    }
    low, high = checked_bounds([node], ranges, constants, vertices=100)["y"]
    assert low < -1.0 and high == 9.0


_GRID = {
    "x": ((2, 3, 4, 5), np.float32, -1.0, 2.0),
    "grid": ((2, 3, 6, 2), np.float32, -1.3, 1.3),
}


@pytest.mark.parametrize("mode", ["linear", "nearest", "cubic"])
@pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align_corners", [0, 1])
def test_grid_sample(mode, padding_mode, align_corners) -> None:
    node = helper.make_node(
        "GridSample",
        ["x", "grid"],
        ["y"],
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    ranges = dict(_GRID, x=((2, 3, 4, 5), np.float32, 1.0, 2.0))
    low, high = checked_bounds([node], ranges, opset=20, vertices=100)["y"]
    zeros = padding_mode == "zeros"
    if mode == "cubic":
        assert low < (0.0 if zeros else 1.0) and high > 2.0
    else:
        assert (low, high) == ((0.0 if zeros else 1.0), 2.0)


@pytest.mark.parametrize("mode", ["bilinear", "nearest", "bicubic"])
def test_contrib_grid_sample(mode) -> None:
    node = helper.make_node(
        "GridSample", ["x", "grid"], ["y"], domain="com.microsoft", mode=mode
    )
    assert checked_bounds([node], _GRID, vertices=50)["y"] is not None


@pytest.mark.parametrize("mode", ["avg", "max"])
@pytest.mark.parametrize("constant_rois", [True, False])
def test_roi_align(mode, constant_rois) -> None:
    node = helper.make_node(
        "RoiAlign",
        ["x", "rois", "batch"],
        ["y"],
        mode=mode,
        output_height=3,
        output_width=2,
        sampling_ratio=2,
        spatial_scale=0.5,
    )
    ranges = {"x": ((2, 3, 6, 6), np.float32, 1.0, 2.0)}
    constants = {"batch": np.array([0, 1, 1], np.int64)}
    if constant_rois:
        constants["rois"] = np.array(
            [[0, 0, 4, 4], [2, 1, 14, 9], [-3, -3, 3, 3]], np.float32
        )
    else:
        ranges["rois"] = ((3, 4), np.float32, -4.0, 16.0)
    bound = checked_bounds([node], ranges, constants, opset=16)["y"]
    assert bound == (0.0, 2.0)


def test_crop_and_resize() -> None:
    node = helper.make_node(
        "CropAndResize",
        ["x", "rois", "batch", "size"],
        ["y"],
        domain="com.microsoft",
        extrapolation_value=5.0,
    )
    ranges = {
        "x": ((2, 3, 6, 6), np.float32, -1.0, 2.0),
        "rois": ((3, 4), np.float32, -0.2, 1.2),
    }
    constants = {
        "batch": np.array([0, 1, 0], np.int32),
        "size": np.array([3, 4], np.int32),
    }
    assert checked_bounds([node], ranges, constants)["y"] == (-1.0, 5.0)


@pytest.mark.parametrize(
    ("theta_shape", "size"), [((2, 2, 3), [2, 3, 4, 5]), ((1, 3, 4), [1, 2, 3, 4, 5])]
)
@pytest.mark.parametrize("align_corners", [0, 1])
def test_affine_grid(theta_shape, size, align_corners) -> None:
    node = helper.make_node(
        "AffineGrid", ["theta", "size"], ["grid"], align_corners=align_corners
    )
    ranges = {"theta": (theta_shape, np.float32, -1.0, 2.0)}
    constants = {"size": np.array(size, np.int64)}
    columns = theta_shape[2] - 1
    bound = checked_bounds([node], ranges, constants, opset=20, vertices=50)["grid"]
    assert bound == (-1.0 - 2.0 * columns, 2.0 + 2.0 * columns)


def test_col2im_sums_the_overlapping_blocks() -> None:
    node = helper.make_node("Col2Im", ["x", "image", "block"], ["y"])
    ranges = {"x": ((1, 2 * 4, 16), np.float32, -1.0, 2.0)}
    constants = {
        "image": np.array([5, 5], np.int64),
        "block": np.array([2, 2], np.int64),
    }
    assert checked_bounds([node], ranges, constants, opset=18)["y"] == (-4.0, 8.0)


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("group", [1, 2])
def test_deform_conv(mask, group) -> None:
    inputs = ["x", "w", "offset", "b", "mask" if mask else ""]
    node = helper.make_node(
        "DeformConv",
        inputs,
        ["y"],
        kernel_shape=[3, 3],
        group=group,
        offset_group=2,
    )
    rng = np.random.default_rng(6)
    constants = {
        "w": rng.uniform(-0.5, 0.5, (4, 4 // group, 3, 3)).astype(np.float32),
        "b": np.array([0.1, -0.2, 0.3, 0.0], np.float32),
    }
    ranges = {
        "x": ((2, 4, 5, 5), np.float32, -1.0, 2.0),
        "offset": ((2, 2 * 2 * 9, 3, 3), np.float32, -3.0, 3.0),
    }
    if mask:
        ranges["mask"] = ((2, 2 * 9, 3, 3), np.float32, 0.0, 1.0)
    bounds = checked_bounds([node], ranges, constants, opset=22, vertices=20)
    assert bounds["y"] is not None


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
