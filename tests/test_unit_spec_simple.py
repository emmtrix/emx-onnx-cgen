"""Interval rules of the simple ops: the data movement and selection ops
(``sound.py``), TopK, the bitwise ops, IsInf, IsNaN, EyeLike and the
Scatter ops (``sound_logic.py``), SwiGLU (``sound_activations.py``) and the
experimental ops (``sound_experimental.py``), against ONNX Runtime (or
onnx.reference) on sampled inputs."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper
from unit_spec_bounds import checked_bounds

pytest.importorskip("onnxruntime")

_RANGES = [(-2.0, 3.0), (1.0, 2.0), (-3.0, -1.0)]


@pytest.mark.parametrize(("low", "high"), _RANGES)
def test_center_crop_pad(low, high) -> None:
    node = helper.make_node("CenterCropPad", ["x", "shape"], ["y"])
    ranges = {"x": ((3, 4), np.float32, low, high)}
    constants = {"shape": np.asarray([2, 6], np.int64)}
    bound = checked_bounds([node], ranges, constants)["y"]
    assert bound == (min(low, 0.0), max(high, 0.0))


@pytest.mark.parametrize("constant_lengths", [True, False])
def test_reverse_sequence(constant_lengths) -> None:
    node = helper.make_node(
        "ReverseSequence", ["x", "lengths"], ["y"], batch_axis=1, time_axis=0
    )
    ranges = {"x": ((4, 3, 2), np.float32, -2.0, 3.0)}
    constants = {}
    if constant_lengths:
        constants["lengths"] = np.asarray([4, 2, 1], np.int64)
    else:
        ranges["lengths"] = ((3,), np.int64, 1, 4)
    assert checked_bounds([node], ranges, constants)["y"] == (-2.0, 3.0)


@pytest.mark.parametrize("constant_condition", [True, False])
def test_compress(constant_condition) -> None:
    node = helper.make_node("Compress", ["x", "condition"], ["y"], axis=1)
    ranges = {"x": ((2, 4), np.float32, -2.0, 3.0)}
    constants = {}
    if constant_condition:
        constants["condition"] = np.asarray([True, False, True, True])
    else:
        ranges["condition"] = ((4,), np.bool_, 0, 1)
    assert checked_bounds([node], ranges, constants)["y"] == (-2.0, 3.0)


@pytest.mark.parametrize("constant_indices", [True, False])
def test_one_hot(constant_indices) -> None:
    node = helper.make_node("OneHot", ["indices", "depth", "values"], ["y"])
    ranges = {"values": ((2,), np.float32, -1.0, 2.0)}
    constants = {"depth": np.asarray(5, np.int64)}
    if constant_indices:
        constants["indices"] = np.asarray([0, 3, -1], np.int64)
    else:
        ranges["indices"] = ((3,), np.int64, -5, 4)
    assert checked_bounds([node], ranges, constants)["y"] == (-1.0, 2.0)


@pytest.mark.parametrize("largest", [0, 1])
@pytest.mark.parametrize(("low", "high"), _RANGES)
def test_top_k(largest, low, high) -> None:
    node = helper.make_node(
        "TopK", ["x", "k"], ["values", "indices"], axis=1, largest=largest
    )
    ranges = {"x": ((2, 5), np.float32, low, high)}
    constants = {"k": np.asarray([3], np.int64)}
    bounds = checked_bounds(
        [node], ranges, constants, types={"indices": np.int64}, samples=50
    )
    assert bounds["values"] == (low, high)
    assert bounds["indices"] == (0.0, 4.0)


@pytest.mark.parametrize("op_type", ["IsInf", "IsNaN"])
def test_finite_values_are_neither_infinite_nor_nan(op_type) -> None:
    node = helper.make_node(op_type, ["x"], ["y"])
    ranges = {"x": ((2, 3), np.float32, -2.0, 3.0)}
    bounds = checked_bounds([node], ranges, types={"y": np.bool_})
    assert bounds["y"] == (0.0, 0.0)


@pytest.mark.parametrize("k", [0, 1, -3])
def test_eye_like(k) -> None:
    node = helper.make_node("EyeLike", ["x"], ["y"], k=k)
    ranges = {"x": ((3, 3), np.float32, -2.0, 3.0)}
    expected = (0.0, 0.0) if k == -3 else (0.0, 1.0)
    assert checked_bounds([node], ranges)["y"] == expected


_INTEGER_RANGES = [(0, 5), (3, 12), (-6, 4), (-9, -2), (-1, 0)]


@pytest.mark.parametrize("op_type", ["BitwiseAnd", "BitwiseOr", "BitwiseXor"])
@pytest.mark.parametrize("a", _INTEGER_RANGES)
@pytest.mark.parametrize("b", _INTEGER_RANGES)
def test_bitwise(op_type, a, b) -> None:
    node = helper.make_node(op_type, ["a", "b"], ["y"])
    ranges = {
        "a": ((4, 6), np.int32, *a),
        "b": ((4, 6), np.int32, *b),
    }
    bound = checked_bounds([node], ranges, types={"y": np.int32}, samples=60)["y"]
    assert bound is not None


@pytest.mark.parametrize("op_type", ["BitwiseAnd", "BitwiseOr", "BitwiseXor"])
def test_bitwise_broadcasts(op_type) -> None:
    node = helper.make_node(op_type, ["a", "b"], ["y"])
    ranges = {"a": ((3, 4), np.uint8, 3, 200), "b": ((4,), np.uint8, 0, 15)}
    bound = checked_bounds([node], ranges, types={"y": np.uint8}, samples=40)["y"]
    assert bound is not None


def test_bitwise_and_of_non_negative_operands() -> None:
    node = helper.make_node("BitwiseAnd", ["a", "b"], ["y"])
    ranges = {"a": ((4,), np.int32, 0, 5), "b": ((4,), np.int32, 3, 12)}
    assert checked_bounds([node], ranges, types={"y": np.int32})["y"] == (0, 5)


@pytest.mark.parametrize(
    ("dtype", "low", "high", "expected"),
    [
        (np.int32, -3, 4, (-5.0, 2.0)),
        (np.uint8, 3, 200, (55.0, 252.0)),
    ],
)
def test_bitwise_not(dtype, low, high, expected) -> None:
    node = helper.make_node("BitwiseNot", ["x"], ["y"])
    ranges = {"x": ((5,), dtype, low, high)}
    assert checked_bounds([node], ranges, types={"y": dtype})["y"] == expected


@pytest.mark.parametrize(
    ("direction", "x", "shift", "expected"),
    [
        ("LEFT", (1, 5), (0, 3), (1.0, 40.0)),
        ("RIGHT", (16, 200), (1, 3), (2.0, 100.0)),
    ],
)
def test_bit_shift(direction, x, shift, expected) -> None:
    node = helper.make_node("BitShift", ["x", "s"], ["y"], direction=direction)
    ranges = {"x": ((6,), np.uint8, *x), "s": ((6,), np.uint8, *shift)}
    assert checked_bounds([node], ranges, types={"y": np.uint8})["y"] == expected


def test_bit_shift_broadcasts() -> None:
    node = helper.make_node("BitShift", ["x", "s"], ["y"], direction="RIGHT")
    ranges = {"x": ((2, 6), np.uint8, 16, 200), "s": ((6,), np.uint8, 1, 3)}
    bounds = checked_bounds([node], ranges, types={"y": np.uint8})
    assert bounds["y"] == (2.0, 100.0)


def test_bit_shift_beyond_the_type_has_no_bound() -> None:
    node = helper.make_node("BitShift", ["x", "s"], ["y"], direction="LEFT")
    ranges = {"x": ((6,), np.uint8, 1, 5), "s": ((6,), np.uint8, 0, 7)}
    assert checked_bounds([node], ranges, types={"y": np.uint8}) == {}


def test_scatter() -> None:
    node = helper.make_node("Scatter", ["data", "indices", "updates"], ["y"], axis=1)
    ranges = {
        "data": ((2, 4), np.float32, -1.0, 1.0),
        "updates": ((2, 2), np.float32, 2.0, 3.0),
    }
    constants = {"indices": np.asarray([[0, 2], [1, 3]], np.int64)}
    assert checked_bounds([node], ranges, constants, opset=10)["y"] == (-1.0, 3.0)


def test_tensor_scatter() -> None:
    node = helper.make_node(
        "TensorScatter", ["cache", "update", "write"], ["y"], axis=2
    )
    ranges = {
        "cache": ((1, 2, 6, 4), np.float32, -1.0, 1.0),
        "update": ((1, 2, 1, 4), np.float32, 2.0, 3.0),
    }
    constants = {"write": np.asarray([3], np.int64)}
    # ONNX Runtime has no TensorScatter yet.
    bounds = checked_bounds([node], ranges, constants, opset=24, reference=True)
    assert bounds["y"] == (-1.0, 3.0)


@pytest.mark.parametrize("alpha", [1.0, 1.702, 0.5])
@pytest.mark.parametrize(("low", "high"), _RANGES)
def test_swiglu(alpha, low, high) -> None:
    node = helper.make_node("SwiGLU", ["a", "b"], ["y"], alpha=alpha)
    ranges = {
        "a": ((4, 6), np.float32, low, high),
        "b": ((4, 6), np.float32, -1.0, 2.0),
    }
    # ONNX Runtime has no SwiGLU of onnx yet.
    bounds = checked_bounds([node], ranges, opset=28, reference=True, samples=50)
    assert bounds["y"] is not None


@pytest.mark.parametrize(
    ("op_type", "attributes", "expected"),
    [
        ("Affine", {"alpha": -2.0, "beta": 1.0}, (-5.0, 5.0)),
        ("Scale", {"scale": 0.5}, (-1.0, 1.5)),
        ("ImageScaler", {"scale": 2.0, "bias": [1.0, -1.0, 0.0]}, (-5.0, 7.0)),
        ("Crop", {"border": [1, 0, 0, 1]}, (-2.0, 3.0)),
    ],
)
def test_experimental_ops(op_type, attributes, expected) -> None:
    node = helper.make_node(op_type, ["x"], ["y"], **attributes)
    ranges = {"x": ((1, 3, 4, 4), np.float32, -2.0, 3.0)}
    assert checked_bounds([node], ranges, opset=9)["y"] == expected
