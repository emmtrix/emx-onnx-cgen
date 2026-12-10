"""Interval rules of the quantized ops of ONNX Runtime
(``sound_quantized.py``), against ONNX Runtime on sampled inputs."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest
from onnx import helper
from unit_spec_bounds import checked_bounds

pytest.importorskip("onnxruntime")

_MS = "com.microsoft"
_U8 = {"x": ((2, 3, 4, 4), np.uint8, 0.0, 255.0)}
_SCALES = {
    "xs": np.array(0.05, np.float32),
    "xz": np.array(128, np.uint8),
    "ys": np.array(0.02, np.float32),
    "yz": np.array(100, np.uint8),
}


def _within_type(bounds: tuple[float, float]) -> bool:
    return 0 <= bounds[0] <= bounds[1] <= 255


def _narrower(bounds: tuple[float, float]) -> bool:
    return _within_type(bounds) and bounds != (0.0, 255.0)


@pytest.mark.parametrize("op_type", ["QLinearAdd", "QLinearMul"])
def test_qlinear_binary(op_type) -> None:
    node = helper.make_node(
        op_type, ["a", "xs", "xz", "b", "xs", "xz", "ys", "yz"], ["y"], domain=_MS
    )
    ranges = {
        "a": ((2, 3), np.uint8, 120.0, 140.0),
        "b": ((3,), np.uint8, 110.0, 150.0),
    }
    bounds = checked_bounds([node], ranges, _SCALES, types={"y": np.uint8})
    assert _narrower(bounds["y"])


@pytest.mark.parametrize(
    ("op_type", "attributes"),
    [("QLinearSigmoid", {}), ("QLinearLeakyRelu", {"alpha": 0.2})],
)
def test_qlinear_activations(op_type, attributes) -> None:
    node = helper.make_node(
        op_type, ["x", "xs", "xz", "ys", "yz"], ["y"], domain=_MS, **attributes
    )
    ranges = {"x": ((2, 5), np.uint8, 0.0, 255.0)}
    bounds = checked_bounds([node], ranges, _SCALES, types={"y": np.uint8})
    assert _narrower(bounds["y"])


def test_qlinear_sigmoid_without_an_input_zero_point() -> None:
    """x is 0 .. 12.75, its sigmoid 0.5 .. 1."""
    node = helper.make_node(
        "QLinearSigmoid", ["x", "xs", "", "ys", "yz"], ["y"], domain=_MS
    )
    ranges = {"x": ((2, 5), np.uint8, 0.0, 255.0)}
    bounds = checked_bounds([node], ranges, _SCALES, types={"y": np.uint8})
    assert bounds["y"][0] >= 124 and bounds["y"][1] <= 151


@pytest.mark.parametrize(
    "attributes",
    [
        {"kernel_shape": [2, 2]},
        {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "strides": [2, 2]},
        {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "count_include_pad": 1},
    ],
)
def test_qlinear_average_pool(attributes) -> None:
    node = helper.make_node(
        "QLinearAveragePool",
        ["x", "xs", "xz", "ys", "yz"],
        ["y"],
        domain=_MS,
        **attributes,
    )
    ranges = {"x": ((2, 3, 4, 4), np.uint8, 100.0, 160.0)}
    bounds = checked_bounds([node], ranges, _SCALES, types={"y": np.uint8})
    assert _narrower(bounds["y"])


@pytest.mark.parametrize("channels_last", [0, 1])
def test_qlinear_global_average_pool(channels_last) -> None:
    node = helper.make_node(
        "QLinearGlobalAveragePool",
        ["x", "xs", "xz", "ys", "yz"],
        ["y"],
        domain=_MS,
        channels_last=channels_last,
    )
    ranges = {"x": ((2, 3, 4, 5), np.uint8, 100.0, 160.0)}
    bounds = checked_bounds([node], ranges, _SCALES, types={"y": np.uint8})
    # (100 - 128) * 0.05 / 0.02 + 100 = 30, (160 - 128) * 2.5 + 100 = 180.
    assert bounds["y"] == (29.0, 181.0)


@pytest.mark.parametrize(("opset", "axis"), [(13, -1), (13, 1), (12, 1)])
def test_qlinear_softmax(opset, axis) -> None:
    node = helper.make_node(
        "QLinearSoftmax",
        ["x", "xs", "xz", "ys", "yz"],
        ["y"],
        domain=_MS,
        axis=axis,
        opset=opset,
    )
    scales = _SCALES | {
        "ys": np.array(1 / 256, np.float32),
        "yz": np.array(0, np.uint8),
    }
    ranges = {"x": ((2, 3, 4), np.uint8, 100.0, 160.0)}
    bounds = checked_bounds([node], ranges, scales, types={"y": np.uint8})
    assert _narrower(bounds["y"])


def test_qlinear_concat() -> None:
    node = helper.make_node(
        "QLinearConcat",
        ["ys", "yz", "a", "xs", "xz", "b", "bs", "xz"],
        ["y"],
        domain=_MS,
        axis=1,
    )
    scales = _SCALES | {"bs": np.array(0.1, np.float32)}
    ranges = {
        "a": ((2, 3), np.uint8, 120.0, 140.0),
        "b": ((2, 2), np.uint8, 128.0, 138.0),
    }
    bounds = checked_bounds([node], ranges, scales, types={"y": np.uint8})
    # a: (120 - 128) * 2.5 + 100 = 80 .. 120; b: 0 .. 1 * 5 * 10 + 100 = 150.
    assert bounds["y"] == (79.0, 151.0)


def test_qlinear_where() -> None:
    node = helper.make_node(
        "QLinearWhere",
        ["c", "a", "xs", "xz", "b", "xs", "xz", "ys", "yz"],
        ["y"],
        domain=_MS,
    )
    ranges = {
        "c": ((2, 3), np.bool_, 0.0, 1.0),
        "a": ((2, 3), np.uint8, 120.0, 140.0),
        "b": ((3,), np.uint8, 128.0, 136.0),
    }
    bounds = checked_bounds([node], ranges, _SCALES, types={"y": np.uint8})
    assert bounds["y"] == (79.0, 131.0)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(("trans_a", "trans_b"), [(0, 0), (1, 1)])
def test_qgemm(quantized, trans_a, trans_b) -> None:
    rng = np.random.default_rng(1)
    weights = rng.integers(-100, 100, (5, 4) if trans_b else (4, 5)).astype(np.int8)
    constants = _SCALES | {
        "ys": np.array(0.5, np.float32),
        "w": weights,
        "ws": np.array([0.01, 0.02, 0.03, 0.04, 0.05], np.float32),
        "wz": np.zeros(5, np.int8),
        "c": rng.integers(-1000, 1000, (5,)).astype(np.int32),
    }
    inputs = ["a", "xs", "xz", "w", "ws", "wz", "c"]
    if quantized:
        inputs += ["ys", "yz"]
    node = helper.make_node(
        "QGemm",
        inputs,
        ["y"],
        domain=_MS,
        alpha=0.5,
        transA=trans_a,
        transB=trans_b,
    )
    ranges = {"a": ((4, 3) if trans_a else (3, 4), np.uint8, 100.0, 160.0)}
    types = {"y": np.uint8 if quantized else np.float32}
    bounds = checked_bounds([node], ranges, constants, types=types)
    assert np.isfinite(bounds["y"]).all()
    if quantized:
        assert _narrower(bounds["y"])


def test_matmul_integer_to_float() -> None:
    weights = np.array([[1, -2], [3, 4], [-5, 6]], np.int8)
    node = helper.make_node(
        "MatMulIntegerToFloat",
        ["a", "w", "xs", "ws", "xz", "wz", "bias"],
        ["y"],
        domain=_MS,
    )
    constants = _SCALES | {
        "w": weights,
        "ws": np.array([0.1, 0.2], np.float32),
        "wz": np.array([1, -1], np.int8),
        "bias": np.array([0.5, -0.5], np.float32),
    }
    ranges = {"a": ((2, 3), np.uint8, 120.0, 140.0)}
    bounds = checked_bounds([node], ranges, constants)
    # Column 1: B - b_zp = [-1, 5, 7] * 0.2, A - a_zp in [-8 .. 12] * 0.05.
    assert bounds["y"][1] == pytest.approx((8 * 1 + 12 * 12) * 0.05 * 0.2 - 0.5)


def test_dynamic_quantize_matmul() -> None:
    weights = np.array([[1, -2], [3, 4], [-5, 6]], np.int8)
    node = helper.make_node(
        "DynamicQuantizeMatMul", ["a", "w", "ws", "wz", "bias"], ["y"], domain=_MS
    )
    constants = {
        "w": weights,
        "ws": np.array([0.1, 0.2], np.float32),
        "wz": np.array([1, -1], np.int8),
        "bias": np.array([0.5, -0.5], np.float32),
    }
    ranges = {"a": ((2, 3), np.float32, -1.5, 2.0)}
    bounds = checked_bounds([node], ranges, constants)
    assert np.isfinite(bounds["y"]).all()


@pytest.mark.parametrize("op_type", ["QuantizeLinear", "DequantizeLinear"])
def test_contrib_quantize_linear(op_type) -> None:
    if op_type == "QuantizeLinear":
        ranges = {"x": ((2, 3), np.float32, -1.0, 2.0)}
        types = {"y": np.uint8}
    else:
        ranges = {"x": ((2, 3), np.uint8, 100.0, 160.0)}
        types = {}
    node = helper.make_node(op_type, ["x", "xs", "xz"], ["y"], domain=_MS)
    bounds = checked_bounds([node], ranges, _SCALES, types=types)
    # QuantizeLinear: -20 .. 40 + 128, one step wider for the rounding.
    expected = (107.0, 169.0) if op_type == "QuantizeLinear" else (-1.4, 1.6)
    assert bounds["y"] == pytest.approx(expected)


def _qattention_constants(per_column: bool) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    columns = 6
    return {
        "w": rng.integers(0, 255, (4, columns), endpoint=True).astype(np.uint8),
        "bias": rng.uniform(-1, 1, columns).astype(np.float32),
        "xs": np.array(0.05, np.float32),
        "xz": np.array(128, np.uint8),
        "ws": (
            rng.uniform(0.01, 0.03, columns).astype(np.float32)
            if per_column
            else np.array(0.02, np.float32)
        ),
        "wz": (
            rng.integers(100, 150, columns).astype(np.uint8)
            if per_column
            else np.array(128, np.uint8)
        ),
    }


@pytest.mark.parametrize("per_column", [False, True])
@pytest.mark.parametrize("unidirectional", [0, 1])
def test_qattention(per_column, unidirectional) -> None:
    node = helper.make_node(
        "QAttention",
        ["x", "w", "bias", "xs", "ws", "", "xz", "wz"],
        ["y"],
        domain=_MS,
        num_heads=2,
        unidirectional=unidirectional,
    )
    ranges = {"x": ((2, 3, 4), np.uint8, 100.0, 160.0)}
    bounds = checked_bounds([node], ranges, _qattention_constants(per_column))
    assert np.isfinite(bounds["y"]).all()


def test_qattention_with_past_and_mask() -> None:
    node = helper.make_node(
        "QAttention",
        ["x", "w", "bias", "xs", "ws", "mask", "xz", "wz", "past"],
        ["y", "present"],
        domain=_MS,
        num_heads=2,
    )
    ranges = {
        "x": ((2, 3, 4), np.uint8, 100.0, 160.0),
        "mask": ((2,), np.int32, 1.0, 5.0),
        "past": ((2, 2, 2, 2, 1), np.float32, -0.5, 0.25),
    }
    bounds = checked_bounds([node], ranges, _qattention_constants(True))
    assert np.isfinite(bounds["y"]).all()
    assert bounds["present"][0] <= -0.5 and bounds["present"][1] >= 0.25


_PACKED = np.arange(4 * 8, dtype=np.uint8).reshape(4, 8) * 7


@pytest.mark.parametrize(
    ("data", "zero", "ids"),
    [
        # Two 4-bit values per byte; one block per row, its zero point packed.
        (_PACKED, np.array([[0x35], [0x08], [0xF1], [0x00]], np.uint8), (0, 3)),
        (_PACKED, None, (-4, 3)),
        (_PACKED[:, :1].repeat(16, axis=1), np.full((4, 1), 0x9A, np.uint8), (1, 2)),
    ],
)
def test_gather_block_quantized_packed(data, zero, ids) -> None:
    blocks = data.shape[1] * 2 // 16
    inputs = ["data", "ids", "scales", "zero"] if zero is not None else None
    constants = {
        "data": data,
        "scales": np.linspace(0.5, 2.0, 4 * blocks, dtype=np.float32).reshape(4, -1),
    }
    if zero is not None:
        constants["zero"] = zero
    node = helper.make_node(
        "GatherBlockQuantized",
        inputs or ["data", "ids", "scales"],
        ["y"],
        domain=_MS,
        block_size=16,
    )
    ranges = {"ids": ((2, 3), np.int64, float(ids[0]), float(ids[1]))}
    bounds = checked_bounds([node], ranges, constants)
    assert np.isfinite(bounds["y"]).all()


@pytest.mark.parametrize(
    ("dtype", "gather_axis", "quantize_axis"),
    [
        (ml_dtypes.int4, 0, 1),
        (ml_dtypes.uint4, 1, 0),
        # 8 bits in uint8: one value per element, gathered along axis 0.
        (np.uint8, 0, 1),
    ],
)
def test_gather_block_quantized_unpacked(dtype, gather_axis, quantize_axis) -> None:
    rng = np.random.default_rng(2)
    low, high = {ml_dtypes.int4: (-8, 7), ml_dtypes.uint4: (0, 15)}.get(dtype, (0, 255))
    data = rng.integers(low, high, (32, 32), endpoint=True).astype(dtype)
    scale_shape = [32, 32]
    scale_shape[quantize_axis] = 2
    constants = {
        "data": data,
        "scales": rng.uniform(0.1, 1.0, scale_shape).astype(np.float32),
        "zero": rng.integers(low, high, scale_shape, endpoint=True).astype(dtype),
    }
    node = helper.make_node(
        "GatherBlockQuantized",
        ["data", "ids", "scales", "zero"],
        ["y"],
        domain=_MS,
        bits=4 if dtype in (ml_dtypes.int4, ml_dtypes.uint4) else 8,
        block_size=16,
        gather_axis=gather_axis,
        quantize_axis=quantize_axis,
    )
    ranges = {"ids": ((3,), np.int32, 2.0, 9.0)}
    bounds = checked_bounds([node], ranges, constants)
    assert np.isfinite(bounds["y"]).all()


def test_gather_block_quantized_constant_indices_are_exact() -> None:
    data = np.array([[0x21, 0x43] * 8, [0x65, 0x87] * 8], np.uint8)
    constants = {
        "data": data,
        "ids": np.array([1], np.int64),
        "scales": np.array([[0.5, 1.0], [2.0, 4.0]], np.float32),
    }
    node = helper.make_node(
        "GatherBlockQuantized",
        ["data", "ids", "scales"],
        ["y"],
        domain=_MS,
        block_size=16,
    )
    ranges = {"unused": ((1,), np.float32, 0.0, 1.0)}
    bounds = checked_bounds([node], ranges, constants)
    # Row 1: nibbles 5 .. 8 minus the zero point 8, times 2 and 4.
    assert bounds["y"] == pytest.approx((-12.0, 0.0))


def test_negative_weight_scales() -> None:
    """A negative scale of B swaps the bounds of its dequantized values."""
    weights = np.array([[1, -2], [3, 4], [-5, 6]], np.int8)
    constants = {
        "w": weights,
        "ws": np.array([-0.1, 0.2], np.float32),
        "wz": np.array([1, -1], np.int8),
        "bias": np.array([0.5, -0.5], np.float32),
    }
    matmul = helper.make_node(
        "MatMulIntegerToFloat",
        ["a", "w", "xs", "ws", "xz", "wz", "bias"],
        ["y"],
        domain=_MS,
    )
    dynamic = helper.make_node(
        "DynamicQuantizeMatMul", ["f", "w", "ws", "wz", "bias"], ["z"], domain=_MS
    )
    ranges = {
        "a": ((2, 3), np.uint8, 120.0, 140.0),
        "f": ((2, 3), np.float32, -1.5, 2.0),
    }
    bounds = checked_bounds([matmul, dynamic], ranges, _SCALES | constants)
    assert np.isfinite(bounds["y"]).all() and np.isfinite(bounds["z"]).all()


def test_qattention_with_a_negative_weight_scale() -> None:
    constants = _qattention_constants(True)
    constants["ws"] = -constants["ws"]
    node = helper.make_node(
        "QAttention",
        ["x", "w", "bias", "xs", "ws", "", "xz", "wz"],
        ["y"],
        domain=_MS,
        num_heads=2,
    )
    ranges = {"x": ((2, 3, 4), np.uint8, 100.0, 160.0)}
    bounds = checked_bounds([node], ranges, constants)
    assert np.isfinite(bounds["y"]).all()


def test_qattention_without_zero_points() -> None:
    node = helper.make_node(
        "QAttention",
        ["x", "w", "bias", "xs", "ws"],
        ["y"],
        domain=_MS,
        num_heads=2,
    )
    ranges = {"x": ((2, 3, 4), np.uint8, 0.0, 40.0)}
    bounds = checked_bounds([node], ranges, _qattention_constants(False))
    assert np.isfinite(bounds["y"]).all()


def test_qembed_layer_normalization() -> None:
    rng = np.random.default_rng(4)
    hidden = 6
    tables = {
        "word": (10, hidden),
        "position": (8, hidden),
        "segment": (2, hidden),
        "gamma": (hidden,),
        "beta": (hidden,),
    }
    constants: dict[str, np.ndarray] = {}
    for name, shape in tables.items():
        constants[name] = rng.integers(0, 255, shape).astype(np.uint8)
        constants[f"{name}_scale"] = np.asarray(0.01, np.float32)
        constants[f"{name}_zero"] = np.asarray(128, np.uint8)
    names = list(tables)
    node = helper.make_node(
        "QEmbedLayerNormalization",
        ["ids", "segments", *names, "mask"]
        + [f"{name}_scale" for name in names]
        + [f"{name}_zero" for name in names],
        ["y", "mask_index"],
        domain="com.microsoft",
        epsilon=1e-5,
    )
    ranges = {
        "ids": ((2, 5), np.int32, 0, 9),
        "segments": ((2, 5), np.int32, 0, 1),
        "mask": ((2, 5), np.int32, 0, 1),
    }
    bounds = checked_bounds(
        [node], ranges, constants, types={"mask_index": np.int32}, samples=40
    )
    assert set(bounds) == {"y", "mask_index"}
