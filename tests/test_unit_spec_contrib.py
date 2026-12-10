"""Interval rules of the ops of ONNX Runtime exports (``sound_contrib.py``),
against ONNX Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen.unit_spec.sound import sound_bounds

ort = pytest.importorskip("onnxruntime")

_MICROSOFT = "com.microsoft"


def _model(
    node: onnx.NodeProto,
    inputs: dict[str, tuple[tuple[int, ...], int]],
    constants: dict[str, np.ndarray],
    opset: int = 21,
) -> onnx.ModelProto:
    graph = helper.make_graph(
        [node],
        "g",
        [
            helper.make_tensor_value_info(name, elem_type, shape)
            for name, (shape, elem_type) in inputs.items()
        ],
        [
            helper.make_value_info(name, onnx.TypeProto())
            for name in node.output
            if name
        ],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", opset),
            helper.make_operatorsetid(_MICROSOFT, 1),
        ],
    )
    model.ir_version = 10
    return model


def _check(
    node: onnx.NodeProto,
    ranges: dict[str, tuple[tuple[int, ...], float, float]],
    constants: dict[str, np.ndarray] | None = None,
    *,
    opset: int = 21,
    samples: int = 20,
) -> dict[str, tuple[float, float]]:
    """The bounds of the node's outputs, checked to hold for the outputs of
    ONNX Runtime on the bounds of the ranges and on random inputs within."""
    constants = constants or {}
    inputs = {
        name: (shape, TensorProto.FLOAT) for name, (shape, _, _) in ranges.items()
    }
    model = _model(node, inputs, constants, opset)
    shapes = {name: shape for name, (shape, _, _) in ranges.items()} | {
        name: value.shape for name, value in constants.items()
    }
    types = {name: "float" for name in (*node.input, *node.output) if name} | {
        name: str(value.dtype) if value.dtype != np.float32 else "float"
        for name, value in constants.items()
    }
    bounds = sound_bounds(
        model.graph,
        {name: (low, high) for name, (_, low, high) in ranges.items()},
        constants,
        shapes,
        types,
        opset,
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    outputs = [name for name in node.output if name]
    rng = np.random.default_rng(0)
    feeds_list = [
        {
            name: np.full(shape, low, np.float32)
            for name, (shape, low, _) in ranges.items()
        },
        {
            name: np.full(shape, high, np.float32)
            for name, (shape, _, high) in ranges.items()
        },
    ] + [
        {
            name: rng.uniform(low, high, shape).astype(np.float32)
            for name, (shape, low, high) in ranges.items()
        }
        for _ in range(samples)
    ]
    for feeds in feeds_list:
        for name, value in zip(outputs, session.run(outputs, feeds)):
            if name not in bounds or value is None:
                continue
            low, high = bounds[name]
            tolerance = 1e-5 * max(1.0, abs(low), abs(high))
            assert low - tolerance <= value.min(), (name, value.min(), bounds[name])
            assert value.max() <= high + tolerance, (name, value.max(), bounds[name])
    return {name: bounds[name] for name in outputs if name in bounds}


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_reaches_its_minimum(approximate: str) -> None:
    node = helper.make_node("Gelu", ["x"], ["y"], approximate=approximate)
    bounds = _check(node, {"x": ((256,), -3.0, 2.0)}, opset=20)
    low, high = bounds["y"]
    assert low == pytest.approx(-0.17, abs=1e-3)
    assert high == pytest.approx(1.9545, abs=1e-3)
    # On one side of the minimum, the values at the bounds.
    bounds = _check(node, {"x": ((8,), 0.5, 1.0)}, opset=20)
    assert bounds["y"][0] == pytest.approx(0.3457, abs=1e-3)


def test_fast_gelu_and_bias_gelu_add_the_bias() -> None:
    bias = np.array([1.0, -1.0, 0.0], np.float32)
    for op_type in ("FastGelu", "BiasGelu"):
        node = helper.make_node(op_type, ["x", "b"], ["y"], domain=_MICROSOFT)
        bounds = _check(node, {"x": ((2, 3), -0.5, 0.5)}, {"b": bias})
        assert bounds["y"][1] == pytest.approx(1.5 * 0.9332, abs=1e-3)


def test_skip_layer_normalization() -> None:
    hidden = 8
    rng = np.random.default_rng(1)
    constants = {
        "gamma": rng.uniform(0.5, 2.0, hidden).astype(np.float32),
        "beta": rng.uniform(-1.0, 1.0, hidden).astype(np.float32),
        "bias": rng.uniform(-1.0, 1.0, hidden).astype(np.float32),
    }
    node = helper.make_node(
        "SkipLayerNormalization",
        ["x", "skip", "gamma", "beta", "bias"],
        ["y", "mean", "inv_std", "sum"],
        domain=_MICROSOFT,
        epsilon=1e-5,
    )
    bounds = _check(
        node,
        {"x": ((2, 3, hidden), -2.0, 1.0), "skip": ((2, 3, hidden), 0.0, 1.0)},
        constants,
    )
    assert bounds["sum"] == pytest.approx(
        (-2.0 + constants["bias"].min(), 2.0 + constants["bias"].max()), abs=1e-6
    )
    assert {"y", "mean", "inv_std"} <= set(bounds)


@pytest.mark.parametrize(
    ("op_type", "domain", "outputs", "opset"),
    [
        ("RMSNormalization", "", ["y"], 23),
        ("SimplifiedLayerNormalization", "", ["y", "inv_std"], 21),
    ],
)
def test_rms_normalization(op_type, domain, outputs, opset) -> None:
    scale = np.linspace(-2.0, 2.0, 6).astype(np.float32)
    node = helper.make_node(
        op_type, ["x", "scale"], outputs, domain=domain, epsilon=1e-5
    )
    bounds = _check(node, {"x": ((4, 6), -1.0, 3.0)}, {"scale": scale}, opset=opset)
    # At most sqrt(n) in magnitude times the scale.
    assert bounds["y"][1] <= np.sqrt(6) * 2.0 + 1e-9


def test_skip_simplified_layer_normalization() -> None:
    gamma = np.linspace(0.5, 1.5, 8).astype(np.float32)
    node = helper.make_node(
        "SkipSimplifiedLayerNormalization",
        ["x", "skip", "gamma"],
        ["y", "", "inv_std", "sum"],
        domain=_MICROSOFT,
    )
    bounds = _check(
        node,
        {"x": ((2, 3, 8), -1.0, 1.0), "skip": ((2, 3, 8), -1.0, 0.5)},
        {"gamma": gamma},
    )
    assert bounds["sum"] == pytest.approx((-2.0, 1.5))
    assert set(bounds) == {"y", "inv_std", "sum"}


def _caches(length: int, half: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.outer(np.arange(length), 1.0 / 10000 ** (np.arange(half) / half))
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


@pytest.mark.parametrize("interleaved", [0, 1])
def test_rotary_embedding(interleaved: int) -> None:
    cos, sin = _caches(16, 4)
    positions = np.array([[0, 3, 7, 15]], np.int64)
    constants = {"cos": cos, "sin": sin, "pos": positions}
    contrib = helper.make_node(
        "RotaryEmbedding",
        ["x", "pos", "cos", "sin"],
        ["y"],
        domain=_MICROSOFT,
        interleaved=interleaved,
    )
    ranges = {"x": ((1, 2, 4, 8), -1.0, 2.0)}
    bounds = _check(contrib, ranges, constants)
    # |x1 cos| + |x2 sin| <= 2 + 2, and the elements that do not rotate.
    low, high = bounds["y"]
    assert -4.0 <= low <= -1.0 and 2.0 <= high <= 4.0
    standard = helper.make_node(
        "RotaryEmbedding", ["x", "cos", "sin", "pos"], ["y"], interleaved=interleaved
    )
    assert _check(standard, ranges, constants, opset=23) == bounds


@pytest.mark.parametrize("past", [False, True])
@pytest.mark.parametrize("do_rotary", [0, 1])
def test_group_query_attention(past: bool, do_rotary: int) -> None:
    batch, length, heads, kv_heads, size, past_length = 1, 3, 4, 2, 16, 5
    total = past_length + length if past else length
    cos, sin = _caches(16, size // 2)
    constants = {
        "seqlens_k": np.array([total - 1], np.int32),
        "total": np.array(total, np.int32),
        "cos": cos,
        "sin": sin,
    }
    ranges = {
        "q": ((batch, length, heads * size), -1.0, 1.0),
        "k": ((batch, length, kv_heads * size), -2.0, 1.0),
        "v": ((batch, length, kv_heads * size), 0.5, 2.0),
    }
    if past:
        ranges["past_k"] = ((batch, kv_heads, past_length, size), -1.0, 3.0)
        ranges["past_v"] = ((batch, kv_heads, past_length, size), 1.0, 4.0)
    node = helper.make_node(
        "GroupQueryAttention",
        [
            "q",
            "k",
            "v",
            "past_k" if past else "",
            "past_v" if past else "",
            "seqlens_k",
            "total",
            "cos" if do_rotary else "",
            "sin" if do_rotary else "",
        ],
        ["y", "present_k", "present_v"],
        domain=_MICROSOFT,
        num_heads=heads,
        kv_num_heads=kv_heads,
        do_rotary=do_rotary,
    )
    bounds = _check(node, ranges, constants)
    assert bounds["present_v"] == bounds["y"] == (0.0, 4.0 if past else 2.0)
    if not do_rotary:
        assert bounds["present_k"] == ((-2.0, 3.0) if past else (-2.0, 1.0))


@pytest.mark.parametrize(
    ("bits", "zero_points"),
    [
        (bits, zero_points)
        for bits in (2, 4, 8)
        for zero_points in ("none", "packed", "float")
        # ONNX Runtime has float zero points only for 2 and 4 bits.
        if not (bits == 8 and zero_points == "float")
    ],
)
def test_matmul_nbits_is_exact_per_element(bits: int, zero_points: str) -> None:
    rows, k, n, block_size = 3, 40, 5, 16
    blocks = -(-k // block_size)
    rng = np.random.default_rng(2)
    quantized = rng.integers(0, 2**bits, (n, blocks * block_size))
    per_byte = 8 // bits
    packed = np.zeros((n, blocks * block_size // per_byte), np.uint8)
    for index in range(per_byte):
        packed |= (quantized[:, index::per_byte] << (bits * index)).astype(np.uint8)
    scales = rng.uniform(0.01, 0.1, (n, blocks)).astype(np.float32)
    constants = {
        "b": packed.reshape(n, blocks, -1),
        "scales": scales.reshape(-1),
        "bias": rng.uniform(-1, 1, n).astype(np.float32),
    }
    zero = np.full((n, blocks), 2 ** (bits - 1), np.float64)
    inputs = ["a", "b", "scales", "", "", "bias"]
    if zero_points == "packed":
        stored = -(-blocks // per_byte) * per_byte
        zero = rng.integers(0, 2**bits, (n, stored)).astype(np.float64)
        zero_bytes = np.zeros((n, stored // per_byte), np.uint8)
        for index in range(per_byte):
            zero_bytes |= (
                zero[:, index::per_byte].astype(np.uint8) << (bits * index)
            ).astype(np.uint8)
        zero = zero[:, :blocks]
        constants["zp"] = zero_bytes.reshape(-1)
        inputs[3] = "zp"
    elif zero_points == "float":
        zero = rng.uniform(0, 2**bits, (n, blocks)).astype(np.float32)
        constants["zp"] = zero.reshape(-1)
        inputs[3] = "zp"
    node = helper.make_node(
        "MatMulNBits",
        inputs,
        ["y"],
        domain=_MICROSOFT,
        K=k,
        N=n,
        bits=bits,
        block_size=block_size,
    )
    bounds = _check(node, {"a": ((rows, k), -1.0, 1.0)}, constants)
    weights = (
        (
            quantized.reshape(n, blocks, block_size)
            - np.asarray(zero, np.float64)[..., None]
        )
        * scales[..., None]
    ).reshape(n, -1)[:, :k]
    largest = np.abs(weights).sum(axis=1) + constants["bias"]
    assert bounds["y"][1] == pytest.approx(largest.max(), rel=1e-6)
