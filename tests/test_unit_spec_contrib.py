"""Interval rules of the ops of ONNX Runtime exports (``sound_contrib.py``),
against ONNX Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from unit_spec_bounds import checked_bounds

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


# -- MultiHeadAttention ------------------------------------------------------------

_MHA = (1, 3, 2, 4)  # batch, length, heads, head size


def _mha_ranges(**extra) -> dict:
    batch, length, heads, size = _MHA
    hidden = heads * size
    return {
        "q": ((batch, length, hidden), np.float32, -1.0, 1.0),
        "k": ((batch, 5, hidden), np.float32, -2.0, 1.0),
        "v": ((batch, 5, hidden), np.float32, 0.5, 2.0),
    } | extra


def _mha(inputs: list[str], outputs=("y",), **attributes) -> onnx.NodeProto:
    return helper.make_node(
        "MultiHeadAttention",
        inputs,
        list(outputs),
        domain=_MICROSOFT,
        num_heads=_MHA[2],
        **attributes,
    )


@pytest.mark.parametrize("unidirectional", [0, 1])
def test_multi_head_attention_within_the_values(unidirectional) -> None:
    from unit_spec_bounds import checked_bounds

    node = _mha(["q", "k", "v"], unidirectional=unidirectional, scale=0.7)
    bounds = checked_bounds([node], _mha_ranges())
    assert bounds == {"y": (0.5, 2.0)}


def test_multi_head_attention_adds_the_bias_and_the_past() -> None:
    from unit_spec_bounds import checked_bounds

    batch, length, heads, size = _MHA
    hidden = heads * size
    bias = np.concatenate(
        [np.zeros(hidden), np.full(hidden, 0.25), np.full(hidden, -0.5)]
    ).astype(np.float32)
    node = _mha(
        ["q", "k", "v", "bias", "", "", "past_k", "past_v"],
        ["y", "present_k", "present_v"],
    )
    ranges = _mha_ranges(
        past_k=((batch, heads, 2, size), np.float32, -3.0, 0.0),
        past_v=((batch, heads, 2, size), np.float32, 3.0, 4.0),
    )
    bounds = checked_bounds([node], ranges, {"bias": bias})
    assert bounds == {
        "y": (0.0, 4.0),
        "present_k": (-3.0, 1.25),
        "present_v": (0.0, 4.0),
    }


def test_multi_head_attention_with_a_mask_includes_zero() -> None:
    from unit_spec_bounds import checked_bounds

    node = _mha(["q", "k", "v", "", "mask"])
    ranges = _mha_ranges(mask=((1, 5), np.int32, 0.0, 1.0))
    assert checked_bounds([node], ranges) == {"y": (0.0, 2.0)}


def test_multi_head_attention_with_keys_per_head() -> None:
    from unit_spec_bounds import checked_bounds

    batch, length, heads, size = _MHA
    node = _mha(["q", "k", "v"])
    ranges = _mha_ranges(
        k=((batch, heads, 5, size), np.float32, -2.0, 1.0),
        v=((batch, heads, 5, size), np.float32, 0.5, 2.0),
    )
    assert checked_bounds([node], ranges) == {"y": (0.5, 2.0)}


def test_multi_head_attention_with_packed_inputs_has_no_bound() -> None:
    """ONNX Runtime does not run packed keys and values on the CPU."""
    batch, length, heads, size = _MHA
    node = _mha(["q", "kv"])
    graph = helper.make_graph([node], "g", [], [])
    bounds = sound_bounds(
        graph,
        {"q": (-1.0, 1.0), "kv": (-1.0, 3.0)},
        {},
        {"q": (batch, length, heads * size), "kv": (batch, 5, heads, 2, size)},
        {"q": "float", "kv": "float", "y": "float"},
        21,
    )
    assert "y" not in bounds


# -- simple and fused contrib ops -------------------------------------------------


def test_contrib_trilu() -> None:
    node = helper.make_node("Trilu", ["x", "k"], ["y"], domain=_MICROSOFT, upper=0)
    ranges = {"x": ((3, 4), np.float32, 1.0, 2.0)}
    constants = {"k": np.asarray(1, np.int64)}
    assert checked_bounds([node], ranges, constants)["y"] == (0.0, 2.0)


@pytest.mark.parametrize("axis", [0, -1, 2])
def test_expand_dims(axis) -> None:
    node = helper.make_node("ExpandDims", ["x", "axis"], ["y"], domain=_MICROSOFT)
    # ONNX Runtime crashes on a constant axis.
    ranges = {
        "x": ((2, 3), np.float32, -2.0, 3.0),
        "axis": ((), np.int32, axis, axis),
    }
    assert checked_bounds([node], ranges)["y"] == (-2.0, 3.0)


def test_matmul_integer16() -> None:
    node = helper.make_node("MatMulInteger16", ["a", "b"], ["y"], domain=_MICROSOFT)
    ranges = {
        "a": ((2, 3), np.int16, -100, 50),
        "b": ((3, 4), np.int16, -20, 30),
    }
    # Midpoint-radius form: exact only where one factor is a constant.
    bound = checked_bounds([node], ranges, types={"y": np.int32})["y"]
    assert bound == (-9000.0, 8250.0)


@pytest.mark.parametrize(("trans_a", "trans_b"), [(0, 0), (1, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize("alpha", [1.0, -0.5])
def test_fused_matmul(trans_a, trans_b, alpha) -> None:
    node = helper.make_node(
        "FusedMatMul",
        ["a", "b"],
        ["y"],
        domain=_MICROSOFT,
        alpha=alpha,
        transA=trans_a,
        transB=trans_b,
    )
    a_shape = (2, 3, 4) if trans_a else (2, 4, 3)
    b_shape = (5, 3) if trans_b else (3, 5)
    ranges = {
        "a": (a_shape, np.float32, -1.0, 2.0),
        "b": (b_shape, np.float32, 0.5, 1.0),
    }
    assert checked_bounds([node], ranges)["y"] is not None


@pytest.mark.parametrize(
    ("activation", "params"),
    [
        ("Relu", None),
        ("Tanh", None),
        ("Sigmoid", None),
        ("LeakyRelu", [0.1]),
        ("HardSigmoid", [0.3, 0.4]),
        ("Clip", [-0.5, 1.5]),
    ],
)
@pytest.mark.parametrize("with_z", [False, True])
def test_fused_conv(activation, params, with_z) -> None:
    attributes = {"activation": activation, "kernel_shape": [3, 3], "pads": [1] * 4}
    if params is not None:
        attributes["activation_params"] = params
    inputs = ["x", "w", "b", "z" if with_z else ""]
    node = helper.make_node("FusedConv", inputs, ["y"], domain=_MICROSOFT, **attributes)
    rng = np.random.default_rng(1)
    constants = {
        "w": rng.uniform(-0.5, 0.5, (2, 3, 3, 3)).astype(np.float32),
        "b": np.asarray([0.1, -0.2], np.float32),
    }
    ranges = {"x": ((1, 3, 5, 5), np.float32, -1.0, 2.0)}
    if with_z:
        ranges["z"] = ((1, 2, 5, 5), np.float32, -0.5, 0.5)
    assert checked_bounds([node], ranges, constants)["y"] is not None


@pytest.mark.parametrize("masked", [False, True])
def test_maxpool_with_mask(masked) -> None:
    node = helper.make_node(
        "MaxpoolWithMask",
        ["x", "mask"],
        ["y"],
        domain=_MICROSOFT,
        kernel_shape=[2, 2],
        strides=[2, 2],
    )
    ranges = {"x": ((1, 2, 4, 4), np.float32, -2.0, 3.0)}
    mask = np.ones((1, 2, 4, 4), np.int32)
    if masked:
        mask[0, 0, :2, :2] = 0
    bounds = checked_bounds([node], ranges, {"mask": mask})
    assert bounds == ({} if masked else {"y": (-2.0, 3.0)})


def test_nhwc_max_pool() -> None:
    node = helper.make_node(
        "NhwcMaxPool", ["x"], ["y"], domain=_MICROSOFT, kernel_shape=[2, 2]
    )
    ranges = {"x": ((1, 4, 4, 3), np.uint8, 10, 200)}
    assert checked_bounds([node], ranges, types={"y": np.uint8})["y"] == (10, 200)


@pytest.mark.parametrize("past", [False, True])
@pytest.mark.parametrize("unidirectional", [0, 1])
@pytest.mark.parametrize("mask", [False, True])
def test_contrib_attention(past, unidirectional, mask) -> None:
    batch, length, hidden, heads, past_length = 2, 3, 8, 2, 4
    rng = np.random.default_rng(2)
    constants = {
        "w": rng.uniform(-0.5, 0.5, (hidden, 3 * hidden)).astype(np.float32),
        "bias": rng.uniform(-0.1, 0.1, (3 * hidden,)).astype(np.float32),
    }
    ranges = {"x": ((batch, length, hidden), np.float32, -1.0, 1.0)}
    total = length + (past_length if past else 0)
    if past:
        size = hidden // heads
        ranges["past"] = ((2, batch, heads, past_length, size), np.float32, -2.0, 2.0)
    if mask:
        constants["mask"] = np.asarray([[1] * total, [1] * (total - 1) + [0]], np.int32)
    node = helper.make_node(
        "Attention",
        ["x", "w", "bias", "mask" if mask else "", "past" if past else ""],
        ["y", "present"] if past else ["y"],
        domain=_MICROSOFT,
        num_heads=heads,
        unidirectional=unidirectional,
    )
    bounds = checked_bounds([node], ranges, constants, samples=40)
    assert set(bounds) == ({"y", "present"} if past else {"y"})


def _embedding_tables(hidden: int = 6) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    return {
        "word": rng.uniform(-1.0, 1.0, (10, hidden)).astype(np.float32),
        "position": rng.uniform(-0.5, 0.5, (8, hidden)).astype(np.float32),
        "segment": rng.uniform(-0.2, 0.2, (2, hidden)).astype(np.float32),
        "gamma": rng.uniform(0.5, 1.5, (hidden,)).astype(np.float32),
        "beta": rng.uniform(-0.1, 0.1, (hidden,)).astype(np.float32),
    }


@pytest.mark.parametrize("position_ids", [False, True])
def test_embed_layer_normalization(position_ids) -> None:
    inputs = ["ids", "segments", "word", "position", "segment", "gamma", "beta"]
    inputs += ["mask", "position_ids" if position_ids else ""]
    node = helper.make_node(
        "EmbedLayerNormalization",
        inputs,
        ["y", "mask_index", "sum"],
        domain=_MICROSOFT,
        epsilon=1e-5,
        mask_index_type=1,
    )
    ranges = {
        "ids": ((2, 5), np.int32, 0, 9),
        "segments": ((2, 5), np.int32, 0, 1),
        "mask": ((2, 5), np.int32, 0, 1),
    }
    if position_ids:
        ranges["position_ids"] = ((2, 5), np.int32, 0, 7)
    types = {"mask_index": np.int32}
    bounds = checked_bounds([node], ranges, _embedding_tables(), types=types)
    assert set(bounds) == {"y", "mask_index", "sum"}
    assert bounds["mask_index"] == (0.0, 5.0)


@pytest.mark.parametrize("bits", [8, 4])
def test_group_query_attention_with_a_quantized_cache(bits) -> None:
    """With a past: ONNX Runtime types the present by it."""
    batch, length, heads, kv_heads, size, past_length = 1, 3, 4, 2, 16, 5
    total = past_length + length
    cache_size = size if bits == 8 else size // 2
    cache_type = np.int8 if bits == 8 else np.uint8
    constants = {
        "seqlens_k": np.array([total - 1], np.int32),
        "total": np.array(total, np.int32),
        "k_scale": np.array([0.05], np.float32),
        "v_scale": np.array([0.3], np.float32),
    }
    ranges = {
        "q": ((batch, length, heads * size), np.float32, -1.0, 1.0),
        "k": ((batch, length, kv_heads * size), np.float32, -2.0, 1.0),
        "v": ((batch, length, kv_heads * size), np.float32, 0.5, 2.0),
    }
    shape = (batch, kv_heads, past_length, cache_size)
    low, high = (-20, 30) if bits == 8 else (0, 255)
    ranges["past_k"] = (shape, cache_type, low, high)
    ranges["past_v"] = (shape, cache_type, low, high)
    inputs = ["q", "k", "v", "past_k", "past_v"]
    inputs += ["seqlens_k", "total", "", "", "", "", "", "k_scale", "v_scale"]
    node = helper.make_node(
        "GroupQueryAttention",
        inputs,
        ["y", "present_k", "present_v"],
        domain=_MICROSOFT,
        num_heads=heads,
        kv_num_heads=kv_heads,
        k_quant_type="PER_TENSOR",
        v_quant_type="PER_TENSOR",
        kv_cache_bit_width=bits,
    )
    types = {"present_k": cache_type, "present_v": cache_type}
    bounds = checked_bounds([node], ranges, constants, types=types, samples=40)
    assert set(bounds) == {"y", "present_k", "present_v"}


@pytest.mark.parametrize(("batch_a", "batch_b"), [(1, 0), (0, 1), (1, 1)])
def test_fused_matmul_transposes_the_batch(batch_a, batch_b) -> None:
    node = helper.make_node(
        "FusedMatMul",
        ["a", "b"],
        ["y"],
        domain=_MICROSOFT,
        transBatchA=batch_a,
        transBatchB=batch_b,
    )
    # op(A) is (3, 4, 2, 5), op(B) is (3, 4, 5, 6); the batches differ in
    # their ranges, so a wrong order of the axes misses the outputs.
    a_shape = (2, 3, 4, 5) if batch_a else (3, 4, 2, 5)
    b_shape = (5, 3, 4, 6) if batch_b else (3, 4, 5, 6)
    rng = np.random.default_rng(5)
    constants = {"b": rng.uniform(-1.0, 1.0, b_shape).astype(np.float32)}
    ranges = {"a": (a_shape, np.float32, -1.0, 2.0)}
    assert checked_bounds([node], ranges, constants)["y"] is not None


def test_fused_matmul_of_vectors_ignores_the_transposes() -> None:
    node = helper.make_node(
        "FusedMatMul", ["a", "b"], ["y"], domain=_MICROSOFT, transA=1, transB=1
    )
    ranges = {
        "a": ((3,), np.float32, -1.0, 2.0),
        "b": ((3,), np.float32, 0.5, 1.0),
    }
    # Midpoint-radius form: exact only where one factor is a constant.
    assert checked_bounds([node], ranges)["y"] == (-3.75, 6.0)


def test_embed_layer_normalization_counts_the_ones_of_the_mask() -> None:
    inputs = ["ids", "segments", "word", "position", "segment", "gamma", "beta"]
    node = helper.make_node(
        "EmbedLayerNormalization",
        [*inputs, "mask"],
        ["y", "mask_index"],
        domain=_MICROSOFT,
    )
    ranges = {
        "ids": ((2, 5), np.int32, 0, 9),
        "segments": ((2, 5), np.int32, 0, 1),
        "mask": ((2, 5), np.int32, 2, 3),
    }
    types = {"mask_index": np.int32}
    bounds = checked_bounds([node], ranges, _embedding_tables(), types=types)
    assert bounds["mask_index"] == (0.0, 0.0)
