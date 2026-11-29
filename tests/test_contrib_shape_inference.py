"""Domain-aware lowering lookup and shape inference for contrib ops."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen.compiler import Compiler
from emx_onnx_cgen.contrib_shape_inference import TensorInfo, infer_contrib_shapes
from emx_onnx_cgen.errors import UnsupportedOpError
from emx_onnx_cgen.lowering.registry import get_lowering
from test_ops import _run_testbench_compare

_OPSETS = [
    helper.make_operatorsetid("", 17),
    helper.make_operatorsetid("com.microsoft", 1),
]


def _model(nodes, inputs, outputs, initializers=()) -> onnx.ModelProto:
    model = helper.make_model(
        helper.make_graph(nodes, "g", inputs, outputs, list(initializers)),
        opset_imports=_OPSETS,
    )
    model.ir_version = 8
    return model


def test_lowering_lookup_is_per_domain() -> None:
    assert get_lowering("SkipLayerNormalization", "com.microsoft") is not None
    # A contrib op name in another domain has no lowering.
    assert get_lowering("SkipLayerNormalization") is None
    assert get_lowering("Relu", "com.microsoft") is None
    assert get_lowering("Relu", "ai.onnx") is get_lowering("Relu")
    # Ops supported in both domains.
    assert get_lowering("RotaryEmbedding", "com.microsoft") is not None
    assert get_lowering("RotaryEmbedding") is not None


def test_contrib_op_in_the_default_domain_is_rejected() -> None:
    hidden = [2, 3, 4]
    node = helper.make_node(
        "SkipLayerNormalization", ["x", "skip", "gamma"], ["y"]
    )  # missing domain="com.microsoft"
    model = _model(
        [node],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, hidden),
            helper.make_tensor_value_info("skip", TensorProto.FLOAT, hidden),
            helper.make_tensor_value_info("gamma", TensorProto.FLOAT, [4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, hidden)],
    )
    with pytest.raises(UnsupportedOpError, match="SkipLayerNormalization"):
        Compiler().compile(model)


def test_rules_keep_symbolic_dims() -> None:
    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["n"]),
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            ["n", "x", "scale"],
            ["s", "", "", "sum"],
            domain="com.microsoft",
        ),
        helper.make_node(
            "MatMulNBits",
            ["s", "w", "w_scale"],
            ["m"],
            domain="com.microsoft",
            K=8,
            N=6,
            bits=4,
            block_size=16,
        ),
    ]
    model = _model(
        nodes,
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 8]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("w", TensorProto.UINT8, [6, 1, 8]),
            helper.make_tensor_value_info("w_scale", TensorProto.FLOAT, [6]),
        ],
        [helper.make_tensor_value_info("m", TensorProto.FLOAT, None)],
    )
    model, added = infer_contrib_shapes(model)
    assert added
    types = {
        value.name: [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param
            for dim in value.type.tensor_type.shape.dim
        ]
        for value in model.graph.value_info
    }
    assert types == {
        "n": ["batch", "seq", 8],
        "s": ["batch", "seq", 8],
        "sum": ["batch", "seq", 8],
    }
    # A graph output declared without a shape gets it in place.
    output = model.graph.output[0]
    assert [
        dim.dim_value if dim.HasField("dim_value") else dim.dim_param
        for dim in output.type.tensor_type.shape.dim
    ] == ["batch", "seq", 6]


@pytest.mark.parametrize(
    ("data_type", "bits", "data_dims", "expected"),
    [
        # 8 bit: one value per byte (Gemma 3 embedding).
        (TensorProto.UINT8, 8, (262, 640), ("batch", "seq", 640)),
        # 4 bit packed two per byte: twice as long on the quantize axis.
        (TensorProto.UINT8, 4, (262, 320), ("batch", "seq", 640)),
    ],
)
def test_gather_block_quantized_rule_keeps_symbolic_dims(
    data_type: int, bits: int, data_dims: tuple, expected: tuple
) -> None:
    from emx_onnx_cgen.contrib_shape_inference import _RULES

    node = helper.make_node(
        "GatherBlockQuantized",
        ["data", "ids", "scales"],
        ["y"],
        domain="com.microsoft",
        bits=bits,
        block_size=32,
        gather_axis=0,
        quantize_axis=1,
    )
    rule = _RULES[("com.microsoft", "GatherBlockQuantized")]
    data = TensorInfo(data_type, data_dims)
    ids = TensorInfo(TensorProto.INT64, ("batch", "seq"))
    scales = TensorInfo(TensorProto.FLOAT, (262, 20))
    assert rule(node, [data, ids, scales]) == [TensorInfo(TensorProto.FLOAT, expected)]


def test_gather_block_quantized_defaults_match_onnxruntime() -> None:
    """No attributes: bits 4, block_size 128, quantize_axis 1 as in ORT."""

    rng = np.random.default_rng(0)
    data = numpy_helper.from_array(
        rng.integers(0, 255, size=(10, 64), dtype=np.uint8), "data"
    )
    scales = numpy_helper.from_array(
        rng.uniform(0.01, 0.1, size=(10, 1)).astype(np.float32), "scales"
    )
    node = helper.make_node(
        "GatherBlockQuantized", ["data", "ids", "scales"], ["g"], domain="com.microsoft"
    )
    model = _model(
        [node, helper.make_node("Relu", ["g"], ["y"])],
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [data, scales],
    )
    _run_testbench_compare(model)


def test_group_query_attention_rule_types_the_attention_output() -> None:
    node = helper.make_node(
        "GroupQueryAttention",
        ["q", "k", "v"],
        ["out", "present_k", "present_v"],
        domain="com.microsoft",
        num_heads=4,
        kv_num_heads=2,
    )
    from emx_onnx_cgen.contrib_shape_inference import _RULES

    rule = _RULES[("com.microsoft", "GroupQueryAttention")]
    query = TensorInfo(TensorProto.FLOAT, ("batch", "seq", 32))
    value = TensorInfo(TensorProto.FLOAT, ("batch", "seq", 16))
    assert rule(node, [query, value, value]) == [
        TensorInfo(TensorProto.FLOAT, ("batch", "seq", 32))
    ]


def test_untyped_contrib_chain_matches_onnxruntime() -> None:
    """No value_info inside the graph: types must flow through contrib ops."""

    hidden = [2, 3, 8]
    gamma = numpy_helper.from_array(np.linspace(0.5, 1.5, 8, dtype=np.float32), "gamma")
    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["x", "gamma"], ["n"]),
        helper.make_node("FastGelu", ["n"], ["g"], domain="com.microsoft"),
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            ["g", "x", "gamma"],
            ["s", "", "", "sum"],
            domain="com.microsoft",
        ),
        # A standard op behind the contrib ops needs their shapes.
        helper.make_node("Transpose", ["s"], ["t"], perm=[0, 2, 1]),
        helper.make_node("Add", ["sum", "x"], ["y"]),
    ]
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, hidden)],
        [
            helper.make_tensor_value_info("t", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, None),
        ],
        [gamma],
    )
    _run_testbench_compare(model)


def test_partial_value_info_is_completed_in_place() -> None:
    nodes = [helper.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["n"])]
    model = _model(
        nodes,
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["seq", 8]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, [8]),
        ],
        [helper.make_tensor_value_info("n", TensorProto.FLOAT, None)],
    )
    model.graph.output[0].name = "out"
    model.graph.node[0].output[0] = "n"
    model.graph.node.append(helper.make_node("Relu", ["n"], ["out"]))
    model.graph.value_info.append(
        helper.make_tensor_value_info("n", TensorProto.FLOAT, None)
    )
    model, added = infer_contrib_shapes(model)
    assert added
    entries = [value for value in model.graph.value_info if value.name == "n"]
    assert len(entries) == 1
    assert [
        dim.dim_value if dim.HasField("dim_value") else dim.dim_param
        for dim in entries[0].type.tensor_type.shape.dim
    ] == ["seq", 8]


def test_types_flow_through_alternating_contrib_and_onnx_ops() -> None:
    """contrib -> Transpose -> contrib needs two rounds with ONNX inference."""

    gamma = numpy_helper.from_array(np.ones(3, dtype=np.float32), "gamma")
    nodes = [
        helper.make_node("FastGelu", ["x"], ["g"], domain="com.microsoft"),
        helper.make_node("Transpose", ["g"], ["t"], perm=[0, 2, 1]),
        helper.make_node("SimplifiedLayerNormalization", ["t", "gamma"], ["n"]),
        helper.make_node("Relu", ["n"], ["y"]),
    ]
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [gamma],
    )
    _run_testbench_compare(model)


def test_types_flow_through_many_contrib_onnx_alternations() -> None:
    """Each layer alternates contrib and ONNX ops, as in a decoder.

    Every round of ONNX inference and contrib rules gets one stage further;
    30 stages need more rounds than the old fixed limit (4 rounds in each of
    the 5 inference passes of the import).
    """

    nodes = []
    value = "x"
    for stage in range(30):
        gelu, transposed = f"g{stage}", f"t{stage}"
        nodes.append(
            helper.make_node("FastGelu", [value], [gelu], domain="com.microsoft")
        )
        nodes.append(
            helper.make_node("Transpose", [gelu], [transposed], perm=[0, 2, 1])
        )
        value = transposed
    nodes.append(helper.make_node("Relu", [value], ["y"]))
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
    )
    _run_testbench_compare(model)


def test_unknown_dims_are_improved_and_stale_shapes_dropped() -> None:
    """A contrib output typed with unk__N gets the real dim once known."""

    from emx_onnx_cgen.contrib_shape_inference import drop_unknown_value_info

    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["n"]),
        helper.make_node("Relu", ["n"], ["r"]),
    ]
    model = _model(
        nodes,
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "s", 8]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, [8]),
        ],
        [helper.make_tensor_value_info("r", TensorProto.FLOAT, None)],
    )
    model.graph.value_info.append(
        helper.make_tensor_value_info("n", TensorProto.FLOAT, [1, "unk__0", 8])
    )
    model, added = infer_contrib_shapes(model)
    assert added
    (entry,) = [value for value in model.graph.value_info if value.name == "n"]
    assert [d.dim_param or d.dim_value for d in entry.type.tensor_type.shape.dim] == [
        1,
        "s",
        8,
    ]
    # A standard op's value_info with an unknown dim is dropped for re-inference.
    model.graph.value_info.append(
        helper.make_tensor_value_info("r_stale", TensorProto.FLOAT, [1, "unk__1", 8])
    )
    model.graph.node.append(helper.make_node("Relu", ["r"], ["r_stale"]))
    model = drop_unknown_value_info(model)
    assert "r_stale" not in {value.name for value in model.graph.value_info}
    assert "n" in {value.name for value in model.graph.value_info}
