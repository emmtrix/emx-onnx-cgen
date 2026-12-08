"""Kernels whose tensors have a named dynamic dimension (``dim_param``).

Each model is the smallest graph for one pattern of the Qwen2.5-0.5B decoder
(onnx-community/Qwen2.5-0.5B-Instruct) with a dynamic ``past_sequence_length``.
ONNX shape inference already names every dimension here, so these models test
lowering and code generation only; the generated code must use the runtime
dimension wherever the shape is dynamic and match ONNX Runtime for several
sizes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import onnx
import pytest
import sympy
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.errors import ShapeInferenceError
from emx_onnx_cgen.ir.op_base import BroadcastingOpBase
from emx_onnx_cgen.lowering.common import _shape_values_from_input
from emx_onnx_cgen.onnx_import import import_onnx


def _make_model(nodes, inputs, outputs, initializers=()) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "dynamic_dim_graph", inputs, outputs, list(initializers)
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _float(name: str, shape: list) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _kv_cache_concat_model() -> onnx.ModelProto:
    """``present = Concat(past, new, axis=1)``: the KV cache grows by one."""

    return _make_model(
        [helper.make_node("Concat", ["past", "new"], ["present"], axis=1)],
        [_float("past", [2, "p", 3]), _float("new", [2, 1, 3])],
        [_float("present", [2, "p + 1", 3])],
    )


def _attention_matmul_model() -> onnx.ModelProto:
    """``probs @ values`` reduces over the dynamic KV length."""

    return _make_model(
        [helper.make_node("MatMul", ["probs", "values"], ["out"])],
        [_float("probs", [2, 1, "n"]), _float("values", [2, "n", 4])],
        [_float("out", [2, 1, 4])],
    )


def _repeat_kv_expand_model() -> onnx.ModelProto:
    """``Expand`` of the KV heads; the dynamic axis is kept (target dim 1)."""

    target = numpy_helper.from_array(np.array([2, 3, 1, 4], dtype=np.int64), "target")
    return _make_model(
        [helper.make_node("Expand", ["kv", "target"], ["out"])],
        [_float("kv", [2, 1, "n", 4])],
        [_float("out", [2, 3, "n", 4])],
        [target],
    )


def _mask_from_shape_model() -> onnx.ModelProto:
    """``x + ConstantOfShape(Shape(x))`` and an Unsqueeze, as for the causal mask."""

    axes = numpy_helper.from_array(np.array([0], dtype=np.int64), "axes")
    one = helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
    return _make_model(
        [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("ConstantOfShape", ["x_shape"], ["ones"], value=one),
            helper.make_node("Add", ["x", "ones"], ["shifted"]),
            helper.make_node("Unsqueeze", ["shifted", "axes"], ["y"]),
        ],
        [_float("x", [2, "n"])],
        [_float("y", [1, 2, "n"])],
        [axes],
    )


def _where_with_scalar_model() -> onnx.ModelProto:
    """``Where(x > 0, x, 0)`` broadcasts a scalar against a dynamic shape."""

    zero = numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero")
    return _make_model(
        [
            helper.make_node("Greater", ["x", "zero"], ["positive"]),
            helper.make_node("Where", ["positive", "x", "zero"], ["y"]),
        ],
        [_float("x", [1, "n"])],
        [_float("y", [1, "n"])],
        [zero],
    )


def _colliding_dim_names_model() -> onnx.ModelProto:
    """``n + 1`` and ``n - 1`` both sanitize to ``n_1`` (no plain ``n`` dim)."""

    return _make_model(
        [
            helper.make_node("Relu", ["x"], ["x_out"]),
            helper.make_node("Relu", ["y"], ["y_out"]),
        ],
        [_float("x", ["n + 1"]), _float("y", ["n - 1"])],
        [_float("x_out", ["n + 1"]), _float("y_out", ["n - 1"])],
    )


def _tensor_named_like_dim_model() -> onnx.ModelProto:
    """Input tensor ``p`` with dim ``p``: the parameter is renamed to ``p_dim``."""

    return _make_model(
        [helper.make_node("Concat", ["p", "new"], ["present"], axis=0)],
        [_float("p", ["p", 3]), _float("new", [1, 3])],
        [_float("present", ["p + 1", 3])],
    )


def _gqa_separate_kv_cache_model(
    *, bias: bool = False, total: str = "total_sequence_length"
) -> onnx.ModelProto:
    """ORT GenAI decode step: GQA with past and present of different lengths.

    The lengths come from the attention mask as in the exports: ``total`` is a
    scalar from ``Shape``, ``seqlens_k`` is ``total - 1``. With ``bias``, an
    attention_bias [1, 1, 1, total] as Gemma 3 passes its padding mask; its
    key axis is spelled ``past + 1`` and present's ``past+1``.
    """

    batch, heads, kv_heads, head = 1, 4, 2, 8
    one = numpy_helper.from_array(np.array(1, dtype=np.int64), "one")
    axes = numpy_helper.from_array(np.array([0], dtype=np.int64), "axes")
    nodes = [
        helper.make_node("Shape", ["mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "one"], ["total64"], axis=0),
        helper.make_node("Cast", ["total64"], ["total"], to=TensorProto.INT32),
        helper.make_node("Sub", ["total64", "one"], ["last64"]),
        helper.make_node("Unsqueeze", ["last64", "axes"], ["last64_1d"]),
        helper.make_node("Cast", ["last64_1d"], ["seqlens"], to=TensorProto.INT32),
        helper.make_node(
            "GroupQueryAttention",
            ["q", "k", "v", "past_k", "past_v", "seqlens", "total"]
            + (["", "", "", "bias"] if bias else []),
            ["out", "present_k", "present_v"],
            domain="com.microsoft",
            num_heads=heads,
            kv_num_heads=kv_heads,
        ),
    ]
    cache = [batch, kv_heads, "past", head]
    present = [batch, kv_heads, "past+1" if bias else total, head]
    graph = helper.make_graph(
        nodes,
        "gqa_separate_kv_cache",
        [
            _float("q", [batch, 1, heads * head]),
            _float("k", [batch, 1, kv_heads * head]),
            _float("v", [batch, 1, kv_heads * head]),
            _float("past_k", cache),
            _float("past_v", cache),
            helper.make_tensor_value_info(
                "mask", TensorProto.INT64, [batch, "past + 1" if bias else total]
            ),
            *([_float("bias", [batch, 1, 1, "past + 1"])] if bias else []),
        ],
        [
            _float("out", [batch, 1, heads * head]),
            _float("present_k", present),
            _float("present_v", present),
        ],
        [one, axes],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 14),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


def _mask_reduce_sum_model() -> onnx.ModelProto:
    """``ReduceSum(attention_mask)`` over the dynamic axis, as GQA exports do."""

    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    return _make_model(
        [helper.make_node("ReduceSum", ["mask", "axes"], ["lengths"], keepdims=1)],
        [helper.make_tensor_value_info("mask", TensorProto.INT64, [1, "n"])],
        [helper.make_tensor_value_info("lengths", TensorProto.INT64, [1, 1])],
        [axes],
    )


def _reduce_mean_dynamic_axis_model() -> onnx.ModelProto:
    """``ReduceMean`` divides by the runtime length of the reduced axis."""

    return _make_model(
        [helper.make_node("ReduceMean", ["x"], ["y"], axes=[1], keepdims=0)],
        [_float("x", [2, "n"])],
        [_float("y", [2])],
    )


def _reduce_mean_derived_dim_model() -> onnx.ModelProto:
    """``ReduceMean`` over ``n + 1`` and a static axis: the count is a product."""

    return _make_model(
        [
            helper.make_node("Relu", ["n_input"], ["n_output"]),
            helper.make_node("ReduceMean", ["x"], ["y"], axes=[1, 2], keepdims=0),
        ],
        [_float("n_input", ["n"]), _float("x", [2, "n + 1", 3])],
        [_float("n_output", ["n"]), _float("y", [2])],
    )


def _reduce_max_keeps_dynamic_axis_model() -> onnx.ModelProto:
    """``ReduceMax`` over a static axis keeps the dynamic one in the output."""

    return _make_model(
        [helper.make_node("ReduceMax", ["x"], ["y"], axes=[0], keepdims=1)],
        [_float("x", [3, "n"])],
        [_float("y", [1, "n"])],
    )


def _reduce_shifts_dynamic_axis_model() -> onnx.ModelProto:
    """``keepdims=0`` moves the dynamic axis of an intermediate tensor to axis 0."""

    return _make_model(
        [
            helper.make_node("ReduceMax", ["x"], ["reduced"], axes=[0], keepdims=0),
            helper.make_node("Relu", ["reduced"], ["y"]),
        ],
        [_float("x", [3, "n"])],
        [_float("y", ["n"])],
    )


def _reshape_splits_heads_model() -> onnx.ModelProto:
    """Reshape(x[1, s, 8], [0, -1, 4]) has 2 * s rows; a RMS norm per head."""

    to_heads = numpy_helper.from_array(np.array([0, -1, 4], dtype=np.int64), "heads")
    back = numpy_helper.from_array(np.array([0, -1, 8], dtype=np.int64), "back")
    return _make_model(
        [
            helper.make_node("Reshape", ["x", "heads"], ["per_head"]),
            helper.make_node("Relu", ["per_head"], ["relu"]),
            helper.make_node("Reshape", ["relu", "back"], ["y"]),
        ],
        [_float("x", [1, "s", 8])],
        [_float("y", [1, "s", 8])],
        [to_heads, back],
    )


def _contrib_model(nodes, inputs, outputs, initializers=()) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "prefill_graph", inputs, outputs, list(initializers)
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 14),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


def _rms_norms_over_runtime_rows_model() -> onnx.ModelProto:
    """Prefill: the norms of every token, with s tokens."""

    scale = numpy_helper.from_array(np.linspace(0.5, 1.5, 8, dtype=np.float32), "scale")
    return _contrib_model(
        [
            helper.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["n"]),
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                ["n", "x", "scale"],
                ["y", "", "", "sum"],
                domain="com.microsoft",
            ),
        ],
        [_float("x", [1, "s", 8])],
        [_float("y", [1, "s", 8]), _float("sum", [1, "s", 8])],
        [scale],
    )


def _quantized_matmul_over_runtime_rows_model() -> onnx.ModelProto:
    """DynamicQuantizeLinear + MatMulInteger as in int8 decoder exports."""

    weight = numpy_helper.from_array(
        np.arange(-16, 16, dtype=np.int8).reshape(8, 4), "weight"
    )
    zero = numpy_helper.from_array(np.array(0, dtype=np.int8), "weight_zero")
    return _make_model(
        [
            helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xz"]),
            helper.make_node(
                "MatMulInteger", ["xq", "weight", "xz", "weight_zero"], ["acc"]
            ),
            helper.make_node("Cast", ["acc"], ["accf"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["accf", "xs"], ["y"]),
        ],
        [_float("x", [1, "s", 8])],
        [_float("y", [1, "s", 4])],
        [weight, zero],
    )


def _embedding_runtime_tokens_model() -> onnx.ModelProto:
    table = numpy_helper.from_array(
        np.arange(40, dtype=np.float32).reshape(10, 4), "table"
    )
    return _make_model(
        [helper.make_node("Gather", ["table", "ids"], ["y"], axis=0)],
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, "s"])],
        [_float("y", [1, "s", 4])],
        [table],
    )


def _rotary_runtime_tokens_model() -> onnx.ModelProto:
    """com.microsoft.RotaryEmbedding over s tokens (position_ids [1, s])."""

    angles = np.linspace(0.0, 2.0, 32, dtype=np.float32).reshape(8, 4)
    cos = numpy_helper.from_array(np.cos(angles), "cos")
    sin = numpy_helper.from_array(np.sin(angles), "sin")
    return _contrib_model(
        [
            helper.make_node(
                "RotaryEmbedding",
                ["x", "positions", "cos", "sin"],
                ["y"],
                domain="com.microsoft",
                num_heads=2,
            )
        ],
        [
            _float("x", [1, "s", 16]),
            helper.make_tensor_value_info("positions", TensorProto.INT64, [1, "s"]),
        ],
        [_float("y", [1, "s", 16])],
        [cos, sin],
    )


def _range_from_past_model() -> onnx.ModelProto:
    """Positions Range(p, p + s): length s although the start is symbolic."""

    index = numpy_helper.from_array(np.array(1, dtype=np.int64), "index")
    one = numpy_helper.from_array(np.array(1, dtype=np.int64), "one")
    return _make_model(
        [
            helper.make_node("Shape", ["past"], ["past_shape"]),
            helper.make_node("Gather", ["past_shape", "index"], ["start"], axis=0),
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "index"], ["count"], axis=0),
            helper.make_node("Add", ["start", "count"], ["limit"]),
            helper.make_node("Range", ["start", "limit", "one"], ["positions"]),
            helper.make_node("Cast", ["positions"], ["pf"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["x", "pf"], ["y"]),
        ],
        [_float("past", [1, "p"]), _float("x", [1, "s"])],
        [_float("y", [1, "s"])],
        [index, one],
    )


def _gather_last_token_model() -> onnx.ModelProto:
    """Gather(x[1, s, 4], [-1], axis=1): a negative index on a runtime axis."""

    last = numpy_helper.from_array(np.array([-1], dtype=np.int64), "last")
    return _make_model(
        [helper.make_node("Gather", ["x", "last"], ["y"], axis=1)],
        [_float("x", [1, "s", 4])],
        [_float("y", [1, 1, 4])],
        [last],
    )


def _slice_last_two_model() -> onnx.ModelProto:
    """x[:, -2:] on a runtime axis, ends INT64_MAX (int32 idx_t overflow)."""

    inits = [
        numpy_helper.from_array(np.array([-2], dtype=np.int64), "starts"),
        numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "ends"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes"),
    ]
    return _make_model(
        [helper.make_node("Slice", ["x", "starts", "ends", "axes"], ["y"])],
        [_float("x", [2, "n"])],
        [_float("y", [2, 2])],
        inits,
    )


def _slice_mask_to_new_tokens_model() -> onnx.ModelProto:
    """mask[:, -s:] with s from Shape(ids), as the LFM2 conv layers."""

    one = numpy_helper.from_array(np.array(1, dtype=np.int64), "one")
    minus = numpy_helper.from_array(np.array(-1, dtype=np.int64), "minus")
    zero = numpy_helper.from_array(np.array([0], dtype=np.int64), "zero")
    end = numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "end")
    axis = numpy_helper.from_array(np.array([1], dtype=np.int64), "axis")
    return _make_model(
        [
            helper.make_node("Shape", ["ids"], ["ids_shape"]),
            helper.make_node("Gather", ["ids_shape", "one"], ["count"], axis=0),
            helper.make_node("Mul", ["count", "minus"], ["neg"]),
            helper.make_node("Unsqueeze", ["neg", "zero"], ["start"]),
            helper.make_node("Slice", ["mask", "start", "end", "axis"], ["tail"]),
            helper.make_node("Cast", ["tail"], ["tail_f"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["tail_f", "x"], ["y"]),
        ],
        [
            helper.make_tensor_value_info("ids", TensorProto.INT64, [1, "s"]),
            helper.make_tensor_value_info("mask", TensorProto.INT64, [1, "p + s"]),
            _float("x", [1, "s"]),
        ],
        [_float("y", [1, "s"])],
        [one, minus, zero, end, axis],
    )


def _short_conv_with_state_model() -> onnx.ModelProto:
    """LFM2's short conv: past state ++ s new tokens, Conv, last s outputs.

    ``conv[1, 4, s + 3]`` -> depthwise Conv (kernel 3) -> ``[1, 4, s + 1]``
    -> ``[:, :, -s:]``; the new state is ``conv[:, :, -3:]``.
    """

    rng = np.random.default_rng(0)
    weight = numpy_helper.from_array(
        rng.standard_normal((4, 1, 3)).astype(np.float32), "weight"
    )
    one = numpy_helper.from_array(np.array(1, dtype=np.int64), "one")
    minus = numpy_helper.from_array(np.array(-1, dtype=np.int64), "minus")
    zero = numpy_helper.from_array(np.array([0], dtype=np.int64), "zero")
    end = numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "end")
    axis = numpy_helper.from_array(np.array([2], dtype=np.int64), "axis")
    last3 = numpy_helper.from_array(np.array([-3], dtype=np.int64), "last3")
    return _make_model(
        [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "one"], ["count"], axis=0),
            helper.make_node("Mul", ["count", "minus"], ["neg"]),
            helper.make_node("Unsqueeze", ["neg", "zero"], ["start"]),
            helper.make_node("Transpose", ["x"], ["xt"], perm=[0, 2, 1]),
            helper.make_node("Concat", ["past", "xt"], ["joined"], axis=2),
            helper.make_node(
                "Conv", ["joined", "weight"], ["conv"], kernel_shape=[3], group=4
            ),
            helper.make_node("Slice", ["conv", "start", "end", "axis"], ["tail"]),
            helper.make_node("Transpose", ["tail"], ["y"], perm=[0, 2, 1]),
            helper.make_node("Slice", ["joined", "last3", "end", "axis"], ["present"]),
        ],
        [_float("x", [1, "s", 4]), _float("past", [1, 4, 3])],
        [_float("y", [1, "s", 4]), _float("present", [1, 4, 3])],
        [weight, one, minus, zero, end, axis, last3],
    )


def _padded_dilated_conv_model() -> onnx.ModelProto:
    """Conv over a runtime length with pads [1, 2] and dilation 2: s - 1."""

    rng = np.random.default_rng(1)
    weight = numpy_helper.from_array(
        rng.standard_normal((2, 2, 3)).astype(np.float32), "weight"
    )
    return _make_model(
        [
            helper.make_node(
                "Conv",
                ["x", "weight"],
                ["y"],
                kernel_shape=[3],
                pads=[1, 2],
                dilations=[2],
            )
        ],
        [_float("x", [1, 2, "s"])],
        [_float("y", [1, 2, "s - 1"])],
        [weight],
    )


def test_runtime_spatial_length_is_conv_only() -> None:
    # The other conv kernels do not loop to dim names.
    from emx_onnx_cgen.errors import UnsupportedOpError

    model = _padded_dilated_conv_model()
    node = model.graph.node[0]
    node.op_type = "FusedConv"
    node.domain = "com.microsoft"
    node.attribute.append(helper.make_attribute("activation", "Relu"))
    model.opset_import.append(helper.make_operatorsetid("com.microsoft", 1))
    with pytest.raises(UnsupportedOpError, match="needs static spatial dims"):
        Compiler(CompilerOptions()).compile(model)


def _split_runtime_rows_model() -> onnx.ModelProto:
    """Split of a static axis with a runtime axis behind it (LFM2 in_proj)."""

    sizes = numpy_helper.from_array(np.array([2, 2, 2], dtype=np.int64), "sizes")
    return _make_model(
        [helper.make_node("Split", ["x", "sizes"], ["a", "b", "c"], axis=1)],
        [_float("x", [1, 6, "s"])],
        [_float("a", [1, 2, "s"]), _float("b", [1, 2, "s"]), _float("c", [1, 2, "s"])],
        [sizes],
    )


def _last_token_model() -> onnx.ModelProto:
    """hidden[:, -1:] of s >= 1 tokens: length 1 only with the lower bound."""

    inits = [
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "starts"),
        numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "ends"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes"),
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), "two"),
    ]
    return _make_model(
        [
            helper.make_node("Slice", ["x", "starts", "ends", "axes"], ["last"]),
            helper.make_node("Mul", ["last", "two"], ["y"]),
        ],
        [_float("x", [1, "s", 4])],
        [_float("y", [1, 1, 4])],
        inits,
    )


def _einsum_runtime_reduce_model() -> onnx.ModelProto:
    """Einsum summing over a runtime axis: the loop runs to its dim name."""

    return _make_model(
        [helper.make_node("Einsum", ["x", "y"], ["z"], equation="bs,bs->b")],
        [_float("x", [2, "s"]), _float("y", [2, "s"])],
        [_float("z", [2])],
    )


def _einsum_runtime_broadcast_model() -> onnx.ModelProto:
    """An ellipsis dim of size 1 broadcasts against a runtime one."""

    return _make_model(
        [helper.make_node("Einsum", ["x", "y"], ["z"], equation="...i,...i->...i")],
        [_float("x", ["b", 3]), _float("y", [1, 3])],
        [_float("z", ["b", 3])],
    )


_MODELS = {
    "kv_cache_concat": (_kv_cache_concat_model, [{"p": 1}, {"p": 5}]),
    "einsum_runtime_reduce": (_einsum_runtime_reduce_model, [{"s": 1}, {"s": 6}]),
    "einsum_runtime_broadcast": (
        _einsum_runtime_broadcast_model,
        [{"b": 1}, {"b": 4}],
    ),
    "colliding_dim_names": (
        _colliding_dim_names_model,
        [{"n + 1": 3, "n - 1": 1}, {"n + 1": 6, "n - 1": 4}],
    ),
    "tensor_named_like_dim": (_tensor_named_like_dim_model, [{"p": 2}, {"p": 4}]),
    "attention_matmul": (_attention_matmul_model, [{"n": 1}, {"n": 6}]),
    "repeat_kv_expand": (_repeat_kv_expand_model, [{"n": 2}, {"n": 7}]),
    "mask_from_shape": (_mask_from_shape_model, [{"n": 1}, {"n": 5}]),
    "where_with_scalar": (_where_with_scalar_model, [{"n": 3}, {"n": 6}]),
    "reshape_splits_heads": (_reshape_splits_heads_model, [{"s": 1}, {"s": 3}]),
    "rms_norms_over_runtime_rows": (
        _rms_norms_over_runtime_rows_model,
        [{"s": 1}, {"s": 4}],
    ),
    "quantized_matmul_over_runtime_rows": (
        _quantized_matmul_over_runtime_rows_model,
        [{"s": 1}, {"s": 4}],
    ),
    "embedding_runtime_tokens": (_embedding_runtime_tokens_model, [{"s": 1}, {"s": 5}]),
    "rotary_runtime_tokens": (_rotary_runtime_tokens_model, [{"s": 1}, {"s": 4}]),
    "gather_last_token": (_gather_last_token_model, [{"s": 2}, {"s": 5}]),
    "split_runtime_rows": (_split_runtime_rows_model, [{"s": 1}, {"s": 5}]),
    "padded_dilated_conv": (_padded_dilated_conv_model, [{"s": 3}, {"s": 7}]),
    "short_conv_with_state": (
        _short_conv_with_state_model,
        [{"s": 1}, {"s": 6}],
    ),
    "slice_last_two": (_slice_last_two_model, [{"n": 2}, {"n": 5}]),
    "slice_mask_to_new_tokens": (
        _slice_mask_to_new_tokens_model,
        [{"p": 0, "s": 2, "p + s": 2}, {"p": 3, "s": 4, "p + s": 7}],
    ),
    "range_from_past": (_range_from_past_model, [{"p": 0, "s": 2}, {"p": 3, "s": 4}]),
    "gqa_attention_bias_runtime_total": (
        lambda: _gqa_separate_kv_cache_model(bias=True),
        [
            {"past": 0, "past + 1": 1, "past+1": 1},
            {"past": 5, "past + 1": 6, "past+1": 6},
        ],
    ),
    "gqa_separate_kv_cache": (
        _gqa_separate_kv_cache_model,
        [
            {"past": 0, "total_sequence_length": 1},
            {"past": 5, "total_sequence_length": 6},
        ],
    ),
    "mask_reduce_sum": (_mask_reduce_sum_model, [{"n": 1}, {"n": 7}]),
    "reduce_mean_dynamic_axis": (
        _reduce_mean_dynamic_axis_model,
        [{"n": 1}, {"n": 5}],
    ),
    "reduce_mean_derived_dim": (
        _reduce_mean_derived_dim_model,
        [{"n": 0, "n + 1": 1}, {"n": 3, "n + 1": 4}],
    ),
    "reduce_shifts_dynamic_axis": (
        _reduce_shifts_dynamic_axis_model,
        [{"n": 1}, {"n": 5}],
    ),
    "reduce_max_keeps_dynamic_axis": (
        _reduce_max_keeps_dynamic_axis_model,
        [{"n": 2}, {"n": 6}],
    ),
}


@pytest.mark.parametrize("case", sorted(_MODELS))
def test_generated_code_has_no_placeholder_dims(case: str) -> None:
    builder, _ = _MODELS[case]
    generated = Compiler(CompilerOptions()).compile(builder())
    # A rank-0 weight is defined as a scalar and may have the value -1.
    code = re.sub(r"^const EMX_UNUSED .*$", "", generated, flags=re.MULTILINE)
    for placeholder in ("< -1;", "[-1]", "= -1LL;", "[dim_", " dim_0"):
        assert placeholder not in code, placeholder


@pytest.mark.parametrize("case", sorted(_MODELS))
def test_verify_against_onnxruntime(case: str, tmp_path: Path) -> None:
    builder, dim_sets = _MODELS[case]
    verify_for_dims(builder(), tmp_path, dim_sets)


def test_einsum_label_needs_one_runtime_dim() -> None:
    # s and t may differ at runtime; the kernel would loop to one of them.
    model = _make_model(
        [helper.make_node("Einsum", ["x", "y"], ["z"], equation="bs,bs->b")],
        [_float("x", [2, "s"]), _float("y", [2, "t"])],
        [_float("z", [2])],
    )
    with pytest.raises(Exception, match="they must be equal"):
        Compiler(CompilerOptions()).compile(model)


def test_kernel_parameter_does_not_shadow_a_dim_parameter() -> None:
    # The GQA input total_sequence_length and the dim of that name meet in one
    # kernel signature.
    generated = Compiler(CompilerOptions()).compile(_gqa_separate_kv_cache_model())
    signature = next(
        line
        for line in generated.splitlines()
        if line.startswith("EMX_NODE_FN void") and "groupqueryattention" in line
    )
    assert "int total_sequence_length," in signature
    assert "const int32_t total_sequence_length_1[restrict 1]" in signature
    assert "present_key[restrict 1][2][total_sequence_length][8]" in signature


def test_derived_dim_is_an_expression_of_its_parameter() -> None:
    # `p + 1` depends on the parameter `p`, so it has no parameter of its own.
    # `p` is also a kernel local, so its C name is `p_dim`.
    generated = Compiler(CompilerOptions()).compile(_kv_cache_concat_model())
    assert "void model(int p_dim, const float past[restrict 2][p_dim][3]," in generated
    assert "float present[restrict 2][(p_dim + 1)][3])" in generated


def test_dim_named_like_a_local_with_a_template_type_is_renamed(
    tmp_path: Path,
) -> None:
    # Softmax declares `{{ c_type }} sum`; a dim `sum` would be shadowed by it
    # and the loops over the axis would run to the running sum instead.
    model = _make_model(
        [helper.make_node("Softmax", ["x"], ["y"], axis=1)],
        [_float("x", [2, "sum"])],
        [_float("y", [2, "sum"])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "void model(int sum_dim, const float x[restrict 2][sum_dim]," in generated
    verify_for_dims(model, tmp_path, [{"sum": 1}, {"sum": 5}])


def test_dim_param_that_is_no_identifier_is_sanitized() -> None:
    model = _make_model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [_float("x", ["n + 1"])],
        [_float("y", ["n + 1"])],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "void model(int n_1, const float x[restrict n_1]" in generated


def test_negative_runtime_dims_are_rejected() -> None:
    generated = Compiler(CompilerOptions()).compile(_attention_matmul_model())
    assert "    if (n_dim < 0) {\n        return;\n    }" in generated


def test_derived_dim_uses_the_renamed_parameter() -> None:
    generated = Compiler(CompilerOptions()).compile(_tensor_named_like_dim_model())
    assert "void model(int p_dim, const float p[restrict p_dim][3]," in generated
    assert "float present[restrict (p_dim + 1)][3])" in generated


def test_colliding_sanitized_dim_names_stay_distinct() -> None:
    generated = Compiler(CompilerOptions()).compile(_colliding_dim_names_model())
    assert "void model(int n_1, int n_1_dim," in generated


def test_expand_rejects_a_dynamic_dim_that_changes_its_name() -> None:
    # x[1, a] expanded to y's shape [3, b]: a may be 1 at runtime (broadcast),
    # which the kernel cannot express, so a and b must be the same dim.
    model = _make_model(
        [
            helper.make_node("Shape", ["y"], ["y_shape"]),
            helper.make_node("Expand", ["x", "y_shape"], ["out"]),
        ],
        [_float("x", [1, "a"]), _float("y", [3, "b"])],
        [_float("out", [3, "b"])],
    )
    with pytest.raises(Exception, match="must keep its dim_param"):
        Compiler(CompilerOptions()).compile(model)


def test_zero_size_dims_broadcast_like_other_sizes() -> None:
    assert BroadcastingOpBase.broadcast_shapes((0,), (0,)) == (0,)
    assert BroadcastingOpBase.broadcast_shapes((2, 0), (1,)) == (2, 0)
    with pytest.raises(ShapeInferenceError):
        BroadcastingOpBase.broadcast_shapes((2, 0), (3,))


def test_lower_bound_decides_the_length_of_the_last_token(tmp_path: Path) -> None:
    # min(1, s) is 1 only for s >= 1; the model function checks the bound.
    model = _last_token_model()
    generated = Compiler(CompilerOptions(dim_param_lower_bounds={"s": 1})).compile(
        model
    )
    assert "if (s_dim < 1) {" in generated
    assert "float y[restrict 1][1][4]" in generated
    verify_for_dims(
        model, tmp_path, [{"s": 1}, {"s": 4}], extra_args=["--input-dim", "s>=1"]
    )


def test_lower_bounds_decide_min_and_max() -> None:
    from emx_onnx_cgen.symbolic_shapes import _decide_min_max

    seq = sympy.Symbol("s", integer=True, nonnegative=True)
    term = sympy.Max(sympy.Integer(0), seq - 1)
    assert _decide_min_max(term, {}) == term
    assert _decide_min_max(term, {}, {seq: 1}) == seq - 1


def test_constant_slice_of_a_runtime_axis_keeps_its_checks() -> None:
    # The runtime kernel would divide by a zero step.
    inits = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "starts"),
        numpy_helper.from_array(np.array([5], dtype=np.int64), "ends"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "steps"),
    ]
    model = _make_model(
        [helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["y"])],
        [_float("x", [2, "n"])],
        [_float("y", [2, 5])],
        inits,
    )
    with pytest.raises(Exception, match="steps must be non-zero"):
        Compiler(CompilerOptions()).compile(model)


def test_static_element_of_a_partly_dynamic_shape_resolves() -> None:
    # Shape(x)[1] of x[N, 6] is the constant 6 although axis 0 is dynamic.
    index = numpy_helper.from_array(np.array([1], dtype=np.int64), "index")
    model = _make_model(
        [
            helper.make_node("Shape", ["x"], ["x_shape"]),
            helper.make_node("Gather", ["x_shape", "index"], ["width"], axis=0),
            helper.make_node("Gather", ["x_shape", "zero"], ["batch"], axis=0),
        ],
        [_float("x", ["N", 6])],
        [
            helper.make_tensor_value_info("width", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("batch", TensorProto.INT64, [1]),
        ],
        [index, numpy_helper.from_array(np.array([0], dtype=np.int64), "zero")],
    )
    graph = import_onnx(model)
    assert _shape_values_from_input(graph, "width", None) == [6]
    assert _shape_values_from_input(graph, "batch", None) is None


def test_reshape_of_a_runtime_dim_keeps_the_static_sizes() -> None:
    # [s, 4] -> [8] is only valid for s = 2, and [s, 6] -> [s, 3] never.
    for target, output in (([8], [8]), ([0, 3], ["s", 3])):
        shape = numpy_helper.from_array(np.array(target, dtype=np.int64), "shape")
        model = _make_model(
            [helper.make_node("Reshape", ["x", "shape"], ["y"])],
            [_float("x", ["s", 4 if target == [8] else 6])],
            [_float("y", output)],
            [shape],
        )
        with pytest.raises(ShapeInferenceError):
            Compiler(CompilerOptions()).compile(model)


def test_rotary_position_ids_need_the_token_dim() -> None:
    model = _rotary_runtime_tokens_model()
    model.graph.input[1].type.tensor_type.shape.dim[1].dim_param = "t"
    with pytest.raises(ShapeInferenceError, match="token dim"):
        Compiler(CompilerOptions()).compile(model)
