"""com.microsoft.GroupQueryAttention against ONNX Runtime.

One kernel covers both cache layouts (past and present of the same length, or
present = past + new tokens), new tokens or none, prompts and decode steps,
rotary embedding, softcap, local windows, smooth softmax, attention_bias and
int8/int4 caches.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from ort_utils import run_ort
from emx_onnx_cgen.compiler import Compiler
from emx_onnx_cgen.errors import ShapeInferenceError, UnsupportedOpError
from test_ops import _compile_and_run_testbench, decode_testbench_array

_HEADS, _KV_HEADS = 4, 2


@dataclass(frozen=True)
class Case:
    batch: int = 1
    seq: int = 1
    kv_seq: int = 1
    past: int = 4
    present: int = 5
    seqlens: tuple[int, ...] = (4,)
    head: int = 8
    attrs: dict = field(default_factory=dict)
    position_ids: bool = False
    bits: int = 0
    per_channel: bool = False
    dtype: int = TensorProto.FLOAT
    # attention_bias batch and head extents (1 broadcasts); None: no bias.
    bias: tuple[int, int] | None = None

    @property
    def total(self) -> int:
        return max(self.seqlens) + 1


CASES = {
    "decode_separate": Case(),
    "decode_shared": Case(past=8, present=8),
    "shared_full": Case(past=4, present=4, seqlens=(3,)),
    "shared_larger_past": Case(past=4, present=4, seqlens=(1,)),
    "padded_batch": Case(batch=2, past=8, present=8, seqlens=(5, 2)),
    "prompt_without_past": Case(seq=3, kv_seq=3, past=0, present=3, seqlens=(2,)),
    "prompt_shared": Case(seq=3, kv_seq=3, past=8, present=8, seqlens=(2,)),
    "chunk": Case(seq=2, kv_seq=2, past=3, present=5, seqlens=(4,)),
    "empty_kv": Case(kv_seq=0, past=8, present=8, seqlens=(6,)),
    "empty_kv_prompt": Case(seq=3, kv_seq=0, past=8, present=8, seqlens=(6,)),
    "rotary": Case(head=16, attrs={"do_rotary": 1}),
    "rotary_interleaved": Case(
        head=16, attrs={"do_rotary": 1, "rotary_interleaved": 1}
    ),
    "rotary_prompt": Case(
        seq=3,
        kv_seq=3,
        past=0,
        present=3,
        seqlens=(2,),
        head=16,
        attrs={"do_rotary": 1},
    ),
    "rotary_padded_batch": Case(
        batch=2, past=8, present=8, seqlens=(5, 2), head=16, attrs={"do_rotary": 1}
    ),
    "rotary_position_ids": Case(
        seq=2,
        kv_seq=2,
        past=3,
        present=5,
        head=16,
        attrs={"do_rotary": 1},
        position_ids=True,
    ),
    "softcap": Case(attrs={"softcap": 2.0}),
    "local_window_prompt": Case(
        seq=6,
        kv_seq=6,
        past=0,
        present=6,
        seqlens=(5,),
        attrs={"local_window_size": 2},
    ),
    "local_window_decode": Case(
        past=6, present=7, seqlens=(6,), attrs={"local_window_size": 3}
    ),
    "smooth_softmax": Case(attrs={"smooth_softmax": 1}),
    "scale": Case(attrs={"scale": 0.3}),
    "float16": Case(dtype=TensorProto.FLOAT16),
    "float16_rotary_prompt": Case(
        seq=3,
        kv_seq=3,
        past=0,
        present=3,
        seqlens=(2,),
        head=16,
        attrs={"do_rotary": 1},
        dtype=TensorProto.FLOAT16,
    ),
    "int8_per_tensor": Case(seq=2, kv_seq=2, past=6, present=6, bits=8),
    "int8_per_channel": Case(
        seq=2, kv_seq=2, past=6, present=6, bits=8, per_channel=True
    ),
    "int4_per_tensor": Case(seq=2, kv_seq=2, past=6, present=6, bits=4),
    "int4_per_channel": Case(
        seq=2, kv_seq=2, past=6, present=6, bits=4, per_channel=True
    ),
    "attention_bias": Case(bias=(1, 1)),
    # ORT requires the bias' key axis to be total_sequence_length (= present).
    "attention_bias_per_batch_and_head": Case(
        batch=2, past=4, present=5, seqlens=(4, 2), bias=(2, _HEADS)
    ),
    "attention_bias_prompt_window_softcap": Case(
        seq=6,
        kv_seq=6,
        past=0,
        present=6,
        seqlens=(5,),
        attrs={"local_window_size": 2, "softcap": 2.0},
        bias=(1, _HEADS),
    ),
    # As in Gemma 3: rotary, a local window and a padding-mask bias.
    "attention_bias_rotary_window": Case(
        past=6,
        present=7,
        seqlens=(6,),
        head=16,
        attrs={"do_rotary": 1, "local_window_size": 3},
        bias=(1, 1),
    ),
}


def _model(case: Case) -> onnx.ModelProto:
    heads, kv_heads, head = _HEADS, _KV_HEADS, case.head
    cache_type = {0: case.dtype, 8: TensorProto.INT8, 4: TensorProto.UINT8}[case.bits]
    cache_head = head // 2 if case.bits == 4 else head

    def info(name, dtype, shape):
        return helper.make_tensor_value_info(name, dtype, shape)

    inputs = [
        info("query", case.dtype, [case.batch, case.seq, heads * head]),
        info("key", case.dtype, [case.batch, case.kv_seq, kv_heads * head]),
        info("value", case.dtype, [case.batch, case.kv_seq, kv_heads * head]),
        info("past_key", cache_type, [case.batch, kv_heads, case.past, cache_head]),
        info("past_value", cache_type, [case.batch, kv_heads, case.past, cache_head]),
        info("seqlens_k", TensorProto.INT32, [case.batch]),
        info("total_sequence_length", TensorProto.INT32, [1]),
    ]
    names = [value.name for value in inputs]
    if case.attrs.get("do_rotary"):
        inputs += [
            info("cos_cache", case.dtype, [16, head // 2]),
            info("sin_cache", case.dtype, [16, head // 2]),
        ]
        names += ["cos_cache", "sin_cache"]
        if case.position_ids:
            inputs.append(
                info("position_ids", TensorProto.INT64, [case.batch, case.seq])
            )
            names.append("position_ids")
    if case.bias is not None:
        inputs.append(
            info(
                "attention_bias",
                case.dtype,
                [*case.bias, case.seq, case.present],
            )
        )
        names += [""] * (10 - len(names)) + ["attention_bias"]
    attrs = dict(case.attrs)
    if case.bits:
        scales = kv_heads * head if case.per_channel else 1
        inputs += [
            info("k_scale", TensorProto.FLOAT, [scales]),
            info("v_scale", TensorProto.FLOAT, [scales]),
        ]
        names += [""] * (12 - len(names)) + ["k_scale", "v_scale"]
        quant = "PER_CHANNEL" if case.per_channel else "PER_TENSOR"
        attrs.update(
            k_quant_type=quant, v_quant_type=quant, kv_cache_bit_width=case.bits
        )
    node = helper.make_node(
        "GroupQueryAttention",
        names,
        ["output", "present_key", "present_value"],
        domain="com.microsoft",
        num_heads=heads,
        kv_num_heads=kv_heads,
        **attrs,
    )
    outputs = [
        info("output", case.dtype, [case.batch, case.seq, heads * head]),
        info(
            "present_key", cache_type, [case.batch, kv_heads, case.present, cache_head]
        ),
        info(
            "present_value",
            cache_type,
            [case.batch, kv_heads, case.present, cache_head],
        ),
    ]
    model = helper.make_model(
        helper.make_graph([node], "gqa", inputs, outputs),
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


def _inputs(case: Case, model: onnx.ModelProto) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    float_type = np.float16 if case.dtype == TensorProto.FLOAT16 else np.float32
    values: dict[str, np.ndarray] = {}
    for value_info in model.graph.input:
        shape = [dim.dim_value for dim in value_info.type.tensor_type.shape.dim]
        elem = value_info.type.tensor_type.elem_type
        name = value_info.name
        if name == "seqlens_k":
            values[name] = np.array(case.seqlens, dtype=np.int32)
        elif name == "total_sequence_length":
            values[name] = np.array([case.total], dtype=np.int32)
        elif name == "position_ids":
            values[name] = np.array(
                [[case.past + i for i in range(case.seq)]] * case.batch, dtype=np.int64
            )
        elif name in {"cos_cache", "sin_cache"}:
            angles = np.random.default_rng(1).uniform(0, 3, size=shape)
            values[name] = (np.cos if name == "cos_cache" else np.sin)(angles).astype(
                float_type
            )
        elif name == "attention_bias":
            bias = rng.standard_normal(shape).astype(float_type)
            # A padding mask as ORT GenAI exports build it: -FLT_MAX.
            bias[..., 0] = np.finfo(float_type).min
            values[name] = bias
        elif name in {"k_scale", "v_scale"}:
            values[name] = rng.uniform(0.02, 0.2, size=shape).astype(np.float32)
        elif elem == TensorProto.INT8:
            values[name] = rng.integers(-100, 100, size=shape, dtype=np.int8)
        elif elem == TensorProto.UINT8:
            values[name] = rng.integers(0, 255, size=shape, dtype=np.uint8)
        else:
            values[name] = rng.standard_normal(shape).astype(float_type)
    return values


@pytest.mark.parametrize("name", sorted(CASES))
def test_group_query_attention_matches_onnxruntime(name: str) -> None:
    case = CASES[name]
    model = _model(case)
    inputs = _inputs(case, model)
    try:
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        expected = run_ort(session, inputs)
    except Exception as exc:  # noqa: BLE001 - ORT lacks some CPU kernels
        if "NOT_IMPLEMENTED" in str(exc):
            pytest.skip(f"ONNX Runtime has no CPU kernel: {exc}")
        raise
    tolerance = 2e-3 if case.dtype == TensorProto.FLOAT16 else 1e-5
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    for output_info, want in zip(model.graph.output, expected):
        got = decode_testbench_array(
            payload["outputs"][output_info.name]["data"], want.dtype
        ).reshape(want.shape)
        if np.issubdtype(want.dtype, np.integer):
            np.testing.assert_array_equal(got, want, err_msg=output_info.name)
        else:
            np.testing.assert_allclose(
                got, want, rtol=10 * tolerance, atol=tolerance, err_msg=output_info.name
            )


@pytest.mark.parametrize(
    ("index", "name", "error"),
    [
        (10, "attention_bias must be 4D", ShapeInferenceError),
        (11, "head_sink", UnsupportedOpError),
    ],
)
def test_group_query_attention_rejects_unsupported_inputs(
    index: int, name: str, error: type[Exception]
) -> None:
    model = _model(Case())
    node = model.graph.node[0]
    node.input.extend([""] * (index - len(node.input)) + ["extra"])
    model.graph.input.append(
        helper.make_tensor_value_info("extra", TensorProto.FLOAT, [1])
    )
    with pytest.raises(error, match=name):
        Compiler().compile(model)


def test_group_query_attention_bias_needs_the_present_length() -> None:
    # A bias over fewer keys than present would be read past its end.
    model = _model(Case(bias=(1, 1)))
    bias = next(v for v in model.graph.input if v.name == "attention_bias")
    bias.type.tensor_type.shape.dim[3].dim_value = 4
    with pytest.raises(UnsupportedOpError, match="present length"):
        Compiler().compile(model)
