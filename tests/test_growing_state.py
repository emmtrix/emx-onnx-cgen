"""Growing state pairs: a KV cache appended with Concat stays in one buffer.

The model is the smallest form of the Qwen2.5 decoder's cache update:
``present = Concat(past, new, axis=1)`` with ``past[2, p, 3]`` and
``present[2, p + 1, 3]``, followed by attention over ``present``. With
``--state-pair past=present`` and ``--input-dim p<=7`` the cache lives in a
global state array of capacity 8; a C driver runs several steps through that buffer
and every step is compared with ONNX Runtime fed the previous ``present``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from shared.scalar_types import ScalarType

from emx_onnx_cgen.codegen.c_emitter import check_growing_state_params
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.errors import CodegenError
from emx_onnx_cgen.ir.state import StateBinding, StatePair
from emx_onnx_cgen.state_aliasing import StateAliasingError, _writes_new_rows
from ort_utils import run_ort

_CAPACITY_BOUND = 7
_STEPS = 5


def _float(name: str, shape: list) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _kv_cache_model(*, writer: str = "Concat") -> onnx.ModelProto:
    if writer == "Concat":
        update = helper.make_node("Concat", ["past", "new"], ["present"], axis=1)
    else:
        # Concat(new, past) prepends: the old rows move, so no shared buffer.
        update = helper.make_node("Concat", ["new", "past"], ["present"], axis=1)
    nodes = [
        helper.make_node("Relu", ["x"], ["new"]),
        update,
        helper.make_node("Transpose", ["present"], ["keys_t"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "keys_t"], ["scores"]),
        # repeat_kv as in Qwen: Unsqueeze + Expand reads the cache through a
        # reshape, whose generic kernel uses a flat (stride-less) view.
        helper.make_node("Unsqueeze", ["present", "axis1"], ["present_1"]),
        helper.make_node("Expand", ["present_1", "heads"], ["repeated"]),
        # MatMul and Expand reading the cache buffer directly.
        helper.make_node("MatMul", ["probs", "present"], ["context"]),
        helper.make_node("Expand", ["present", "heads"], ["broadcast"]),
    ]
    graph = helper.make_graph(
        nodes,
        "growing_kv_cache",
        [
            _float("past", [2, "p", 3]),
            _float("x", [2, 1, 3]),
            _float("q", [2, 1, 3]),
            _float("probs", [2, 1, "p + 1"]),
        ],
        [
            _float("present", [2, "p + 1", 3]),
            _float("scores", [2, 1, "p + 1"]),
            _float("repeated", [2, 2, "p + 1", 3]),
            _float("context", [2, 1, 3]),
            _float("broadcast", [2, 2, "p + 1", 3]),
        ],
        [
            numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
            numpy_helper.from_array(np.array([2, 2, 1, 1], dtype=np.int64), "heads"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _options(**overrides: Any) -> CompilerOptions:
    values: dict[str, Any] = {
        "state_pairs": (StatePair("past", "present"),),
        "dim_param_upper_bounds": {"p": _CAPACITY_BOUND},
    }
    values.update(overrides)
    return CompilerOptions(**values)


def test_growing_state_is_one_buffer_with_capacity() -> None:
    generated = Compiler(_options()).compile(_kv_cache_model())
    assert "float model_state_past[2][8][3]; /* state: past -> present */" in generated
    # The Relu that computes the new row writes it behind the old rows, which
    # are in place already; the Concat is gone.
    assert (
        "void node0_relu(int p_dim, const float input0[restrict 2][1][3], "
        "float output[restrict 2][8][3])" in generated
    )
    assert "output[i0][p_dim][i2] = ref_scalar_f32_relu(input0[i0][0][i2]);" in (
        generated
    )
    assert "Writes present[i0][p + i1][i2] = new[i0][i1][i2]" in generated
    assert "Concat" not in {
        line.split(": ")[1] for line in generated.splitlines() if "OpType: " in line
    }
    # Readers declare the capacity and loop over the valid rows only. The
    # Transpose of the cache folds into the MatMul, which reads the buffer
    # through the view, and so does the Unsqueeze in front of the Expand.
    assert "Transpose" not in {
        line.split(": ")[1] for line in generated.splitlines() if "OpType: " in line
    }
    assert (
        "const float input1[restrict 2][8][3], "
        "float output[restrict 2][1][(p_dim + 1)]" in generated
    )
    assert "acc += input0[i0][0][k] * input1[i0][i2][k];" in generated
    assert "output[i0][i1][i2][i3] = input0[i0][i2][i3];" in generated
    assert "for (idx_t i2 = 0; i2 < (p_dim + 1); ++i2)" in generated
    assert "    if (p_dim < 0 || p_dim > 7) {" in generated
    assert "node0_relu(p_dim, x, model_state_past);" in generated


def test_concat_copies_the_new_rows_without_multi_write() -> None:
    """With --tensor-views single-write the Concat stays and copies only the
    new row; the old rows are in place."""
    generated = Compiler(_options(tensor_views="single-write")).compile(
        _kv_cache_model()
    )
    assert (
        "void node1_concat(int p_dim, const float input_1[restrict 2][1][3], "
        in generated
    )
    assert "output[i0][p_dim][i2] = input_1[i0][0][i2];" in generated
    assert "node1_concat(p_dim, tmp0_new, model_state_past);" in generated


def test_growing_state_needs_a_capacity() -> None:
    with pytest.raises(StateAliasingError, match="needs a capacity"):
        Compiler(_options(dim_param_upper_bounds=None)).compile(_kv_cache_model())


def test_growing_state_must_append() -> None:
    with pytest.raises(StateAliasingError, match="only the new rows are written"):
        Compiler(_options()).compile(_kv_cache_model(writer="prepend"))


_DRIVER = r"""
#include <stdio.h>

int main(void) {
    if (!model_load("")) {
        return 2;
    }
    model_state_reset();
    for (int step = 0; step < STEPS; ++step) {
        int p = step;
        float x[2][1][3];
        float q[2][1][3];
        float scores[2][1][p + 1];
        float repeated[2][2][p + 1][3];
        float probs[2][1][p + 1];
        float context[2][1][3];
        float broadcast[2][2][p + 1][3];
        if (fread(x, sizeof(x), 1, stdin) != 1 || fread(q, sizeof(q), 1, stdin) != 1
            || fread(probs, sizeof(probs), 1, stdin) != 1) {
            return 1;
        }
        model(p, x, q, probs, scores, repeated, context, broadcast);
        printf("%s[[", step ? "," : "");
        for (int h = 0; h < 2; ++h)
            for (int t = 0; t <= p; ++t)
                printf("%s%.9g", (h || t) ? "," : "", scores[h][0][t]);
        printf("],[");
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int t = 0; t <= p; ++t)
                    for (int d = 0; d < 3; ++d)
                        printf("%s%.9g", (a || b || t || d) ? "," : "", repeated[a][b][t][d]);
        printf("],[");
        for (int h = 0; h < 2; ++h)
            for (int d = 0; d < 3; ++d)
                printf("%s%.9g", (h || d) ? "," : "", context[h][0][d]);
        printf("],[");
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                for (int t = 0; t <= p; ++t)
                    for (int d = 0; d < 3; ++d)
                        printf("%s%.9g", (a || b || t || d) ? "," : "", broadcast[a][b][t][d]);
        printf("]]");
    }
    printf("\n");
#ifdef HEAP_STATE
    model_unload();
#endif
    return 0;
}
"""


def test_growing_state_matches_onnxruntime_over_steps(tmp_path: Path) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    model = _kv_cache_model()
    generated = Compiler(_options()).compile(model)
    source = tmp_path / "driver.c"
    source.write_text(
        generated + f"\n#define STEPS {_STEPS}\n" + _DRIVER, encoding="utf-8"
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [compiler_cmd, "-std=c99", "-O1", str(source), "-o", str(exe), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    rng = np.random.default_rng(0)
    steps = [
        (
            rng.standard_normal((2, 1, 3)).astype(np.float32),
            rng.standard_normal((2, 1, 3)).astype(np.float32),
            rng.standard_normal((2, 1, step + 1)).astype(np.float32),
        )
        for step in range(_STEPS)
    ]
    stdin = b"".join(x.tobytes() + q.tobytes() + pr.tobytes() for x, q, pr in steps)
    result = subprocess.run([str(exe)], input=stdin, check=True, capture_output=True)
    got = json.loads("[" + result.stdout.decode() + "]")

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    past = np.zeros((2, 0, 3), dtype=np.float32)
    for step, (x, q, probs) in enumerate(steps):
        present, *expected = run_ort(
            session, {"past": past, "x": x, "q": q, "probs": probs}
        )
        for got_values, want in zip(got[step], expected):
            np.testing.assert_allclose(
                np.array(got_values, dtype=np.float32), want.reshape(-1), rtol=1e-5
            )
        past = present


def test_testbench_rejects_growing_state_pairs() -> None:
    with pytest.raises(
        Exception, match=r"does not support growing state pairs yet \(past=present\)"
    ):
        Compiler(_options(emit_testbench=True)).compile(_kv_cache_model())


def test_growing_state_rejects_flat_readers() -> None:
    # Flatten would read the cache through the generic flat Reshape kernel.
    model = _kv_cache_model()
    model.graph.node.append(helper.make_node("Flatten", ["present"], ["flat"]))
    model.graph.output.append(_float("flat", [2, "3*p + 3"]))
    with pytest.raises(StateAliasingError, match="cannot read such a strided view"):
        Compiler(_options()).compile(model)


def _gqa_kv_cache_model() -> onnx.ModelProto:
    """ORT GenAI decode step: GroupQueryAttention appends to past_k/past_v.

    present has length ``p + 1`` (what ``--input-dim
    total_sequence_length=past_sequence_length+1`` makes of the export's own
    ``total_sequence_length``); the lengths come from the attention mask.
    """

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
            ["q", "k", "v", "past_k", "past_v", "seqlens", "total"],
            ["out", "present_k", "present_v"],
            domain="com.microsoft",
            num_heads=4,
            kv_num_heads=2,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "gqa_kv_cache",
        [
            _float("q", [1, 1, 32]),
            _float("k", [1, 1, 16]),
            _float("v", [1, 1, 16]),
            _float("past_k", [1, 2, "p", 8]),
            _float("past_v", [1, 2, "p", 8]),
            helper.make_tensor_value_info("mask", TensorProto.INT64, [1, "p + 1"]),
        ],
        [
            _float("out", [1, 1, 32]),
            _float("present_k", [1, 2, "p + 1", 8]),
            _float("present_v", [1, 2, "p + 1", 8]),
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


def _gqa_options(
    *, value_pair: bool = True, state_storage: str = "static"
) -> CompilerOptions:
    pairs = [StatePair("past_k", "present_k")]
    if value_pair:
        pairs.append(StatePair("past_v", "present_v"))
    return CompilerOptions(
        state_pairs=tuple(pairs),
        dim_param_upper_bounds={"p": _CAPACITY_BOUND},
        state_storage=state_storage,
    )


def _driver_source(generated: str, state_storage: str, defines: str) -> str:
    # The drivers load first; with heap state they also unload at the end.
    heap = "#define HEAP_STATE\n" if state_storage == "malloc" else ""
    return generated + "\n" + heap + defines


def test_group_query_attention_appends_to_growing_state() -> None:
    generated = Compiler(_gqa_options()).compile(_gqa_kv_cache_model())
    assert "float model_state_past_k[1][2][8][8];" in generated
    assert "float model_state_past_v[1][2][8][8];" in generated
    signature = next(
        line
        for line in generated.splitlines()
        if line.startswith("EMX_NODE_FN void") and "groupqueryattention" in line
    )
    # past_k/past_v are the first rows of the present buffers: no parameters.
    assert "past_key" not in signature and "past_value" not in signature
    assert (
        "float present_key[restrict 1][2][8][8], float present_value[restrict 1][2][8][8]"
        in (signature)
    )
    assert "for (idx_t s_ = past_len_; s_ < (p_dim + 1); ++s_) {" in generated


_GQA_DRIVER = r"""
#include <stdio.h>

int main(void) {
    if (!model_load("")) {
        return 2;
    }
    model_state_reset();
    for (int step = 0; step < STEPS; ++step) {
        int p = step;
        float q[1][1][32];
        float k[1][1][16];
        float v[1][1][16];
        int64_t mask[1][p + 1];
        float out[1][1][32];
        if (fread(q, sizeof(q), 1, stdin) != 1 || fread(k, sizeof(k), 1, stdin) != 1
            || fread(v, sizeof(v), 1, stdin) != 1) {
            return 1;
        }
        for (int t = 0; t <= p; ++t) {
            mask[0][t] = 1;
        }
        model(p, q, k, v, mask, out);
        printf("%s[", step ? "," : "");
        for (int d = 0; d < 32; ++d) {
            printf("%s%.9g", d ? "," : "", out[0][0][d]);
        }
        printf("]");
    }
    printf("\n");
#ifdef HEAP_STATE
    model_unload();
#endif
    return 0;
}
"""


@pytest.mark.parametrize("state_storage", ["static", "malloc"])
def test_group_query_attention_growing_state_matches_onnxruntime(
    tmp_path: Path, state_storage: str
) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    model = _gqa_kv_cache_model()
    generated = Compiler(_gqa_options(state_storage=state_storage)).compile(model)
    source = tmp_path / "driver.c"
    source.write_text(
        _driver_source(generated, state_storage, f"#define STEPS {_STEPS}\n")
        + _GQA_DRIVER,
        encoding="utf-8",
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [compiler_cmd, "-std=c99", "-O1", str(source), "-o", str(exe), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    rng = np.random.default_rng(0)
    steps = [
        tuple(
            rng.standard_normal(shape).astype(np.float32)
            for shape in ((1, 1, 32), (1, 1, 16), (1, 1, 16))
        )
        for _ in range(_STEPS)
    ]
    stdin = b"".join(q.tobytes() + k.tobytes() + v.tobytes() for q, k, v in steps)
    result = subprocess.run([str(exe)], input=stdin, check=True, capture_output=True)
    got = json.loads("[" + result.stdout.decode() + "]")

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    past_k = np.zeros((1, 2, 0, 8), dtype=np.float32)
    past_v = np.zeros((1, 2, 0, 8), dtype=np.float32)
    for step, (q, k, v) in enumerate(steps):
        mask = np.ones((1, step + 1), dtype=np.int64)
        out, past_k, past_v = run_ort(
            session,
            {"q": q, "k": k, "v": v, "past_k": past_k, "past_v": past_v, "mask": mask},
        )
        np.testing.assert_allclose(
            np.array(got[step], dtype=np.float32), out.reshape(-1), rtol=1e-5, atol=1e-6
        )


_HEAP_ALLOCATION_DRIVER = r"""
static int calloc_calls;
static int calloc_fail_at;
static void *counting_calloc(size_t count, size_t size) {
    return ++calloc_calls == calloc_fail_at ? NULL : calloc(count, size);
}
#define calloc counting_calloc
"""

_HEAP_ALLOCATION_MAIN = r"""
int main(void) {
    float q[1][1][32] = {{{0}}};
    float k[1][1][16] = {{{0}}};
    float v[1][1][16] = {{{0}}};
    int64_t mask[1][1] = {{1}};
    float out[1][1][32];
    out[0][0][0] = 7.0f;
    /* Without state the model does nothing. */
    model(0, q, k, v, mask, out);
    if (out[0][0][0] != 7.0f) return 1;
    /* The second allocation fails: no state is left allocated. */
    calloc_fail_at = 2;
    if (model_load("")) return 2;
    if (model_state_past_k != NULL || model_state_past_v != NULL) return 3;
    model_state_reset();
    calloc_fail_at = 0;
    if (!model_load("")) return 4;
    if (model_state_past_k == NULL || model_state_past_v == NULL) return 5;
    float (*kept)[2][8][8] = model_state_past_k;
    if (!model_load("") || model_state_past_k != kept) return 6;
    model(0, q, k, v, mask, out);
    if (out[0][0][0] == 7.0f) return 7;
    model_unload();
    if (model_state_past_k != NULL || model_state_past_v != NULL) return 8;
    model_unload();
    return 0;
}
"""


def test_heap_state_is_allocated_all_or_nothing(tmp_path: Path) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    generated = Compiler(_gqa_options(state_storage="malloc")).compile(
        _gqa_kv_cache_model()
    )
    source = tmp_path / "driver.c"
    # stdlib.h first, so the macro only renames the calls in the model.
    source.write_text(
        "#include <stdlib.h>\n"
        + _HEAP_ALLOCATION_DRIVER
        + generated
        + _HEAP_ALLOCATION_MAIN,
        encoding="utf-8",
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [compiler_cmd, "-std=c99", "-O1", str(source), "-o", str(exe), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(exe)], capture_output=True)
    assert result.returncode == 0, result


def test_group_query_attention_can_append_to_the_key_cache_only() -> None:
    generated = Compiler(_gqa_options(value_pair=False)).compile(_gqa_kv_cache_model())
    signature = next(
        line
        for line in generated.splitlines()
        if line.startswith("EMX_NODE_FN void") and "groupqueryattention" in line
    )
    assert "past_key" not in signature
    assert "const float past_value[restrict 1][2][p_dim][8]" in signature
    call = next(
        line
        for line in generated.splitlines()
        if "_groupqueryattention(p_dim, " in line
    )
    assert call.count("model_state_past_k") == 1
    assert ", past_v, " in call


def test_group_query_attention_state_input_is_copied_before_the_writer() -> None:
    # A Transpose of past_k in front of GQA stays a copy: folded into the
    # Relu, its read would move behind GQA, which may rewrite rows of past.
    model = _gqa_kv_cache_model()
    model.graph.node.insert(
        0, helper.make_node("Transpose", ["past_k"], ["past_t"], perm=[0, 1, 3, 2])
    )
    model.graph.node.append(helper.make_node("Relu", ["past_t"], ["past_relu"]))
    model.graph.output.append(_float("past_relu", [1, 2, 8, "p"]))
    generated = Compiler(_gqa_options()).compile(model)
    assert "OpType: Transpose" in generated


def test_group_query_attention_state_input_not_read_after_the_writer() -> None:
    # GQA may rewrite rows of past from seqlens_k on, so a later reader of
    # past_k would see the new rows.
    model = _gqa_kv_cache_model()
    model.graph.node.append(helper.make_node("Relu", ["past_k"], ["past_relu"]))
    model.graph.output.append(_float("past_relu", [1, 2, "p", 8]))
    with pytest.raises(StateAliasingError, match="may rewrite rows of it"):
        Compiler(_gqa_options()).compile(model)


def test_cli_alias_makes_a_genai_cache_a_growing_state(tmp_path: Path) -> None:
    from emx_onnx_cgen import cli

    # The export's own present length t, related to p only by the alias.
    model = _gqa_kv_cache_model()
    for value_info in [*model.graph.input, *model.graph.output]:
        for dim in value_info.type.tensor_type.shape.dim:
            if dim.dim_param == "p + 1":
                dim.dim_param = "t"
    onnx.save(model, tmp_path / "model.onnx")
    result = cli.run_cli_command(
        [
            "compile",
            str(tmp_path / "model.onnx"),
            str(tmp_path / "model.c"),
            "--input-dim",
            "p<=7",
            "--input-dim",
            "t=p+1",
            "--state-pair",
            "past_k=present_k,past_v=present_v",
        ]
    )
    assert result.exit_code == 0, result.result
    generated = result.generated
    assert generated is not None
    assert "float model_state_past_k[1][2][8][8];" in generated
    assert "const int64_t mask[restrict 1][(p_dim + 1)]" in generated


def _gqa_prefill_model() -> onnx.ModelProto:
    """GQA decode/prefill step: ``s`` new tokens grow the cache ``p -> p + s``."""

    model = _gqa_kv_cache_model()
    graph = model.graph
    for value_info in [*graph.input, *graph.output]:
        dims = value_info.type.tensor_type.shape.dim
        if value_info.name in {"q", "k", "v", "out"}:
            dims[1].ClearField("dim_value")
            dims[1].dim_param = "s"
        for dim in dims:
            if dim.dim_param == "p + 1":
                dim.dim_param = "p + s"
    return model


_PREFILL_DRIVER = r"""
#include <stdio.h>

int main(void) {
    static const int lengths[STEPS] = {3, 1, 1, 2, 1};
    if (!model_load("")) {
        return 2;
    }
    model_state_reset();
    int p = 0;
    for (int step = 0; step < STEPS; ++step) {
        int s = lengths[step];
        float q[1][s][32];
        float k[1][s][16];
        float v[1][s][16];
        int64_t mask[1][p + s];
        float out[1][s][32];
        if (fread(q, sizeof(q), 1, stdin) != 1 || fread(k, sizeof(k), 1, stdin) != 1
            || fread(v, sizeof(v), 1, stdin) != 1) {
            return 1;
        }
        for (int t = 0; t < p + s; ++t) {
            mask[0][t] = 1;
        }
        model(s, p, q, k, v, mask, out);
        printf("%s[", step ? "," : "");
        for (int i = 0; i < s; ++i)
            for (int d = 0; d < 32; ++d)
                printf("%s%.9g", (i || d) ? "," : "", out[0][i][d]);
        printf("]");
        p += s;
    }
    printf("\n");
#ifdef HEAP_STATE
    model_unload();
#endif
    return 0;
}
"""


@pytest.mark.parametrize("state_storage", ["static", "malloc"])
def test_group_query_attention_prefill_grows_state_by_sequence_length(
    tmp_path: Path, state_storage: str
) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    model = _gqa_prefill_model()
    options = CompilerOptions(
        state_pairs=(
            StatePair("past_k", "present_k"),
            StatePair("past_v", "present_v"),
        ),
        dim_param_upper_bounds={"p": 7, "s": 4},
        state_storage=state_storage,
    )
    generated = Compiler(options).compile(model)
    # Capacity: the largest p plus the largest s.
    if state_storage == "malloc":
        assert "float (*restrict model_state_past_k)[2][11][8];" in generated
        assert "model_state_past_k = calloc(1, sizeof(*model_state_past_k));" in (
            generated
        )
    else:
        assert "float model_state_past_k[1][2][11][8];" in generated
    lengths = [3, 1, 1, 2, 1]
    source = tmp_path / "driver.c"
    source.write_text(
        _driver_source(generated, state_storage, f"#define STEPS {len(lengths)}\n")
        + _PREFILL_DRIVER,
        encoding="utf-8",
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [compiler_cmd, "-std=c99", "-O1", str(source), "-o", str(exe), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    rng = np.random.default_rng(0)
    steps = [
        tuple(
            rng.standard_normal(shape).astype(np.float32)
            for shape in ((1, s, 32), (1, s, 16), (1, s, 16))
        )
        for s in lengths
    ]
    stdin = b"".join(q.tobytes() + k.tobytes() + v.tobytes() for q, k, v in steps)
    result = subprocess.run([str(exe)], input=stdin, check=True, capture_output=True)
    got = json.loads("[" + result.stdout.decode() + "]")

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    past_k = np.zeros((1, 2, 0, 8), dtype=np.float32)
    past_v = np.zeros((1, 2, 0, 8), dtype=np.float32)
    for step, (q, k, v) in enumerate(steps):
        mask = np.ones((1, past_k.shape[2] + q.shape[1]), dtype=np.int64)
        out, past_k, past_v = run_ort(
            session,
            {"q": q, "k": k, "v": v, "past_k": past_k, "past_v": past_v, "mask": mask},
        )
        np.testing.assert_allclose(
            np.array(got[step], dtype=np.float32), out.reshape(-1), rtol=1e-5, atol=1e-6
        )


def test_parameter_of_a_growing_state_must_declare_the_capacity() -> None:
    binding = StateBinding(
        input_name="past",
        output_name="present",
        shape=(2, 8, 3),
        dtype=ScalarType.F32,
        growth_axis=1,
        growth=1,
    )
    head = "EMX_NODE_FN void node2_matmul(int p_dim, const float input1"
    body = ", float output[2][1][(p_dim + 1)]) {\n}\n"
    args = ("p_dim", "past", "scores")
    check_growing_state_params(
        head + "[restrict 2][8][3]" + body, "node2_matmul", args, {"past": binding}
    )
    with pytest.raises(CodegenError, match="without its capacity 8 on axis 1"):
        check_growing_state_params(
            head + "[2][(p_dim + 1)][3]" + body,
            "node2_matmul",
            args,
            {"past": binding},
        )


@pytest.mark.parametrize(
    ("node", "shape"),
    [
        (helper.make_node("Relu", ["present"], ["read"]), [2, "p + 1", 3]),
        (helper.make_node("Add", ["present", "present"], ["read"]), [2, "p + 1", 3]),
        (helper.make_node("Softmax", ["present"], ["read"], axis=1), [2, "p + 1", 3]),
        (
            helper.make_node("ReduceSum", ["present", "axis1"], ["read"], keepdims=0),
            [2, 3],
        ),
        (
            helper.make_node("ReduceMean", ["present"], ["read"], axes=[1]),
            [2, 1, 3],
        ),
        (
            helper.make_node("Cast", ["present"], ["read"], to=TensorProto.DOUBLE),
            [2, "p + 1", 3],
        ),
    ],
    ids=["unary", "binary", "softmax", "reduce", "reduce_mean", "cast"],
)
def test_kernels_that_read_views_read_the_growing_state(
    node: onnx.NodeProto, shape: list
) -> None:
    model = _kv_cache_model()
    model.graph.node.append(node)
    dtype = TensorProto.DOUBLE if node.op_type == "Cast" else TensorProto.FLOAT
    model.graph.output.append(helper.make_tensor_value_info("read", dtype, shape))
    # Compiles only if the kernel declares the state with its capacity
    # (check_growing_state_params).
    generated = Compiler(_options()).compile(model)
    assert "[restrict 2][8][3]" in generated
    # Every loop runs up to the length of the state, not its capacity; only
    # the state reset clears the whole buffer.
    kernels = generated[: generated.index("void model_state_reset(")]
    assert "< 8;" not in kernels


def _kv_cache_with_reader_model(new_rows: int | str = 1) -> onnx.ModelProto:
    """Concat(past, new) with a second reader of the new rows (Abs) and a
    reduction over the whole state."""
    nodes = [
        helper.make_node("Relu", ["x"], ["new"]),
        helper.make_node("Concat", ["past", "new"], ["present"], axis=1),
        helper.make_node("Abs", ["new"], ["side"]),
        helper.make_node("ReduceSum", ["present"], ["total"], keepdims=1),
    ]
    length = "p + 1" if new_rows == 1 else f"p + {new_rows}"
    graph = helper.make_graph(
        nodes,
        "growing_kv_cache_reader",
        [_float("past", [2, "p", 3]), _float("x", [2, new_rows, 3])],
        [
            _float("present", [2, length, 3]),
            _float("side", [2, new_rows, 3]),
            _float("total", [1, 1, 1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    return model


def test_other_readers_read_the_new_rows_from_the_state() -> None:
    generated = Compiler(_options()).compile(_kv_cache_with_reader_model())
    assert "output[i0][p_dim][i2] = ref_scalar_f32_relu(input0[i0][0][i2]);" in (
        generated
    )
    assert (
        "Reads new[i0][i1][i2] = present[i0][p + i1][i2] "
        "(part 1 of the Concat, written in place)" in generated
    )
    assert "output[i0][0][i2] = ref_scalar_f32_abs(input0[i0][p_dim][i2]);" in (
        generated
    )
    assert "node1_abs(p_dim, model_state_past, side);" in generated


def test_new_rows_of_a_runtime_extent_are_copied_by_the_concat() -> None:
    """A prefill appends `s` rows: the parts behind them would start at a
    second runtime term, so the Concat copies them."""
    generated = Compiler(
        _options(dim_param_upper_bounds={"p": _CAPACITY_BOUND, "s": 4})
    ).compile(_kv_cache_with_reader_model("s"))
    assert "node1_concat(p_dim, s_dim, tmp0_new, model_state_past);" in generated


def test_only_writers_behind_the_valid_rows_may_write_the_state() -> None:
    lowered = Compiler(_options()).lower(_kv_cache_model()).lowered
    relu = lowered.ops[0]
    (binding,) = lowered.state_bindings
    assert _writes_new_rows(lowered.op_context, relu, binding)
    # Rows behind the length of another tensor are not the new rows.
    other = dataclasses.replace(binding, input_name="x")
    assert not _writes_new_rows(lowered.op_context, relu, other)
