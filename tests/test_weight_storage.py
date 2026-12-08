"""--weight-storage: weight-file weights as static arrays or heap buffers."""

from __future__ import annotations

from typing import Any

import re
import subprocess
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.codegen.memory_report import memory_section_lines
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.state import StatePair
from golden_utils import assert_golden, describe

GOLDEN_DIR = Path(__file__).parent / "golden"


def _weight_model() -> onnx.ModelProto:
    """y = (x @ w + b) * s: weights of rank 2, 1 and 0."""

    rng = np.random.default_rng(0)
    initializers = [
        numpy_helper.from_array(rng.standard_normal((4, 3)).astype(np.float32), "w"),
        numpy_helper.from_array(rng.standard_normal(3).astype(np.float32), "b"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "s"),
    ]
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["xw"]),
        helper.make_node("Add", ["xw", "b"], ["xwb"]),
        helper.make_node("Mul", ["xwb", "s"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "weights",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        initializer=initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


def _compile(model: onnx.ModelProto, **options: Any) -> str:
    return Compiler(CompilerOptions(large_weight_threshold=1, **options)).compile(model)


def test_malloc_declares_row_pointers_and_allocates_in_load() -> None:
    generated = _compile(_weight_model(), weight_storage="malloc")
    # Rank 2 points to its rows, rank 1 and 0 are plain pointers; each is the
    # only way to its buffer.
    assert re.findall(r"^float \(\*restrict \w+\)(\[\d+\]);$", generated, re.M) == [
        "[3]"
    ]
    assert len(re.findall(r"^float \*restrict \w+;$", generated, re.M)) == 2
    # Rows: 4 for w[4][3], 3 for b[3], 1 for the scalar s.
    allocations = re.findall(
        r"^        (\w+) = malloc\((\d+) \* sizeof\(\*\1\)\);$", generated, re.M
    )
    assert sorted(int(rows) for _, rows in allocations) == [1, 3, 4]
    first = allocations[0][0]
    assert "static void model_weights_free(void) {" in generated
    assert "    model_weights_free();\n}" in generated  # in _unload
    assert f"    if ({first} == NULL) {{\n        return;\n    }}" in generated
    assert "from model.bin, heap" in memory_section_lines(generated)[0]


def test_codegen_golden_heap_weights_testbench(golden_description: str) -> None:
    """y = (x @ w + b) * s with the weights on the heap (`--weight-storage malloc`):
    row pointers, allocated and read by _load, freed by _unload and on a failed load;
    the testbench loads and unloads.
    """
    generated = _compile(
        describe(_weight_model(), golden_description),
        weight_storage="malloc",
        model_name="heap_weights_model",
        emit_testbench=True,
    )
    assert_golden(generated, GOLDEN_DIR / "heap_weights_model_testbench.c")


def test_heap_weights_keep_restrict() -> None:
    # Each heap weight is a buffer of its own, passed by its name.
    static = _compile(_weight_model(), weight_storage="static")
    heap = _compile(_weight_model(), weight_storage="malloc")
    assert heap.count("[restrict ") == static.count("[restrict ") > 0


def test_heap_weight_pointers_without_restrict_arrays() -> None:
    generated = _compile(
        _weight_model(), weight_storage="malloc", restrict_arrays=False
    )
    assert "restrict" not in generated.split("restrict_arrays")[-1]
    assert re.search(r"^float \(\*\w+\)\[3\];$", generated, re.M)


def test_auto_keeps_small_weights_static() -> None:
    assert _compile(_weight_model()) == _compile(
        _weight_model(), weight_storage="static"
    ).replace(" *   weight_storage: static\n", "")


@pytest.mark.parametrize("storage", ["static", "malloc"])
def test_weights_match_onnxruntime(tmp_path: Path, storage: str) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_weight_model(), model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--temp-dir-root",
            str(tmp_path),
            "--large-weight-threshold",
            "1",
            "--weight-storage",
            storage,
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result


def _state_weight_model(width: int) -> onnx.ModelProto:
    """acc_next = acc * s + x: a state, one temporary and one weight."""

    nodes = [
        helper.make_node("Mul", ["acc", "s"], ["scaled"]),
        helper.make_node("Add", ["scaled", "x"], ["acc_next"]),
    ]
    graph = helper.make_graph(
        nodes,
        "state",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, width]),
            helper.make_tensor_value_info("acc", TensorProto.FLOAT, [1, width]),
        ],
        [helper.make_tensor_value_info("acc_next", TensorProto.FLOAT, [1, width])],
        initializer=[numpy_helper.from_array(np.array([2.0], np.float32), "s")],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )


@pytest.mark.parametrize(
    ("state_storage", "weights", "state"),
    [
        # Both auto: once the static data reaches 1 GiB, both move.
        ("auto", "from model.bin, heap", "(heap)"),
        # A fixed state storage stays; the weights still move.
        ("static", "from model.bin, heap", "(static)"),
    ],
)
def test_auto_moves_weights_once_static_data_reaches_1_gib(
    state_storage: str, weights: str, state: str
) -> None:
    # State and temporaries of 640 MiB each: 1.25 GiB of static data.
    generated = Compiler(
        CompilerOptions(
            state_pairs=(StatePair("acc", "acc_next"),),
            state_storage=state_storage,
            large_weight_threshold=1,
        )
    ).compile(_state_weight_model(160 * 1024**2))
    lines = memory_section_lines(generated)
    assert weights in lines[0]
    assert lines[1].endswith(state)


def test_static_data_leaves_out_heap_weights() -> None:
    generated = _compile(_weight_model(), weight_storage="malloc")
    assert "note:" not in "\n".join(memory_section_lines(generated))


_LOAD_HARNESS = r"""
#include <stdio.h>
static void run(const char *label) {
    const float x[2][4] = {{1, 2, 3, 4}, {-1, 0.5f, 2, -3}};
    float y[2][3] = {{42, 42, 42}, {42, 42, 42}};
    model(x, y);
    printf("%s", label);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            printf(" %.6g", y[i][j]);
    printf("\n");
}
int main(void) {
    if (model_load("missing.bin")) return 1;
    run("missing");
    if (!model_load("model.bin")) return 2;
    run("loaded");
    if (!model_load("model.bin")) return 3;
    run("reloaded");
    model_unload();
    run("unloaded");
    return 0;
}
"""


def test_failed_load_leaves_no_heap_weights(tmp_path: Path) -> None:
    # A failed _load frees the weights: the model function does not run on
    # unfilled buffers. Loading again reuses them, _unload frees them.
    compiler_cmd = cli._resolve_compiler(None)
    if compiler_cmd is None:
        pytest.skip("No C compiler available")
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_weight_model(), model_path)
    out_path = tmp_path / "model.c"
    exit_code = cli.main(
        [
            "compile",
            str(model_path),
            str(out_path),
            "--large-weight-threshold",
            "1",
            "--weight-storage",
            "malloc",
        ]
    )
    assert exit_code == 0
    source = tmp_path / "harness.c"
    source.write_text(
        out_path.read_text(encoding="utf-8") + _LOAD_HARNESS, encoding="utf-8"
    )
    exe_path = tmp_path / "harness"
    subprocess.run(
        [
            *compiler_cmd,
            "-std=c99",
            "-Wall",
            "-Werror",
            str(source),
            "-o",
            str(exe_path),
            "-lm",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(exe_path)], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run
    lines = {line.split()[0]: line.split()[1:] for line in run.stdout.splitlines()}
    untouched = ["42"] * 6
    assert lines["missing"] == untouched
    assert lines["unloaded"] == untouched
    assert lines["loaded"] == lines["reloaded"] != untouched
    weights = {
        t.name: numpy_helper.to_array(t) for t in _weight_model().graph.initializer
    }
    x = np.array([[1, 2, 3, 4], [-1, 0.5, 2, -3]], dtype=np.float32)
    expected = (x @ weights["w"] + weights["b"]) * weights["s"]
    np.testing.assert_allclose(
        np.array(lines["loaded"], dtype=np.float32).reshape(2, 3), expected, rtol=1e-5
    )
