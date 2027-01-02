"""DequantizeLinear folded into the kernels that read its output: a view that
computes its elements (`TensorView.value_map`)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.tensor_view import TensorView, ValueMap, ViewAxis

FLOAT = TensorProto.FLOAT


def _lm_head(
    rows: int,
    *,
    zero_point: np.ndarray | None = np.array(131, dtype=np.uint8),
    scale: np.ndarray = np.array(0.0123, dtype=np.float32),
    reader: str = "MatMul",
) -> onnx.ModelProto:
    """`MatMul(x, DequantizeLinear(Transpose(w_q)))`, the LM head of a model
    with a quantized tied embedding, for `rows` rows of `x`."""
    weight = np.random.default_rng(0).integers(0, 256, size=(16, 8), dtype=np.uint8)
    dq_inputs = ["w_t", "scale"] + ([] if zero_point is None else ["zp"])
    constants = [numpy_helper.from_array(weight, "w_q")]
    constants.append(numpy_helper.from_array(scale, "scale"))
    if zero_point is not None:
        constants.append(numpy_helper.from_array(zero_point, "zp"))
    if reader == "MatMul":
        output = helper.make_tensor_value_info("y", FLOAT, [1, rows, 16])
        read = helper.make_node("MatMul", ["x", "w"], ["y"], name="/lm_head")
    else:
        output = helper.make_tensor_value_info("y", FLOAT, [8, 16])
        read = helper.make_node(reader, ["w", "w"], ["y"], name="/reader")
    graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["w_q"], ["w_t"], perm=[1, 0], name="/t"),
            helper.make_node("DequantizeLinear", dq_inputs, ["w"], name="/dq"),
            read,
        ],
        "lm_head",
        [helper.make_tensor_value_info("x", FLOAT, [1, rows, 8])]
        if reader == "MatMul"
        else [],
        [output],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def _kernel_op_types(generated: str) -> list[str]:
    return [
        line.split(": ", 1)[1]
        for line in generated.splitlines()
        if line.startswith(" * OpType: ")
    ]


def _testbench_outputs(model: onnx.ModelProto, tensor_views: str, work: Path) -> dict:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    inputs = {"x": np.linspace(-2.0, 2.0, 8, dtype=np.float32).reshape(1, 1, 8)}
    options = CompilerOptions(
        emit_testbench=True, testbench_inputs=inputs, tensor_views=tensor_views
    )
    generated = Compiler(options).compile(model)
    c_path = work / f"{tensor_views}.c"
    exe_path = work / tensor_views
    c_path.write_text(generated, encoding="utf-8")
    subprocess.run(
        [compiler_cmd, "-std=c99", str(c_path), "-o", str(exe_path), "-lm"],
        check=True,
        capture_output=True,
    )
    result = subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)["outputs"]


def test_dequantize_linear_folds_into_a_matmul_with_one_row(tmp_path: Path) -> None:
    model = _lm_head(1)
    generated = Compiler(CompilerOptions()).compile(model)
    assert _kernel_op_types(generated) == ["MatMul"]
    assert "const uint8_t input1[restrict 16][8]" in generated
    assert (
        "acc += input0[0][0][k] * (((float)input1[i2][k] - 131.0f) * 0.0122999996f);"
        in generated
    )
    assert "(DequantizeLinear folded into this node)" in generated
    verify_for_dims(model, tmp_path, [{}])


def test_folded_dequantize_linear_computes_the_same_bits(tmp_path: Path) -> None:
    """Every element and the order of the sum stay those of the kernels the
    fold replaces."""
    model = _lm_head(1)
    assert _testbench_outputs(model, "single-write", tmp_path) == (
        _testbench_outputs(model, "off", tmp_path)
    )


def test_dequantize_linear_without_zero_point(tmp_path: Path) -> None:
    model = _lm_head(1, zero_point=None)
    generated = Compiler(CompilerOptions()).compile(model)
    assert "acc += input0[0][0][k] * ((float)input1[i2][k] * 0.0122999996f);" in (
        generated
    )
    verify_for_dims(model, tmp_path, [{}])


def test_dequantize_linear_stays_for_a_matmul_with_more_rows(tmp_path: Path) -> None:
    # Each element would be dequantized once per row; the Transpose still
    # folds into the DequantizeLinear kernel.
    model = _lm_head(3)
    generated = Compiler(CompilerOptions()).compile(model)
    assert _kernel_op_types(generated) == ["DequantizeLinear", "MatMul"]
    verify_for_dims(model, tmp_path, [{}])


@pytest.mark.parametrize(
    "case",
    ["reader_without_value_views", "per_axis_scale", "non_finite_scale"],
)
def test_dequantize_linear_stays(case: str) -> None:
    if case == "reader_without_value_views":
        model = _lm_head(1, reader="Add")
        expected = ["DequantizeLinear", "Add"]
    elif case == "per_axis_scale":
        model = _lm_head(
            1,
            scale=np.full(16, 0.0123, dtype=np.float32),
            zero_point=np.full(16, 131, dtype=np.uint8),
        )
        for node in model.graph.node:
            if node.op_type == "DequantizeLinear":
                node.attribute.append(helper.make_attribute("axis", 1))
        expected = ["DequantizeLinear", "MatMul"]
    else:
        model = _lm_head(1, scale=np.array(np.inf, dtype=np.float32))
        expected = ["DequantizeLinear", "MatMul"]
    generated = Compiler(CompilerOptions()).compile(model)
    assert _kernel_op_types(generated) == expected


def test_value_map_composes_with_index_maps() -> None:
    dequantize = TensorView(
        (ViewAxis(0), ViewAxis(1)), (None, None), ValueMap("float", "131.0f", "0.5f")
    )
    transpose = TensorView.permutation((1, 0))
    for composed in (transpose.then(dequantize), dequantize.then(transpose)):
        assert composed.value_map == dequantize.value_map
        assert not composed.is_identity
        assert composed.source_subscripts(("i0", "i1")) == ("i1", "i0")
    assert transpose.then(dequantize).describe("w_q", "w") == (
        "w[i0][i1] = (((float)w_q[i1][i0] - 131.0f) * 0.5f)"
    )
    with pytest.raises(ValueError, match="compute their elements"):
        dequantize.then(dequantize)
