from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.matmul_transpose_fusion import fuse_constant_transposes_into_matmul

_RNG = np.random.default_rng(7)


def _model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[str],
    initializers: list[onnx.TensorProto],
    opset: int = 21,
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        "matmul_transpose_fusion",
        inputs,
        [
            helper.make_tensor_value_info(name, TensorProto.UNDEFINED, None)
            for name in outputs
        ],
        initializer=initializers,
    )
    opsets = [helper.make_opsetid("", opset)]
    model = helper.make_model(
        graph, opset_imports=opsets, ir_version=helper.find_min_ir_version_for(opsets)
    )
    return onnx.shape_inference.infer_shapes(model)


def _float(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
    return numpy_helper.from_array(_RNG.normal(size=shape).astype(np.float32), name)


def _int8(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
    values = _RNG.integers(-128, 128, size=shape, dtype=np.int8)
    return numpy_helper.from_array(values, name)


def _x(shape: list[int]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)


def _fused(model: onnx.ModelProto) -> onnx.ModelProto:
    rewritten = onnx.ModelProto()
    rewritten.CopyFrom(model)
    rewritten, _ = fuse_constant_transposes_into_matmul(rewritten)
    return rewritten


def _op_types(model: onnx.ModelProto) -> list[str]:
    return [node.op_type for node in model.graph.node]


def _attrs(node: onnx.NodeProto) -> dict[str, object]:
    return {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}


def _verify_c(model: onnx.ModelProto, tmp_path: Path) -> None:
    """The generated C code (compiled with the fusion) matches ONNX Runtime."""
    onnx.checker.check_model(model)
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    result = cli.run_cli_command(["emx-onnx-cgen", "verify", str(model_path)])
    assert result.exit_code == 0, result.result
    assert (result.result or "").startswith("OK"), result.result


def _transposed_weight_model(perm: list[int] | None = None) -> onnx.ModelProto:
    attrs = {} if perm is None else {"perm": perm}
    return _model(
        [
            helper.make_node("Transpose", ["w"], ["w_t"], **attrs),
            helper.make_node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [_x([3, 5])],
        ["y"],
        [_float("w", (4, 5))],
    )


@pytest.mark.parametrize("perm", [None, [1, 0]])
def test_transposed_constant_weight_is_read_in_place(perm, tmp_path: Path) -> None:
    model = _transposed_weight_model(perm)
    fused = _fused(model)
    assert _op_types(fused) == ["FusedMatMul"]
    (node,) = fused.graph.node
    assert node.domain == "com.microsoft"
    assert list(node.input) == ["x", "w"]
    assert _attrs(node) == {"transB": 1}
    assert "w_t" not in {info.name for info in fused.graph.value_info}
    _verify_c(model, tmp_path)


def test_transposed_constant_left_operand(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["w"], ["w_t"], perm=[0, 2, 1]),
            helper.make_node("MatMul", ["w_t", "x"], ["y"]),
        ],
        [_x([2, 4, 3])],
        ["y"],
        [_float("w", (2, 4, 5))],
    )
    (node,) = _fused(model).graph.node
    assert list(node.input) == ["w", "x"]
    assert _attrs(node) == {"transA": 1}
    _verify_c(model, tmp_path)


def _tied_lm_head_model(
    scale_shape: tuple[int, ...] = (), axis: int | None = None
) -> onnx.ModelProto:
    """The quantized embedding of an LLM, gathered for the input and
    transposed for the LM head, as in the Qwen2.5 int8 exports."""
    vocab, hidden = 6, 4
    scale_size = int(np.prod(scale_shape)) if scale_shape else 1
    scale = (_RNG.random(scale_size).astype(np.float32) / 50 + 0.01).reshape(
        scale_shape
    )
    zero_point = _RNG.integers(-3, 4, size=scale_shape, dtype=np.int8)
    attrs = {} if axis is None else {"axis": axis}
    return _model(
        [
            helper.make_node("Gather", ["embed_q", "ids"], ["embed_rows_q"]),
            helper.make_node(
                "DequantizeLinear", ["embed_rows_q", "embed_scale", "embed_zp"], ["h"]
            ),
            helper.make_node("Transpose", ["embed_q"], ["embed_t_q"], perm=[1, 0]),
            helper.make_node(
                "DequantizeLinear",
                ["embed_t_q", "head_scale", "head_zp"],
                ["embed_t"],
                **attrs,
            ),
            helper.make_node("MatMul", ["h", "embed_t"], ["logits"]),
        ],
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 3])],
        ["logits"],
        [
            _int8("embed_q", (vocab, hidden)),
            numpy_helper.from_array(np.float32(0.05), "embed_scale"),
            numpy_helper.from_array(np.int8(1), "embed_zp"),
            numpy_helper.from_array(scale, "head_scale"),
            numpy_helper.from_array(zero_point, "head_zp"),
        ],
    )


def test_tied_quantized_lm_head_dequantizes_untransposed_weights(
    tmp_path: Path,
) -> None:
    model = _tied_lm_head_model()
    fused = _fused(model)
    assert _op_types(fused) == [
        "Gather",
        "DequantizeLinear",
        "DequantizeLinear",
        "FusedMatMul",
    ]
    dequantize, matmul = fused.graph.node[2:]
    assert dequantize.input[0] == "embed_q"
    assert list(matmul.input) == ["h", dequantize.output[0]]
    assert _attrs(matmul) == {"transB": 1}
    (info,) = [i for i in fused.graph.value_info if i.name == dequantize.output[0]]
    assert [d.dim_value for d in info.type.tensor_type.shape.dim] == [6, 4]
    assert len(fused.graph.initializer) == len(model.graph.initializer)
    _verify_c(model, tmp_path)


@pytest.mark.parametrize("axis", [None, 1, -1])
def test_per_axis_dequantize_axis_follows_the_transpose(axis, tmp_path: Path) -> None:
    # Per output column of the LM head, i.e. axis 1 of the transposed weights.
    model = _tied_lm_head_model(scale_shape=(6,), axis=axis)
    dequantize = _fused(model).graph.node[2]
    assert _attrs(dequantize)["axis"] == 0
    _verify_c(model, tmp_path)


def test_blocked_dequantize_is_kept() -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["w_q"], ["w_t_q"], perm=[1, 0]),
            helper.make_node(
                "DequantizeLinear",
                ["w_t_q", "scale"],
                ["w_t"],
                axis=0,
                block_size=2,
            ),
            helper.make_node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [_x([3, 4])],
        ["y"],
        [
            _int8("w_q", (6, 4)),
            numpy_helper.from_array(np.full((2, 6), 0.1, np.float32), "scale"),
        ],
    )
    assert _op_types(_fused(model)) == ["Transpose", "DequantizeLinear", "MatMul"]


@pytest.mark.parametrize(
    "case",
    [
        "runtime_operand",
        "shared_transpose",
        "graph_output",
        "batch_perm",
        "rank3_default",
    ],
)
def test_unsupported_patterns_are_kept(case: str) -> None:
    nodes = [helper.make_node("MatMul", ["x", "w_t"], ["y"])]
    inputs = [_x([2, 3, 5])]
    outputs = ["y"]
    initializers = [_float("w", (2, 4, 5))]
    transpose = helper.make_node("Transpose", ["w"], ["w_t"], perm=[0, 2, 1])
    if case == "runtime_operand":
        inputs.append(helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 4, 5]))
        initializers = []
    elif case == "shared_transpose":
        nodes.append(helper.make_node("Relu", ["w_t"], ["z"]))
        outputs.append("z")
    elif case == "graph_output":
        outputs.append("w_t")
    elif case == "batch_perm":
        initializers = [_float("w", (5, 2, 4))]
        transpose = helper.make_node("Transpose", ["w"], ["w_t"], perm=[1, 0, 2])
    elif case == "rank3_default":
        initializers = [_float("w", (4, 5, 2))]
        transpose = helper.make_node("Transpose", ["w"], ["w_t"])
    model = _model([transpose, *nodes], inputs, outputs, initializers)
    fused, changed = fuse_constant_transposes_into_matmul(model)
    assert not changed
    assert "MatMul" in _op_types(fused)
    assert "Transpose" in _op_types(fused)


def test_integer_matmul_is_kept() -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["w"], ["w_t"]),
            helper.make_node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.INT32, [3, 5])],
        ["y"],
        [numpy_helper.from_array(np.ones((4, 5), np.int32), "w")],
    )
    _, changed = fuse_constant_transposes_into_matmul(model)
    assert not changed


@pytest.mark.parametrize("rows", [["n", 5], [9, 5], [3, 3, 5]])
def test_many_or_unknown_rows_keep_the_transpose(rows) -> None:
    # Above a few rows the slower transposed read costs more than the copy.
    model = _model(
        [
            helper.make_node("Transpose", ["w"], ["w_t"]),
            helper.make_node("MatMul", ["x", "w_t"], ["y"]),
        ],
        [_x(rows)],
        ["y"],
        [_float("w", (4, 5))],
    )
    _, changed = fuse_constant_transposes_into_matmul(model)
    assert not changed


def test_vector_operand_is_one_row(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Transpose", ["w"], ["w_t"]),
            helper.make_node("MatMul", ["w_t", "x"], ["y"]),
        ],
        [_x([4])],
        ["y"],
        [_float("w", (4, 5))],
    )
    (node,) = _fused(model).graph.node
    assert _attrs(node) == {"transA": 1}
    _verify_c(model, tmp_path)


def test_runtime_dims_reach_the_fused_matmul_kernel(tmp_path: Path) -> None:
    """FusedMatMul kernels take the runtime dims like every other kernel."""
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not compiler_cmd:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    graph = helper.make_graph(
        [
            helper.make_node(
                "FusedMatMul", ["x", "w"], ["y"], domain="com.microsoft", transB=1
            )
        ],
        "fused_matmul_runtime_dims",
        [_x(["n", 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 4])],
        initializer=[_float("w", (4, 5))],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    model = helper.make_model(graph, opset_imports=opsets, ir_version=10)
    source = Compiler(CompilerOptions(dim_param_upper_bounds={"n": 4})).compile(model)
    c_path = tmp_path / "model.c"
    c_path.write_text(source, encoding="utf-8")
    subprocess.run(
        [compiler_cmd, "-std=c99", "-Wall", "-Werror", "-c", str(c_path)]
        + ["-o", str(tmp_path / "model.o")],
        check=True,
        capture_output=True,
    )
