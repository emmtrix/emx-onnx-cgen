"""Kernels have no loops over static axes of extent 1."""

from __future__ import annotations

import re
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.axis_loops import ElementLoopNest


def test_static_axes_of_extent_1_get_no_loop() -> None:
    nest = ElementLoopNest.over((1, 14, 1, "n"))
    assert nest.index_vars == ("0", "i1", "0", "i3")
    assert nest.loop_vars == ("i1", "i3")
    assert nest.loop_sizes == (14, "n")
    assert nest.index == "[0][i1][0][i3]"


def test_dynamic_axis_keeps_its_loop() -> None:
    nest = ElementLoopNest.over(("n", 0))
    assert nest.loop_vars == ("i0", "i1")
    assert nest.index == "[i0][i1]"


def test_one_element_needs_no_loop() -> None:
    nest = ElementLoopNest.over((1,))
    assert nest.loop_vars == ()
    assert nest.index == "[0]"


def _broadcast_add_model() -> onnx.ModelProto:
    """The attention-mask Add of a decode step: batch and query length 1."""

    graph = helper.make_graph(
        [helper.make_node("Add", ["scores", "mask"], ["out"])],
        "broadcast_add",
        [
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3, 1, "n"]),
            helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 1, "n"]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 1, "n"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_broadcast_add_loops_over_the_other_axes_only(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_broadcast_add_model())
    assert re.search(r"< 1;", generated) is None
    assert "output[0][i1][0][i3] = " in generated
    # n may be 1 at run time, too
    verify_for_dims(_broadcast_add_model(), tmp_path, [{"n": 1}, {"n": 5}])


def _copy_ops_model() -> onnx.ModelProto:
    """Concat, Transpose, Unsqueeze and Gather of a decode step: query length 1."""

    graph = helper.make_graph(
        [
            helper.make_node("Concat", ["a", "b"], ["cat"], axis=2),
            helper.make_node("Transpose", ["cat"], ["t"], perm=[2, 1, 0, 3]),
            helper.make_node("Unsqueeze", ["t", "axes"], ["u"]),
            helper.make_node("Gather", ["u", "index"], ["out"], axis=0),
        ],
        "copy_ops",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 3, 1, "n"]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 3, 1, "n"]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 3, 1, "n"])],
        initializer=[
            helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
            helper.make_tensor("index", TensorProto.INT64, [1], [-1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_copy_ops_loop_over_the_other_axes_only(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_copy_ops_model())
    assert re.search(r"< 1;", generated) is None
    assert "output[0][i1][1][i3] = input_1[0][i1][0][i3];" in generated
    assert "output[i0][i1][0][i3] = input0[0][i1][i0][i3];" in generated
    assert "output[i0][0][i2][0][i4] = input0[i0][i2][0][i4];" in generated
    assert "output[0][0][i2][0][i4] = data[gather_index][0][i2][0][i4];" in generated
    verify_for_dims(_copy_ops_model(), tmp_path, [{"n": 1}, {"n": 5}])


def _reshape_and_split_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [
            helper.make_node("Reshape", ["x", "shape"], ["r"]),
            helper.make_node("Split", ["r", "sizes"], ["first", "rest"], axis=1),
        ],
        "reshape_and_split",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4, 1])],
        [
            helper.make_tensor_value_info("first", TensorProto.FLOAT, [1, 1, 2]),
            helper.make_tensor_value_info("rest", TensorProto.FLOAT, [1, 3, 2]),
        ],
        initializer=[
            helper.make_tensor("shape", TensorProto.INT64, [3], [1, 4, 2]),
            helper.make_tensor("sizes", TensorProto.INT64, [2], [1, 3]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_reshape_and_split_loop_over_the_other_axes_only(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_reshape_and_split_model())
    assert re.search(r"< 1;", generated) is None
    assert "output[0][i1][i2] = input0_data[(i1 * 2 + i2)];" in generated
    assert "output_0[0][0][i2] = input0[0][0][i2];" in generated
    assert "output_1[0][i1][i2] = input0[0][i1 + 1][i2];" in generated
    verify_for_dims(_reshape_and_split_model(), tmp_path, [{}])


def _matmul_model() -> onnx.ModelProto:
    """The attention scores of a decode step and the quantization of a hidden state."""

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["q", "k"], ["scores"]),
            helper.make_node("DynamicQuantizeLinear", ["h"], ["hq", "scale", "zero"]),
        ],
        "matmul",
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 3, 1, 4]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 3, 4, "n"]),
            helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 1, 8]),
        ],
        [
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3, 1, "n"]),
            helper.make_tensor_value_info("hq", TensorProto.UINT8, [1, 1, 8]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("zero", TensorProto.UINT8, []),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_matmul_loops_over_the_other_axes_only(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_matmul_model())
    assert re.search(r"< 1;", generated) is None
    assert "acc += input0[0][i1][0][k] * input1[0][i1][k][i3];" in generated
    assert "output[0][i1][0][i3] = acc;" in generated
    assert "output[0][0][i2] = (uint8_t)rounded;" in generated
    verify_for_dims(_matmul_model(), tmp_path, [{"n": 1}, {"n": 5}])


def _normalize_and_quantize_model() -> onnx.ModelProto:
    """Softmax, ReduceMean, QuantizeLinear/DequantizeLinear and ScatterND of a decode step."""

    graph = helper.make_graph(
        [
            helper.make_node("Softmax", ["scores"], ["probs"], axis=-1),
            helper.make_node("ReduceMean", ["probs"], ["mean"], axes=[3], keepdims=1),
            helper.make_node("QuantizeLinear", ["probs", "scale", "zero"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["dq"]),
            helper.make_node(
                "ScatterND", ["data", "indices", "updates"], ["scattered"]
            ),
        ],
        "normalize_and_quantize",
        [
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3, 1, "n"]),
            helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 4, 1]),
            helper.make_tensor_value_info("updates", TensorProto.FLOAT, [1, 1]),
        ],
        [
            helper.make_tensor_value_info("mean", TensorProto.FLOAT, [1, 3, 1, 1]),
            helper.make_tensor_value_info("dq", TensorProto.FLOAT, [1, 3, 1, "n"]),
            helper.make_tensor_value_info("scattered", TensorProto.FLOAT, [1, 4, 1]),
        ],
        initializer=[
            helper.make_tensor("scale", TensorProto.FLOAT, [], [0.01]),
            helper.make_tensor("zero", TensorProto.UINT8, [], [3]),
            helper.make_tensor("indices", TensorProto.INT64, [1, 2], [0, -2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_normalize_and_quantize_loop_over_the_other_axes_only(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_normalize_and_quantize_model())
    assert re.search(r"< 1;", generated) is None
    assert "output[0][i1][0][i3] = value / sum;" in generated
    assert "output[0][i1][0][0] = acc / " in generated
    assert "output[0][i1][0][i3] = (float)dequantized;" in generated
    assert "output[index0][index1][0] = update_val;" in generated
    verify_for_dims(_normalize_and_quantize_model(), tmp_path, [{"n": 1}, {"n": 5}])
