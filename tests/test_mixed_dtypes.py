from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

from ort_utils import run_ort
from emx_onnx_cgen.compiler import Compiler


def _make_mixed_dtype_model() -> onnx.ModelProto:
    float_input = helper.make_tensor_value_info("float_in", TensorProto.FLOAT, [2, 2])
    int_input = helper.make_tensor_value_info("int_in", TensorProto.INT32, [2, 2])
    output = helper.make_tensor_value_info("out", TensorProto.INT32, [2, 2])
    bias = helper.make_tensor("bias", TensorProto.INT32, [2, 2], [1, 2, 3, 4])
    add = helper.make_node("Add", ["int_in", "bias"], ["out"])
    graph = helper.make_graph(
        [add], "mixed_dtype_graph", [float_input, int_input], [output], [bias]
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=11,
    )


def _make_cast_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 2])
    output = helper.make_tensor_value_info("output", TensorProto.INT32, [2, 2])
    node = helper.make_node(
        "Cast",
        ["input"],
        ["output"],
        to=TensorProto.INT32,
    )
    graph = helper.make_graph(
        [node],
        "cast_graph",
        [input_info],
        [output],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=11,
    )


def _make_castlike_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 2])
    like_info = helper.make_tensor_value_info("like", TensorProto.INT32, [2, 2])
    output = helper.make_tensor_value_info("output", TensorProto.INT32, [2, 2])
    node = helper.make_node(
        "CastLike",
        ["input", "like"],
        ["output"],
    )
    graph = helper.make_graph(
        [node],
        "castlike_graph",
        [input_info, like_info],
        [output],
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 19)],
        ir_version=11,
    )


def _make_constant_string_model() -> onnx.ModelProto:
    output = helper.make_tensor_value_info("out", TensorProto.STRING, [2])
    constant = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["const_out"],
        value_strings=[b"hello", b"world"],
    )
    identity = helper.make_node("Identity", ["const_out"], ["out"])
    graph = helper.make_graph(
        [constant, identity], "constant_string_graph", [], [output]
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=11,
    )


def test_compile_supports_mixed_dtypes() -> None:
    model = _make_mixed_dtype_model()
    compiler = Compiler()
    generated = compiler.compile(model)
    assert "const float float_in[restrict 2][2]" in generated
    assert "const int32_t int_in[restrict 2][2]" in generated
    assert "int32_t out[restrict 2][2]" in generated


def test_mixed_dtype_model_matches_onnxruntime() -> None:
    model = _make_mixed_dtype_model()
    float_input = np.random.rand(2, 2).astype(np.float32)
    int_input = np.array([[5, -2], [7, 0]], dtype=np.int32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"float_in": float_input, "int_in": int_input})

    evaluator = ReferenceEvaluator(model)
    (reference_out,) = evaluator.run(
        None, {"float_in": float_input, "int_in": int_input}
    )
    np.testing.assert_array_equal(reference_out, ort_out)


def test_cast_matches_numpy() -> None:
    model = _make_cast_model()
    input_data = np.array([[1.25, -2.5], [3.0, 4.75]], dtype=np.float32)
    expected = input_data.astype(np.int32)
    evaluator = ReferenceEvaluator(model)
    (reference_out,) = evaluator.run(None, {"input": input_data})
    np.testing.assert_array_equal(reference_out, expected)


def test_castlike_matches_numpy() -> None:
    model = _make_castlike_model()
    input_data = np.array([[1.25, -2.5], [3.0, 4.75]], dtype=np.float32)
    like_data = np.array([[1, 2], [3, 4]], dtype=np.int32)
    expected = input_data.astype(np.int32)
    evaluator = ReferenceEvaluator(model)
    (reference_out,) = evaluator.run(None, {"input": input_data, "like": like_data})
    np.testing.assert_array_equal(reference_out, expected)


def test_compile_supports_constant_string_initializer() -> None:
    model = _make_constant_string_model()
    compiler = Compiler()
    generated = compiler.compile(model)
    assert (
        "const EMX_UNUSED char weight1_const_out[2][EMX_STRING_MAX_LEN] = {"
        in generated
    )
    assert '"hello"' in generated
    assert '"world"' in generated
