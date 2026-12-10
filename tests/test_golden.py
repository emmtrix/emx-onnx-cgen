from __future__ import annotations

# NOTE: This file contains only golden codegen tests.

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from typing import Callable
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

from emx_onnx_cgen import Compiler, cli
from emx_onnx_cgen.codegen.c_emitter import CEmitter
from emx_onnx_cgen.errors import CodegenError
from emx_onnx_cgen.codegen.memory_report import without_memory_section
from emx_onnx_cgen.compiler import CompilerOptions
from emx_onnx_cgen.sequence_shape_hints import parse_sequence_element_shape_hints
from dynamic_dim_verify import verify_for_dims
from golden_utils import assert_golden, describe
from ort_utils import run_ort


def _run_reference(
    model: onnx.ModelProto, inputs: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    evaluator = ReferenceEvaluator(model)
    outputs = evaluator.run(None, inputs)
    assert isinstance(outputs, list)  # a dict only with intermediate=True
    return {output.name: value for output, value in zip(model.graph.output, outputs)}


def _make_binary_model(op_type: str, shape: list[int]) -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, shape)
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)
    node = helper.make_node(op_type, inputs=["a", "b"], outputs=["out"])
    graph = helper.make_graph(
        [node], f"{op_type.lower()}_graph", [input_a, input_b], [output]
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_prelu_channel_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3, 4])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3, 4])
    node = helper.make_node("PRelu", inputs=["a", "b"], outputs=["out"])
    graph = helper.make_graph(
        [node], "prelu_channel_graph", [input_a, input_b], [output]
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 6)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_mod_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Mod", inputs=["a", "b"], outputs=["out"], fmod=1)
    graph = helper.make_graph([node], "mod_graph", [input_a, input_b], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_add_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3, 4])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3, 4])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3, 4])
    node = helper.make_node("Add", inputs=["a", "b"], outputs=["out"])
    graph = helper.make_graph([node], "add_graph", [input_a, input_b], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_mul_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Mul", inputs=["a", "b"], outputs=["out"])
    graph = helper.make_graph([node], "mul_graph", [input_a, input_b], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_io_model() -> onnx.ModelProto:
    seq_input = helper.make_tensor_sequence_value_info(
        "seq_in", TensorProto.FLOAT, [2, 3]
    )
    tensor_input = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    seq_output = helper.make_tensor_sequence_value_info(
        "seq_out", TensorProto.FLOAT, [2, 3]
    )
    tensor_output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    identity_node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph(
        [identity_node],
        "sequence_io_graph",
        [seq_input, tensor_input],
        [seq_output, tensor_output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    return model


def _make_ragged_sequence_identity_model() -> onnx.ModelProto:
    seq_input = helper.make_tensor_sequence_value_info(
        "seq_in", TensorProto.FLOAT, ["N"]
    )
    seq_output = helper.make_tensor_sequence_value_info(
        "seq_out", TensorProto.FLOAT, ["N"]
    )
    identity_node = helper.make_node("Identity", inputs=["seq_in"], outputs=["seq_out"])
    graph = helper.make_graph(
        [identity_node],
        "ragged_sequence_identity_graph",
        [seq_input],
        [seq_output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    return model


def _make_mul_add_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3])
    input_c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    mul_node = helper.make_node("Mul", inputs=["a", "b"], outputs=["mul_out"])
    add_node = helper.make_node("Add", inputs=["mul_out", "c"], outputs=["out"])
    graph = helper.make_graph(
        [mul_node, add_node],
        "mul_add_graph",
        [input_a, input_b, input_c],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_mul_add_relu_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3])
    input_c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    mul_node = helper.make_node("Mul", inputs=["a", "b"], outputs=["mul_out"])
    add_node = helper.make_node("Add", inputs=["mul_out", "c"], outputs=["add_out"])
    relu_node = helper.make_node("Relu", inputs=["add_out"], outputs=["out"])
    graph = helper.make_graph(
        [mul_node, add_node, relu_node],
        "mul_add_relu_graph",
        [input_a, input_b, input_c],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_large_temp_model() -> onnx.ModelProto:
    shape = [1, 257]
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, shape)
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)
    add_node = helper.make_node("Add", inputs=["a", "b"], outputs=["tmp"])
    relu_node = helper.make_node("Relu", inputs=["tmp"], outputs=["out"])
    graph = helper.make_graph(
        [add_node, relu_node],
        "large_temp_graph",
        [input_a, input_b],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_tanh_model() -> onnx.ModelProto:
    input_x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Tanh", inputs=["x"], outputs=["out"])
    graph = helper.make_graph([node], "tanh_graph", [input_x], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_relu_model() -> onnx.ModelProto:
    input_x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Relu", inputs=["x"], outputs=["out"])
    graph = helper.make_graph([node], "relu_graph", [input_x], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_identity_string_model() -> onnx.ModelProto:
    input_x = helper.make_tensor_value_info("x", TensorProto.STRING, [2])
    output = helper.make_tensor_value_info("out", TensorProto.STRING, [2])
    node = helper.make_node("Identity", inputs=["x"], outputs=["out"])
    graph = helper.make_graph([node], "identity_string_graph", [input_x], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_string_normalizer_model() -> onnx.ModelProto:
    input_x = helper.make_tensor_value_info("x", TensorProto.STRING, [4])
    output = helper.make_tensor_value_info("out", TensorProto.STRING, [3])
    node = helper.make_node(
        "StringNormalizer",
        inputs=["x"],
        outputs=["out"],
        case_change_action="UPPER",
        is_case_sensitive=1,
        stopwords=["monday"],
    )
    graph = helper.make_graph([node], "string_normalizer_graph", [input_x], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 10)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_string_concat_model() -> onnx.ModelProto:
    input_x = helper.make_tensor_value_info("x", TensorProto.STRING, [3])
    input_y = helper.make_tensor_value_info("y", TensorProto.STRING, [1])
    output = helper.make_tensor_value_info("out", TensorProto.STRING, [3])
    node = helper.make_node(
        "StringConcat",
        inputs=["x", "y"],
        outputs=["out"],
    )
    graph = helper.make_graph(
        [node], "string_concat_graph", [input_x, input_y], [output]
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 20)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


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
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_matmul_model() -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
    input_b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [3, 4])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])
    node = helper.make_node("MatMul", inputs=["a", "b"], outputs=["out"])
    graph = helper.make_graph([node], "matmul_graph", [input_a, input_b], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_add_initializer_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    weight_values = np.linspace(0.1, 0.6, num=6, dtype=np.float32).reshape(2, 3)
    weight_initializer = helper.make_tensor(
        "weight",
        TensorProto.FLOAT,
        dims=[2, 3],
        vals=weight_values.flatten().tolist(),
    )
    weight_info = helper.make_tensor_value_info("weight", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Add", inputs=["in0", "weight"], outputs=["out"])
    graph = helper.make_graph(
        [node],
        "add_init_graph",
        [input_info, weight_info],
        [output],
        initializer=[weight_initializer],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_large_weight_initializer_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    weight_values = np.linspace(0.1, 0.6, num=6, dtype=np.float32).reshape(2, 3)
    weight_initializer = helper.make_tensor(
        "weight_large",
        TensorProto.FLOAT,
        dims=[2, 3],
        vals=weight_values.flatten().tolist(),
    )
    weight_info = helper.make_tensor_value_info(
        "weight_large", TensorProto.FLOAT, [2, 3]
    )
    node = helper.make_node("Add", inputs=["in0", "weight_large"], outputs=["out"])
    graph = helper.make_graph(
        [node],
        "add_large_init_graph",
        [input_info, weight_info],
        [output],
        initializer=[weight_initializer],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _load_official_onnx_model(repo_relative_path: str) -> onnx.ModelProto:
    return onnx.load(Path(__file__).resolve().parent.parent / repo_relative_path)


def _mark_dynamic_dims(
    model: onnx.ModelProto,
    *,
    input_dim_params: list[str],
    output_dim_params: list[str],
) -> onnx.ModelProto:
    for value_info in model.graph.input:
        for dim, dim_param in zip(
            value_info.type.tensor_type.shape.dim, input_dim_params
        ):
            dim.dim_param = dim_param
    for value_info in model.graph.output:
        for dim, dim_param in zip(
            value_info.type.tensor_type.shape.dim, output_dim_params
        ):
            dim.dim_param = dim_param
    return model


def test_codegen_golden_tanh(golden_description: str) -> None:
    """Tanh of a 2x3 float tensor: one unary elementwise kernel."""
    model = _make_tanh_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "tanh_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_relu(golden_description: str) -> None:
    """Relu of a 2x3 float tensor: one unary elementwise kernel."""
    model = _make_relu_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "relu_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_sequence_io(golden_description: str) -> None:
    """A tensor sequence as graph input and output, copied by Identity."""
    model = _make_sequence_io_model()
    compiler = Compiler(CompilerOptions(model_name="sequence_io_model"))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "sequence_io_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_ragged_sequence_identity(golden_description: str) -> None:
    """Identity of a sequence whose elements have different lengths (at most 8,
    `--sequence-element-shape`).
    """
    model = _make_ragged_sequence_identity_model()
    compiler = Compiler(
        CompilerOptions(
            model_name="ragged_sequence_identity_model",
            sequence_element_shapes=parse_sequence_element_shape_hints(
                ["seq_in=[<=8]"]
            ),
        )
    )
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "ragged_sequence_identity_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_dynamic_dims(golden_description: str) -> None:
    """Relu with the dynamic dims N and C: runtime dims as parameters of the model and the
    kernel.
    """
    model = _mark_dynamic_dims(
        _make_relu_model(),
        input_dim_params=["N", "C"],
        output_dim_params=["N", "C"],
    )
    compiler = Compiler(
        CompilerOptions(
            model_name="dynamic_dims_model",
        )
    )
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "dynamic_dims_model.c"
    assert_golden(generated, golden_path)


def test_tanh_matches_onnxruntime() -> None:
    model = _make_tanh_model()
    input_x = np.random.rand(2, 3).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"x": input_x})

    reference_outputs = _run_reference(model, {"x": input_x})
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


def test_relu_matches_onnxruntime() -> None:
    model = _make_relu_model()
    input_x = np.random.randn(2, 3).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"x": input_x})

    reference_outputs = _run_reference(model, {"x": input_x})
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


def test_codegen_golden_add(golden_description: str) -> None:
    """Add of two 2x3 float tensors."""
    model = _make_add_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "add_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_add_no_restrict(golden_description: str) -> None:
    """Add of two 2x3 float tensors without `restrict` on the array parameters."""
    model = _make_add_model()
    compiler = Compiler(CompilerOptions(restrict_arrays=False))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "add_model_no_restrict.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_add_initializer(golden_description: str) -> None:
    """Add of a 2x3 input and a 2x3 weight: the weight as a static initializer."""
    model = _make_add_initializer_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "add_initializer_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_large_weight_loader(golden_description: str) -> None:
    """Add with a weight above the large weight threshold: the weight is read from a file
    by the generated loader, with testbench.
    """
    model = _make_large_weight_initializer_model()
    compiler = Compiler(
        CompilerOptions(
            model_name="large_weight_model",
            large_weight_threshold=4,
            emit_testbench=True,
        )
    )
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "large_weight_model_testbench.c"
    assert_golden(generated, golden_path)


def test_add_matches_onnxruntime() -> None:
    model = _make_add_model()
    input_a = np.random.rand(2, 3, 4).astype(np.float32)
    input_b = np.random.rand(2, 3, 4).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"a": input_a, "b": input_b})

    reference_outputs = _run_reference(model, {"a": input_a, "b": input_b})
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


def test_codegen_golden_mul(golden_description: str) -> None:
    """Mul of two 2x3 float tensors."""
    model = _make_mul_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "mul_model.c"
    assert_golden(generated, golden_path)


def test_mul_matches_onnxruntime() -> None:
    model = _make_mul_model()
    input_a = np.random.rand(2, 3).astype(np.float32)
    input_b = np.random.rand(2, 3).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"a": input_a, "b": input_b})

    reference_outputs = _run_reference(model, {"a": input_a, "b": input_b})
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "op_type, expected_fn",
    [
        ("Sub", lambda left, right: left - right),
        ("Div", lambda left, right: left / right),
        ("Pow", np.power),
        ("Min", np.minimum),
        ("Max", np.maximum),
        ("Mean", lambda left, right: (left + right) * 0.5),
        ("Sum", lambda left, right: left + right),
        ("PRelu", lambda left, right: np.where(left > 0.0, left, right * left)),
    ],
    ids=["Sub", "Div", "Pow", "Min", "Max", "Mean", "Sum", "PRelu"],
)
def test_binary_ops_match_numpy(
    op_type: str, expected_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> None:
    model = _make_binary_model(op_type, [2, 3])
    left = np.random.uniform(-1.0, 1.0, size=(2, 3)).astype(np.float32)
    right = np.random.uniform(0.1, 2.0, size=(2, 3)).astype(np.float32)
    if op_type in {"Div", "Pow"}:
        left = np.random.uniform(0.1, 2.0, size=(2, 3)).astype(np.float32)
    if op_type == "PRelu":
        left = np.random.uniform(-1.0, 1.0, size=(2, 3)).astype(np.float32)
        right = np.random.uniform(0.1, 1.0, size=(2, 3)).astype(np.float32)
    expected = expected_fn(left, right)
    reference_outputs = _run_reference(model, {"a": left, "b": right})
    np.testing.assert_allclose(reference_outputs["out"], expected, rtol=1e-4, atol=1e-5)


def test_prelu_channel_broadcast_matches_numpy() -> None:
    model = _make_prelu_channel_model()
    left = np.random.uniform(-1.0, 1.0, size=(2, 3, 4)).astype(np.float32)
    slope = np.random.uniform(0.1, 1.0, size=(3,)).astype(np.float32)
    expected = np.where(
        left > 0.0,
        left,
        left * slope.reshape(1, 3, 1),
    )
    reference_outputs = _run_reference(model, {"a": left, "b": slope})
    np.testing.assert_allclose(reference_outputs["out"], expected, rtol=1e-4, atol=1e-5)


def test_mod_matches_numpy() -> None:
    model = _make_mod_model()
    left = np.random.uniform(0.1, 2.0, size=(2, 3)).astype(np.float32)
    right = np.random.uniform(0.1, 2.0, size=(2, 3)).astype(np.float32)
    expected = np.fmod(left, right)
    reference_outputs = _run_reference(model, {"a": left, "b": right})
    np.testing.assert_allclose(reference_outputs["out"], expected, rtol=1e-4, atol=1e-5)


def test_codegen_golden_mul_add(golden_description: str) -> None:
    """Mul followed by Add on 2x3 float tensors: a temporary between two kernels."""
    model = _make_mul_add_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "mul_add_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_mul_add_relu(golden_description: str) -> None:
    """Mul, Add and Relu on 2x3 float tensors: a chain of temporaries."""
    model = _make_mul_add_relu_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "mul_add_relu_model.c"
    assert_golden(generated, golden_path)


@pytest.mark.parametrize(
    "storage",
    ["auto-pool", "static", "static-pool", "malloc", "malloc-scoped", "malloc-pool"],
)
def test_codegen_golden_large_temp_storage(
    storage: str, golden_description: str
) -> None:
    """A chain of large temporaries (a -> t1 -> t2 -> t3 -> out) in one storage mode for
    large temporaries (`--large-temp-storage`).
    """
    # One model for every storage, so the goldens can be compared side by side.
    model_name = f"large_temp_{storage.replace('-', '_')}_model"
    compiler = Compiler(
        CompilerOptions(model_name=model_name, large_temp_storage=storage)
    )
    generated = compiler.compile(
        describe(_make_large_temp_chain_model(1), golden_description)
    )
    assert_golden(generated, Path(__file__).parent / "golden" / f"{model_name}.c")


@pytest.mark.parametrize("storage", ["static-pool", "malloc-pool"])
def test_codegen_golden_bounded_runtime_temps_in_pool(
    storage: str, golden_description: str
) -> None:
    """A fixed-size large temporary and one of N rows (N <= 4) that share the temporary
    pool.
    """
    model_name = f"large_temp_{storage.replace('-', '_')}_bounded_model"
    compiler = Compiler(
        CompilerOptions(
            model_name=model_name,
            large_temp_storage=storage,
            dim_param_upper_bounds={"N": 4},
        )
    )
    generated = compiler.compile(
        describe(_make_mixed_size_large_temp_model(), golden_description)
    )
    assert_golden(generated, Path(__file__).parent / "golden" / f"{model_name}.c")


def test_large_temp_threshold_zero_disables_static_storage() -> None:
    model = _make_large_temp_model()

    static_generated = Compiler(CompilerOptions(large_temp_storage="static")).compile(
        model
    )
    stack_generated = Compiler(
        CompilerOptions(large_temp_threshold_bytes=0, large_temp_storage="static")
    ).compile(model)

    # Static storage keeps the large fixed-size temporary off the heap; only
    # runtime-sized temporaries use it.
    assert "    static float tmp0_tmp[1][257];" in static_generated
    assert "malloc(" not in static_generated
    assert "#include <stdlib.h>" not in static_generated

    # Threshold 0 keeps everything on the stack: the temporary becomes a
    # plain (non-static) local array.
    assert "static float tmp0_tmp" not in stack_generated
    assert "    float tmp0_tmp[1][257];" in stack_generated


def test_large_temp_storage_malloc_heap_allocates_fixed_size_temps() -> None:
    generated = Compiler(CompilerOptions(large_temp_storage="malloc")).compile(
        _make_large_temp_model()
    )
    assert " *   large_temp_storage: malloc" in generated
    assert "#include <stdlib.h>" in generated
    assert "float (*tmp0_tmp)[257] = malloc(sizeof(*tmp0_tmp) * 1);" in generated
    assert "free(tmp0_tmp);" in generated
    assert "static float tmp0_tmp" not in generated
    # Only a non-default setting is listed in the header.
    assert "large_temp_storage" not in Compiler().compile(_make_large_temp_model())


def test_large_temp_storage_defaults_to_auto_pool() -> None:
    model = _make_large_temp_chain_model(1)
    default = Compiler(CompilerOptions()).compile(model)
    auto = Compiler(CompilerOptions(large_temp_storage="auto-pool")).compile(model)
    assert default == auto
    # A small pool is static; _unload() exists with auto-pool anyway.
    assert "static EMX_POOL_ALIGN unsigned char tmp_pool[" in default
    assert "#include <stdlib.h>" not in default
    assert "void model_unload(void)" in default


def _make_runtime_rows_model() -> onnx.ModelProto:
    """``y = -relu(x)``: one temporary of n rows of 1024 floats (4 KiB each)."""
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["t"]), helper.make_node("Neg", ["t"], ["y"])],
        "runtime_rows_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 1024])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 1024])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


@pytest.mark.parametrize(
    ("rows", "on_heap"), [(256 * 1024 - 1, False), (256 * 1024, True)]
)
def test_auto_pool_moves_a_pool_of_one_gib_to_the_heap(
    rows: int, on_heap: bool
) -> None:
    # 256 Ki rows of 4 KiB are exactly 1 GiB.
    generated = Compiler(CompilerOptions(dim_param_upper_bounds={"n": rows})).compile(
        _make_runtime_rows_model()
    )
    static_pool = "static EMX_POOL_ALIGN unsigned char tmp_pool[" in generated
    heap_pool = "model_tmp_pool = malloc(" in generated
    assert (static_pool, heap_pool) == (not on_heap, on_heap)
    assert "void model_unload(void)" in generated


def test_large_temp_storage_rejects_unknown_value() -> None:
    with pytest.raises(CodegenError, match="large_temp_storage must be one of"):
        Compiler(CompilerOptions(large_temp_storage="stack"))


def test_large_temp_storage_malloc_matches_onnxruntime(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_make_large_temp_model(), model_path)
    verify = ["verify", str(model_path), "--temp-dir-root", str(tmp_path)]
    result = cli.run_cli_command([*verify, "--large-temp-storage", "malloc"])
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result
    # The option reached code generation: the code differs from static storage.
    static = cli.run_cli_command([*verify, "--large-temp-storage", "static"])
    assert result.generated_checksum and static.generated_checksum
    assert result.generated_checksum != static.generated_checksum


def _make_dynamic_large_temp_model() -> onnx.ModelProto:
    shape: list[str | int] = ["N", 257]
    graph = helper.make_graph(
        [
            helper.make_node("Relu", inputs=["a"], outputs=["tmp"]),
            helper.make_node("Relu", inputs=["tmp"], outputs=["out"]),
        ],
        "dynamic_large_temp_graph",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


def test_runtime_sized_large_temp_uses_heap() -> None:
    generated = Compiler(CompilerOptions()).compile(_make_dynamic_large_temp_model())
    assert "float (*tmp0_tmp)[257] = malloc(sizeof(*tmp0_tmp) * N);" in generated
    assert "free(tmp0_tmp);" in generated
    assert "static float tmp0_tmp" not in generated


def _make_large_temp_chain_model(first_dim: str | int) -> onnx.ModelProto:
    """a -> t1 -> t2 -> t3 -> out; t1 dies at node 1, t2 at node 2."""
    shape: list[str | int] = [first_dim, 257]
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["a"], ["t1"]),
            helper.make_node("Neg", ["t1"], ["t2"]),
            helper.make_node("Add", ["t2", "a"], ["t3"]),
            helper.make_node("Relu", ["t3"], ["out"]),
        ],
        "large_temp_chain_graph",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


def _model_function_lines(source: str) -> list[str]:
    start = source.index("\nvoid model(")
    return source[start : source.index("\n}\n", start)].splitlines()


@pytest.mark.parametrize("first_dim", [1, "N"], ids=["fixed", "runtime_sized"])
def test_large_temp_storage_malloc_scoped_frees_after_last_use(
    first_dim: str | int,
) -> None:
    # single-write: every temporary keeps a variable of its own.
    generated = Compiler(
        CompilerOptions(large_temp_storage="malloc-scoped", tensor_views="single-write")
    ).compile(_make_large_temp_chain_model(first_dim))
    lines = _model_function_lines(generated)

    def line_of(prefix: str) -> int:
        return next(i for i, line in enumerate(lines) if line.startswith(prefix))

    count = "N" if first_dim == "N" else "1"
    assert line_of("    node0_relu(") < line_of(
        f"    float (*tmp1_t2)[257] = malloc(sizeof(*tmp1_t2) * {count});"
    )
    assert line_of("    node1_neg(") < line_of("    free(tmp0_t1);")
    assert line_of("    free(tmp0_t1);") < line_of("    float (*tmp2_t3)[257]")
    # The last Relu calls the function of the first (same code).
    dim_arg = "N, " if first_dim == "N" else ""
    assert line_of(f"    node0_relu({dim_arg}tmp2_t3") < line_of("    free(tmp2_t3);")
    # A failed allocation releases only the buffers that are still live.
    t3_failure = lines[line_of("    if (tmp2_t3 == NULL") :][:3]
    assert t3_failure[1:] == [
        "        free(tmp1_t2);",
        "        return;",
    ]


def _make_zero_sized_heap_temp_model() -> onnx.ModelProto:
    """A runtime-sized heap temporary next to an output that does not use it."""
    shape: list[str | int] = ["N", 257]
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["a"], ["t1"]),
            helper.make_node("Relu", ["t1"], ["out1"]),
            helper.make_node("Neg", ["b"], ["out2"]),
        ],
        "zero_sized_heap_temp_graph",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, shape),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [4]),
        ],
        [
            helper.make_tensor_value_info("out1", TensorProto.FLOAT, shape),
            helper.make_tensor_value_info("out2", TensorProto.FLOAT, [4]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


# malloc(0) may return NULL; this driver makes it do so.
_ZERO_SIZE_MALLOC_PRELUDE = """#include <stdio.h>
#include <stdlib.h>
static void *null_on_zero_malloc(size_t size) {
    return size == 0 ? NULL : malloc(size);
}
#define malloc(size) null_on_zero_malloc(size)
"""

_ZERO_SIZE_MALLOC_DRIVER = """
int main(void) {
    static float a[1][257];
    static float out1[1][257];
    const float b[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float out2[4] = {0};
    model(0, a, b, out1, out2);
    printf("%g %g %g %g\\n", out2[0], out2[1], out2[2], out2[3]);
    return 0;
}
"""


@pytest.mark.parametrize(
    "storage", ["malloc-scoped", "malloc", "static", "malloc-pool", "static-pool"]
)
def test_zero_sized_heap_temp_is_no_allocation_failure(
    tmp_path: Path, storage: str
) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    generated = Compiler(CompilerOptions(large_temp_storage=storage)).compile(
        _make_zero_sized_heap_temp_model()
    )
    assert "if (tmp0_t1 == NULL && sizeof(*tmp0_t1) * N != 0) {" in generated
    source = tmp_path / "driver.c"
    source.write_text(
        _ZERO_SIZE_MALLOC_PRELUDE + generated + _ZERO_SIZE_MALLOC_DRIVER,
        encoding="utf-8",
    )
    exe = tmp_path / "driver"
    subprocess.run(
        [compiler_cmd, "-std=c99", str(source), "-o", str(exe), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    # With N = 0 the call must still run to the end and write out2.
    assert result.stdout.split() == ["-1", "-2", "-3", "-4"]


def test_fixed_size_heap_temp_checks_only_for_null() -> None:
    generated = Compiler(CompilerOptions(large_temp_storage="malloc")).compile(
        _make_large_temp_model()
    )
    assert "if (tmp0_tmp == NULL) {" in generated


def test_malloc_pool_places_fixed_size_temps_at_planned_offsets() -> None:
    # single-write: every temporary keeps a variable of its own.
    generated = Compiler(
        CompilerOptions(large_temp_storage="malloc-pool", tensor_views="single-write")
    ).compile(_make_large_temp_chain_model(1))
    # One allocation in model_load; t3 reuses the memory of t1, which is dead
    # after node 1.
    assert generated.count("malloc(") == 1
    assert "        model_tmp_pool = malloc(2068);" in generated
    assert "/* pool: 2068 bytes for 3 temporaries, 3084 without sharing */" in (
        generated.splitlines()
    )
    lines = _model_function_lines(generated)
    assert "    float (*tmp0_t1)[257] = (void *)(model_tmp_pool + 0);" in lines
    assert "    float (*tmp1_t2)[257] = (void *)(model_tmp_pool + 1040);" in lines
    assert "    float (*tmp2_t3)[257] = (void *)(model_tmp_pool + 0);" in lines
    # Declared at the first use, as with malloc-scoped.
    assert lines.index("    node0_relu(a, tmp0_t1);") < lines.index(
        "    float (*tmp1_t2)[257] = (void *)(model_tmp_pool + 1040);"
    )
    assert not [line for line in lines if "free(" in line]


_POOL_LIFETIME_DRIVER = """
#include <stdio.h>
static float a[1][257];
static float out[1][257];
static void run(void) {
    out[0][0] = 7.0f;
    model(a, out);
    printf("%g ", out[0][0]);
}
int main(void) {
    a[0][0] = -1.0f;
    run();
    if (!model_load("unused") || !model_load("unused")) {
        return 1;
    }
    run();
    model_unload();
    run();
    model_unload();
    return 0;
}
"""


def test_malloc_pool_lives_from_load_to_unload(tmp_path: Path) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    generated = Compiler(CompilerOptions(large_temp_storage="malloc-pool")).compile(
        _make_large_temp_chain_model(1)
    )
    source = tmp_path / "driver.c"
    source.write_text(generated + _POOL_LIFETIME_DRIVER, encoding="utf-8")
    exe = tmp_path / "driver"
    subprocess.run(
        [compiler_cmd, "-std=c99", str(source), "-o", str(exe), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    # Without a pool the call does nothing; between load and unload it runs
    # (relu(-relu(a) + a) is 0). A second load or unload is harmless.
    assert result.stdout.split() == ["7", "0", "7"]


def _make_mixed_size_large_temp_model() -> onnx.ModelProto:
    """A fixed-size and a runtime-sized large temporary."""
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["b"], ["fixed"]),
            helper.make_node("Relu", ["a"], ["runtime"]),
            helper.make_node("Add", ["runtime", "fixed"], ["out"]),
        ],
        "mixed_size_large_temp_graph",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, ["N", 257]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 257]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N", 257])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


def test_malloc_pool_runtime_sized_temp_failure_keeps_pool() -> None:
    lines = _model_function_lines(
        Compiler(CompilerOptions(large_temp_storage="malloc-pool")).compile(
            _make_mixed_size_large_temp_model()
        )
    )
    assert "    float (*tmp0_fixed)[257] = (void *)(model_tmp_pool + 0);" in lines
    start = lines.index(
        "    if (tmp1_runtime == NULL && sizeof(*tmp1_runtime) * N != 0) {"
    )
    # The pool belongs to model_load/model_unload, not to the call.
    assert lines[start + 1] == "        return;"


def test_malloc_pool_mixed_sizes_match_onnxruntime(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    # N stays dynamic, so one temporary is pooled and one is runtime-sized.
    onnx.save_model(_make_mixed_size_large_temp_model(), model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--temp-dir-root",
            str(tmp_path),
            "--large-temp-storage",
            "malloc-pool",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result


def test_malloc_pool_name_avoids_model_names() -> None:
    # A parameter named like the pool global would shadow it in the model
    # function, so the parameter is renamed.
    model = _make_large_temp_chain_model(1)
    model.graph.input[0].name = "model_tmp_pool"
    model.graph.node[0].input[0] = "model_tmp_pool"
    model.graph.node[2].input[1] = "model_tmp_pool"
    generated = Compiler(CompilerOptions(large_temp_storage="malloc-pool")).compile(
        model
    )
    assert "static unsigned char *model_tmp_pool;" in generated
    signature = next(
        line for line in generated.splitlines() if line.startswith("void model(")
    )
    assert "model_tmp_pool[" not in signature


def test_malloc_pool_dim_name_avoids_pool_global() -> None:
    model = _make_mixed_size_large_temp_model()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "model_tmp_pool"
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "model_tmp_pool"
    generated = Compiler(CompilerOptions(large_temp_storage="malloc-pool")).compile(
        model
    )
    assert "(void *)(model_tmp_pool + 0)" in generated
    signature = next(
        line for line in generated.splitlines() if line.startswith("void model(")
    )
    assert signature.startswith("void model(int model_tmp_pool_dim, ")


@pytest.mark.parametrize("name", ["model_load", "model_unload"])
def test_malloc_pool_testbench_calls_are_not_shadowed(
    tmp_path: Path, name: str
) -> None:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    model = _make_large_temp_chain_model(1)
    model.graph.input[0].name = name
    model.graph.node[0].input[0] = name
    model.graph.node[2].input[1] = name
    generated = Compiler(
        CompilerOptions(large_temp_storage="malloc-pool", emit_testbench=True)
    ).compile(model)
    source = tmp_path / "model.c"
    source.write_text(generated, encoding="utf-8")
    subprocess.run(
        [compiler_cmd, "-std=c99", "-c", str(source), "-o", str(tmp_path / "m.o")],
        check=True,
        capture_output=True,
        text=True,
    )


def test_static_pool_places_fixed_size_temps_without_allocator() -> None:
    # single-write: every temporary keeps a variable of its own.
    generated = Compiler(
        CompilerOptions(large_temp_storage="static-pool", tensor_views="single-write")
    ).compile(_make_large_temp_chain_model(1))
    assert "malloc(" not in generated
    assert "free(" not in generated
    assert "#include <stdlib.h>" not in generated
    lines = _model_function_lines(generated)
    # The layout of malloc-pool.
    assert "    /* pool: 2068 bytes for 3 temporaries, 3084 without sharing */" in lines
    assert "    static EMX_POOL_ALIGN unsigned char tmp_pool[2068];" in lines
    assert "#ifndef EMX_POOL_ALIGN" in generated
    assert "    float (*tmp0_t1)[257] = (void *)(tmp_pool + 0);" in lines
    assert "    float (*tmp1_t2)[257] = (void *)(tmp_pool + 1040);" in lines
    assert "    float (*tmp2_t3)[257] = (void *)(tmp_pool + 0);" in lines


def test_static_pool_runtime_sized_temp_is_scoped_heap() -> None:
    lines = _model_function_lines(
        Compiler(CompilerOptions(large_temp_storage="static-pool")).compile(
            _make_mixed_size_large_temp_model()
        )
    )
    assert "    float (*tmp0_fixed)[257] = (void *)(tmp_pool + 0);" in lines
    start = lines.index(
        "    if (tmp1_runtime == NULL && sizeof(*tmp1_runtime) * N != 0) {"
    )
    # The static pool is never freed.
    assert lines[start + 1] == "        return;"
    assert [line for line in lines if "free(" in line] == ["    free(tmp1_runtime);"]


@pytest.mark.parametrize(
    ("storage", "pool"),
    [("static-pool", "tmp_pool"), ("malloc-pool", "model_tmp_pool")],
)
def test_pool_places_bounded_runtime_sized_temps(storage: str, pool: str) -> None:
    # With N<=4 the runtime-sized temporary gets the room of 4 rows in the pool
    # (larger ones are placed first).
    generated = Compiler(
        CompilerOptions(large_temp_storage=storage, dim_param_upper_bounds={"N": 4})
    ).compile(_make_mixed_size_large_temp_model())
    lines = _model_function_lines(generated)
    assert f"    float (*tmp1_runtime)[257] = (void *)({pool} + 0);" in lines
    assert f"    float (*tmp0_fixed)[257] = (void *)({pool} + 4112);" in lines
    assert not [line for line in lines if "malloc(" in line or "free(" in line]


def _make_derived_and_unbounded_temp_model() -> onnx.ModelProto:
    """A temporary of ``N + 1`` rows (bounded through N) and one of ``M`` rows."""
    graph = helper.make_graph(
        [
            helper.make_node("Concat", ["a", "row"], ["cat"], axis=0),
            helper.make_node("Relu", ["cat"], ["out1"]),
            helper.make_node("Relu", ["c"], ["t2"]),
            helper.make_node("Neg", ["t2"], ["out2"]),
        ],
        "derived_and_unbounded_temp_graph",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, ["N", 257]),
            helper.make_tensor_value_info("row", TensorProto.FLOAT, [1, 257]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT, ["M", 257]),
        ],
        [
            helper.make_tensor_value_info("out1", TensorProto.FLOAT, ["N + 1", 257]),
            helper.make_tensor_value_info("out2", TensorProto.FLOAT, ["M", 257]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


def test_static_pool_derived_dim_is_pooled_unbounded_stays_on_heap() -> None:
    lines = _model_function_lines(
        Compiler(
            CompilerOptions(
                large_temp_storage="static-pool", dim_param_upper_bounds={"N": 4}
            )
        ).compile(_make_derived_and_unbounded_temp_model())
    )
    # N + 1 <= 5 rows of 257 floats; M has no bound.
    assert "    static EMX_POOL_ALIGN unsigned char tmp_pool[5140];" in lines
    assert "    float (*tmp0_cat)[257] = (void *)(tmp_pool + 0);" in lines
    assert "    float (*tmp1_t2)[257] = malloc(sizeof(*tmp1_t2) * M);" in lines


def test_static_pool_bounded_runtime_sized_temps_match_onnxruntime(
    tmp_path: Path,
) -> None:
    verify_for_dims(
        _make_mixed_size_large_temp_model(),
        tmp_path,
        [{"N": 1}, {"N": 4}],
        ["--input-dim=N<=4", "--large-temp-storage=static-pool"],
    )


def test_static_pool_mixed_sizes_match_onnxruntime(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_make_mixed_size_large_temp_model(), model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--temp-dir-root",
            str(tmp_path),
            "--large-temp-storage",
            "static-pool",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result


def test_static_pool_names_avoid_model_names() -> None:
    # single-write: every temporary keeps a variable of its own.
    model = _make_large_temp_chain_model(1)
    model.graph.input[0].name = "tmp_pool"
    model.graph.node[0].input[0] = "tmp_pool"
    model.graph.node[2].input[1] = "tmp_pool"
    generated = Compiler(
        CompilerOptions(large_temp_storage="static-pool", tensor_views="single-write")
    ).compile(model)
    assert "    static EMX_POOL_ALIGN unsigned char tmp_pool1[2068];" in generated


def test_static_pool_without_pool_defines_no_align_macro() -> None:
    generated = Compiler(
        CompilerOptions(large_temp_storage="static-pool", large_temp_threshold_bytes=0)
    ).compile(_make_large_temp_chain_model(1))
    assert "EMX_POOL_ALIGN" not in generated


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param(["-std=c99"], id="c99-attribute"),
        pytest.param(["-std=c11"], id="c11-alignas"),
        pytest.param(["-std=c99", "-DEMX_POOL_ALIGN="], id="user-defined"),
        pytest.param(["-std=c99", "-DEMX_LARGE_TEMPS_ON_STACK"], id="stack"),
    ],
)
def test_static_pool_align_macro_compiles(tmp_path: Path, flags: list[str]) -> None:
    result = _compile_static_pool_model(tmp_path, flags)
    assert result.returncode == 0, result.stderr


def test_static_pool_without_known_align_syntax_fails(tmp_path: Path) -> None:
    compiler = shutil.which("gcc")
    if compiler is None:
        pytest.skip("gcc not available")
    # Only the define block: system headers do not cope with -U__GNUC__.
    source = tmp_path / "align.c"
    source.write_text(
        CEmitter._emit_pool_align_define()
        + "\nstatic EMX_POOL_ALIGN unsigned char pool[64];\n",
        encoding="utf-8",
    )
    # A C99 compiler that is neither gcc/clang nor MSVC.
    result = subprocess.run(
        [compiler, "-std=c99", "-U__GNUC__", "-U__clang__", "-E", str(source)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "define EMX_POOL_ALIGN to align a static array to 64 bytes" in (
        result.stderr
    )


def _compile_static_pool_model(
    tmp_path: Path, flags: list[str]
) -> subprocess.CompletedProcess[str]:
    compiler = shutil.which("gcc")
    if compiler is None:
        pytest.skip("gcc not available")
    source = tmp_path / "model.c"
    source.write_text(
        Compiler(CompilerOptions(large_temp_storage="static-pool")).compile(
            _make_large_temp_chain_model(1)
        ),
        encoding="utf-8",
    )
    return subprocess.run(
        [compiler, *flags, "-Wall", "-Werror", "-c", str(source), "-o", os.devnull],
        capture_output=True,
        text=True,
    )


def test_static_pool_keeps_fixed_size_strings_static() -> None:
    graph = helper.make_graph(
        [
            helper.make_node("StringConcat", ["x", "y"], ["t"]),
            helper.make_node("StringConcat", ["t", "y"], ["out"]),
        ],
        "fixed_size_string_temp_graph",
        [
            helper.make_tensor_value_info("x", TensorProto.STRING, [3]),
            helper.make_tensor_value_info("y", TensorProto.STRING, [1]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.STRING, [3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 20)])
    model.ir_version = 9
    generated = Compiler(
        CompilerOptions(large_temp_storage="static-pool", large_temp_threshold_bytes=1)
    ).compile(model)
    # The element size of strings is a C macro, so they stay out of the pool.
    assert "    static char tmp0_t[3][EMX_STRING_MAX_LEN];" in generated
    assert "tmp_pool" not in generated


def _make_runtime_sized_string_temp_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [
            helper.make_node(
                "StringNormalizer", ["s"], ["t"], case_change_action="UPPER"
            ),
            helper.make_node(
                "StringNormalizer", ["t"], ["out"], case_change_action="LOWER"
            ),
        ],
        "runtime_sized_string_temp_graph",
        [helper.make_tensor_value_info("s", TensorProto.STRING, ["N"])],
        [helper.make_tensor_value_info("out", TensorProto.STRING, ["N"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


def test_runtime_sized_string_heap_temp_holds_whole_strings(tmp_path: Path) -> None:
    model = _make_runtime_sized_string_temp_model()
    generated = Compiler(CompilerOptions(large_temp_threshold_bytes=1)).compile(model)
    # N strings, not N bytes.
    assert (
        "    char (*tmp0_t)[EMX_STRING_MAX_LEN] = malloc(sizeof(*tmp0_t) * N);"
        in generated
    )
    model_path = tmp_path / "model.onnx"
    onnx.save_model(model, model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--temp-dir-root",
            str(tmp_path),
            "--large-temp-threshold",
            "1",
            # onnx.reference 1.23.2 drops every empty string in
            # StringNormalizer, not only the stopwords.
            "--runtime",
            "onnxruntime",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None
    assert result.result.startswith("OK"), result.result


def test_failed_heap_allocation_frees_earlier_temps() -> None:
    # single-write: every temporary keeps a variable of its own.
    lines = _model_function_lines(
        Compiler(
            CompilerOptions(large_temp_storage="malloc", tensor_views="single-write")
        ).compile(_make_large_temp_chain_model("N"))
    )
    start = lines.index("    if (tmp2_t3 == NULL && sizeof(*tmp2_t3) * N != 0) {")
    assert lines[start + 1 : start + 4] == [
        "        free(tmp1_t2);",
        "        free(tmp0_t1);",
        "        return;",
    ]


def test_large_temp_storage_malloc_scoped_matches_onnxruntime(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save_model(_make_large_temp_chain_model(2), model_path)
    verify = ["verify", str(model_path), "--temp-dir-root", str(tmp_path)]
    for storage in ("malloc-scoped", "malloc", "static", "malloc-pool", "static-pool"):
        result = cli.run_cli_command([*verify, "--large-temp-storage", storage])
        assert result.exit_code == 0, result.result
        assert result.result is not None
        assert result.result.startswith("OK"), result.result


def _make_sequence_temp_model() -> onnx.ModelProto:
    graph = helper.make_graph(
        [
            helper.make_node("SequenceConstruct", inputs=["x", "x"], outputs=["seq"]),
            helper.make_node("SequenceAt", inputs=["seq", "index"], outputs=["y"]),
        ],
        "sequence_temp_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        initializer=[helper.make_tensor("index", TensorProto.INT64, [], [0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    return model


def _select_large_temp_variant(source: str, *, on_stack: bool) -> str:
    """Resolve the EMX_LARGE_TEMPS_ON_STACK conditionals like the C preprocessor.

    Other conditionals and their lines are kept as they are.
    """
    kept: list[str] = []
    # One entry per open conditional, None for the other ones.
    active: list[bool | None] = []

    def visible() -> bool:
        return all(state is not False for state in active)

    for line in source.splitlines():
        if line in {
            "#ifdef EMX_LARGE_TEMPS_ON_STACK",
            "#ifndef EMX_LARGE_TEMPS_ON_STACK",
        }:
            active.append(on_stack == line.startswith("#ifdef"))
            continue
        own = bool(active) and active[-1] is not None
        if own and line == "#else":
            active[-1] = not active[-1]
            continue
        if own and line == "#endif":
            active.pop()
            continue
        if visible():
            kept.append(line)
        if line.startswith("#if"):
            active.append(None)
        elif line == "#endif":
            active.pop()
    return "\n".join(kept)


def _without_threshold_traces(source: str) -> str:
    # The memory report tells where the temporaries live, which is what the
    # threshold changes.
    return "\n".join(
        line
        for line in without_memory_section(source).splitlines()
        if "large_temp_threshold:" not in line
        and "large_temp_storage:" not in line
        and line != "#include <stdlib.h>"
    )


@pytest.mark.parametrize(
    ("make_model", "threshold", "storage", "large_declaration"),
    [
        (_make_large_temp_model, 1024, "static", "    static float tmp0_tmp[1][257];"),
        (
            _make_large_temp_model,
            1024,
            "malloc",
            "    float (*tmp0_tmp)[257] = malloc(sizeof(*tmp0_tmp) * 1);",
        ),
        (
            _make_dynamic_large_temp_model,
            1024,
            "static",
            "    float (*tmp0_tmp)[257] = malloc(sizeof(*tmp0_tmp) * N);",
        ),
        # Sequence buffers stay static with either storage.
        (
            _make_sequence_temp_model,
            100,
            "malloc",
            "    static float tmp0_seq[EMX_SEQUENCE_MAX_LEN][2][3];",
        ),
    ],
    ids=["static", "malloc", "heap_vla", "static_sequence"],
)
def test_large_temps_on_stack_macro_matches_threshold_zero(
    make_model: Callable[[], onnx.ModelProto],
    threshold: int,
    storage: str,
    large_declaration: str,
) -> None:
    model = make_model()
    thresholded = Compiler(
        CompilerOptions(
            emit_testbench=True,
            large_temp_threshold_bytes=threshold,
            large_temp_storage=storage,
        )
    ).compile(model)
    unbounded = Compiler(
        CompilerOptions(
            emit_testbench=True,
            large_temp_threshold_bytes=0,
            large_temp_storage=storage,
        )
    ).compile(model)

    assert "EMX_LARGE_TEMPS_ON_STACK" in thresholded
    assert "EMX_LARGE_TEMPS_ON_STACK" not in unbounded
    assert _without_threshold_traces(
        _select_large_temp_variant(thresholded, on_stack=True)
    ) == _without_threshold_traces(unbounded)
    # The model's own temporary, not the testbench's static buffers.
    assert large_declaration in thresholded


@pytest.mark.parametrize(
    ("storage", "first_dim"),
    [
        ("malloc-scoped", "N"),
        ("malloc-scoped", 1),
        ("malloc-pool", 1),
        ("static-pool", 1),
    ],
)
def test_large_temps_on_stack_macro_with_scoped_declarations(
    storage: str, first_dim: str | int
) -> None:
    # The stack variant declares each temporary at its first use instead of at
    # the top, so it has the lines of --large-temp-threshold 0 in another order.
    model = _make_large_temp_chain_model(first_dim)
    scoped = Compiler(CompilerOptions(large_temp_storage=storage)).compile(model)
    unbounded = Compiler(
        CompilerOptions(large_temp_threshold_bytes=0, large_temp_storage=storage)
    ).compile(model)
    on_stack = _without_threshold_traces(
        _select_large_temp_variant(scoped, on_stack=True)
    )
    assert on_stack != _without_threshold_traces(unbounded)
    on_stack_lines = on_stack.splitlines()
    assert sorted(filter(None, on_stack_lines)) == sorted(
        filter(None, _without_threshold_traces(unbounded).splitlines())
    )


def test_mul_add_matches_onnxruntime() -> None:
    model = _make_mul_add_model()
    input_a = np.random.rand(2, 3).astype(np.float32)
    input_b = np.random.rand(2, 3).astype(np.float32)
    input_c = np.random.rand(2, 3).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"a": input_a, "b": input_b, "c": input_c})

    reference_outputs = _run_reference(
        model, {"a": input_a, "b": input_b, "c": input_c}
    )
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


def test_mul_add_relu_matches_onnxruntime() -> None:
    model = _make_mul_add_relu_model()
    input_a = np.random.rand(2, 3).astype(np.float32)
    input_b = np.random.rand(2, 3).astype(np.float32)
    input_c = np.random.rand(2, 3).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"a": input_a, "b": input_b, "c": input_c})

    reference_outputs = _run_reference(
        model, {"a": input_a, "b": input_b, "c": input_c}
    )
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


def test_codegen_golden_identity_string(golden_description: str) -> None:
    """Identity of a string tensor: strings as fixed-size char arrays."""
    model = _make_identity_string_model()
    compiler = Compiler(CompilerOptions(model_name="identity_string_model"))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "identity_string_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_string_normalizer(golden_description: str) -> None:
    """StringNormalizer on a string tensor."""
    model = _make_string_normalizer_model()
    compiler = Compiler(CompilerOptions(model_name="string_normalizer_model"))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "string_normalizer_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_string_concat(golden_description: str) -> None:
    """StringConcat of a string tensor and a broadcast string."""
    model = _make_string_concat_model()
    compiler = Compiler(CompilerOptions(model_name="string_concat_model"))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "string_concat_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_constant_string(golden_description: str) -> None:
    """A string Constant copied to the output by Identity."""
    model = _make_constant_string_model()
    compiler = Compiler(CompilerOptions(model_name="constant_string_model"))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "constant_string_model.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_loop_range_official_model(golden_description: str) -> None:
    """The official ONNX backend test model test_range_float_type_positive_delta_expanded:
    Range expanded into a Loop.
    """
    model = _load_official_onnx_model(
        "onnx-backend-test-data/node/test_range_float_type_positive_delta_expanded/model.onnx"
    )
    compiler = Compiler(CompilerOptions(model_name="loop_range_float_model"))
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "loop_range_float_model.c"
    assert_golden(generated, golden_path)


def test_codegen_loop11_emits_runtime_loop() -> None:
    model = _load_official_onnx_model(
        "onnx-backend-test-data/node/test_loop11/model.onnx"
    )
    compiler = Compiler(CompilerOptions(model_name="loop11_model"))
    generated = compiler.compile(model)
    assert "for (int64_t idx = 0; idx < trip; ++idx)" in generated
    assert "loop_add_table" in generated


def test_codegen_loop13_seq_emits_runtime_loop() -> None:
    model = _load_official_onnx_model(
        "onnx-backend-test-data/node/test_loop13_seq/model.onnx"
    )
    compiler = Compiler(CompilerOptions(model_name="loop13_seq_model"))
    generated = compiler.compile(model)
    assert "for (int64_t idx = 0; idx < append_count; ++idx)" in generated
    assert "loop_insert_table" in generated


def test_codegen_loop_sequence_map_uses_runtime_tensor_shape_for_copy() -> None:
    model = _load_official_onnx_model(
        "onnx-backend-test-data/node/test_sequence_map_identity_1_sequence_1_tensor/model.onnx"
    )
    compiler = Compiler(
        CompilerOptions(
            sequence_element_shapes=parse_sequence_element_shape_hints(["x0=[<=9]"])
        )
    )
    generated = compiler.compile(model)
    assert "for (idx_t e = 0; e < y1__dim_0[(idx_t)i]; ++e)" in generated
    assert (
        "for (idx_t e = 0; e < 10; ++e) { output_sequence_1[(idx_t)i][e]"
        not in generated
    )


def test_codegen_golden_matmul(golden_description: str) -> None:
    """MatMul of a 2x3 and a 3x4 float tensor."""
    model = _make_matmul_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "matmul_model.c"
    assert_golden(generated, golden_path)


def test_codegen_includes_testbench(golden_description: str) -> None:
    """Add of two 2x3 float tensors with the testbench in the same file."""
    model = _make_add_model()
    options = CompilerOptions(emit_testbench=True)
    compiler = Compiler(options)
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "add_model_testbench.c"
    assert_golden(generated, golden_path)


def test_codegen_testbench_output_format_defaults_to_json() -> None:
    model = _make_add_model()
    compiler = Compiler(CompilerOptions(emit_testbench=True))
    generated = compiler.compile(model)

    assert 'printf("{\\n  \\"outputs\\": {\\n");' in generated
    assert "testbench_print_json(out);" in generated


def test_codegen_testbench_output_format_txt(golden_description: str) -> None:
    """Add of two 2x3 float tensors with a testbench that prints its outputs as text
    (`--testbench-output-format txt`).
    """
    model = _make_add_model()
    options = CompilerOptions(emit_testbench=True, testbench_output_format="txt")
    compiler = Compiler(options)
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "add_model_testbench_txt.c"
    assert_golden(generated, golden_path)


def test_codegen_testbench_output_format_txt_emmtrix(golden_description: str) -> None:
    """Add of two 2x3 float tensors with a testbench that prints its outputs in the emmtrix
    text format (`--testbench-output-format txt-emmtrix`).
    """
    model = _make_add_model()
    options = CompilerOptions(
        emit_testbench=True, testbench_output_format="txt-emmtrix"
    )
    compiler = Compiler(options)
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "add_model_testbench_txt_emmtrix.c"
    assert_golden(generated, golden_path)


def test_codegen_testbench_output_format_txt_emmtrix_custom_ulp() -> None:
    model = _make_add_model()
    options = CompilerOptions(
        emit_testbench=True, testbench_output_format="txt-emmtrix:123.5"
    )
    compiler = Compiler(options)
    generated = compiler.compile(model)

    assert "#ULP123.5" in generated


def test_reduce_mean_uses_fp64_accumulator_when_requested() -> None:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 1, 4])
    node = helper.make_node(
        "ReduceMean",
        inputs=["input"],
        outputs=["output"],
        axes=[1],
        keepdims=1,
    )
    graph = helper.make_graph([node], "reduce_mean_fp64_graph", [input_info], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)

    generated = Compiler(CompilerOptions(fp32_accumulation_strategy="fp64")).compile(
        model
    )

    assert "double acc = 0.0;" in generated
    assert "output[i0][0][i2] = acc / 3.0;" in generated


def test_codegen_testbench_uses_large_temp_threshold_for_io_buffers() -> None:
    model = _make_add_model()

    static_generated = Compiler(
        CompilerOptions(emit_testbench=True, large_temp_threshold_bytes=95)
    ).compile(model)
    stack_generated = Compiler(
        CompilerOptions(emit_testbench=True, large_temp_threshold_bytes=96)
    ).compile(model)

    assert "    static float a[2][3][4];" in static_generated
    assert "    static float b[2][3][4];" in static_generated
    assert "    static float out[2][3][4];" in static_generated
    assert "    static float a[2][3][4];" not in stack_generated
    assert "    static float b[2][3][4];" not in stack_generated
    assert "    static float out[2][3][4];" not in stack_generated
    assert "    float a[2][3][4];" in stack_generated
    assert "    float b[2][3][4];" in stack_generated
    assert "    float out[2][3][4];" in stack_generated


def test_codegen_separate_testbench_source(golden_description: str) -> None:
    """Add of two 2x3 float tensors with the testbench in a separate source file."""
    model = _make_add_model()
    compiler = Compiler(CompilerOptions(emit_testbench=False))
    testbench = compiler.compile_testbench(describe(model, golden_description))
    decls = compiler.compile_testbench_declarations(describe(model, golden_description))
    from emx_onnx_cgen.cli import _wrap_separate_testbench_source

    rendered = _wrap_separate_testbench_source(decls, testbench)
    golden_path = Path(__file__).parent / "golden" / "add_model_testbench_separate.c"
    assert_golden(rendered, golden_path)


def test_matmul_matches_onnxruntime() -> None:
    model = _make_matmul_model()
    input_a = np.random.rand(2, 3).astype(np.float32)
    input_b = np.random.rand(3, 4).astype(np.float32)

    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_out,) = run_ort(sess, {"a": input_a, "b": input_b})

    reference_outputs = _run_reference(model, {"a": input_a, "b": input_b})
    np.testing.assert_allclose(reference_outputs["out"], ort_out, rtol=1e-4, atol=1e-5)


# -- Float8 golden tests -----------------------------------------------------


def _make_cast_float_to_f8e4m3fn_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT8E4M3FN, [2, 3])
    node = helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT8E4M3FN)
    graph = helper.make_graph([node], "cast_f32_to_f8e4m3fn", [x], [y])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_opsetid("", 25)],
    )
    model.ir_version = 10
    return model


def _make_cast_f8e4m3fn_to_float_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT8E4M3FN, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT)
    graph = helper.make_graph([node], "cast_f8e4m3fn_to_f32", [x], [y])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_opsetid("", 25)],
    )
    model.ir_version = 10
    return model


def test_codegen_golden_cast_float_to_f8e4m3fn(golden_description: str) -> None:
    """Cast from float to float8e4m3fn."""
    model = _make_cast_float_to_f8e4m3fn_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "cast_float_to_f8e4m3fn.c"
    assert_golden(generated, golden_path)


def test_codegen_golden_cast_f8e4m3fn_to_float(golden_description: str) -> None:
    """Cast from float8e4m3fn to float."""
    model = _make_cast_f8e4m3fn_to_float_model()
    compiler = Compiler()
    generated = compiler.compile(describe(model, golden_description))
    golden_path = Path(__file__).parent / "golden" / "cast_f8e4m3fn_to_float.c"
    assert_golden(generated, golden_path)
