from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import json
import math
import os
from dataclasses import FrozenInstanceError, fields
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx.reference import ReferenceEvaluator

from onnx import TensorProto, helper, numpy_helper

from shared.scalar_functions import ScalarFunction
from shared.scalar_types import ScalarType

from emx_onnx_cgen.ir.ops import (
    AdamOp,
    EinsumOp,
    MultiInputBinaryOp,
)
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.errors import (
    CodegenError,
    ShapeInferenceError,
    UnsupportedOpError,
)
from emx_onnx_cgen.ir.context import GraphContext
from emx_onnx_cgen.ir.op_context import OpContext
from emx_onnx_cgen.ir.ops import CompressOp, NonMaxSuppressionOp, NonZeroOp, ResizeOp
from emx_onnx_cgen.ir.model import Graph, Node, TensorType, Value
from emx_onnx_cgen.lowering.flatten import lower_flatten
from emx_onnx_cgen.lowering.affine_grid import lower_affine_grid
from emx_onnx_cgen.lowering.grid_sample import lower_grid_sample
from emx_onnx_cgen.lowering.roi_align import lower_roi_align
from emx_onnx_cgen.lowering.conv_integer import lower_conv_integer
from emx_onnx_cgen.lowering.concat_from_sequence import lower_concat_from_sequence
from emx_onnx_cgen.lowering.matmul_integer import lower_matmul_integer
from emx_onnx_cgen.lowering.matmul_nbits import lower_matmul_nbits
from emx_onnx_cgen.lowering.one_hot import lower_onehot
from emx_onnx_cgen.lowering.depth_space import (
    lower_depth_to_space,
    lower_space_to_depth,
)
from emx_onnx_cgen.lowering.scatter import lower_scatter
from emx_onnx_cgen.lowering.scatter_elements import lower_scatter_elements
from emx_onnx_cgen.lowering.scatter_nd import lower_scatternd
from emx_onnx_cgen.lowering.sequence_at import lower_sequence_at
from emx_onnx_cgen.lowering.sequence_construct import lower_sequence_construct
from emx_onnx_cgen.lowering.sequence_empty import lower_sequence_empty
from emx_onnx_cgen.lowering.sequence_erase import lower_sequence_erase
from emx_onnx_cgen.lowering.sequence_insert import lower_sequence_insert
from emx_onnx_cgen.lowering.sequence_length import lower_sequence_length
from emx_onnx_cgen.lowering.split_to_sequence import lower_split_to_sequence
from emx_onnx_cgen.lowering.shape import lower_shape
from emx_onnx_cgen.lowering.squeeze import lower_squeeze
from emx_onnx_cgen.lowering.upsample import lower_upsample
from emx_onnx_cgen.lowering import variadic as _variadic  # noqa: F401
from emx_onnx_cgen.lowering import load_lowering_registry
from emx_onnx_cgen.lowering.registry import get_lowering
from emx_onnx_cgen.onnx_import import import_onnx
from emx_onnx_cgen.sequence_shape_hints import parse_sequence_element_shape_hints
from emx_onnx_cgen.ops import apply_binary_op, binary_op_symbol
from emx_onnx_cgen.testbench import decode_testbench_array
from ort_utils import run_ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _lowering(op_type: str, domain: str = "") -> Callable[..., Any]:
    lowering = get_lowering(op_type, domain)
    assert lowering is not None, f"no lowering registered for {op_type}"
    return lowering


def _run_reference(
    model: onnx.ModelProto, inputs: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    evaluator = ReferenceEvaluator(model)
    outputs = evaluator.run(None, inputs)
    assert isinstance(outputs, list)
    return {output.name: value for output, value in zip(model.graph.output, outputs)}


def _reference_outputs(
    model: onnx.ModelProto, inputs: Mapping[str, object]
) -> list[np.ndarray]:
    """Run the reference evaluator on a model whose outputs are all tensors."""
    outputs = ReferenceEvaluator(model).run(None, dict(inputs))
    assert isinstance(outputs, list)
    for output in outputs:
        assert isinstance(output, np.ndarray), type(output)
    return outputs


def _make_operator_model(
    *,
    op_type: str,
    input_shapes: list[list[int]],
    output_shape: list[int],
    dtype: int,
    attrs: dict[str, Any] | None = None,
    opset: int = 13,
) -> onnx.ModelProto:
    input_names = [f"in{idx}" for idx in range(len(input_shapes))]
    inputs = [
        helper.make_tensor_value_info(name, dtype, shape)
        for name, shape in zip(input_names, input_shapes)
    ]
    output = helper.make_tensor_value_info("out", dtype, output_shape)
    node = helper.make_node(
        op_type,
        inputs=input_names,
        outputs=[output.name],
        **(attrs or {}),
    )
    graph = helper.make_graph([node], f"{op_type.lower()}_graph", inputs, [output])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_symbolic_reshape_model(
    *,
    input_shape: list[int | str],
    output_shape: list[int | str],
    target_shape: list[int],
    dtype: int = TensorProto.FLOAT,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", dtype, input_shape)
    output_info = helper.make_tensor_value_info("out", dtype, output_shape)
    shape_initializer = helper.make_tensor(
        "shape",
        TensorProto.INT64,
        [len(target_shape)],
        target_shape,
    )
    node = helper.make_node("Reshape", inputs=["in0", "shape"], outputs=["out"])
    graph = helper.make_graph(
        [node],
        "reshape_graph",
        [input_info],
        [output_info],
        [shape_initializer],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_tfidf_vectorizer_model(
    *,
    input_shape: list[int],
    output_shape: list[int],
    mode: str,
    min_gram_length: int,
    max_gram_length: int,
    max_skip_count: int,
    ngram_counts: list[int],
    ngram_indexes: list[int],
    pool_int64s: list[int],
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.INT32, input_shape)
    output_info = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "TfIdfVectorizer",
        inputs=["in0"],
        outputs=["out"],
        mode=mode,
        min_gram_length=min_gram_length,
        max_gram_length=max_gram_length,
        max_skip_count=max_skip_count,
        ngram_counts=ngram_counts,
        ngram_indexes=ngram_indexes,
        pool_int64s=pool_int64s,
    )
    graph = helper.make_graph(
        [node],
        "tfidf_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 9)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_string_normalizer_model(
    *,
    input_shape: list[int],
    output_shape: list[int],
    case_change_action: str = "NONE",
    is_case_sensitive: int = 0,
    stopwords: list[str] | None = None,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.STRING, input_shape)
    output_info = helper.make_tensor_value_info("out", TensorProto.STRING, output_shape)
    attrs: dict[str, Any] = {
        "case_change_action": case_change_action,
        "is_case_sensitive": is_case_sensitive,
    }
    if stopwords is not None:
        attrs["stopwords"] = stopwords
    node = helper.make_node(
        "StringNormalizer",
        inputs=["in0"],
        outputs=["out"],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "string_normalizer_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 10)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_string_concat_model(
    *,
    input0_shape: list[int],
    input1_shape: list[int],
    output_shape: list[int],
) -> onnx.ModelProto:
    input0_info = helper.make_tensor_value_info("in0", TensorProto.STRING, input0_shape)
    input1_info = helper.make_tensor_value_info("in1", TensorProto.STRING, input1_shape)
    output_info = helper.make_tensor_value_info("out", TensorProto.STRING, output_shape)
    node = helper.make_node(
        "StringConcat",
        inputs=["in0", "in1"],
        outputs=["out"],
    )
    graph = helper.make_graph(
        [node],
        "string_concat_graph",
        [input0_info, input1_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 20)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_regex_full_match_model(
    *,
    input_shape: list[int],
    pattern: str,
    opset: int = 20,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.STRING, input_shape)
    output_info = helper.make_tensor_value_info("out", TensorProto.BOOL, input_shape)
    node = helper.make_node(
        "RegexFullMatch",
        inputs=["in0"],
        outputs=["out"],
        pattern=pattern,
    )
    graph = helper.make_graph(
        [node],
        "regex_full_match_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_array_feature_extractor_model(
    *,
    data_shape: list[int],
    indices_shape: list[int],
    output_shape: list[int],
    data_dtype: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    data_info = helper.make_tensor_value_info("in0", data_dtype, data_shape)
    indices_info = helper.make_tensor_value_info(
        "in1", TensorProto.INT64, indices_shape
    )
    output_info = helper.make_tensor_value_info("out", data_dtype, output_shape)
    node = helper.make_node(
        "ArrayFeatureExtractor",
        inputs=["in0", "in1"],
        outputs=["out"],
        domain="ai.onnx.ml",
    )
    graph = helper.make_graph(
        [node],
        "array_feature_extractor_graph",
        [data_info, indices_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("ai.onnx.ml", 1),
        ],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_binarizer_model(
    *,
    input_shape: list[int],
    output_shape: list[int],
    dtype: int,
    threshold: float = 0.0,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", dtype, input_shape)
    output_info = helper.make_tensor_value_info("out", dtype, output_shape)
    node = helper.make_node(
        "Binarizer",
        inputs=["in0"],
        outputs=["out"],
        domain="ai.onnx.ml",
        threshold=threshold,
    )
    graph = helper.make_graph(
        [node],
        "binarizer_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("ai.onnx.ml", 1),
        ],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_adam_model(
    *, tensor_shape: list[int], tensor_count: int = 1
) -> onnx.ModelProto:
    rate = helper.make_tensor_value_info("R", TensorProto.FLOAT, [])
    timestep = helper.make_tensor_value_info("T", TensorProto.INT64, [])
    x_inputs = [
        helper.make_tensor_value_info(f"X{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    ]
    g_inputs = [
        helper.make_tensor_value_info(f"G{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    ]
    v_inputs = [
        helper.make_tensor_value_info(f"V{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    ]
    h_inputs = [
        helper.make_tensor_value_info(f"H{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    ]
    outputs = [
        helper.make_tensor_value_info(f"X_new{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    ]
    outputs.extend(
        helper.make_tensor_value_info(f"V_new{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    )
    outputs.extend(
        helper.make_tensor_value_info(f"H_new{idx}", TensorProto.FLOAT, tensor_shape)
        for idx in range(tensor_count)
    )

    node_inputs = [
        rate.name,
        timestep.name,
        *(value.name for value in x_inputs),
        *(value.name for value in g_inputs),
        *(value.name for value in v_inputs),
        *(value.name for value in h_inputs),
    ]
    node_outputs = [value.name for value in outputs]
    node = helper.make_node(
        "Adam",
        inputs=node_inputs,
        outputs=node_outputs,
        domain="ai.onnx.preview.training",
        alpha=0.9,
        beta=0.999,
        epsilon=1e-8,
    )
    graph = helper.make_graph(
        [node],
        "adam_graph",
        [rate, timestep, *x_inputs, *g_inputs, *v_inputs, *h_inputs],
        outputs,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("ai.onnx.preview.training", 1),
        ],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _flatten_output_shape(input_shape: list[int], axis: int) -> list[int]:
    rank = len(input_shape)
    if axis < 0:
        axis += rank
    first = int(np.prod(input_shape[:axis])) if axis else 1
    second = int(np.prod(input_shape[axis:])) if axis < rank else 1
    return [first, second]


def _make_flatten_model(input_shape: list[int], axis: int) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output_shape = _flatten_output_shape(input_shape, axis)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "Flatten",
        inputs=["in0"],
        outputs=[output.name],
        axis=axis,
    )
    graph = helper.make_graph(
        [node],
        "flatten_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_squeeze_lowering_model(
    input_shape: list[int],
    output_shape: list[int],
    *,
    axes: list[int] | None = None,
    include_axes_input: bool = False,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    inputs = ["in0"]
    initializers: list[onnx.TensorProto] = []
    attrs: dict[str, Any] = {}
    if include_axes_input:
        if axes is None:
            raise ValueError("axes must be provided when axes input is included")
        axes_values = np.array(axes, dtype=np.int64)
        axes_tensor = helper.make_tensor(
            "axes",
            TensorProto.INT64,
            dims=axes_values.shape,
            vals=axes_values.tolist(),
        )
        initializers.append(axes_tensor)
        inputs.append("axes")
    elif axes is not None:
        attrs["axes"] = axes
    node = helper.make_node(
        "Squeeze",
        inputs=inputs,
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "squeeze_graph",
        [input_info],
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _broadcast_shape(input_shape: list[int], target_shape: list[int]) -> list[int]:
    output_rank = max(len(input_shape), len(target_shape))
    padded_input = [1] * (output_rank - len(input_shape)) + input_shape
    padded_target = [1] * (output_rank - len(target_shape)) + target_shape
    output_shape: list[int] = []
    for input_dim, target_dim in zip(padded_input, padded_target):
        if input_dim == 1:
            output_shape.append(target_dim)
        elif target_dim == 1 or input_dim == target_dim:
            output_shape.append(input_dim)
        else:
            raise ValueError(
                f"Shapes {input_shape} and {target_shape} are not broadcastable"
            )
    return output_shape


def _make_expand_model(
    *,
    input_shape: list[int],
    target_shape: list[int],
    dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output_shape = _broadcast_shape(input_shape, target_shape)
    output = helper.make_tensor_value_info("output", dtype, output_shape)
    shape_tensor = helper.make_tensor(
        "shape",
        TensorProto.INT64,
        dims=[len(target_shape)],
        vals=target_shape,
    )
    node = helper.make_node("Expand", inputs=["input", "shape"], outputs=[output.name])
    graph = helper.make_graph(
        [node],
        "expand_graph",
        [input_info],
        [output],
        initializer=[shape_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_scatter_model(
    *,
    data_shape: list[int],
    indices_shape: list[int],
    axis: int,
    dtype: int,
    opset: int = 10,
) -> onnx.ModelProto:
    data_info = helper.make_tensor_value_info("data", dtype, data_shape)
    updates_info = helper.make_tensor_value_info("updates", dtype, indices_shape)
    output = helper.make_tensor_value_info("output", dtype, data_shape)
    axis_dim = data_shape[axis]
    index_values = np.arange(np.prod(indices_shape), dtype=np.int64) % axis_dim
    indices_tensor = helper.make_tensor(
        "indices",
        TensorProto.INT64,
        dims=indices_shape,
        vals=index_values.tolist(),
    )
    node = helper.make_node(
        "Scatter",
        inputs=["data", "indices", "updates"],
        outputs=[output.name],
        axis=axis,
    )
    graph = helper.make_graph(
        [node],
        "scatter_graph",
        [data_info, updates_info],
        [output],
        initializer=[indices_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_scatternd_model(
    *,
    data_shape: list[int],
    indices: np.ndarray,
    updates_shape: list[int],
    dtype: int,
    reduction: str = "none",
    opset: int = 18,
) -> onnx.ModelProto:
    data_info = helper.make_tensor_value_info("data", dtype, data_shape)
    updates_info = helper.make_tensor_value_info("updates", dtype, updates_shape)
    output = helper.make_tensor_value_info("output", dtype, data_shape)
    indices_tensor = helper.make_tensor(
        "indices",
        TensorProto.INT64,
        dims=list(indices.shape),
        vals=indices.astype(np.int64).ravel().tolist(),
    )
    attrs = {}
    if reduction != "none":
        attrs["reduction"] = reduction
    node = helper.make_node(
        "ScatterND",
        inputs=["data", "indices", "updates"],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "scatternd_graph",
        [data_info, updates_info],
        [output],
        initializer=[indices_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_scatter_elements_model(
    *,
    data_shape: list[int],
    indices_shape: list[int],
    axis: int,
    dtype: int,
    reduction: str = "none",
    opset: int = 18,
) -> onnx.ModelProto:
    data_info = helper.make_tensor_value_info("data", dtype, data_shape)
    updates_info = helper.make_tensor_value_info("updates", dtype, indices_shape)
    output = helper.make_tensor_value_info("output", dtype, data_shape)
    axis_dim = data_shape[axis]
    index_values = np.arange(np.prod(indices_shape), dtype=np.int64) % axis_dim
    indices_tensor = helper.make_tensor(
        "indices",
        TensorProto.INT64,
        dims=indices_shape,
        vals=index_values.tolist(),
    )
    attrs: dict[str, Any] = {"axis": axis}
    if reduction != "none":
        attrs["reduction"] = reduction
    node = helper.make_node(
        "ScatterElements",
        inputs=["data", "indices", "updates"],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "scatter_elements_graph",
        [data_info, updates_info],
        [output],
        initializer=[indices_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_range_model(
    *,
    start: float | int,
    limit: float | int,
    delta: float | int,
    dtype: int,
    opset: int = 11,
) -> onnx.ModelProto:
    start_tensor = helper.make_tensor(
        "start",
        dtype,
        dims=[],
        vals=[start],
    )
    limit_tensor = helper.make_tensor(
        "limit",
        dtype,
        dims=[],
        vals=[limit],
    )
    delta_tensor = helper.make_tensor(
        "delta",
        dtype,
        dims=[],
        vals=[delta],
    )
    output_values = np.arange(start, limit, delta, dtype=np.dtype("float64"))
    output_shape = [int(output_values.shape[0])]
    output = helper.make_tensor_value_info("output", dtype, output_shape)
    node = helper.make_node(
        "Range",
        inputs=["start", "limit", "delta"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "range_graph",
        [],
        [output],
        initializer=[start_tensor, limit_tensor, delta_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_random_uniform_model(
    *,
    output_shape: list[int],
    dtype: int = TensorProto.FLOAT,
    low: float = 0.0,
    high: float = 1.0,
    seed: float | None = None,
    opset: int = 22,
) -> onnx.ModelProto:
    output = helper.make_tensor_value_info("output", dtype, output_shape)
    attrs: dict[str, Any] = {
        "shape": output_shape,
        "dtype": dtype,
        "low": low,
        "high": high,
    }
    if seed is not None:
        attrs["seed"] = seed
    node = helper.make_node(
        "RandomUniform",
        inputs=[],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph([node], "random_uniform_graph", [], [output])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_random_uniform_like_model(
    *,
    input_shape: list[int],
    input_dtype: int = TensorProto.FLOAT,
    output_dtype: int | None = None,
    low: float = 0.0,
    high: float = 1.0,
    seed: float | None = None,
    opset: int = 22,
) -> onnx.ModelProto:
    output_dtype = input_dtype if output_dtype is None else output_dtype
    input_info = helper.make_tensor_value_info("input", input_dtype, input_shape)
    output = helper.make_tensor_value_info("output", output_dtype, input_shape)
    attrs: dict[str, Any] = {"low": low, "high": high}
    if output_dtype != input_dtype:
        attrs["dtype"] = output_dtype
    if seed is not None:
        attrs["seed"] = seed
    node = helper.make_node(
        "RandomUniformLike",
        inputs=[input_info.name],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node], "random_uniform_like_graph", [input_info], [output]
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_onehot_model(
    *,
    indices_shape: list[int],
    depth: int,
    axis: int,
    indices_dtype: int,
    values_dtype: int,
    off_value: float | int = 0,
    on_value: float | int = 1,
    opset: int = 13,
) -> onnx.ModelProto:
    indices_info = helper.make_tensor_value_info(
        "indices", indices_dtype, indices_shape
    )
    depth_tensor = helper.make_tensor(
        "depth",
        TensorProto.INT64,
        dims=[],
        vals=[depth],
    )
    values_tensor = helper.make_tensor(
        "values",
        values_dtype,
        dims=[2],
        vals=[off_value, on_value],
    )
    axis_norm = axis
    if axis_norm < 0:
        axis_norm += len(indices_shape) + 1
    output_shape = indices_shape[:axis_norm] + [depth] + indices_shape[axis_norm:]
    output = helper.make_tensor_value_info("output", values_dtype, output_shape)
    node = helper.make_node(
        "OneHot",
        inputs=["indices", "depth", "values"],
        outputs=[output.name],
        axis=axis,
    )
    graph = helper.make_graph(
        [node],
        "onehot_graph",
        [indices_info],
        [output],
        initializer=[depth_tensor, values_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_hardmax_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Hardmax",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=13,
    )


def _make_global_max_pool_model() -> onnx.ModelProto:
    input_shape = [1, 2, 4, 3]
    return _make_operator_model(
        op_type="GlobalMaxPool",
        input_shapes=[input_shape],
        output_shape=[input_shape[0], input_shape[1], 1, 1],
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _make_mish_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Mish",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        opset=18,
    )


def _make_cumsum_model(
    *,
    input_shape: list[int],
    axis: int,
    dtype: int,
    exclusive: bool = False,
    reverse: bool = False,
    opset: int = 14,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output = helper.make_tensor_value_info("output", dtype, input_shape)
    axis_tensor = helper.make_tensor(
        "axis",
        TensorProto.INT64,
        dims=[],
        vals=[axis],
    )
    node = helper.make_node(
        "CumSum",
        inputs=["input", "axis"],
        outputs=[output.name],
        exclusive=int(exclusive),
        reverse=int(reverse),
    )
    graph = helper.make_graph(
        [node],
        "cumsum_graph",
        [input_info],
        [output],
        initializer=[axis_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_cumprod_model(
    *,
    input_shape: list[int],
    axis: int,
    dtype: int,
    exclusive: bool = False,
    reverse: bool = False,
    opset: int = 26,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output = helper.make_tensor_value_info("output", dtype, input_shape)
    axis_tensor = helper.make_tensor(
        "axis",
        TensorProto.INT64,
        dims=[],
        vals=[axis],
    )
    node = helper.make_node(
        "CumProd",
        inputs=["input", "axis"],
        outputs=[output.name],
        exclusive=int(exclusive),
        reverse=int(reverse),
    )
    graph = helper.make_graph(
        [node],
        "cumprod_graph",
        [input_info],
        [output],
        initializer=[axis_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_dft_model(
    *,
    input_shape: list[int],
    axis: int,
    dtype: int,
    dft_length: int | None = None,
    inverse: bool = False,
    onesided: bool = False,
    include_axis_input: bool = True,
    axis_as_initializer: bool = True,
    opset: int = 20,
) -> onnx.ModelProto:
    if len(input_shape) < 2:
        raise ValueError("DFT input shape must have rank >= 2")
    axis_norm = axis if axis >= 0 else axis + len(input_shape)
    if axis_norm < 0 or axis_norm >= len(input_shape) - 1:
        raise ValueError("DFT axis must target a signal dimension")
    fft_length = dft_length if dft_length is not None else input_shape[axis_norm]
    if onesided and inverse:
        output_axis_dim = fft_length
    else:
        output_axis_dim = fft_length // 2 + 1 if onesided else fft_length
    output_shape = list(input_shape)
    output_shape[axis_norm] = output_axis_dim
    output_shape[-1] = 1 if onesided and inverse else 2

    input_info = helper.make_tensor_value_info("x", dtype, input_shape)
    output_info = helper.make_tensor_value_info("y", dtype, output_shape)
    graph_inputs = [input_info]

    initializers: list[onnx.TensorProto] = []
    node_inputs = ["x"]
    if dft_length is not None:
        dft_length_tensor = helper.make_tensor(
            "dft_length",
            TensorProto.INT64,
            dims=[],
            vals=[int(dft_length)],
        )
        initializers.append(dft_length_tensor)
        node_inputs.append("dft_length")
    elif include_axis_input:
        node_inputs.append("")
    attrs: dict[str, Any] = {
        "inverse": int(inverse),
        "onesided": int(onesided),
    }
    if include_axis_input:
        if axis_as_initializer:
            axis_tensor = helper.make_tensor(
                "axis",
                TensorProto.INT64,
                dims=[],
                vals=[int(axis)],
            )
            initializers.append(axis_tensor)
        else:
            graph_inputs.append(
                helper.make_tensor_value_info("axis", TensorProto.INT64, [])
            )
        node_inputs.append("axis")
    else:
        attrs["axis"] = int(axis)

    node = helper.make_node(
        "DFT",
        inputs=node_inputs,
        outputs=[output_info.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "dft_graph",
        graph_inputs,
        [output_info],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_eye_like_model(
    *,
    input_shape: list[int],
    dtype: int,
    k: int = 0,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output = helper.make_tensor_value_info("output", dtype, input_shape)
    node = helper.make_node(
        "EyeLike",
        inputs=["input"],
        outputs=[output.name],
        k=k,
    )
    graph = helper.make_graph([node], "eye_like_graph", [input_info], [output])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_trilu_model(
    *,
    input_shape: list[int],
    dtype: int,
    upper: bool = True,
    k: int | None = None,
    include_k_input: bool = False,
    opset: int = 14,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output = helper.make_tensor_value_info("output", dtype, input_shape)
    inputs = ["input"]
    graph_inputs = [input_info]
    initializers: list[onnx.TensorProto] = []
    if include_k_input:
        k_info = helper.make_tensor_value_info("k", TensorProto.INT64, [])
        graph_inputs.append(k_info)
        inputs.append("k")
    elif k is not None:
        k_tensor = helper.make_tensor(
            "k",
            TensorProto.INT64,
            dims=[],
            vals=[k],
        )
        inputs.append("k")
        initializers.append(k_tensor)
    node = helper.make_node(
        "Trilu",
        inputs=inputs,
        outputs=[output.name],
        upper=int(upper),
    )
    graph = helper.make_graph(
        [node],
        "trilu_graph",
        graph_inputs,
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_center_crop_pad_model(
    *,
    input_shape: list[int],
    target_shape: list[int],
    dtype: int,
    axes: list[int] | None = None,
    opset: int = 18,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output_info = helper.make_tensor_value_info("output", dtype, target_shape)
    shape_tensor = helper.make_tensor(
        "shape",
        TensorProto.INT64,
        dims=[len(target_shape)],
        vals=target_shape,
    )
    node_attrs: dict = {}
    if axes is not None:
        node_attrs["axes"] = axes
    node = helper.make_node(
        "CenterCropPad",
        inputs=["input", "shape"],
        outputs=["output"],
        **node_attrs,
    )
    graph = helper.make_graph(
        [node],
        "center_crop_pad_graph",
        [input_info],
        [output_info],
        initializer=[shape_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_tile_model(
    *,
    input_shape: list[int],
    repeats: list[int],
    dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output_shape = [dim * repeat for dim, repeat in zip(input_shape, repeats)]
    output = helper.make_tensor_value_info("output", dtype, output_shape)
    repeats_tensor = helper.make_tensor(
        "repeats",
        TensorProto.INT64,
        dims=[len(repeats)],
        vals=repeats,
    )
    node = helper.make_node(
        "Tile",
        inputs=["input", "repeats"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "tile_graph",
        [input_info],
        [output],
        initializer=[repeats_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _exclusive_cumsum_numpy(data: np.ndarray, axis: int) -> np.ndarray:
    result = np.zeros_like(data)
    if data.shape[axis] == 0:
        return result
    cumsum = np.cumsum(data, axis=axis, dtype=data.dtype)
    src_slice = [slice(None)] * data.ndim
    dst_slice = [slice(None)] * data.ndim
    src_slice[axis] = slice(None, -1)
    dst_slice[axis] = slice(1, None)
    result[tuple(dst_slice)] = cumsum[tuple(src_slice)]
    return result


def _cumsum_numpy(
    data: np.ndarray,
    *,
    axis: int,
    exclusive: bool,
    reverse: bool,
) -> np.ndarray:
    working = np.flip(data, axis=axis) if reverse else data
    if exclusive:
        result = _exclusive_cumsum_numpy(working, axis)
    else:
        result = np.cumsum(working, axis=axis, dtype=data.dtype)
    return np.flip(result, axis=axis) if reverse else result


def _exclusive_cumprod_numpy(data: np.ndarray, axis: int) -> np.ndarray:
    result = np.ones_like(data)
    if data.shape[axis] == 0:
        return result
    cumprod = np.cumprod(data, axis=axis, dtype=data.dtype)
    src_slice = [slice(None)] * data.ndim
    dst_slice = [slice(None)] * data.ndim
    src_slice[axis] = slice(None, -1)
    dst_slice[axis] = slice(1, None)
    result[tuple(dst_slice)] = cumprod[tuple(src_slice)]
    return result


def _cumprod_numpy(
    data: np.ndarray,
    *,
    axis: int,
    exclusive: bool,
    reverse: bool,
) -> np.ndarray:
    working = np.flip(data, axis=axis) if reverse else data
    if exclusive:
        result = _exclusive_cumprod_numpy(working, axis)
    else:
        result = np.cumprod(working, axis=axis, dtype=data.dtype)
    return np.flip(result, axis=axis) if reverse else result


def _make_pad_model(
    *,
    input_shape: list[int],
    pads: list[int],
    value: float | int | None,
    dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output_shape = [
        dim + pads[index] + pads[index + len(input_shape)]
        for index, dim in enumerate(input_shape)
    ]
    output = helper.make_tensor_value_info("output", dtype, output_shape)
    pads_tensor = helper.make_tensor(
        "pads",
        TensorProto.INT64,
        dims=[len(pads)],
        vals=pads,
    )
    inputs = ["input", "pads"]
    initializers = [pads_tensor]
    if value is not None:
        value_tensor = helper.make_tensor(
            "value",
            dtype,
            dims=[],
            vals=[value],
        )
        inputs.append("value")
        initializers.append(value_tensor)
    node = helper.make_node(
        "Pad",
        inputs=inputs,
        outputs=[output.name],
        mode="constant",
    )
    graph = helper.make_graph(
        [node],
        "pad_graph",
        [input_info],
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _depth_to_space_reference(
    value: np.ndarray, *, blocksize: int, mode: str = "DCR"
) -> np.ndarray:
    if value.ndim != 4:
        raise ValueError("DepthToSpace expects 4D input")
    b, c, h, w = value.shape
    if mode == "DCR":
        tmpshape = (
            b,
            blocksize,
            blocksize,
            c // (blocksize * blocksize),
            h,
            w,
        )
        reshaped = value.reshape(tmpshape)
        transposed = np.transpose(reshaped, [0, 3, 4, 1, 5, 2])
    else:
        tmpshape = (
            b,
            c // (blocksize * blocksize),
            blocksize,
            blocksize,
            h,
            w,
        )
        reshaped = value.reshape(tmpshape)
        transposed = np.transpose(reshaped, [0, 1, 4, 2, 5, 3])
    finalshape = (
        b,
        c // (blocksize * blocksize),
        h * blocksize,
        w * blocksize,
    )
    return np.reshape(transposed, finalshape)


def _space_to_depth_reference(value: np.ndarray, *, blocksize: int) -> np.ndarray:
    if value.ndim != 4:
        raise ValueError("SpaceToDepth expects 4D input")
    b, c, h, w = value.shape
    tmpshape = (
        b,
        c,
        h // blocksize,
        blocksize,
        w // blocksize,
        blocksize,
    )
    reshaped = np.reshape(value, tmpshape)
    transposed = np.transpose(reshaped, [0, 3, 5, 1, 2, 4])
    finalshape = (
        b,
        c * blocksize * blocksize,
        h // blocksize,
        w // blocksize,
    )
    return np.reshape(transposed, finalshape)


def _make_split_model(
    *,
    input_shape: list[int],
    split_sizes: list[int] | None,
    axis: int,
    dtype: int,
    opset: int = 18,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    outputs: list[onnx.ValueInfoProto] = []
    output_names: list[str] = []
    attrs: dict[str, Any] = {"axis": axis}
    if split_sizes is None:
        num_outputs = 3
        base = input_shape[axis] // num_outputs
        last = input_shape[axis] - base * (num_outputs - 1)
        split_sizes = [base] * (num_outputs - 1) + [last]
        attrs["num_outputs"] = num_outputs
        inputs = ["input"]
        initializer = []
    else:
        inputs = ["input", "split"]
        split_tensor = helper.make_tensor(
            "split",
            TensorProto.INT64,
            dims=[len(split_sizes)],
            vals=split_sizes,
        )
        initializer = [split_tensor]
    for index, size in enumerate(split_sizes):
        output_shape = list(input_shape)
        output_shape[axis] = size
        name = f"output_{index}"
        output_names.append(name)
        outputs.append(helper.make_tensor_value_info(name, dtype, output_shape))
    node = helper.make_node(
        "Split",
        inputs=inputs,
        outputs=output_names,
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "split_graph",
        [input_info],
        outputs,
        initializer=initializer,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_reverse_sequence_model(
    *,
    input_shape: list[int],
    sequence_lens: list[int],
    batch_axis: int = 1,
    time_axis: int = 0,
    dtype: int = TensorProto.FLOAT,
    seq_dtype: int = TensorProto.INT64,
    opset: int = 10,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output = helper.make_tensor_value_info("output", dtype, input_shape)
    sequence_lens_tensor = helper.make_tensor(
        "sequence_lens",
        seq_dtype,
        dims=[len(sequence_lens)],
        vals=sequence_lens,
    )
    node = helper.make_node(
        "ReverseSequence",
        inputs=["input", "sequence_lens"],
        outputs=[output.name],
        batch_axis=batch_axis,
        time_axis=time_axis,
    )
    graph = helper.make_graph(
        [node],
        "reverse_sequence_graph",
        [input_info],
        [output],
        initializer=[sequence_lens_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_construct_model() -> onnx.ModelProto:
    tensor0 = helper.make_tensor_value_info("tensor0", TensorProto.FLOAT, [3])
    tensor1 = helper.make_tensor_value_info("tensor1", TensorProto.FLOAT, [3])
    output_sequence = helper.make_tensor_sequence_value_info(
        "output_sequence", TensorProto.FLOAT, shape=[3]
    )
    node = helper.make_node(
        "SequenceConstruct",
        inputs=["tensor0", "tensor1"],
        outputs=["output_sequence"],
    )
    graph = helper.make_graph(
        [node],
        "sequence_construct_graph",
        [tensor0, tensor1],
        [output_sequence],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_empty_model() -> onnx.ModelProto:
    output_sequence = helper.make_tensor_sequence_value_info(
        "output_sequence", TensorProto.FLOAT, shape=[3]
    )
    node = helper.make_node(
        "SequenceEmpty",
        inputs=[],
        outputs=["output_sequence"],
    )
    graph = helper.make_graph(
        [node],
        "sequence_empty_graph",
        [],
        [output_sequence],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_concat_from_sequence_model(*, axis: int, new_axis: int) -> onnx.ModelProto:
    tensor0 = helper.make_tensor_value_info("tensor0", TensorProto.FLOAT, [2, 3])
    tensor1 = helper.make_tensor_value_info("tensor1", TensorProto.FLOAT, [2, 3])
    if new_axis:
        output_shape = [2, 2, 3] if axis in {1, -2} else [2, 3, 2]
    else:
        output_shape = [2, 6] if axis in {1, -1} else [4, 3]
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[2, 3]
    )
    construct = helper.make_node(
        "SequenceConstruct", inputs=["tensor0", "tensor1"], outputs=["sequence"]
    )
    concat = helper.make_node(
        "ConcatFromSequence",
        inputs=["sequence"],
        outputs=["output"],
        axis=axis,
        new_axis=new_axis,
    )
    graph = helper.make_graph(
        [construct, concat],
        "concat_from_sequence_graph",
        [tensor0, tensor1],
        [output],
        value_info=[sequence],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_at_model() -> onnx.ModelProto:
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[3]
    )
    position = helper.make_tensor(
        "position",
        TensorProto.INT64,
        dims=[1],
        vals=[0],
    )
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [3])
    node = helper.make_node(
        "SequenceAt",
        inputs=["sequence", "position"],
        outputs=["output"],
    )
    graph = helper.make_graph(
        [node],
        "sequence_at_graph",
        [sequence],
        [output],
        initializer=[position],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_length_model() -> onnx.ModelProto:
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[3]
    )
    output = helper.make_tensor_value_info("output", TensorProto.INT64, [])
    node = helper.make_node(
        "SequenceLength",
        inputs=["sequence"],
        outputs=["output"],
    )
    graph = helper.make_graph(
        [node],
        "sequence_length_graph",
        [sequence],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_erase_model(*, with_position: bool) -> onnx.ModelProto:
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[3]
    )
    inputs = [sequence]
    node_inputs = ["sequence"]
    initializers = []
    if with_position:
        position = helper.make_tensor(
            "position",
            TensorProto.INT64,
            dims=[1],
            vals=[0],
        )
        node_inputs.append("position")
        initializers.append(position)
    output_sequence = helper.make_tensor_sequence_value_info(
        "output_sequence", TensorProto.FLOAT, shape=[3]
    )
    node = helper.make_node(
        "SequenceErase",
        inputs=node_inputs,
        outputs=["output_sequence"],
    )
    graph = helper.make_graph(
        [node],
        "sequence_erase_graph",
        inputs,
        [output_sequence],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_split_to_sequence_model(
    *,
    with_split: bool,
    keepdims: int,
    split_as_input: bool = False,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 6])
    output_shape = [3, 2] if with_split else ([3] if keepdims == 0 else [3, 1])
    if split_as_input:
        output_shape = None
    output_sequence = helper.make_tensor_sequence_value_info(
        "output_sequence",
        TensorProto.FLOAT,
        shape=output_shape,
    )
    node_inputs = ["input"]
    inputs = [input_info]
    initializers = []
    if with_split:
        node_inputs.append("split")
        if split_as_input:
            inputs.append(
                helper.make_tensor_value_info("split", TensorProto.INT64, [3])
            )
        else:
            split = helper.make_tensor(
                "split", TensorProto.INT64, dims=[3], vals=[2, 2, 2]
            )
            initializers.append(split)
    node = helper.make_node(
        "SplitToSequence",
        inputs=node_inputs,
        outputs=["output_sequence"],
        axis=1,
        keepdims=keepdims,
    )
    graph = helper.make_graph(
        [node],
        "split_to_sequence_graph",
        inputs,
        [output_sequence],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 24)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_sequence_insert_model(*, with_position: bool) -> onnx.ModelProto:
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[3]
    )
    tensor = helper.make_tensor_value_info("tensor", TensorProto.FLOAT, [3])
    inputs = [sequence, tensor]
    node_inputs = ["sequence", "tensor"]
    initializers = []
    if with_position:
        position = helper.make_tensor(
            "position",
            TensorProto.INT64,
            dims=[1],
            vals=[0],
        )
        node_inputs.append("position")
        initializers.append(position)
    output_sequence = helper.make_tensor_sequence_value_info(
        "output_sequence", TensorProto.FLOAT, shape=[3]
    )
    node = helper.make_node(
        "SequenceInsert",
        inputs=node_inputs,
        outputs=["output_sequence"],
    )
    graph = helper.make_graph(
        [node],
        "sequence_insert_graph",
        inputs,
        [output_sequence],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _reverse_sequence_reference(
    value: np.ndarray,
    *,
    sequence_lens: list[int],
    batch_axis: int,
    time_axis: int,
) -> np.ndarray:
    output = np.array(value, copy=True)
    for batch_index, seq_len in enumerate(sequence_lens):
        clipped_seq_len = max(0, min(int(seq_len), value.shape[time_axis]))
        if clipped_seq_len <= 1:
            continue
        index: list[int | slice] = [slice(None)] * value.ndim
        index[batch_axis] = batch_index
        index[time_axis] = slice(0, clipped_seq_len)
        output[tuple(index)] = np.flip(value[tuple(index)], axis=time_axis)
    return output


def _make_compare_model(
    *,
    op_type: str,
    input_shapes: list[list[int]],
    output_shape: list[int],
    input_dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_names = [f"in{idx}" for idx in range(len(input_shapes))]
    inputs = [
        helper.make_tensor_value_info(name, input_dtype, shape)
        for name, shape in zip(input_names, input_shapes)
    ]
    output = helper.make_tensor_value_info("out", TensorProto.BOOL, output_shape)
    node = helper.make_node(
        op_type,
        inputs=input_names,
        outputs=[output.name],
    )
    graph = helper.make_graph([node], f"{op_type.lower()}_graph", inputs, [output])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_reduce_model(
    *,
    op_type: str,
    input_shape: list[int],
    output_shape: list[int],
    axes: list[int],
    keepdims: int,
    dtype: int,
    opset: int = 18,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", dtype, input_shape)
    output = helper.make_tensor_value_info("out", dtype, output_shape)
    axes_values = np.array(axes, dtype=np.int64)
    axes_tensor = helper.make_tensor(
        "axes",
        TensorProto.INT64,
        dims=axes_values.shape,
        vals=axes_values.tolist(),
    )
    node = helper.make_node(
        op_type,
        inputs=["in0", "axes"],
        outputs=[output.name],
        keepdims=keepdims,
    )
    graph = helper.make_graph(
        [node],
        f"{op_type.lower()}_graph",
        [input_info],
        [output],
        initializer=[axes_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_reduce_model_with_axes_input(
    *,
    op_type: str,
    input_shape: list[int],
    output_shape: list[int],
    axes_shape: list[int],
    keepdims: int,
    dtype: int,
    opset: int = 18,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", dtype, input_shape)
    axes_info = helper.make_tensor_value_info("axes", TensorProto.INT64, axes_shape)
    output = helper.make_tensor_value_info("out", dtype, output_shape)
    node = helper.make_node(
        op_type,
        inputs=["in0", "axes"],
        outputs=[output.name],
        keepdims=keepdims,
    )
    graph = helper.make_graph(
        [node],
        f"{op_type.lower()}_graph",
        [input_info, axes_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_constant_add_model() -> onnx.ModelProto:
    input_shape = [2, 3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    const_values = np.linspace(0.5, 1.0, num=6, dtype=np.float32).reshape(input_shape)
    const_tensor = helper.make_tensor(
        "const_tensor",
        TensorProto.FLOAT,
        dims=input_shape,
        vals=const_values.flatten().tolist(),
    )
    const_node = helper.make_node(
        "Constant",
        inputs=[],
        outputs=["const_out"],
        value=const_tensor,
    )
    const_info = helper.make_tensor_value_info(
        "const_out", TensorProto.FLOAT, input_shape
    )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, input_shape)
    add_node = helper.make_node(
        "Add", inputs=["in0", "const_out"], outputs=[output.name]
    )
    graph = helper.make_graph(
        [const_node, add_node],
        "constant_add_graph",
        [input_info],
        [output],
        value_info=[const_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_constant_of_shape_model() -> onnx.ModelProto:
    shape_values = np.array([2, 3, 4], dtype=np.int64)
    shape_tensor = helper.make_tensor(
        "shape",
        TensorProto.INT64,
        dims=shape_values.shape,
        vals=shape_values.tolist(),
    )
    value_tensor = helper.make_tensor(
        "fill",
        TensorProto.FLOAT,
        dims=[1],
        vals=[1.25],
    )
    output_shape = shape_values.tolist()
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "ConstantOfShape",
        inputs=["shape"],
        outputs=[output.name],
        value=value_tensor,
    )
    graph = helper.make_graph(
        [node],
        "constant_of_shape_graph",
        [],
        [output],
        initializer=[shape_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_reshape_model() -> onnx.ModelProto:
    input_shape = [2, 3, 4]
    output_shape = [2, 12]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    shape_values = np.array([0, -1], dtype=np.int64)
    shape_tensor = helper.make_tensor(
        "shape",
        TensorProto.INT64,
        dims=shape_values.shape,
        vals=shape_values.tolist(),
    )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "Reshape",
        inputs=["in0", "shape"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "reshape_graph",
        [input_info],
        [output],
        initializer=[shape_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_squeeze_model() -> onnx.ModelProto:
    input_shape = [1, 3, 1, 5]
    output_shape = [3, 5]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    axes_values = np.array([0, 2], dtype=np.int64)
    axes_tensor = helper.make_tensor(
        "axes",
        TensorProto.INT64,
        dims=axes_values.shape,
        vals=axes_values.tolist(),
    )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "Squeeze",
        inputs=["in0", "axes"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "squeeze_graph",
        [input_info],
        [output],
        initializer=[axes_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_cast_model() -> onnx.ModelProto:
    input_shape = [2, 3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.INT32, input_shape)
    node = helper.make_node(
        "Cast",
        inputs=["in0"],
        outputs=[output.name],
        to=TensorProto.INT32,
    )
    graph = helper.make_graph(
        [node],
        "cast_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_bitcast_model() -> onnx.ModelProto:
    input_shape = [2, 3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.INT32, input_shape)
    node = helper.make_node(
        "BitCast",
        inputs=["in0"],
        outputs=[output.name],
        to=TensorProto.INT32,
    )
    graph = helper.make_graph(
        [node],
        "bitcast_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 26)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_castlike_model() -> onnx.ModelProto:
    input_shape = [2, 3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    like_info = helper.make_tensor_value_info("in1", TensorProto.INT32, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.INT32, input_shape)
    node = helper.make_node(
        "CastLike",
        inputs=["in0", "in1"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "castlike_graph",
        [input_info, like_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 19)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_lstm_model(
    *,
    seq_length: int,
    batch_size: int,
    input_size: int,
    hidden_size: int,
    dtype: int,
    include_optional_inputs: bool,
    include_y: bool,
    include_y_h: bool,
    include_y_c: bool,
    layout: int = 0,
) -> onnx.ModelProto:
    x_shape = (
        [seq_length, batch_size, input_size]
        if layout == 0
        else [batch_size, seq_length, input_size]
    )
    inputs = [
        helper.make_tensor_value_info("X", dtype, x_shape),
        helper.make_tensor_value_info("W", dtype, [1, 4 * hidden_size, input_size]),
        helper.make_tensor_value_info("R", dtype, [1, 4 * hidden_size, hidden_size]),
    ]
    input_names = ["X", "W", "R"]
    if include_optional_inputs:
        state_shape = (
            [1, batch_size, hidden_size]
            if layout == 0
            else [batch_size, 1, hidden_size]
        )
        inputs.extend(
            [
                helper.make_tensor_value_info("B", dtype, [1, 8 * hidden_size]),
                helper.make_tensor_value_info(
                    "sequence_lens", TensorProto.INT32, [batch_size]
                ),
                helper.make_tensor_value_info("initial_h", dtype, state_shape),
                helper.make_tensor_value_info("initial_c", dtype, state_shape),
                helper.make_tensor_value_info("P", dtype, [1, 3 * hidden_size]),
            ]
        )
        input_names.extend(["B", "sequence_lens", "initial_h", "initial_c", "P"])
    outputs = []
    output_names: list[str] = []
    if include_y:
        y_shape = (
            [seq_length, 1, batch_size, hidden_size]
            if layout == 0
            else [batch_size, seq_length, 1, hidden_size]
        )
        outputs.append(helper.make_tensor_value_info("Y", dtype, y_shape))
        output_names.append("Y")
    state_shape = (
        [1, batch_size, hidden_size] if layout == 0 else [batch_size, 1, hidden_size]
    )
    if include_y_h:
        outputs.append(helper.make_tensor_value_info("Y_h", dtype, state_shape))
        output_names.append("Y_h")
    if include_y_c:
        outputs.append(helper.make_tensor_value_info("Y_c", dtype, state_shape))
        output_names.append("Y_c")
    node = helper.make_node(
        "LSTM",
        inputs=input_names,
        outputs=output_names,
        hidden_size=hidden_size,
        layout=layout,
    )
    graph = helper.make_graph(
        [node],
        "lstm_graph",
        inputs,
        outputs,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 14)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_rnn_model(
    *,
    seq_length: int,
    batch_size: int,
    input_size: int,
    hidden_size: int,
    dtype: int,
    include_optional_inputs: bool,
    include_y: bool,
    include_y_h: bool,
    layout: int = 0,
) -> onnx.ModelProto:
    x_shape = (
        [seq_length, batch_size, input_size]
        if layout == 0
        else [batch_size, seq_length, input_size]
    )
    inputs = [
        helper.make_tensor_value_info("X", dtype, x_shape),
        helper.make_tensor_value_info("W", dtype, [1, hidden_size, input_size]),
        helper.make_tensor_value_info("R", dtype, [1, hidden_size, hidden_size]),
    ]
    input_names = ["X", "W", "R"]
    if include_optional_inputs:
        state_shape = (
            [1, batch_size, hidden_size]
            if layout == 0
            else [batch_size, 1, hidden_size]
        )
        inputs.extend(
            [
                helper.make_tensor_value_info("B", dtype, [1, 2 * hidden_size]),
                helper.make_tensor_value_info(
                    "sequence_lens", TensorProto.INT32, [batch_size]
                ),
                helper.make_tensor_value_info("initial_h", dtype, state_shape),
            ]
        )
        input_names.extend(["B", "sequence_lens", "initial_h"])
    outputs = []
    output_names: list[str] = []
    if include_y:
        y_shape = (
            [seq_length, 1, batch_size, hidden_size]
            if layout == 0
            else [batch_size, seq_length, 1, hidden_size]
        )
        outputs.append(helper.make_tensor_value_info("Y", dtype, y_shape))
        output_names.append("Y")
    state_shape = (
        [1, batch_size, hidden_size] if layout == 0 else [batch_size, 1, hidden_size]
    )
    if include_y_h:
        outputs.append(helper.make_tensor_value_info("Y_h", dtype, state_shape))
        output_names.append("Y_h")
    node = helper.make_node(
        "RNN",
        inputs=input_names,
        outputs=output_names,
        hidden_size=hidden_size,
        layout=layout,
    )
    graph = helper.make_graph(
        [node],
        "rnn_graph",
        inputs,
        outputs,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 14)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _lstm_reference(
    *,
    x: np.ndarray,
    w: np.ndarray,
    r: np.ndarray,
    b: np.ndarray,
    sequence_lens: np.ndarray,
    initial_h: np.ndarray,
    initial_c: np.ndarray,
    p: np.ndarray,
    layout: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if layout == 1:
        x = np.swapaxes(x, 0, 1)
        initial_h = np.swapaxes(initial_h, 0, 1)
        initial_c = np.swapaxes(initial_c, 0, 1)
    seq_length, batch_size, _ = x.shape
    hidden_size = r.shape[-1]
    y = np.zeros((seq_length, 1, batch_size, hidden_size), dtype=x.dtype)
    h_prev = initial_h[0].copy()
    c_prev = initial_c[0].copy()
    bias = b[0, : 4 * hidden_size] + b[0, 4 * hidden_size :]
    p_i = p[0, :hidden_size]
    p_o = p[0, hidden_size : 2 * hidden_size]
    p_f = p[0, 2 * hidden_size :]
    for step in range(seq_length):
        active_mask = step < sequence_lens
        if not np.all(active_mask):
            y[step, 0] = np.where(active_mask[:, None], y[step, 0], 0)
        x_t = x[step]
        gates = x_t @ w[0].T + h_prev @ r[0].T + bias
        i, o, f, c = np.split(gates, 4, axis=1)
        i = 1 / (1 + np.exp(-(i + p_i * c_prev)))
        f = 1 / (1 + np.exp(-(f + p_f * c_prev)))
        c_tilde = np.tanh(c)
        c_new = f * c_prev + i * c_tilde
        o = 1 / (1 + np.exp(-(o + p_o * c_new)))
        h_new = o * np.tanh(c_new)
        h_prev = np.where(active_mask[:, None], h_new, h_prev)
        c_prev = np.where(active_mask[:, None], c_new, c_prev)
        y[step, 0] = np.where(active_mask[:, None], h_prev, 0)
    y_h = h_prev.reshape(1, batch_size, hidden_size)
    y_c = c_prev.reshape(1, batch_size, hidden_size)
    if layout == 1:
        y = np.transpose(y, (2, 0, 1, 3))
        y_h = np.swapaxes(y_h, 0, 1)
        y_c = np.swapaxes(y_c, 0, 1)
    return y, y_h, y_c


def _shape_output_shape(
    input_shape: list[int], start: int | None, end: int | None
) -> list[int]:
    rank = len(input_shape)
    start_index = 0 if start is None else start
    end_index = rank if end is None else end
    if start_index < 0:
        start_index += rank
    if end_index < 0:
        end_index += rank
    start_index = max(0, min(start_index, rank))
    end_index = max(0, min(end_index, rank))
    if end_index <= start_index:
        raise ValueError("Shape start must be less than end")
    return [end_index - start_index]


def _make_shape_model(
    *,
    input_shape: list[int],
    start: int | None = None,
    end: int | None = None,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output_shape = _shape_output_shape(input_shape, start, end)
    output = helper.make_tensor_value_info("out", TensorProto.INT64, output_shape)
    attrs: dict[str, Any] = {}
    if start is not None:
        attrs["start"] = start
    if end is not None:
        attrs["end"] = end
    node = helper.make_node(
        "Shape",
        inputs=["in0"],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "shape_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_shape_dim_param_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, [2, 3])
    reshape_output = helper.make_tensor_value_info("reshaped", TensorProto.FLOAT, ["N"])
    shape_output = helper.make_tensor_value_info("out", TensorProto.INT64, [1])
    reshape_shape = numpy_helper.from_array(np.array([6], dtype=np.int64), name="shape")
    reshape_node = helper.make_node(
        "Reshape",
        inputs=["in0", "shape"],
        outputs=["reshaped"],
    )
    shape_node = helper.make_node(
        "Shape",
        inputs=["reshaped"],
        outputs=[shape_output.name],
    )
    graph = helper.make_graph(
        [reshape_node, shape_node],
        "shape_dim_param_graph",
        [input_info],
        [shape_output],
        initializer=[reshape_shape],
        value_info=[reshape_output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_size_model(*, input_shape: list[int], opset: int = 13) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.INT64, [])
    node = helper.make_node("Size", inputs=["in0"], outputs=[output.name])
    graph = helper.make_graph([node], "size_graph", [input_info], [output])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_unique_model(
    *,
    input_shape: list[int],
    output_shapes: tuple[
        Sequence[int | None],
        Sequence[int | None],
        Sequence[int | None],
        Sequence[int | None],
    ],
    dtype: int = TensorProto.FLOAT,
    axis: int | None = None,
    sorted_output: int = 1,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", dtype, input_shape)
    y_shape, indices_shape, inverse_shape, counts_shape = output_shapes
    y_info = helper.make_tensor_value_info("y", dtype, y_shape)
    indices_info = helper.make_tensor_value_info(
        "indices", TensorProto.INT64, indices_shape
    )
    inverse_info = helper.make_tensor_value_info(
        "inverse_indices", TensorProto.INT64, inverse_shape
    )
    counts_info = helper.make_tensor_value_info(
        "counts", TensorProto.INT64, counts_shape
    )
    attrs: dict[str, Any] = {"sorted": sorted_output}
    if axis is not None:
        attrs["axis"] = axis
    node = helper.make_node(
        "Unique",
        inputs=["in0"],
        outputs=["y", "indices", "inverse_indices", "counts"],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "unique_graph",
        [input_info],
        [y_info, indices_info, inverse_info, counts_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_nonzero_model(
    *,
    input_shape: list[int],
    output_shape: list[int],
    input_dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", input_dtype, input_shape)
    output = helper.make_tensor_value_info("output", TensorProto.INT64, output_shape)
    node = helper.make_node("NonZero", inputs=["input"], outputs=[output.name])
    graph = helper.make_graph(
        [node],
        "nonzero_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_non_max_suppression_model() -> onnx.ModelProto:
    boxes = helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, 4, 4])
    scores = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2, 4])
    max_output = helper.make_tensor_value_info("max_output", TensorProto.INT64, [])
    iou_threshold = helper.make_tensor_value_info(
        "iou_threshold", TensorProto.FLOAT, []
    )
    score_threshold = helper.make_tensor_value_info(
        "score_threshold", TensorProto.FLOAT, []
    )
    output = helper.make_tensor_value_info(
        "selected_indices", TensorProto.INT64, [8, 3]
    )
    node = helper.make_node(
        "NonMaxSuppression",
        inputs=["boxes", "scores", "max_output", "iou_threshold", "score_threshold"],
        outputs=[output.name],
        center_point_box=0,
    )
    graph = helper.make_graph(
        [node],
        "non_max_suppression_graph",
        [boxes, scores, max_output, iou_threshold, score_threshold],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_slice_model() -> onnx.ModelProto:
    input_shape = [2, 3, 4]
    output_shape = [2, 3, 1]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    starts_values = np.array([0, 1], dtype=np.int64)
    ends_values = np.array([2, 3], dtype=np.int64)
    axes_values = np.array([0, 2], dtype=np.int64)
    steps_values = np.array([1, 2], dtype=np.int64)
    starts = helper.make_tensor(
        "starts",
        TensorProto.INT64,
        dims=starts_values.shape,
        vals=starts_values.tolist(),
    )
    ends = helper.make_tensor(
        "ends",
        TensorProto.INT64,
        dims=ends_values.shape,
        vals=ends_values.tolist(),
    )
    axes = helper.make_tensor(
        "axes",
        TensorProto.INT64,
        dims=axes_values.shape,
        vals=axes_values.tolist(),
    )
    steps = helper.make_tensor(
        "steps",
        TensorProto.INT64,
        dims=steps_values.shape,
        vals=steps_values.tolist(),
    )
    node = helper.make_node(
        "Slice",
        inputs=["in0", "starts", "ends", "axes", "steps"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "slice_graph",
        [input_info],
        [output],
        initializer=[starts, ends, axes, steps],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_resize_model(
    coordinate_transformation_mode: str = "asymmetric",
) -> onnx.ModelProto:
    input_shape = [1, 1, 2, 2]
    output_shape = [1, 1, 4, 4]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    sizes_values = np.array(output_shape, dtype=np.int64)
    sizes_tensor = helper.make_tensor(
        "sizes",
        TensorProto.INT64,
        dims=sizes_values.shape,
        vals=sizes_values.tolist(),
    )
    node = helper.make_node(
        "Resize",
        inputs=["in0", "", "", "sizes"],
        outputs=[output.name],
        mode="nearest",
        coordinate_transformation_mode=coordinate_transformation_mode,
        nearest_mode="floor",
    )
    graph = helper.make_graph(
        [node],
        "resize_graph",
        [input_info],
        [output],
        initializer=[sizes_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_upsample_model() -> onnx.ModelProto:
    input_shape = [1, 1, 2, 2]
    output_shape = [1, 1, 4, 6]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    scales_values = np.array([1.0, 1.0, 2.0, 3.0], dtype=np.float32)
    scales_tensor = helper.make_tensor(
        "scales",
        TensorProto.FLOAT,
        dims=scales_values.shape,
        vals=scales_values.tolist(),
    )
    node = helper.make_node(
        "Upsample",
        inputs=["in0", "scales"],
        outputs=[output.name],
        mode="nearest",
    )
    graph = helper.make_graph(
        [node],
        "upsample_graph",
        [input_info],
        [output],
        initializer=[scales_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 9)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_gridsample_model(
    *,
    input_shape: list[int],
    grid_shape: list[int],
    output_shape: list[int],
    mode: str = "linear",
    padding_mode: str = "zeros",
    align_corners: int = 0,
    opset: int = 22,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)
    grid_info = helper.make_tensor_value_info("grid", TensorProto.FLOAT, grid_shape)
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "GridSample",
        inputs=["x", "grid"],
        outputs=[output.name],
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    graph = helper.make_graph(
        [node],
        "gridsample_graph",
        [input_info, grid_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_roi_align_model(
    *,
    input_shape: list[int],
    rois: np.ndarray,
    batch_indices: np.ndarray,
    output_height: int,
    output_width: int,
    sampling_ratio: int = 0,
    spatial_scale: float = 1.0,
    mode: str = "avg",
    coordinate_transformation_mode: str = "half_pixel",
    opset: int = 22,
) -> onnx.ModelProto:
    num_rois = rois.shape[0]
    output_shape = [num_rois, input_shape[1], output_height, output_width]
    input_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)
    rois_info = helper.make_tensor_value_info(
        "rois", TensorProto.FLOAT, list(rois.shape)
    )
    batch_indices_info = helper.make_tensor_value_info(
        "batch_indices", TensorProto.INT64, list(batch_indices.shape)
    )
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "RoiAlign",
        inputs=["x", "rois", "batch_indices"],
        outputs=[output.name],
        output_height=output_height,
        output_width=output_width,
        sampling_ratio=sampling_ratio,
        spatial_scale=spatial_scale,
        mode=mode,
        coordinate_transformation_mode=coordinate_transformation_mode,
    )
    graph = helper.make_graph(
        [node],
        "roi_align_graph",
        [input_info, rois_info, batch_indices_info],
        [output],
        initializer=[
            numpy_helper.from_array(rois.astype(np.float32), name="rois"),
            numpy_helper.from_array(
                batch_indices.astype(np.int64), name="batch_indices"
            ),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_affine_grid_model(
    *,
    theta_shape: list[int],
    size: list[int],
    grid_shape: list[int],
    align_corners: int = 0,
    opset: int = 20,
) -> onnx.ModelProto:
    theta_info = helper.make_tensor_value_info("theta", TensorProto.FLOAT, theta_shape)
    size_info = helper.make_tensor_value_info("size", TensorProto.INT64, [len(size)])
    grid_info = helper.make_tensor_value_info("grid", TensorProto.FLOAT, grid_shape)
    node = helper.make_node(
        "AffineGrid",
        inputs=["theta", "size"],
        outputs=["grid"],
        align_corners=align_corners,
    )
    graph = helper.make_graph(
        [node],
        "affine_grid_graph",
        [theta_info, size_info],
        [grid_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_dropout_model(
    *,
    with_ratio: bool = False,
    with_training_mode: bool = False,
    with_mask_output: bool = False,
    ratio: float = 0.5,
    training_mode: bool = False,
) -> onnx.ModelProto:
    input_shape = [2, 3, 4]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    ratio_info = helper.make_tensor_value_info("ratio", TensorProto.FLOAT, [])
    training_info = helper.make_tensor_value_info("training", TensorProto.BOOL, [])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, input_shape)
    mask = helper.make_tensor_value_info("mask", TensorProto.BOOL, input_shape)

    node_inputs = ["in0"]
    graph_inputs = [input_info]
    initializers: list[onnx.TensorProto] = []
    if with_ratio:
        node_inputs.append(ratio_info.name)
        graph_inputs.append(ratio_info)
        initializers.append(
            numpy_helper.from_array(np.array(ratio, dtype=np.float32), "ratio")
        )
    if with_training_mode:
        if not with_ratio:
            node_inputs.append("")
        node_inputs.append(training_info.name)
        graph_inputs.append(training_info)
        initializers.append(
            numpy_helper.from_array(np.array(training_mode, dtype=np.bool_), "training")
        )

    node_outputs = [output.name]
    graph_outputs = [output]
    if with_mask_output:
        node_outputs.append(mask.name)
        graph_outputs.append(mask)

    node = helper.make_node(
        "Dropout",
        inputs=node_inputs,
        outputs=node_outputs,
        seed=0,
    )
    graph = helper.make_graph(
        [node],
        "dropout_graph",
        graph_inputs,
        graph_outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 22)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _unsqueeze_output_shape(input_shape: list[int], axes: list[int]) -> list[int]:
    output_rank = len(input_shape) + len(axes)
    normalized_axes = []
    for axis in axes:
        if axis < 0:
            axis += output_rank
        if axis < 0 or axis >= output_rank:
            raise ValueError(f"Axis {axis} out of range for rank {output_rank}")
        normalized_axes.append(axis)
    if len(set(normalized_axes)) != len(normalized_axes):
        raise ValueError("Axes must be unique")
    normalized_axes = sorted(normalized_axes)
    output_dims = []
    input_index = 0
    for axis in range(output_rank):
        if axis in normalized_axes:
            output_dims.append(1)
        else:
            output_dims.append(input_shape[input_index])
            input_index += 1
    return output_dims


def _reduce_output_shape(
    input_shape: list[int], axes: list[int], keepdims: int
) -> list[int]:
    rank = len(input_shape)
    normalized = []
    for axis in axes:
        if axis < 0:
            axis += rank
        normalized.append(axis)
    if keepdims:
        return [
            1 if axis in normalized else dim for axis, dim in enumerate(input_shape)
        ]
    return [dim for axis, dim in enumerate(input_shape) if axis not in normalized]


def _arg_reduce_output_shape(
    input_shape: list[int], axis: int, keepdims: int
) -> list[int]:
    rank = len(input_shape)
    if axis < 0:
        axis += rank
    if keepdims:
        return [
            1 if dim_axis == axis else dim for dim_axis, dim in enumerate(input_shape)
        ]
    return [dim for dim_axis, dim in enumerate(input_shape) if dim_axis != axis]


def _topk_output_shape(input_shape: list[int], axis: int, k: int) -> list[int]:
    rank = len(input_shape)
    if axis < 0:
        axis += rank
    output_shape = list(input_shape)
    output_shape[axis] = k
    return output_shape


def _make_arg_reduce_model(
    *,
    op_type: str,
    input_shape: list[int],
    output_shape: list[int],
    axis: int,
    keepdims: int,
    select_last_index: int,
    dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output = helper.make_tensor_value_info("output", TensorProto.INT64, output_shape)
    node = helper.make_node(
        op_type,
        inputs=["input"],
        outputs=[output.name],
        axis=axis,
        keepdims=keepdims,
        select_last_index=select_last_index,
    )
    graph = helper.make_graph(
        [node],
        f"{op_type.lower()}_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_topk_model(
    *,
    input_shape: list[int],
    output_shape: list[int],
    axis: int,
    k: int,
    largest: int,
    sorted: int,
    dtype: int,
    opset: int = 13,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    values_info = helper.make_tensor_value_info("values", dtype, output_shape)
    indices_info = helper.make_tensor_value_info(
        "indices", TensorProto.INT64, output_shape
    )
    k_init = numpy_helper.from_array(np.array([k], dtype=np.int64), name="k")
    node = helper.make_node(
        "TopK",
        inputs=[input_info.name, "k"],
        outputs=[values_info.name, indices_info.name],
        axis=axis,
        largest=largest,
        sorted=sorted,
    )
    graph = helper.make_graph(
        [node],
        "topk_graph",
        [input_info],
        [values_info, indices_info],
        initializer=[k_init],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_det_model(
    *, input_shape: list[int], output_shape: list[int], dtype: int, opset: int = 22
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    output_info = helper.make_tensor_value_info("output", dtype, output_shape)
    node = helper.make_node("Det", inputs=[input_info.name], outputs=[output_info.name])
    graph = helper.make_graph([node], "det_graph", [input_info], [output_info])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_unsqueeze_model(
    *, input_shape: list[int], axes: list[int], opset: int = 13
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output_shape = _unsqueeze_output_shape(input_shape, axes)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    if opset >= 13:
        axes_values = np.array(axes, dtype=np.int64)
        axes_tensor = helper.make_tensor(
            "axes",
            TensorProto.INT64,
            dims=axes_values.shape,
            vals=axes_values.tolist(),
        )
        node = helper.make_node(
            "Unsqueeze",
            inputs=["in0", "axes"],
            outputs=[output.name],
        )
        graph = helper.make_graph(
            [node],
            "unsqueeze_graph",
            [input_info],
            [output],
            initializer=[axes_tensor],
        )
    else:
        node = helper.make_node(
            "Unsqueeze",
            inputs=["in0"],
            outputs=[output.name],
            axes=axes,
        )
        graph = helper.make_graph(
            [node],
            "unsqueeze_graph",
            [input_info],
            [output],
        )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_conv_model() -> onnx.ModelProto:
    input_shape = [1, 1, 4, 4]
    weight_shape = [1, 1, 3, 3]
    output_shape = [1, 1, 4, 4]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    weight_values = np.arange(9, dtype=np.float32).reshape(weight_shape)
    weight_tensor = helper.make_tensor(
        "weight",
        TensorProto.FLOAT,
        dims=weight_shape,
        vals=weight_values.flatten().tolist(),
    )
    bias_values = np.array([0.25], dtype=np.float32)
    bias_tensor = helper.make_tensor(
        "bias",
        TensorProto.FLOAT,
        dims=[1],
        vals=bias_values.tolist(),
    )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    conv_node = helper.make_node(
        "Conv",
        inputs=["in0", "weight", "bias"],
        outputs=[output.name],
        pads=[1, 1, 1, 1],
        strides=[1, 1],
    )
    graph = helper.make_graph(
        [conv_node],
        "conv_graph",
        [input_info],
        [output],
        initializer=[weight_tensor, bias_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_causal_conv_with_state_model(
    *,
    batch: int = 1,
    channels: int = 2,
    seq_len: int = 4,
    kernel_size: int = 3,
    activation: str = "none",
    with_bias: bool = False,
    with_past_state: bool = False,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [batch, channels, seq_len]
    )
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [batch, channels, seq_len]
    )
    present_state = helper.make_tensor_value_info(
        "present_state", TensorProto.FLOAT, [batch, channels, kernel_size - 1]
    )
    weight_values = np.arange(channels * kernel_size, dtype=np.float32).reshape(
        channels, 1, kernel_size
    ) / max(kernel_size, 1)
    weight_tensor = helper.make_tensor(
        "weight",
        TensorProto.FLOAT,
        dims=[channels, 1, kernel_size],
        vals=weight_values.reshape(-1).tolist(),
    )
    inputs = [input_info]
    initializers = [weight_tensor]
    node_inputs = ["input", "weight"]
    if with_bias:
        bias_values = np.linspace(-0.25, 0.25, channels, dtype=np.float32)
        bias_tensor = helper.make_tensor(
            "bias",
            TensorProto.FLOAT,
            dims=[channels],
            vals=bias_values.tolist(),
        )
        initializers.append(bias_tensor)
        node_inputs.append("bias")
    else:
        node_inputs.append("")
    if with_past_state:
        past_state = helper.make_tensor_value_info(
            "past_state", TensorProto.FLOAT, [batch, channels, kernel_size - 1]
        )
        inputs.append(past_state)
        node_inputs.append("past_state")
    else:
        node_inputs.append("")
    # ONNX models omit trailing optional inputs rather than passing empty names.
    while node_inputs and node_inputs[-1] == "":
        node_inputs.pop()
    node = helper.make_node(
        "CausalConvWithState",
        inputs=node_inputs,
        outputs=[output.name, present_state.name],
        domain="com.microsoft",
        activation=activation,
        ndim=1,
    )
    graph = helper.make_graph(
        [node],
        "causal_conv_with_state_graph",
        inputs,
        [output, present_state],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_convinteger_model(*, per_channel_zero_point: bool = False) -> onnx.ModelProto:
    input_shape = [1, 1, 3, 3]
    weight_shape = [2, 1, 2, 2]
    output_shape = [1, 2, 4, 4]
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT8, input_shape)
    weight_values = np.arange(8, dtype=np.uint8).reshape(weight_shape)
    weight_tensor = helper.make_tensor(
        "weight",
        TensorProto.UINT8,
        dims=weight_shape,
        vals=weight_values.flatten().tolist(),
    )
    x_zero_point = helper.make_tensor(
        "x_zero_point", TensorProto.UINT8, dims=[], vals=[1]
    )
    if per_channel_zero_point:
        w_zero_point = helper.make_tensor(
            "w_zero_point",
            TensorProto.UINT8,
            dims=[2],
            vals=[0, 1],
        )
    else:
        w_zero_point = helper.make_tensor(
            "w_zero_point", TensorProto.UINT8, dims=[], vals=[0]
        )
    output = helper.make_tensor_value_info("out", TensorProto.INT32, output_shape)
    conv_node = helper.make_node(
        "ConvInteger",
        inputs=["in0", "weight", "x_zero_point", "w_zero_point"],
        outputs=[output.name],
        pads=[1, 1, 1, 1],
        strides=[1, 1],
    )
    graph = helper.make_graph(
        [conv_node],
        "convinteger_graph",
        [input_info],
        [output],
        initializer=[weight_tensor, x_zero_point, w_zero_point],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 10)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_qlinearconv_model(
    *, per_channel_weights: bool = False, include_bias: bool = False
) -> onnx.ModelProto:
    input_shape = [1, 1, 3, 3]
    weight_shape = [2, 1, 2, 2]
    output_shape = [1, 2, 4, 4]
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT8, input_shape)
    weight_values = np.arange(8, dtype=np.uint8).reshape(weight_shape)
    weight_tensor = helper.make_tensor(
        "weight",
        TensorProto.UINT8,
        dims=weight_shape,
        vals=weight_values.flatten().tolist(),
    )
    x_scale = helper.make_tensor("x_scale", TensorProto.FLOAT, dims=[], vals=[0.125])
    x_zero_point = helper.make_tensor(
        "x_zero_point", TensorProto.UINT8, dims=[], vals=[7]
    )
    if per_channel_weights:
        w_scale = helper.make_tensor(
            "w_scale", TensorProto.FLOAT, dims=[2], vals=[0.25, 0.25]
        )
        w_zero_point = helper.make_tensor(
            "w_zero_point", TensorProto.UINT8, dims=[2], vals=[3, 3]
        )
    else:
        w_scale = helper.make_tensor("w_scale", TensorProto.FLOAT, dims=[], vals=[0.25])
        w_zero_point = helper.make_tensor(
            "w_zero_point", TensorProto.UINT8, dims=[], vals=[3]
        )
    y_scale = helper.make_tensor("y_scale", TensorProto.FLOAT, dims=[], vals=[0.25])
    y_zero_point = helper.make_tensor(
        "y_zero_point", TensorProto.UINT8, dims=[], vals=[11]
    )
    bias = helper.make_tensor(
        "bias",
        TensorProto.INT32,
        dims=[2],
        vals=[1, -2],
    )
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, output_shape)
    inputs = [
        "in0",
        "x_scale",
        "x_zero_point",
        "weight",
        "w_scale",
        "w_zero_point",
        "y_scale",
        "y_zero_point",
    ]
    initializers = [
        weight_tensor,
        x_scale,
        x_zero_point,
        w_scale,
        w_zero_point,
        y_scale,
        y_zero_point,
    ]
    if include_bias:
        inputs.append("bias")
        initializers.append(bias)
    conv_node = helper.make_node(
        "QLinearConv",
        inputs=inputs,
        outputs=[output.name],
        pads=[1, 1, 1, 1],
        strides=[1, 1],
    )
    graph = helper.make_graph(
        [conv_node],
        "qlinearconv_graph",
        [input_info],
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 10)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_qlinearadd_model() -> onnx.ModelProto:
    input_info0 = helper.make_tensor_value_info("in0", TensorProto.UINT8, [1, 2, 3])
    input_info1 = helper.make_tensor_value_info("in1", TensorProto.UINT8, [1, 1, 3])
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, [1, 2, 3])
    a_scale = helper.make_tensor("a_scale", TensorProto.FLOAT, dims=[], vals=[0.25])
    a_zero_point = helper.make_tensor(
        "a_zero_point", TensorProto.UINT8, dims=[], vals=[10]
    )
    b_scale = helper.make_tensor("b_scale", TensorProto.FLOAT, dims=[], vals=[0.5])
    b_zero_point = helper.make_tensor(
        "b_zero_point", TensorProto.UINT8, dims=[], vals=[3]
    )
    y_scale = helper.make_tensor("y_scale", TensorProto.FLOAT, dims=[], vals=[0.125])
    y_zero_point = helper.make_tensor(
        "y_zero_point", TensorProto.UINT8, dims=[], vals=[20]
    )
    node = helper.make_node(
        "QLinearAdd",
        inputs=[
            "in0",
            "a_scale",
            "a_zero_point",
            "in1",
            "b_scale",
            "b_zero_point",
            "y_scale",
            "y_zero_point",
        ],
        outputs=[output.name],
        domain="com.microsoft",
    )
    graph = helper.make_graph(
        [node],
        "qlinearadd_graph",
        [input_info0, input_info1],
        [output],
        initializer=[
            a_scale,
            a_zero_point,
            b_scale,
            b_zero_point,
            y_scale,
            y_zero_point,
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 10),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def _qlinear_average_pool_model(
    shape: list[int], kernel_shape: list[int], strides: list[int], y_zero_point: int
) -> onnx.ModelProto:
    out_shape = [
        *shape[:2],
        *(
            (dim - kernel) // stride + 1
            for dim, kernel, stride in zip(shape[2:], kernel_shape, strides)
        ),
    ]
    graph = helper.make_graph(
        [
            helper.make_node(
                "QLinearAveragePool",
                ["x", "scale", "x_zero_point", "scale", "y_zero_point"],
                ["y"],
                domain="com.microsoft",
                kernel_shape=kernel_shape,
                strides=strides,
            )
        ],
        "qlinear_average_pool_ties",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, shape)],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, out_shape)],
        initializer=[
            helper.make_tensor("scale", TensorProto.FLOAT, dims=[], vals=[1.0]),
            helper.make_tensor("x_zero_point", TensorProto.UINT8, dims=[], vals=[0]),
            helper.make_tensor(
                "y_zero_point", TensorProto.UINT8, dims=[], vals=[y_zero_point]
            ),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


@pytest.mark.parametrize(
    ("x", "kernel_shape", "strides", "y_zero_point", "expected"),
    [
        # Windows inside the image: onnxruntime rounds mean / y_scale + y_zero_point,
        # so the means 0.5 and 2.5 become 13.5 -> 14 and 15.5 -> 16.
        ([[0, 1, 2, 3], [1, 0, 2, 3]], [2, 2], [2, 2], 13, [14, 16]),
        # A window over the whole image takes its global path: the mean 0.5 rounds
        # to 0 before the zero point is added.
        ([[0, 1], [1, 0]], [2, 2], [1, 1], 13, [13]),
    ],
)
def test_qlinear_average_pool_rounds_like_onnxruntime(
    x: list[list[int]],
    kernel_shape: list[int],
    strides: list[int],
    y_zero_point: int,
    expected: list[int],
) -> None:
    inputs = {"x": np.array([[x]], dtype=np.uint8)}
    model = _qlinear_average_pool_model(
        list(inputs["x"].shape), kernel_shape, strides, y_zero_point
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (reference,) = run_ort(session, inputs)
    np.testing.assert_array_equal(reference.reshape(-1), expected)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    actual = decode_testbench_array(payload["outputs"]["y"]["data"], np.uint8)
    np.testing.assert_array_equal(actual.reshape(reference.shape), reference)


def _make_qlinearsoftmax_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT8, [1, 2, 4])
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, [1, 2, 4])
    x_scale = helper.make_tensor("x_scale", TensorProto.FLOAT, dims=[], vals=[0.125])
    x_zero_point = helper.make_tensor(
        "x_zero_point", TensorProto.UINT8, dims=[], vals=[3]
    )
    y_scale = helper.make_tensor(
        "y_scale", TensorProto.FLOAT, dims=[], vals=[1.0 / 256.0]
    )
    y_zero_point = helper.make_tensor(
        "y_zero_point", TensorProto.UINT8, dims=[], vals=[0]
    )
    node = helper.make_node(
        "QLinearSoftmax",
        inputs=["in0", "x_scale", "x_zero_point", "y_scale", "y_zero_point"],
        outputs=[output.name],
        domain="com.microsoft",
        opset=13,
    )
    graph = helper.make_graph(
        [node],
        "qlinearsoftmax_graph",
        [input_info],
        [output],
        initializer=[x_scale, x_zero_point, y_scale, y_zero_point],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 15),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def _make_qlinearconcat_model(
    dtype: int = TensorProto.UINT8,
    n_inputs: int = 2,
    axis: int = 1,
) -> onnx.ModelProto:
    # Build shapes: first input is base shape, others vary only on axis dim
    base_shape = [2, 3, 4]
    axis_dim_others = 1  # axis-dimension size for inputs 1..n
    shapes = [base_shape] + [
        [base_shape[d] if d != axis else axis_dim_others for d in range(3)]
        for _ in range(n_inputs - 1)
    ]
    out_shape = list(base_shape)
    out_shape[axis] = sum(s[axis] for s in shapes)

    input_infos = [
        helper.make_tensor_value_info(f"X{i}", dtype, shapes[i])
        for i in range(n_inputs)
    ]
    output_info = helper.make_tensor_value_info("Y", dtype, out_shape)
    y_scale = helper.make_tensor("y_scale", TensorProto.FLOAT, dims=[], vals=[0.25])
    y_zp = helper.make_tensor("y_zp", dtype, dims=[], vals=[5])
    input_scales = [
        helper.make_tensor(f"x_scale{i}", TensorProto.FLOAT, dims=[], vals=[0.5])
        for i in range(n_inputs)
    ]
    input_zps = [
        helper.make_tensor(f"x_zp{i}", dtype, dims=[], vals=[10])
        for i in range(n_inputs)
    ]
    node_inputs = ["y_scale", "y_zp"]
    for i in range(n_inputs):
        node_inputs += [f"X{i}", f"x_scale{i}", f"x_zp{i}"]
    node = helper.make_node(
        "QLinearConcat",
        inputs=node_inputs,
        outputs=["Y"],
        domain="com.microsoft",
        axis=axis,
    )
    graph = helper.make_graph(
        [node],
        "qlinearconcat_graph",
        input_infos,
        [output_info],
        initializer=[y_scale, y_zp, *input_scales, *input_zps],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 15),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def _make_matmulinteger_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT8, [2, 3])
    weight_values = np.arange(12, dtype=np.uint8).reshape(3, 4)
    weight_tensor = helper.make_tensor(
        "in1",
        TensorProto.UINT8,
        dims=[3, 4],
        vals=weight_values.flatten().tolist(),
    )
    a_zero_point = helper.make_tensor(
        "a_zero_point", TensorProto.UINT8, dims=[], vals=[1]
    )
    b_zero_point = helper.make_tensor(
        "b_zero_point", TensorProto.UINT8, dims=[], vals=[2]
    )
    output = helper.make_tensor_value_info("out", TensorProto.INT32, [2, 4])
    node = helper.make_node(
        "MatMulInteger",
        inputs=["in0", "in1", "a_zero_point", "b_zero_point"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "matmulinteger_graph",
        [input_info],
        [output],
        initializer=[weight_tensor, a_zero_point, b_zero_point],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 10)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_conv_transpose_model() -> onnx.ModelProto:
    input_shape = [1, 1, 3, 3]
    weight_shape = [1, 1, 3, 3]
    output_shape = [1, 1, 3, 3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    weight_values = np.arange(9, dtype=np.float32).reshape(weight_shape)
    weight_tensor = helper.make_tensor(
        "weight",
        TensorProto.FLOAT,
        dims=weight_shape,
        vals=weight_values.flatten().tolist(),
    )
    bias_values = np.array([0.5], dtype=np.float32)
    bias_tensor = helper.make_tensor(
        "bias",
        TensorProto.FLOAT,
        dims=[1],
        vals=bias_values.tolist(),
    )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    conv_node = helper.make_node(
        "ConvTranspose",
        inputs=["in0", "weight", "bias"],
        outputs=[output.name],
        pads=[1, 1, 1, 1],
        strides=[1, 1],
    )
    graph = helper.make_graph(
        [conv_node],
        "convtranspose_graph",
        [input_info],
        [output],
        initializer=[weight_tensor, bias_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_conv_transpose_with_output_shape_model() -> onnx.ModelProto:
    input_shape = [1, 1, 3, 3]
    weight_shape = [1, 2, 3, 3]
    output_shape = [1, 2, 10, 8]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    weight_values = np.arange(18, dtype=np.float32).reshape(weight_shape)
    weight_tensor = helper.make_tensor(
        "weight",
        TensorProto.FLOAT,
        dims=weight_shape,
        vals=weight_values.flatten().tolist(),
    )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    conv_node = helper.make_node(
        "ConvTranspose",
        inputs=["in0", "weight"],
        outputs=[output.name],
        output_shape=[10, 8],
        strides=[3, 2],
    )
    graph = helper.make_graph(
        [conv_node],
        "convtranspose_output_shape_graph",
        [input_info],
        [output],
        initializer=[weight_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_deform_conv_model(
    *,
    with_mask_bias: bool = False,
    with_multiple_offset_groups: bool = False,
) -> onnx.ModelProto:
    if with_multiple_offset_groups:
        input_shape = [1, 2, 3, 3]
        weight_shape = [1, 2, 2, 2]
        offset_shape = [1, 16, 2, 2]
        output_shape = [1, 1, 2, 2]
        input_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)
        offset_info = helper.make_tensor_value_info(
            "offset", TensorProto.FLOAT, offset_shape
        )
        weight_values = np.ones(weight_shape, dtype=np.float32)
        weight_tensor = helper.make_tensor(
            "W",
            TensorProto.FLOAT,
            dims=weight_shape,
            vals=weight_values.flatten().tolist(),
        )
        inputs = ["X", "W", "offset"]
        initializers = [weight_tensor]
        node = helper.make_node(
            "DeformConv",
            inputs=inputs,
            outputs=["Y"],
            kernel_shape=[2, 2],
            pads=[0, 0, 0, 0],
            offset_group=2,
        )
    elif with_mask_bias:
        input_shape = [1, 1, 3, 3]
        weight_shape = [1, 1, 2, 2]
        offset_shape = [1, 8, 2, 2]
        mask_shape = [1, 4, 2, 2]
        output_shape = [1, 1, 2, 2]
        input_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)
        offset_info = helper.make_tensor_value_info(
            "offset", TensorProto.FLOAT, offset_shape
        )
        weight_values = np.ones(weight_shape, dtype=np.float32)
        weight_tensor = helper.make_tensor(
            "W",
            TensorProto.FLOAT,
            dims=weight_shape,
            vals=weight_values.flatten().tolist(),
        )
        bias_values = np.ones([1], dtype=np.float32)
        bias_tensor = helper.make_tensor(
            "B", TensorProto.FLOAT, dims=[1], vals=bias_values.tolist()
        )
        mask_info = helper.make_tensor_value_info("mask", TensorProto.FLOAT, mask_shape)
        inputs = ["X", "W", "offset", "B", "mask"]
        initializers = [weight_tensor, bias_tensor]
        node = helper.make_node(
            "DeformConv",
            inputs=inputs,
            outputs=["Y"],
            kernel_shape=[2, 2],
            pads=[0, 0, 0, 0],
        )
    else:
        input_shape = [1, 1, 3, 3]
        weight_shape = [1, 1, 2, 2]
        offset_shape = [1, 8, 2, 2]
        output_shape = [1, 1, 2, 2]
        input_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)
        offset_info = helper.make_tensor_value_info(
            "offset", TensorProto.FLOAT, offset_shape
        )
        weight_values = np.ones(weight_shape, dtype=np.float32)
        weight_tensor = helper.make_tensor(
            "W",
            TensorProto.FLOAT,
            dims=weight_shape,
            vals=weight_values.flatten().tolist(),
        )
        inputs = ["X", "W", "offset"]
        initializers = [weight_tensor]
        node = helper.make_node(
            "DeformConv",
            inputs=inputs,
            outputs=["Y"],
            kernel_shape=[2, 2],
            pads=[0, 0, 0, 0],
        )
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, output_shape)
    graph_inputs = [input_info]
    if with_mask_bias:
        graph_inputs.append(offset_info)
        graph_inputs.append(mask_info)
    else:
        graph_inputs.append(offset_info)
    graph = helper.make_graph(
        [node],
        "deform_conv_graph",
        graph_inputs,
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 19)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _lppool_output_shape(
    input_shape: list[int],
    kernel_shape: list[int],
    strides: list[int],
    pads: list[int],
    dilations: list[int] | None = None,
    ceil_mode: int = 0,
) -> list[int]:
    spatial_rank = len(input_shape) - 2
    dilation_values = dilations or [1] * spatial_rank
    output_spatial = []
    for dim, kernel, stride, pad_start, pad_end, dilation in zip(
        input_shape[2:],
        kernel_shape,
        strides,
        pads[:spatial_rank],
        pads[spatial_rank:],
        dilation_values,
    ):
        effective_kernel = dilation * (kernel - 1) + 1
        numerator = dim + pad_start + pad_end - effective_kernel
        if ceil_mode:
            out_dim = (numerator + stride - 1) // stride + 1
            if (out_dim - 1) * stride >= dim + pad_start:
                out_dim -= 1
        else:
            out_dim = numerator // stride + 1
        output_spatial.append(out_dim)
    return [input_shape[0], input_shape[1], *output_spatial]


def _lppool_output_shape_auto_pad(
    input_shape: list[int],
    kernel_shape: list[int],
    strides: list[int],
    auto_pad: str,
    dilations: list[int] | None = None,
) -> list[int]:
    spatial_rank = len(input_shape) - 2
    dilation_values = dilations or [1] * spatial_rank
    output_spatial = []
    for dim, kernel, stride, dilation in zip(
        input_shape[2:], kernel_shape, strides, dilation_values
    ):
        effective_kernel = dilation * (kernel - 1) + 1
        if auto_pad == "VALID":
            output_spatial.append(math.ceil((dim - effective_kernel + 1) / stride))
        elif auto_pad in {"SAME_UPPER", "SAME_LOWER"}:
            output_spatial.append(math.ceil(dim / stride))
        else:
            raise ValueError(f"Unsupported auto_pad {auto_pad}")
    return [input_shape[0], input_shape[1], *output_spatial]


def _make_lp_pool_model(
    *,
    input_shape: list[int] | None = None,
    kernel_shape: list[int] | None = None,
    strides: list[int] | None = None,
    pads: list[int] | None = None,
    dilations: list[int] | None = None,
    p: int | float = 2,
    auto_pad: str | None = None,
    ceil_mode: int = 0,
) -> onnx.ModelProto:
    input_shape = input_shape or [1, 1, 4, 4]
    spatial_rank = len(input_shape) - 2
    kernel_shape = kernel_shape or [2, 2]
    strides = strides or [2, 2]
    dilations = dilations or [1] * spatial_rank
    if auto_pad is None:
        pads = pads or ([0] * (2 * spatial_rank))
        output_shape = _lppool_output_shape(
            input_shape,
            kernel_shape,
            strides,
            pads,
            dilations,
            ceil_mode,
        )
    else:
        output_shape = _lppool_output_shape_auto_pad(
            input_shape,
            kernel_shape,
            strides,
            auto_pad,
            dilations,
        )

    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)
    attrs: dict[str, Any] = {
        "kernel_shape": kernel_shape,
        "strides": strides,
        "dilations": dilations,
        "p": p,
        "ceil_mode": ceil_mode,
    }
    if auto_pad is None:
        attrs["pads"] = pads
    else:
        attrs["auto_pad"] = auto_pad
    node = helper.make_node(
        "LpPool",
        inputs=["in0"],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "lppool_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 22)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_quantize_linear_model() -> onnx.ModelProto:
    input_shape = [2, 2]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, input_shape)
    scale_tensor = helper.make_tensor(
        "scale",
        TensorProto.FLOAT,
        dims=[],
        vals=[0.1],
    )
    zero_point_tensor = helper.make_tensor(
        "zero_point",
        TensorProto.UINT8,
        dims=[],
        vals=[128],
    )
    node = helper.make_node(
        "QuantizeLinear",
        inputs=["in0", "scale", "zero_point"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "quantize_linear_graph",
        [input_info],
        [output],
        initializer=[scale_tensor, zero_point_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_quantize_linear_blocked_model() -> onnx.ModelProto:
    input_shape = [2, 4]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, input_shape)
    scale_values = np.array([[0.5, 0.25], [0.1, 0.2]], dtype=np.float32)
    scale_tensor = helper.make_tensor(
        "scale",
        TensorProto.FLOAT,
        dims=list(scale_values.shape),
        vals=scale_values.flatten().tolist(),
    )
    zero_point_values = np.array([[4, 8], [10, 12]], dtype=np.uint8)
    zero_point_tensor = helper.make_tensor(
        "zero_point",
        TensorProto.UINT8,
        dims=list(zero_point_values.shape),
        vals=zero_point_values.flatten().tolist(),
    )
    node = helper.make_node(
        "QuantizeLinear",
        inputs=["in0", "scale", "zero_point"],
        outputs=[output.name],
        axis=1,
        block_size=2,
    )
    graph = helper.make_graph(
        [node],
        "quantize_linear_blocked_graph",
        [input_info],
        [output],
        initializer=[scale_tensor, zero_point_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 21)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def _make_dynamic_quantize_linear_model() -> onnx.ModelProto:
    input_shape = [2, 3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, input_shape)
    output_scale = helper.make_tensor_value_info("out_scale", TensorProto.FLOAT, [])
    output_zero_point = helper.make_tensor_value_info(
        "out_zero_point", TensorProto.UINT8, []
    )
    node = helper.make_node(
        "DynamicQuantizeLinear",
        inputs=["in0"],
        outputs=[output.name, output_scale.name, output_zero_point.name],
    )
    graph = helper.make_graph(
        [node],
        "dynamic_quantize_linear_graph",
        [input_info],
        [output, output_scale, output_zero_point],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_dequantize_linear_int32_model() -> onnx.ModelProto:
    input_shape = [2, 2]
    input_info = helper.make_tensor_value_info("in0", TensorProto.INT32, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, input_shape)
    scale_tensor = helper.make_tensor(
        "scale",
        TensorProto.FLOAT,
        dims=[],
        vals=[0.25],
    )
    node = helper.make_node(
        "DequantizeLinear",
        inputs=["in0", "scale"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "dequantize_linear_int32_graph",
        [input_info],
        [output],
        initializer=[scale_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 19)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_dequantize_linear_uint32_model() -> onnx.ModelProto:
    input_shape = [2, 2]
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT32, input_shape)
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, input_shape)
    scale_tensor = helper.make_tensor(
        "scale",
        TensorProto.FLOAT,
        dims=[],
        vals=[0.25],
    )
    node = helper.make_node(
        "DequantizeLinear",
        inputs=["in0", "scale"],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "dequantize_linear_uint32_graph",
        [input_info],
        [output],
        initializer=[scale_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 19)],
    )
    model.ir_version = 9
    # Intentionally skip ONNX checker: uint32 is a compiler extension for lowering tests.
    return model


def _make_batchnorm_model() -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    input_shape = [2, 3, 2, 2]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    params = {
        "scale": np.array([1.0, 1.5, -0.5], dtype=np.float32),
        "bias": np.array([0.0, 0.1, -0.2], dtype=np.float32),
        "mean": np.array([0.5, -0.5, 1.0], dtype=np.float32),
        "var": np.array([0.25, 0.5, 1.5], dtype=np.float32),
    }
    initializers = []
    for name, values in params.items():
        initializers.append(
            helper.make_tensor(
                name,
                TensorProto.FLOAT,
                dims=values.shape,
                vals=values.flatten().tolist(),
            )
        )
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, input_shape)
    node = helper.make_node(
        "BatchNormalization",
        inputs=["in0", "scale", "bias", "mean", "var"],
        outputs=[output.name],
        epsilon=1e-5,
    )
    graph = helper.make_graph(
        [node],
        "batchnorm_graph",
        [input_info],
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model, params


def _make_batchnorm_training_model() -> onnx.ModelProto:
    input_shape = [2, 3, 2, 2]
    channel_shape = [3]
    input_info = helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)
    scale_info = helper.make_tensor_value_info(
        "scale", TensorProto.FLOAT, channel_shape
    )
    bias_info = helper.make_tensor_value_info("bias", TensorProto.FLOAT, channel_shape)
    mean_info = helper.make_tensor_value_info("mean", TensorProto.FLOAT, channel_shape)
    var_info = helper.make_tensor_value_info("var", TensorProto.FLOAT, channel_shape)

    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, input_shape)
    running_mean = helper.make_tensor_value_info(
        "running_mean", TensorProto.FLOAT, channel_shape
    )
    running_var = helper.make_tensor_value_info(
        "running_var", TensorProto.FLOAT, channel_shape
    )

    node = helper.make_node(
        "BatchNormalization",
        inputs=["in0", "scale", "bias", "mean", "var"],
        outputs=[output.name, running_mean.name, running_var.name],
        epsilon=1e-5,
        momentum=0.9,
        training_mode=1,
    )
    graph = helper.make_graph(
        [node],
        "batchnorm_training_graph",
        [input_info, scale_info, bias_info, mean_info, var_info],
        [output, running_mean, running_var],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 15)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_lp_normalization_model(
    *, input_shape: list[int], axis: int, p: int
) -> onnx.ModelProto:
    return _make_operator_model(
        op_type="LpNormalization",
        input_shapes=[input_shape],
        output_shape=input_shape,
        dtype=TensorProto.FLOAT,
        attrs={"axis": axis, "p": p},
        opset=22,
    )


def _make_instance_normalization_model(
    *, input_shape: list[int], epsilon: float = 1e-5
) -> onnx.ModelProto:
    channels = input_shape[1]
    return _make_operator_model(
        op_type="InstanceNormalization",
        input_shapes=[input_shape, [channels], [channels]],
        output_shape=input_shape,
        dtype=TensorProto.FLOAT,
        attrs={"epsilon": epsilon},
        opset=22,
    )


def _make_group_normalization_model(
    *, input_shape: list[int], num_groups: int, epsilon: float = 1e-5
) -> onnx.ModelProto:
    channels = input_shape[1]
    return _make_operator_model(
        op_type="GroupNormalization",
        input_shapes=[input_shape, [channels], [channels]],
        output_shape=input_shape,
        dtype=TensorProto.FLOAT,
        attrs={"epsilon": epsilon, "num_groups": num_groups},
        opset=21,
    )


def _make_layer_normalization_model(
    *, input_shape: list[int], axis: int, epsilon: float = 1e-5
) -> onnx.ModelProto:
    axis_index = axis if axis >= 0 else axis + len(input_shape)
    normalized_shape = input_shape[axis_index:]
    return _make_operator_model(
        op_type="LayerNormalization",
        input_shapes=[input_shape, normalized_shape, normalized_shape],
        output_shape=input_shape,
        dtype=TensorProto.FLOAT,
        attrs={"axis": axis, "epsilon": epsilon},
        opset=17,
    )


def _make_mean_variance_normalization_model(
    *, input_shape: list[int], axes: list[int] | None = None
) -> onnx.ModelProto:
    attrs = {"axes": axes} if axes is not None else None
    return _make_operator_model(
        op_type="MeanVarianceNormalization",
        input_shapes=[input_shape],
        output_shape=input_shape,
        dtype=TensorProto.FLOAT,
        attrs=attrs,
        opset=13,
    )


def _make_rms_normalization_model(
    *, input_shape: list[int], axis: int, epsilon: float = 1e-5
) -> onnx.ModelProto:
    axis_index = axis if axis >= 0 else axis + len(input_shape)
    normalized_shape = input_shape[axis_index:]
    return _make_operator_model(
        op_type="RMSNormalization",
        input_shapes=[input_shape, normalized_shape],
        output_shape=input_shape,
        dtype=TensorProto.FLOAT,
        attrs={"axis": axis, "epsilon": epsilon},
        opset=23,
    )


def _make_skip_layer_normalization_model(
    *,
    input_shape: list[int],
    skip_shape: list[int],
    with_beta: bool = True,
    with_bias: bool = False,
    with_skip_output: bool = False,
    epsilon: float = 1e-12,
    simplified: bool = False,
    dtype: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    """SkipLayerNormalization, or with ``simplified`` its RMS variant.

    SkipSimplifiedLayerNormalization has no beta input; its bias is input 3.
    """
    hidden_size = input_shape[-1]
    input_info = helper.make_tensor_value_info("input", dtype, input_shape)
    skip_info = helper.make_tensor_value_info("skip", dtype, skip_shape)
    gamma_info = helper.make_tensor_value_info("gamma", dtype, [hidden_size])
    inputs_info = [input_info, skip_info, gamma_info]
    node_inputs = ["input", "skip", "gamma"]
    if with_beta:
        beta_info = helper.make_tensor_value_info("beta", dtype, [hidden_size])
        inputs_info.append(beta_info)
        node_inputs.append("beta")
    elif not simplified:
        node_inputs.append("")
    if with_bias:
        bias_info = helper.make_tensor_value_info("bias", dtype, [hidden_size])
        inputs_info.append(bias_info)
        node_inputs.append("bias")
    output = helper.make_tensor_value_info("output", dtype, input_shape)
    node_outputs = ["output"]
    if with_skip_output:
        node_outputs.extend(["", "", "skip_add_output"])
    outputs_info = [output]
    if with_skip_output:
        skip_add_out = helper.make_tensor_value_info(
            "skip_add_output", dtype, input_shape
        )
        outputs_info.append(skip_add_out)
    node = helper.make_node(
        "SkipSimplifiedLayerNormalization" if simplified else "SkipLayerNormalization",
        inputs=node_inputs,
        outputs=node_outputs,
        domain="com.microsoft",
        epsilon=epsilon,
    )
    graph = helper.make_graph(
        [node],
        "skip_layer_norm_graph",
        inputs_info,
        outputs_info,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def _make_simplified_layer_normalization_model(
    *,
    input_shape: list[int],
    axis: int = -1,
    epsilon: float | None = None,
    with_inv_std_output: bool = False,
    dtype: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    """ONNX Runtime's SimplifiedLayerNormalization (default domain, opset 1)."""

    axis_index = axis if axis >= 0 else axis + len(input_shape)
    attrs: dict[str, Any] = {"axis": axis}
    if epsilon is not None:
        attrs["epsilon"] = epsilon
    outputs = ["out", "inv_std_var"] if with_inv_std_output else ["out"]
    node = helper.make_node(
        "SimplifiedLayerNormalization", ["in0", "scale"], outputs, **attrs
    )
    output_infos = [helper.make_tensor_value_info("out", dtype, input_shape)]
    if with_inv_std_output:
        output_infos.append(
            helper.make_tensor_value_info(
                "inv_std_var",
                dtype,
                [*input_shape[:axis_index], *([1] * (len(input_shape) - axis_index))],
            )
        )
    graph = helper.make_graph(
        [node],
        "simplified_layer_norm_graph",
        [
            helper.make_tensor_value_info("in0", dtype, input_shape),
            helper.make_tensor_value_info("scale", dtype, input_shape[axis_index:]),
        ],
        output_infos,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 14)],
    )
    model.ir_version = 7
    return model


def _maxpool_output_shape(
    input_shape: list[int],
    kernel_shape: list[int],
    strides: list[int],
    pads: list[int],
    ceil_mode: int,
) -> list[int]:
    spatial_rank = len(kernel_shape)
    pad_begin = pads[:spatial_rank]
    pad_end = pads[spatial_rank:]
    out_spatial = []
    for dim, kernel, stride, pad_start, pad_finish in zip(
        input_shape[2:], kernel_shape, strides, pad_begin, pad_end
    ):
        numerator = dim + pad_start + pad_finish - kernel
        if ceil_mode:
            out_dim = (numerator + stride - 1) // stride + 1
            if (out_dim - 1) * stride >= dim + pad_start:
                out_dim -= 1
        else:
            out_dim = numerator // stride + 1
        out_spatial.append(out_dim)
    return [input_shape[0], input_shape[1], *out_spatial]


def _make_maxpool_model(
    *,
    input_shape: list[int],
    kernel_shape: list[int],
    strides: list[int],
    pads: list[int],
    ceil_mode: int,
    dtype: int = TensorProto.FLOAT,
    opset: int = 13,
) -> onnx.ModelProto:
    output_shape = _maxpool_output_shape(
        input_shape, kernel_shape, strides, pads, ceil_mode
    )
    input_info = helper.make_tensor_value_info("in0", dtype, input_shape)
    output = helper.make_tensor_value_info("out", dtype, output_shape)
    node = helper.make_node(
        "MaxPool",
        inputs=["in0"],
        outputs=[output.name],
        kernel_shape=kernel_shape,
        strides=strides,
        pads=pads,
        ceil_mode=ceil_mode,
    )
    graph = helper.make_graph(
        [node],
        "maxpool_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_maxunpool_model(*, with_output_shape: bool) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])

    initializers = [
        helper.make_tensor(
            "indices",
            TensorProto.INT64,
            dims=[1, 1, 2, 2],
            vals=[5, 7, 13, 15],
        )
    ]
    inputs = [x]
    node_inputs = ["x", "indices"]
    if with_output_shape:
        output_shape = helper.make_tensor(
            "output_shape",
            TensorProto.INT64,
            dims=[4],
            vals=[1, 1, 4, 4],
        )
        initializers.append(output_shape)
        node_inputs.append("output_shape")

    node = helper.make_node(
        "MaxUnpool",
        inputs=node_inputs,
        outputs=["y"],
        kernel_shape=[2, 2],
        strides=[2, 2],
    )
    graph = helper.make_graph(
        [node], "maxunpool_graph", inputs, [y], initializer=initializers
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 22)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_gather_elements_model(
    *,
    data_shape: list[int],
    indices_shape: list[int],
    axis: int,
    data_dtype: int = TensorProto.FLOAT,
    indices_dtype: int = TensorProto.INT64,
    indices_values: np.ndarray | None = None,
    indices_as_initializer: bool = False,
    opset: int = 13,
) -> onnx.ModelProto:
    data_input = helper.make_tensor_value_info("data", data_dtype, data_shape)
    inputs = [data_input]
    initializers = []
    value_infos = []
    if indices_as_initializer:
        if indices_values is None:
            raise ValueError("indices_values is required for initializer inputs")
        indices_tensor = helper.make_tensor(
            "indices",
            indices_dtype,
            dims=indices_shape,
            vals=indices_values.flatten().tolist(),
        )
        initializers.append(indices_tensor)
        value_infos.append(
            helper.make_tensor_value_info("indices", indices_dtype, indices_shape)
        )
    else:
        inputs.append(
            helper.make_tensor_value_info("indices", indices_dtype, indices_shape)
        )
    output = helper.make_tensor_value_info("out", data_dtype, indices_shape)
    node = helper.make_node(
        "GatherElements",
        inputs=["data", "indices"],
        outputs=[output.name],
        axis=axis,
    )
    graph = helper.make_graph(
        [node],
        "gather_elements_graph",
        inputs,
        [output],
        initializer=initializers,
        value_info=value_infos,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_compress_model(
    *,
    data_shape: list[int],
    condition_values: np.ndarray,
    axis: int | None,
    data_dtype: int = TensorProto.FLOAT,
    condition_as_initializer: bool = False,
    opset: int = 13,
) -> onnx.ModelProto:
    condition_values = condition_values.astype(np.bool_)
    condition_shape = [int(condition_values.size)]
    if axis is None:
        output_shape = [int(np.count_nonzero(condition_values))]
    else:
        normalized_axis = axis if axis >= 0 else axis + len(data_shape)
        output_shape = list(data_shape)
        output_shape[normalized_axis] = int(np.count_nonzero(condition_values))

    data_input = helper.make_tensor_value_info("data", data_dtype, data_shape)
    inputs = [data_input]
    initializers = []
    value_infos = []
    if condition_as_initializer:
        condition_tensor = helper.make_tensor(
            "condition",
            TensorProto.BOOL,
            dims=condition_shape,
            vals=condition_values.tolist(),
        )
        initializers.append(condition_tensor)
        value_infos.append(
            helper.make_tensor_value_info(
                "condition", TensorProto.BOOL, condition_shape
            )
        )
    else:
        inputs.append(
            helper.make_tensor_value_info(
                "condition", TensorProto.BOOL, condition_shape
            )
        )

    output = helper.make_tensor_value_info("out", data_dtype, output_shape)
    attrs: dict[str, Any] = {}
    if axis is not None:
        attrs["axis"] = axis
    node = helper.make_node(
        "Compress",
        inputs=["data", "condition"],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "compress_graph",
        inputs,
        [output],
        initializer=initializers,
        value_info=value_infos,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_gather_model(
    *,
    data_shape: list[int],
    indices_shape: list[int],
    axis: int,
    data_dtype: int = TensorProto.FLOAT,
    indices_dtype: int = TensorProto.INT64,
    indices_values: np.ndarray | None = None,
    indices_as_initializer: bool = False,
    opset: int = 13,
) -> onnx.ModelProto:
    data_input = helper.make_tensor_value_info("data", data_dtype, data_shape)
    inputs = [data_input]
    initializers = []
    value_infos = []
    if indices_as_initializer:
        if indices_values is None:
            raise ValueError("indices_values is required for initializer inputs")
        indices_tensor = helper.make_tensor(
            "indices",
            indices_dtype,
            dims=indices_shape,
            vals=indices_values.flatten().tolist(),
        )
        initializers.append(indices_tensor)
        value_infos.append(
            helper.make_tensor_value_info("indices", indices_dtype, indices_shape)
        )
    else:
        inputs.append(
            helper.make_tensor_value_info("indices", indices_dtype, indices_shape)
        )
    axis_index = axis if axis >= 0 else axis + len(data_shape)
    output_shape = (
        data_shape[:axis_index] + indices_shape + data_shape[axis_index + 1 :]
    )
    output = helper.make_tensor_value_info("out", data_dtype, output_shape)
    node = helper.make_node(
        "Gather",
        inputs=["data", "indices"],
        outputs=[output.name],
        axis=axis,
    )
    graph = helper.make_graph(
        [node],
        "gather_graph",
        inputs,
        [output],
        initializer=initializers,
        value_info=value_infos,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_gathernd_model(
    *,
    data_shape: list[int],
    indices_shape: list[int],
    batch_dims: int = 0,
    data_dtype: int = TensorProto.FLOAT,
    indices_dtype: int = TensorProto.INT64,
    indices_values: np.ndarray | None = None,
    indices_as_initializer: bool = False,
    opset: int = 13,
) -> onnx.ModelProto:
    data_input = helper.make_tensor_value_info("data", data_dtype, data_shape)
    inputs = [data_input]
    initializers = []
    value_infos = []
    if indices_as_initializer:
        if indices_values is None:
            raise ValueError("indices_values is required for initializer inputs")
        indices_tensor = helper.make_tensor(
            "indices",
            indices_dtype,
            dims=indices_shape,
            vals=indices_values.flatten().tolist(),
        )
        initializers.append(indices_tensor)
        value_infos.append(
            helper.make_tensor_value_info("indices", indices_dtype, indices_shape)
        )
    else:
        inputs.append(
            helper.make_tensor_value_info("indices", indices_dtype, indices_shape)
        )
    index_depth = indices_shape[-1]
    output_shape = indices_shape[:-1] + data_shape[batch_dims + index_depth :]
    output = helper.make_tensor_value_info("out", data_dtype, output_shape)
    attrs: dict[str, Any] = {}
    if batch_dims:
        attrs["batch_dims"] = batch_dims
    node = helper.make_node(
        "GatherND",
        inputs=["data", "indices"],
        outputs=[output.name],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "gathernd_graph",
        inputs,
        [output],
        initializer=initializers,
        value_info=value_infos,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", opset)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _average_pool_output_shape(
    input_shape: list[int],
    kernel_shape: list[int],
    strides: list[int],
    pads: list[int],
) -> list[int]:
    spatial_rank = len(input_shape) - 2
    if spatial_rank not in {1, 2, 3}:
        raise ValueError(f"Unsupported AveragePool spatial rank {spatial_rank}")
    batch, channels = input_shape[:2]
    in_spatial = input_shape[2:]
    pad_begin = pads[:spatial_rank]
    pad_end = pads[spatial_rank:]
    out_spatial = []
    for dim, kernel, stride, pad_start, pad_finish in zip(
        in_spatial, kernel_shape, strides, pad_begin, pad_end
    ):
        out_dim = (dim + pad_start + pad_finish - kernel) // stride + 1
        out_spatial.append(out_dim)
    return [batch, channels, *out_spatial]


def _average_pool_output_shape_auto_pad(
    input_shape: list[int],
    kernel_shape: list[int],
    strides: list[int],
    auto_pad: str,
    *,
    dilations: list[int] | None = None,
    ceil_mode: int = 0,
) -> list[int]:
    spatial_rank = len(input_shape) - 2
    if spatial_rank not in {1, 2, 3}:
        raise ValueError(f"Unsupported AveragePool spatial rank {spatial_rank}")
    if auto_pad not in {"SAME_UPPER", "SAME_LOWER", "VALID"}:
        raise ValueError(f"Unsupported auto_pad {auto_pad}")
    if dilations is None:
        dilations = [1] * spatial_rank
    batch, channels = input_shape[:2]
    in_spatial = input_shape[2:]
    pad_begin = []
    pad_end = []
    for dim, stride, dilation, kernel in zip(
        in_spatial, strides, dilations, kernel_shape
    ):
        effective_kernel = dilation * (kernel - 1) + 1
        if auto_pad == "VALID":
            pad_begin.append(0)
            pad_end.append(0)
            continue
        out_dim = math.ceil(dim / stride)
        pad_needed = max(0, (out_dim - 1) * stride + effective_kernel - dim)
        if auto_pad == "SAME_UPPER":
            pad_start = pad_needed // 2
        else:
            pad_start = (pad_needed + 1) // 2
        pad_begin.append(pad_start)
        pad_end.append(pad_needed - pad_start)
    out_spatial = []
    for dim, stride, dilation, kernel, pad_start, pad_finish in zip(
        in_spatial, strides, dilations, kernel_shape, pad_begin, pad_end
    ):
        effective_kernel = dilation * (kernel - 1) + 1
        numerator = dim + pad_start + pad_finish - effective_kernel
        if ceil_mode:
            out_dim = (numerator + stride - 1) // stride + 1
            if (out_dim - 1) * stride >= dim + pad_start:
                out_dim -= 1
        else:
            out_dim = numerator // stride + 1
        out_spatial.append(out_dim)
    return [batch, channels, *out_spatial]


def _tensorproto_to_dtype(elem_type: int) -> np.dtype:
    mapping: dict[int, type[np.generic]] = {
        TensorProto.FLOAT: np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.DOUBLE: np.float64,
        TensorProto.INT64: np.int64,
        TensorProto.INT32: np.int32,
        TensorProto.INT16: np.int16,
        TensorProto.INT8: np.int8,
        TensorProto.UINT64: np.uint64,
        TensorProto.UINT32: np.uint32,
        TensorProto.UINT16: np.uint16,
        TensorProto.UINT8: np.uint8,
        TensorProto.BOOL: np.bool_,
    }
    try:
        return np.dtype(mapping[elem_type])
    except KeyError as exc:
        raise ValueError(f"Unsupported elem_type {elem_type}") from exc


def _value_info_shape(value_info: onnx.ValueInfoProto) -> list[int]:
    shape = []
    tensor_shape = value_info.type.tensor_type.shape
    for dim in tensor_shape.dim:
        if dim.dim_value > 0:
            shape.append(dim.dim_value)
        else:
            shape.append(1)
    return shape


def _make_random_array(
    rng: np.random.Generator, *, shape: list[int], dtype: np.dtype
) -> np.ndarray:
    if dtype == np.bool_:
        return rng.integers(0, 2, size=shape, dtype=np.int64).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return rng.standard_normal(shape).astype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        return rng.integers(0, 5, size=shape, dtype=np.int64).astype(dtype)
    if np.issubdtype(dtype, np.signedinteger):
        return rng.integers(-5, 5, size=shape, dtype=np.int64).astype(dtype)
    raise ValueError(f"Unsupported dtype {dtype}")


def _gathernd_numpy(
    data: np.ndarray, indices: np.ndarray, *, batch_dims: int = 0
) -> np.ndarray:
    index_depth = indices.shape[-1]
    tail_shape = data.shape[batch_dims + index_depth :]
    output = np.empty(indices.shape[:-1] + tail_shape, dtype=data.dtype)
    prefix_shape = indices.shape[:-1]
    prefix_iter = np.ndindex(*prefix_shape) if prefix_shape else [()]
    for prefix in prefix_iter:
        raw_index = indices[prefix]
        if index_depth == 1:
            index_values = [int(np.asarray(raw_index).item())]
        else:
            index_values = [int(value) for value in raw_index]
        for dim_index, value in enumerate(index_values):
            if value < 0:
                index_values[dim_index] = value + data.shape[batch_dims + dim_index]
        data_index: list[int | slice] = [*prefix[:batch_dims], *index_values]
        data_index.extend([slice(None)] * len(tail_shape))
        output_index = prefix + (slice(None),) * len(tail_shape)
        output[output_index] = data[tuple(data_index)]
    return output


def _rotary_embedding_numpy(
    input_value: np.ndarray,
    cos_cache: np.ndarray,
    sin_cache: np.ndarray,
    *,
    interleaved: bool = False,
    rotary_embedding_dim: int = 0,
) -> np.ndarray:
    original_shape = input_value.shape
    if input_value.ndim == 4:
        input_value = np.transpose(input_value, (0, 2, 1, 3))
    head_size = input_value.shape[-1]
    if rotary_embedding_dim == 0:
        rotary_embedding_dim = head_size
    x_rotate = input_value[..., :rotary_embedding_dim]
    x_not_rotate = input_value[..., rotary_embedding_dim:]
    cos_cache = np.expand_dims(cos_cache, axis=2)
    sin_cache = np.expand_dims(sin_cache, axis=2)
    if interleaved:
        x1 = x_rotate[..., 0::2]
        x2 = x_rotate[..., 1::2]
    else:
        x1, x2 = np.split(x_rotate, 2, axis=-1)
    real = (cos_cache * x1) - (sin_cache * x2)
    imag = (sin_cache * x1) + (cos_cache * x2)
    if interleaved:
        real = np.expand_dims(real, axis=-1)
        imag = np.expand_dims(imag, axis=-1)
        x_rotate_concat = np.concatenate((real, imag), axis=-1)
        x_rotate = np.reshape(x_rotate_concat, x_rotate.shape)
    else:
        x_rotate = np.concatenate((real, imag), axis=-1)
    output = np.concatenate((x_rotate, x_not_rotate), axis=-1)
    if len(original_shape) == 4:
        output = np.transpose(output, (0, 2, 1, 3))
    return output


def _run_ort_compare(model: onnx.ModelProto) -> None:
    initializer_names = {init.name for init in model.graph.initializer}
    rng = np.random.default_rng(0)
    inputs: dict[str, np.ndarray] = {}
    for value_info in model.graph.input:
        if value_info.name in initializer_names:
            continue
        elem_type = value_info.type.tensor_type.elem_type
        dtype = _tensorproto_to_dtype(elem_type)
        shape = _value_info_shape(value_info)
        inputs[value_info.name] = _make_random_array(rng, shape=shape, dtype=dtype)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_outputs = run_ort(session, inputs)
    reference_outputs = _run_reference(model, inputs)
    try:
        for output_info, ort_output in zip(model.graph.output, ort_outputs):
            output_name = output_info.name
            compiled_output = reference_outputs[output_name]
            if np.issubdtype(compiled_output.dtype, np.floating):
                np.testing.assert_allclose(
                    compiled_output,
                    ort_output,
                    rtol=1e-4,
                    atol=1e-5,
                )
            else:
                np.testing.assert_array_equal(compiled_output, ort_output)
    except AssertionError:
        op_types = {node.op_type for node in model.graph.node}
        if op_types & {"OneHot", "BatchNormalization"}:
            pytest.xfail("ONNX ReferenceEvaluator diverges from ORT for this op")
        raise


def test_rotary_embedding_numpy_match() -> None:
    model = _make_operator_model(
        op_type="RotaryEmbedding",
        input_shapes=[[1, 2, 3, 4], [1, 3, 2], [1, 3, 2]],
        output_shape=[1, 2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={},
        opset=23,
    )
    rng = np.random.default_rng(0)
    inputs = {
        "in0": rng.normal(size=(1, 2, 3, 4)).astype(np.float32),
        "in1": rng.normal(size=(1, 3, 2)).astype(np.float32),
        "in2": rng.normal(size=(1, 3, 2)).astype(np.float32),
    }
    reference_outputs = _run_reference(model, inputs)
    expected = _rotary_embedding_numpy(
        inputs["in0"],
        inputs["in1"],
        inputs["in2"],
    )
    np.testing.assert_allclose(reference_outputs["out"], expected, rtol=1e-4, atol=1e-5)


def test_rotary_embedding_ort_compare() -> None:
    model = _make_operator_model(
        op_type="RotaryEmbedding",
        input_shapes=[[1, 2, 3, 4], [1, 3, 2], [1, 3, 2]],
        output_shape=[1, 2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={},
        opset=23,
    )
    _run_ort_compare_or_skip(
        model,
        skip_substrings=("NOT_IMPLEMENTED", "RotaryEmbedding"),
    )


def _make_ms_rotary_embedding_model(
    *, input_shape: list[int], half_dim: int, attrs: dict[str, Any]
) -> onnx.ModelProto:
    """``com.microsoft.RotaryEmbedding`` with position_ids and 2D caches."""

    seq_len = input_shape[1] if len(input_shape) == 3 else input_shape[2]
    node = helper.make_node(
        "RotaryEmbedding",
        ["x", "position_ids", "cos_cache", "sin_cache"],
        ["y"],
        domain="com.microsoft",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "ms_rotary_embedding",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape),
            helper.make_tensor_value_info(
                "position_ids", TensorProto.INT64, [input_shape[0], seq_len]
            ),
            helper.make_tensor_value_info(
                "cos_cache", TensorProto.FLOAT, [8, half_dim]
            ),
            helper.make_tensor_value_info(
                "sin_cache", TensorProto.FLOAT, [8, half_dim]
            ),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, input_shape)],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


@pytest.mark.parametrize(
    ("input_shape", "attrs"),
    [
        ([1, 2, 16], {"num_heads": 0}),
        ([1, 2, 16], {}),
        ([1, 2, 16], {"num_heads": 0, "interleaved": 1}),
        ([1, 2, 2, 8], {"num_heads": 0}),
    ],
    ids=["3d_num_heads_0", "3d_no_num_heads", "3d_interleaved", "4d_num_heads_0"],
)
def test_ms_rotary_embedding_without_num_heads_matches_onnxruntime(
    input_shape: list[int], attrs: dict[str, Any]
) -> None:
    # ORT GenAI exports write num_heads=0; ORT takes head_size = 2 * cache width.
    model = _make_ms_rotary_embedding_model(
        input_shape=input_shape, half_dim=4, attrs=attrs
    )
    seq_len = input_shape[1] if len(input_shape) == 3 else input_shape[2]
    rng = np.random.default_rng(0)
    inputs = {
        "x": rng.normal(size=input_shape).astype(np.float32),
        "position_ids": np.array([[3, 5][:seq_len]], dtype=np.int64),
        "cos_cache": rng.normal(size=(8, 4)).astype(np.float32),
        "sin_cache": rng.normal(size=(8, 4)).astype(np.float32),
    }
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (expected,) = run_ort(session, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    output = decode_testbench_array(
        payload["outputs"]["y"]["data"], np.float32
    ).reshape(input_shape)
    np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-6)


def test_ms_rotary_embedding_partial_rotation_requires_num_heads() -> None:
    # ORT: "num_heads must be provided if rotary_embedding_dim is specified".
    model = _make_ms_rotary_embedding_model(
        input_shape=[1, 2, 16],
        half_dim=2,
        attrs={"num_heads": 0, "rotary_embedding_dim": 4},
    )
    with pytest.raises(UnsupportedOpError, match="rotary_embedding_dim is set"):
        Compiler().compile(model)


def test_selu_custom_attributes_testbench_compare() -> None:
    model = _make_operator_model(
        op_type="Selu",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"alpha": 1.1, "gamma": 0.9},
    )
    _run_testbench_compare(model)


def _make_ms_attention_model(
    *,
    batch: int = 1,
    seq_len: int = 2,
    input_hidden: int = 4,
    num_heads: int = 2,
    qkv_hidden_sizes: list[int] | None = None,
    unidirectional: int = 0,
    mask_shape: list[int] | None = None,
) -> onnx.ModelProto:
    """Build a com.microsoft::Attention model."""
    hidden = input_hidden
    if qkv_hidden_sizes is not None:
        total_qkv = sum(qkv_hidden_sizes)
        v_hidden = qkv_hidden_sizes[2]
    else:
        total_qkv = 3 * hidden
        v_hidden = hidden
    inputs_info = [
        helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [batch, seq_len, input_hidden]
        ),
        helper.make_tensor_value_info(
            "weight", TensorProto.FLOAT, [input_hidden, total_qkv]
        ),
        helper.make_tensor_value_info("bias", TensorProto.FLOAT, [total_qkv]),
    ]
    node_inputs = ["input", "weight", "bias"]
    if mask_shape is not None:
        inputs_info.append(
            helper.make_tensor_value_info("mask_index", TensorProto.INT32, mask_shape)
        )
        node_inputs.append("mask_index")
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [batch, seq_len, v_hidden]
    )
    attrs: dict[str, Any] = {"num_heads": num_heads}
    if qkv_hidden_sizes is not None:
        attrs["qkv_hidden_sizes"] = qkv_hidden_sizes
    if unidirectional:
        attrs["unidirectional"] = unidirectional
    node = helper.make_node(
        "Attention",
        inputs=node_inputs,
        outputs=[output.name],
        domain="com.microsoft",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "ms_attention_graph",
        inputs_info,
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_ms_attention_basic_testbench_compare() -> None:
    model = _make_ms_attention_model()
    _run_testbench_compare(model)


def test_ms_attention_unidirectional_testbench_compare() -> None:
    model = _make_ms_attention_model(unidirectional=1)
    _run_testbench_compare(model)


def test_ms_attention_2d_mask_testbench_compare() -> None:
    model = _make_ms_attention_model(batch=1, mask_shape=[1, 2])
    _run_testbench_compare(model)


def test_ms_attention_qkv_sizes_testbench_compare() -> None:
    model = _make_ms_attention_model(qkv_hidden_sizes=[6, 6, 4])
    _run_testbench_compare(model)


def _make_linear_attention_model(
    *,
    batch: int = 1,
    seq_len: int = 2,
    q_heads: int = 1,
    kv_heads: int = 1,
    n_k_heads: int | None = None,
    qk_head_size: int = 4,
    v_head_size: int = 4,
    update_rule: str = "linear",
    use_past: bool = False,
    decay_last_dim: int | None = None,
    beta_last_dim: int | None = None,
    scale: float | None = 0.5,
) -> onnx.ModelProto:
    if n_k_heads is None:
        n_k_heads = kv_heads
    q_hidden = q_heads * qk_head_size
    k_hidden = n_k_heads * qk_head_size
    v_hidden = kv_heads * v_head_size
    state_shape = [batch, kv_heads, qk_head_size, v_head_size]
    inputs_info = [
        helper.make_tensor_value_info(
            "query", TensorProto.FLOAT, [batch, seq_len, q_hidden]
        ),
        helper.make_tensor_value_info(
            "key", TensorProto.FLOAT, [batch, seq_len, k_hidden]
        ),
        helper.make_tensor_value_info(
            "value", TensorProto.FLOAT, [batch, seq_len, v_hidden]
        ),
    ]
    node_inputs = ["query", "key", "value"]
    if use_past:
        inputs_info.append(
            helper.make_tensor_value_info("past_state", TensorProto.FLOAT, state_shape)
        )
        node_inputs.append("past_state")
    else:
        node_inputs.append("")
    if update_rule in {"gated", "gated_delta"}:
        if decay_last_dim is None:
            decay_last_dim = kv_heads * qk_head_size
        inputs_info.append(
            helper.make_tensor_value_info(
                "decay", TensorProto.FLOAT, [batch, seq_len, decay_last_dim]
            )
        )
        node_inputs.append("decay")
    else:
        node_inputs.append("")
    if update_rule in {"delta", "gated_delta"}:
        if beta_last_dim is None:
            beta_last_dim = kv_heads
        inputs_info.append(
            helper.make_tensor_value_info(
                "beta", TensorProto.FLOAT, [batch, seq_len, beta_last_dim]
            )
        )
        node_inputs.append("beta")
    else:
        node_inputs.append("")

    outputs = [
        helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            [batch, seq_len, max(q_heads, kv_heads) * v_head_size],
        ),
        helper.make_tensor_value_info("present_state", TensorProto.FLOAT, state_shape),
    ]
    attrs: dict[str, Any] = {
        "q_num_heads": q_heads,
        "kv_num_heads": kv_heads,
        "update_rule": update_rule,
        "chunk_size": 64,
    }
    if scale is not None:
        attrs["scale"] = scale
    node = helper.make_node(
        "LinearAttention",
        inputs=node_inputs,
        outputs=[output.name for output in outputs],
        domain="com.microsoft",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "linear_attention_graph",
        inputs_info,
        outputs,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_linear_attention_linear_testbench_compare() -> None:
    model = _make_linear_attention_model(scale=None)
    _run_testbench_compare(model)


def test_linear_attention_linear_gqa_with_past_testbench_compare() -> None:
    model = _make_linear_attention_model(
        q_heads=4,
        kv_heads=2,
        qk_head_size=2,
        v_head_size=2,
        use_past=True,
    )
    _run_testbench_compare(model)


def test_linear_attention_linear_inverse_gqa_testbench_compare() -> None:
    model = _make_linear_attention_model(
        q_heads=2,
        kv_heads=4,
        n_k_heads=4,
        qk_head_size=4,
        v_head_size=4,
    )
    _run_testbench_compare(model)


def test_linear_attention_gated_scalar_decay_testbench_compare() -> None:
    model = _make_linear_attention_model(
        update_rule="gated",
        use_past=True,
        decay_last_dim=1,
    )
    _run_testbench_compare(model)


def test_linear_attention_delta_scalar_beta_testbench_compare() -> None:
    model = _make_linear_attention_model(
        update_rule="delta",
        beta_last_dim=1,
    )
    _run_testbench_compare(model)


def test_linear_attention_gated_delta_head_decay_testbench_compare() -> None:
    model = _make_linear_attention_model(
        batch=2,
        q_heads=4,
        kv_heads=2,
        qk_head_size=2,
        v_head_size=3,
        update_rule="gated_delta",
        use_past=True,
        decay_last_dim=2,
        beta_last_dim=2,
    )
    _run_testbench_compare(model)


def test_linear_attention_kgqa_testbench_compare() -> None:
    model = _make_linear_attention_model(
        q_heads=4,
        kv_heads=4,
        n_k_heads=2,
        qk_head_size=4,
        v_head_size=4,
        update_rule="gated_delta",
        use_past=True,
        decay_last_dim=4,
        beta_last_dim=4,
    )
    _run_testbench_compare(model)


def _make_multihead_attention_model(
    *,
    batch: int = 1,
    q_seq: int = 2,
    kv_seq: int = 3,
    num_heads: int = 2,
    qk_head_size: int = 4,
    v_head_size: int = 4,
    has_bias: bool = True,
    has_key_padding_mask: bool = False,
    past_seq: int = 0,
    has_present: bool = False,
    unidirectional: int = 0,
) -> onnx.ModelProto:
    """Build a com.microsoft::MultiHeadAttention model with separate Q/K/V inputs."""
    q_hidden = num_heads * qk_head_size
    k_hidden = num_heads * qk_head_size
    v_hidden = num_heads * v_head_size
    total_seq = kv_seq + past_seq

    inputs_info = [
        helper.make_tensor_value_info(
            "query", TensorProto.FLOAT, [batch, q_seq, q_hidden]
        ),
        helper.make_tensor_value_info(
            "key", TensorProto.FLOAT, [batch, kv_seq, k_hidden]
        ),
        helper.make_tensor_value_info(
            "value", TensorProto.FLOAT, [batch, kv_seq, v_hidden]
        ),
    ]
    node_inputs = ["query", "key", "value"]
    if has_bias:
        inputs_info.append(
            helper.make_tensor_value_info(
                "bias", TensorProto.FLOAT, [q_hidden + k_hidden + v_hidden]
            )
        )
        node_inputs.append("bias")
    else:
        node_inputs.append("")
    if has_key_padding_mask:
        inputs_info.append(
            helper.make_tensor_value_info(
                "key_padding_mask", TensorProto.INT32, [batch, kv_seq]
            )
        )
        node_inputs.extend(["key_padding_mask"])
    else:
        node_inputs.append("")
    node_inputs.append("")  # attention_bias
    if past_seq > 0:
        inputs_info.append(
            helper.make_tensor_value_info(
                "past_key",
                TensorProto.FLOAT,
                [batch, num_heads, past_seq, qk_head_size],
            )
        )
        inputs_info.append(
            helper.make_tensor_value_info(
                "past_value",
                TensorProto.FLOAT,
                [batch, num_heads, past_seq, v_head_size],
            )
        )
        node_inputs.extend(["past_key", "past_value"])
    else:
        node_inputs.extend(["", ""])

    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [batch, q_seq, v_hidden]
    )
    node_outputs = ["output"]
    outputs = [output]
    if has_present:
        present_key = helper.make_tensor_value_info(
            "present_key",
            TensorProto.FLOAT,
            [batch, num_heads, total_seq, qk_head_size],
        )
        present_value = helper.make_tensor_value_info(
            "present_value",
            TensorProto.FLOAT,
            [batch, num_heads, total_seq, v_head_size],
        )
        node_outputs.extend(["present_key", "present_value"])
        outputs.extend([present_key, present_value])

    attrs: dict[str, Any] = {"num_heads": num_heads}
    if unidirectional:
        attrs["unidirectional"] = unidirectional
    node = helper.make_node(
        "MultiHeadAttention",
        inputs=node_inputs,
        outputs=node_outputs,
        domain="com.microsoft",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "multihead_attention_graph",
        inputs_info,
        outputs,
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def _make_group_query_attention_model(
    *,
    batch: int = 1,
    num_heads: int = 2,
    kv_num_heads: int = 1,
    qk_head_size: int = 8,
    v_head_size: int = 8,
    max_seq_len: int = 4,
    seqlens_shape: tuple[int, ...] = (1,),
    with_past: bool = True,
    q_seq: int = 1,
    kv_seq: int = 1,
    seqlens_value: np.ndarray | None = None,
) -> onnx.ModelProto:
    q_hidden = num_heads * qk_head_size
    k_hidden = kv_num_heads * qk_head_size
    v_hidden = kv_num_heads * v_head_size

    inputs_info = [
        helper.make_tensor_value_info(
            "query", TensorProto.FLOAT, [batch, q_seq, q_hidden]
        ),
        helper.make_tensor_value_info(
            "key", TensorProto.FLOAT, [batch, kv_seq, k_hidden]
        ),
        helper.make_tensor_value_info(
            "value", TensorProto.FLOAT, [batch, kv_seq, v_hidden]
        ),
    ]
    node_inputs = ["query", "key", "value"]

    if with_past:
        inputs_info.append(
            helper.make_tensor_value_info(
                "past_key",
                TensorProto.FLOAT,
                [batch, kv_num_heads, max_seq_len, qk_head_size],
            )
        )
        inputs_info.append(
            helper.make_tensor_value_info(
                "past_value",
                TensorProto.FLOAT,
                [batch, kv_num_heads, max_seq_len, v_head_size],
            )
        )
        node_inputs.extend(["past_key", "past_value"])
    else:
        node_inputs.extend(["", ""])

    if seqlens_value is None:
        seqlens_value = np.zeros(seqlens_shape, dtype=np.int32)
    else:
        seqlens_value = seqlens_value.astype(np.int32)
    total_seq_value = np.array([max_seq_len], dtype=np.int32)
    seqlens_tensor = numpy_helper.from_array(seqlens_value, name="seqlens_k")
    total_seq_tensor = numpy_helper.from_array(
        total_seq_value, name="total_sequence_length"
    )
    node_inputs.extend(["seqlens_k", "total_sequence_length", "", "", "", "", ""])

    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [batch, q_seq, q_hidden]
    )
    present_key = helper.make_tensor_value_info(
        "present_key",
        TensorProto.FLOAT,
        [batch, kv_num_heads, max_seq_len, qk_head_size],
    )
    present_value = helper.make_tensor_value_info(
        "present_value",
        TensorProto.FLOAT,
        [batch, kv_num_heads, max_seq_len, v_head_size],
    )

    node = helper.make_node(
        "GroupQueryAttention",
        inputs=node_inputs,
        outputs=["output", "present_key", "present_value"],
        domain="com.microsoft",
        num_heads=num_heads,
        kv_num_heads=kv_num_heads,
        local_window_size=-1,
        qk_output=0,
        smooth_softmax=-1,
        k_quant_type="NONE",
        v_quant_type="NONE",
    )
    graph = helper.make_graph(
        [node],
        "group_query_attention_graph",
        inputs_info,
        [output, present_key, present_value],
        initializer=[seqlens_tensor, total_seq_tensor],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_multihead_attention_basic_testbench_compare() -> None:
    model = _make_multihead_attention_model()
    _run_testbench_compare(model)


def test_multihead_attention_no_bias_testbench_compare() -> None:
    model = _make_multihead_attention_model(has_bias=False)
    _run_testbench_compare(model)


def test_multihead_attention_cross_attention_testbench_compare() -> None:
    model = _make_multihead_attention_model(q_seq=2, kv_seq=5)
    _run_testbench_compare(model)


def test_multihead_attention_diff_head_sizes_testbench_compare() -> None:
    model = _make_multihead_attention_model(qk_head_size=4, v_head_size=2)
    _run_testbench_compare(model)


def test_multihead_attention_unidirectional_testbench_compare() -> None:
    model = _make_multihead_attention_model(unidirectional=1)
    _run_testbench_compare(model)


def test_multihead_attention_with_present_testbench_compare() -> None:
    model = _make_multihead_attention_model(has_present=True)
    _run_testbench_compare(model)


def test_multihead_attention_with_past_and_present_testbench_compare() -> None:
    model = _make_multihead_attention_model(past_seq=2, has_present=True)
    _run_testbench_compare(model)


def test_group_query_attention_with_past_testbench_compare() -> None:
    model = _make_group_query_attention_model(with_past=True)
    _run_testbench_compare(model)


def test_group_query_attention_legacy_2d_seqlens_testbench_compare() -> None:
    model = _make_group_query_attention_model(
        batch=2,
        num_heads=2,
        kv_num_heads=1,
        qk_head_size=8,
        v_head_size=8,
        max_seq_len=1,
        seqlens_shape=(1, 2),
        with_past=False,
    )
    _run_testbench_compare(model)


def _run_gqa_testbench_compare(model: onnx.ModelProto) -> None:
    """Compare the compiled C testbench against onnxruntime for a GQA model.

    Unlike ``_run_testbench_compare`` this preserves static zero-sized input
    dimensions (the empty key/value tensors of the shared-KV case) instead of
    substituting 1, so onnxruntime receives the exact declared shapes.
    """
    initializer_names = {init.name for init in model.graph.initializer}
    rng = np.random.default_rng(0)
    inputs: dict[str, np.ndarray] = {}
    for value_info in model.graph.input:
        if value_info.name in initializer_names:
            continue
        dtype = _tensorproto_to_dtype(value_info.type.tensor_type.elem_type)
        shape = [dim.dim_value for dim in value_info.type.tensor_type.shape.dim]
        inputs[value_info.name] = _make_random_array(rng, shape=shape, dtype=dtype)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_outputs = run_ort(session, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    outputs_payload = payload.get("outputs", {})
    for output_info, ort_output in zip(model.graph.output, ort_outputs):
        output_payload = outputs_payload.get(output_info.name)
        if output_payload is None:
            raise AssertionError(f"Missing output {output_info.name} in testbench data")
        output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
        output_data = output_data.reshape(ort_output.shape)
        np.testing.assert_allclose(output_data, ort_output, rtol=1e-4, atol=1e-5)


def test_group_query_attention_empty_kv_shared_past_testbench_compare() -> None:
    model = _make_group_query_attention_model(
        kv_seq=0,
        with_past=True,
        max_seq_len=4,
        seqlens_value=np.array([2], dtype=np.int32),
    )
    _run_gqa_testbench_compare(model)


def test_group_query_attention_empty_kv_batched_testbench_compare() -> None:
    model = _make_group_query_attention_model(
        batch=2,
        kv_seq=0,
        with_past=True,
        max_seq_len=4,
        seqlens_shape=(2,),
        seqlens_value=np.array([1, 3], dtype=np.int32),
    )
    _run_gqa_testbench_compare(model)


def test_group_query_attention_empty_kv_gqa_ratio_testbench_compare() -> None:
    model = _make_group_query_attention_model(
        num_heads=8,
        kv_num_heads=1,
        kv_seq=0,
        with_past=True,
        max_seq_len=4,
        seqlens_value=np.array([2], dtype=np.int32),
    )
    _run_gqa_testbench_compare(model)


def test_group_query_attention_empty_kv_large_head_testbench_compare() -> None:
    model = _make_group_query_attention_model(
        qk_head_size=64,
        v_head_size=64,
        kv_seq=0,
        with_past=True,
        max_seq_len=4,
        seqlens_value=np.array([2], dtype=np.int32),
    )
    _run_gqa_testbench_compare(model)


def test_group_query_attention_empty_kv_prompt_causal_testbench_compare() -> None:
    # q_seq > 1 attending only into the past cache exercises the causal mask.
    model = _make_group_query_attention_model(
        q_seq=8,
        kv_seq=0,
        with_past=True,
        max_seq_len=8,
        seqlens_value=np.array([7], dtype=np.int32),
    )
    _run_gqa_testbench_compare(model)


def _make_gqa_separate_buffers_model(
    *,
    batch: int,
    seq: int,
    past: int,
    present: int,
    attrs: dict[str, Any] | None = None,
) -> onnx.ModelProto:
    """GQA whose present is past followed by the new tokens (static lengths)."""

    heads, kv_heads, head = 4, 2, 8
    node = helper.make_node(
        "GroupQueryAttention",
        ["query", "key", "value", "past_key", "past_value", "seqlens_k", "total"],
        ["output", "present_key", "present_value"],
        domain="com.microsoft",
        num_heads=heads,
        kv_num_heads=kv_heads,
        **(attrs or {}),
    )

    def tensor(name: str, dtype: int, shape: list[int]) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, dtype, shape)

    graph = helper.make_graph(
        [node],
        "gqa_separate_buffers",
        [
            tensor("query", TensorProto.FLOAT, [batch, seq, heads * head]),
            tensor("key", TensorProto.FLOAT, [batch, seq, kv_heads * head]),
            tensor("value", TensorProto.FLOAT, [batch, seq, kv_heads * head]),
            tensor("past_key", TensorProto.FLOAT, [batch, kv_heads, past, head]),
            tensor("past_value", TensorProto.FLOAT, [batch, kv_heads, past, head]),
            tensor("seqlens_k", TensorProto.INT32, [batch]),
            tensor("total", TensorProto.INT32, []),
        ],
        [
            tensor("output", TensorProto.FLOAT, [batch, seq, heads * head]),
            tensor("present_key", TensorProto.FLOAT, [batch, kv_heads, present, head]),
            tensor(
                "present_value", TensorProto.FLOAT, [batch, kv_heads, present, head]
            ),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


@pytest.mark.parametrize(
    ("batch", "seq", "past", "seqlens"),
    [(1, 1, 4, [4]), (2, 1, 4, [4, 2]), (1, 2, 3, [4]), (1, 3, 0, [2])],
    ids=["decode", "padded_batch", "chunk", "prompt"],
)
def test_group_query_attention_separate_buffers_match_onnxruntime(
    batch: int, seq: int, past: int, seqlens: list[int]
) -> None:
    present = past + seq
    model = _make_gqa_separate_buffers_model(
        batch=batch, seq=seq, past=past, present=present
    )
    rng = np.random.default_rng(0)
    inputs = {
        "query": rng.standard_normal((batch, seq, 32)).astype(np.float32),
        "key": rng.standard_normal((batch, seq, 16)).astype(np.float32),
        "value": rng.standard_normal((batch, seq, 16)).astype(np.float32),
        "past_key": rng.standard_normal((batch, 2, past, 8)).astype(np.float32),
        "past_value": rng.standard_normal((batch, 2, past, 8)).astype(np.float32),
        "seqlens_k": np.array(seqlens, dtype=np.int32),
        "total": np.array(present, dtype=np.int32),
    }
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    expected = dict(
        zip(["output", "present_key", "present_value"], run_ort(session, inputs))
    )
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    for name, reference in expected.items():
        actual = decode_testbench_array(
            payload["outputs"][name]["data"], np.float32
        ).reshape(reference.shape)
        np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-6)


def test_group_query_attention_rejects_mismatched_cache_axes() -> None:
    # Unnamed input dims get distinct names (past_key_dim_2, past_value_dim_2),
    # so key and value could differ in length at runtime.
    model = _make_gqa_separate_buffers_model(batch=1, seq=1, past=4, present=5)
    for value_info in model.graph.input:
        if value_info.name in {"past_key", "past_value"}:
            value_info.type.tensor_type.shape.dim[2].Clear()
    with pytest.raises(ShapeInferenceError, match="same sequence axis"):
        Compiler().compile(model)


def _run_ort_compare_or_skip(
    model: onnx.ModelProto, *, skip_substrings: tuple[str, ...]
) -> None:
    try:
        _run_ort_compare(model)
    except Exception as exc:  # noqa: BLE001 - keep test behavior aligned with CLI skip
        if any(substr in str(exc) for substr in skip_substrings):
            pytest.skip(
                "onnxruntime does not implement this operator in the test environment."
            )
        raise


def _compile_and_run_testbench(
    model: onnx.ModelProto, *, testbench_inputs: dict[str, np.ndarray]
) -> dict[str, Any]:
    compiler_cmd = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler_cmd is None:
        pytest.skip("C compiler not available (set CC or install gcc/clang)")
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        c_path = temp_path / "model.c"
        exe_path = temp_path / "model"
        options = CompilerOptions(
            emit_testbench=True,
        )
        compiler = Compiler(options)
        generated = compiler.compile(model)
        c_path.write_text(generated, encoding="utf-8")
        subprocess.run(
            [compiler_cmd, "-std=c99", "-O2", str(c_path), "-o", str(exe_path), "-lm"],
            check=True,
            capture_output=True,
            text=True,
        )
        input_path = temp_path / "inputs.bin"
        initializer_names = {init.name for init in model.graph.initializer}
        with input_path.open("wb") as handle:
            for value_info in model.graph.input:
                if value_info.name in initializer_names:
                    continue
                array = testbench_inputs.get(value_info.name)
                if array is None:
                    raise AssertionError(f"Missing testbench input {value_info.name}")
                handle.write(np.ascontiguousarray(array).tobytes(order="C"))
        result = subprocess.run(
            [str(exe_path), str(input_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    return json.loads(result.stdout)


def _encode_string_testbench_input(array: np.ndarray) -> np.ndarray:
    encoded = np.zeros(array.shape, dtype="S256")
    flat_encoded = encoded.reshape(-1)
    flat_values = array.reshape(-1)
    for index, value in enumerate(flat_values):
        if isinstance(value, bytes):
            chunk = value[:255]
        else:
            chunk = str(value).encode("utf-8")[:255]
        flat_encoded[index] = chunk
    return encoded


def _run_testbench_compare(
    model: onnx.ModelProto, *, rtol: float = 1e-4, atol: float = 1e-5
) -> None:
    initializer_names = {init.name for init in model.graph.initializer}
    rng = np.random.default_rng(0)
    inputs: dict[str, np.ndarray] = {}
    for value_info in model.graph.input:
        if value_info.name in initializer_names:
            continue
        elem_type = value_info.type.tensor_type.elem_type
        dtype = _tensorproto_to_dtype(elem_type)
        shape = _value_info_shape(value_info)
        inputs[value_info.name] = _make_random_array(rng, shape=shape, dtype=dtype)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_outputs = run_ort(session, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    outputs_payload = payload.get("outputs", {})
    for output_info, ort_output in zip(model.graph.output, ort_outputs):
        output_payload = outputs_payload.get(output_info.name)
        if output_payload is None:
            raise AssertionError(f"Missing output {output_info.name} in testbench data")
        output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
        output_data = output_data.reshape(ort_output.shape)
        if np.issubdtype(ort_output.dtype, np.floating):
            np.testing.assert_allclose(
                output_data,
                ort_output,
                rtol=rtol,
                atol=atol,
            )
        else:
            np.testing.assert_array_equal(output_data, ort_output)


def _run_reference_testbench_compare(model: onnx.ModelProto) -> None:
    """Compare compiled C testbench output against the ONNX reference evaluator.

    Use this for operators not supported by onnxruntime.
    """
    initializer_names = {init.name for init in model.graph.initializer}
    rng = np.random.default_rng(0)
    inputs: dict[str, np.ndarray] = {}
    for value_info in model.graph.input:
        if value_info.name in initializer_names:
            continue
        elem_type = value_info.type.tensor_type.elem_type
        dtype = _tensorproto_to_dtype(elem_type)
        shape = _value_info_shape(value_info)
        inputs[value_info.name] = _make_random_array(rng, shape=shape, dtype=dtype)
    reference_outputs = _run_reference(model, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    outputs_payload = payload.get("outputs", {})
    for output_info in model.graph.output:
        output_name = output_info.name
        ref_output = reference_outputs[output_name]
        output_payload = outputs_payload.get(output_name)
        if output_payload is None:
            raise AssertionError(f"Missing output {output_name} in testbench data")
        output_data = decode_testbench_array(output_payload["data"], ref_output.dtype)
        output_data = output_data.reshape(ref_output.shape)
        if np.issubdtype(ref_output.dtype, np.floating):
            np.testing.assert_allclose(
                output_data,
                ref_output,
                rtol=1e-4,
                atol=1e-5,
            )
        else:
            np.testing.assert_array_equal(output_data, ref_output)
    model = _make_string_normalizer_model(
        input_shape=[4],
        output_shape=[3],
        case_change_action="LOWER",
        is_case_sensitive=0,
        stopwords=["monday"],
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("StringNormalizer")
    op = lowering(graph, graph.nodes[0])
    assert op.case_change_action == "LOWER"
    assert op.is_case_sensitive is False
    assert op.stopwords == ("monday",)


def _load_test_data_tensor(path: Path) -> np.ndarray:
    tensor = onnx.TensorProto()
    tensor.ParseFromString(path.read_bytes())
    return numpy_helper.to_array(tensor)


def test_string_normalizer_codegen_emits_transform_logic() -> None:
    model = _make_string_normalizer_model(
        input_shape=[4],
        output_shape=[3],
        case_change_action="UPPER",
        is_case_sensitive=1,
        stopwords=["monday"],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "toupper" in generated
    assert "strcmp" in generated
    assert "monday" in generated


def test_string_concat_lowering() -> None:
    model = _make_string_concat_model(
        input0_shape=[3],
        input1_shape=[3],
        output_shape=[3],
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("StringConcat")
    op = lowering(graph, graph.nodes[0])
    assert op.input0 == "in0"
    assert op.input1 == "in1"
    assert op.output == "out"


def test_string_concat_codegen_emits_strncpy_strncat() -> None:
    model = _make_string_concat_model(
        input0_shape=[3],
        input1_shape=[3],
        output_shape=[3],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "strncpy" in generated
    assert "strncat" in generated


def test_string_concat_codegen_broadcasting() -> None:
    model = _make_string_concat_model(
        input0_shape=[3],
        input1_shape=[1],
        output_shape=[3],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "input1[0]" in generated


def _make_string_split_model(
    *,
    input_shape: list[int],
    output_y_shape: list[int],
    output_z_shape: list[int],
    delimiter: str | None = None,
    maxsplit: int | None = None,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.STRING, input_shape)
    output_y_info = helper.make_tensor_value_info(
        "out_y", TensorProto.STRING, output_y_shape
    )
    output_z_info = helper.make_tensor_value_info(
        "out_z", TensorProto.INT64, output_z_shape
    )
    attrs: dict[str, Any] = {}
    if delimiter is not None:
        attrs["delimiter"] = delimiter
    if maxsplit is not None:
        attrs["maxsplit"] = maxsplit
    node = helper.make_node(
        "StringSplit",
        inputs=["in0"],
        outputs=["out_y", "out_z"],
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "string_split_graph",
        [input_info],
        [output_y_info, output_z_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 20)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def test_string_split_lowering_with_delimiter() -> None:
    model = _make_string_split_model(
        input_shape=[2],
        output_y_shape=[2, 2],
        output_z_shape=[2],
        delimiter=".",
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("StringSplit")
    op = lowering(graph, graph.nodes[0])
    assert op.delimiter == "."
    assert op.maxsplit == -1


def test_string_split_lowering_with_maxsplit() -> None:
    model = _make_string_split_model(
        input_shape=[2],
        output_y_shape=[2, 3],
        output_z_shape=[2],
        maxsplit=2,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("StringSplit")
    op = lowering(graph, graph.nodes[0])
    assert op.delimiter == ""
    assert op.maxsplit == 2


def test_string_split_codegen_emits_split_logic() -> None:
    model = _make_string_split_model(
        input_shape=[2],
        output_y_shape=[2, 2],
        output_z_shape=[2],
        delimiter=".",
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "strstr" in generated
    assert '"."' in generated


def test_string_split_codegen_emits_whitespace_logic() -> None:
    model = _make_string_split_model(
        input_shape=[2],
        output_y_shape=[2, 3],
        output_z_shape=[2],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "strstr" not in generated


def test_regex_full_match_lowering() -> None:
    model = _make_regex_full_match_model(
        input_shape=[3],
        pattern=r"(\W|^)[\w.\-]{0,25}@(yahoo|gmail)\.com(\W|$)",
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("RegexFullMatch")
    op = lowering(graph, graph.nodes[0])
    assert op.input0 == "in0"
    assert op.output == "out"
    assert op.pattern == r"(\W|^)[\w.\-]{0,25}@(yahoo|gmail)\.com(\W|$)"


def test_regex_full_match_codegen_embeds_generated_matcher() -> None:
    model = _make_regex_full_match_model(
        input_shape=[3],
        pattern=r"www\.[\w.-]+\.\bcom\b",
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "regex_full_match" in generated
    assert "_regex_match" in generated
    assert "Unsupported anchor" not in generated


def test_regex_full_match_matches_onnxruntime() -> None:
    model = _make_regex_full_match_model(
        input_shape=[3],
        pattern=r"www\.[\w.-]+\.\bcom\b",
    )
    ort_inputs = np.array(
        ["www.google.com", "www.facebook.com", "www.bbc.co.uk"],
        dtype=object,
    )
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_output = run_ort(session, {"in0": ort_inputs})[0]
    payload = _compile_and_run_testbench(
        model,
        testbench_inputs={"in0": _encode_string_testbench_input(ort_inputs)},
    )
    output_payload = payload.get("outputs", {}).get("out")
    if output_payload is None:
        raise AssertionError("Missing output out in testbench data")
    output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
    output_data = output_data.reshape(ort_output.shape)
    np.testing.assert_array_equal(output_data, ort_output)


_TOKENIZER_SEPARATOR_CASES = {
    # Separators that match the empty string skip a character per match, so
    # every token is shorter than mincharnum and the rows end up empty.
    "empty_match": (["a*"], ["bbb"], 0),
    "empty_match_multibyte": ([" ", "x*"], ["äö ü", "x"], 0),
    "non_empty_regex": (["b+"], ["abba cbd", "b"], 3),
}


@pytest.mark.parametrize("case", sorted(_TOKENIZER_SEPARATOR_CASES))
def test_tokenizer_separators_match_onnxruntime(case: str) -> None:
    separators, values, max_tokens = _TOKENIZER_SEPARATOR_CASES[case]
    node = helper.make_node(
        "Tokenizer",
        ["in0"],
        ["out"],
        domain="com.microsoft",
        mark=0,
        mincharnum=1,
        pad_value="#",
        separators=separators,
    )
    graph = helper.make_graph(
        [node],
        "tokenizer_graph",
        [helper.make_tensor_value_info("in0", TensorProto.STRING, [len(values)])],
        [
            helper.make_tensor_value_info(
                "out", TensorProto.STRING, [len(values), max_tokens]
            )
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    ort_inputs = np.array(values, dtype=object)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_output = run_ort(session, {"in0": ort_inputs})[0]
    assert ort_output.shape == (len(values), max_tokens)
    payload = _compile_and_run_testbench(
        model,
        testbench_inputs={"in0": _encode_string_testbench_input(ort_inputs)},
    )
    output_payload = payload.get("outputs", {}).get("out")
    assert output_payload is not None, "Missing output 'out'"
    output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
    output_data = output_data.reshape(ort_output.shape)
    np.testing.assert_array_equal(output_data, ort_output)


def _make_relu_nan_model(case: str) -> onnx.ModelProto:
    elem_type = TensorProto.DOUBLE if case == "relu_f64" else TensorProto.FLOAT
    if case == "fused_conv_relu":
        # A 1x1 identity convolution, so the activation sees the input values.
        node = helper.make_node(
            "FusedConv", ["x", "w"], ["y"], domain="com.microsoft", activation="Relu"
        )
        initializers = [
            numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "w")
        ]
        shape = [1, 1, 2, 3]
    else:
        node = helper.make_node("Relu", ["x"], ["y"])
        initializers = []
        shape = [2, 3]
    graph = helper.make_graph(
        [node],
        "relu_nan",
        [helper.make_tensor_value_info("x", elem_type, shape)],
        [helper.make_tensor_value_info("y", elem_type, shape)],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


@pytest.mark.parametrize("case", ["relu_f32", "relu_f64", "fused_conv_relu"])
def test_relu_propagates_nan_like_onnxruntime(case: str) -> None:
    model = _make_relu_nan_model(case)
    np_dtype = np.float64 if case == "relu_f64" else np.float32
    shape = [dim.dim_value for dim in model.graph.input[0].type.tensor_type.shape.dim]
    values = np.array([np.nan, -np.nan, -0.0, -1.5, 0.0, 2.5], dtype=np_dtype)
    input_x = values.reshape(shape)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (ort_output,) = run_ort(session, {"x": input_x})
    assert np.isnan(ort_output.reshape(-1)[:2]).all()
    payload = _compile_and_run_testbench(model, testbench_inputs={"x": input_x})
    output_payload = payload.get("outputs", {}).get("y")
    assert output_payload is not None, "Missing output 'y'"
    output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
    np.testing.assert_array_equal(output_data.reshape(ort_output.shape), ort_output)


def _make_murmur_hash3_model(
    *,
    input_shape: list[int],
    input_elem_type: int,
    output_elem_type: int,
    seed: int = 0,
    positive: int = 0,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", input_elem_type, input_shape)
    output_info = helper.make_tensor_value_info("out", output_elem_type, input_shape)
    node = helper.make_node(
        "MurmurHash3",
        inputs=["in0"],
        outputs=["out"],
        domain="com.microsoft",
        seed=seed,
        positive=positive,
    )
    graph = helper.make_graph(
        [node],
        "murmur_hash3_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_murmur_hash3_lowering_int32() -> None:
    model = _make_murmur_hash3_model(
        input_shape=[2],
        input_elem_type=TensorProto.INT32,
        output_elem_type=TensorProto.INT32,
        seed=0,
        positive=0,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("MurmurHash3", "com.microsoft")
    from shared.scalar_types import ScalarType

    op = lowering(graph, graph.nodes[0])
    assert op.input0 == "in0"
    assert op.output == "out"
    assert op.seed == 0
    assert op.input_dtype == ScalarType.I32
    assert op.output_dtype == ScalarType.I32


def test_murmur_hash3_lowering_rejects_unsupported_dtype() -> None:
    model = _make_murmur_hash3_model(
        input_shape=[1],
        input_elem_type=TensorProto.INT16,
        output_elem_type=TensorProto.INT32,
        seed=0,
        positive=0,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("MurmurHash3", "com.microsoft")
    with pytest.raises(UnsupportedOpError):
        lowering(graph, graph.nodes[0])


def test_murmur_hash3_codegen_emits_hash_function() -> None:
    model = _make_murmur_hash3_model(
        input_shape=[4],
        input_elem_type=TensorProto.INT32,
        output_elem_type=TensorProto.INT32,
        seed=0,
        positive=0,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "0xcc9e2d51" in generated
    assert "0x1b873593" in generated


def test_murmur_hash3_int32_matches_onnxruntime() -> None:
    model = _make_murmur_hash3_model(
        input_shape=[3],
        input_elem_type=TensorProto.INT32,
        output_elem_type=TensorProto.UINT32,
        seed=0,
        positive=1,
    )
    inputs = {"in0": np.array([3, 4, 5], dtype=np.int32)}
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_output = run_ort(session, inputs)[0]
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    output_payload = payload.get("outputs", {}).get("out")
    assert output_payload is not None, "Missing output 'out'"
    output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
    output_data = output_data.reshape(ort_output.shape)
    np.testing.assert_array_equal(output_data, ort_output)


def test_murmur_hash3_string_matches_onnxruntime() -> None:
    model = _make_murmur_hash3_model(
        input_shape=[2],
        input_elem_type=TensorProto.STRING,
        output_elem_type=TensorProto.UINT32,
        seed=0,
        positive=1,
    )
    ort_inputs = np.array(["foo", "bar"], dtype=object)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_output = run_ort(session, {"in0": ort_inputs})[0]
    payload = _compile_and_run_testbench(
        model,
        testbench_inputs={"in0": _encode_string_testbench_input(ort_inputs)},
    )
    output_payload = payload.get("outputs", {}).get("out")
    assert output_payload is not None, "Missing output 'out'"
    output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
    output_data = output_data.reshape(ort_output.shape)
    np.testing.assert_array_equal(output_data, ort_output)


def test_murmur_hash3_nonzero_seed_matches_onnxruntime() -> None:
    model = _make_murmur_hash3_model(
        input_shape=[2],
        input_elem_type=TensorProto.INT32,
        output_elem_type=TensorProto.INT32,
        seed=42,
        positive=0,
    )
    inputs = {"in0": np.array([3, 4], dtype=np.int32)}
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_output = run_ort(session, inputs)[0]
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    output_payload = payload.get("outputs", {}).get("out")
    assert output_payload is not None, "Missing output 'out'"
    output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
    output_data = output_data.reshape(ort_output.shape)
    np.testing.assert_array_equal(output_data, ort_output)


def test_tfidf_vectorizer_testbench_match() -> None:
    model = _make_tfidf_vectorizer_model(
        input_shape=[4],
        output_shape=[3],
        mode="TF",
        min_gram_length=1,
        max_gram_length=1,
        max_skip_count=0,
        ngram_counts=[0],
        ngram_indexes=[0, 1, 2],
        pool_int64s=[1, 2, 3],
    )
    inputs = {"in0": np.array([1, 2, 1, 4], dtype=np.int32)}
    reference_outputs = _run_reference(model, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    output_payload = payload.get("outputs", {}).get("out")
    if output_payload is None:
        raise AssertionError("Missing output out in testbench data")
    output_data = decode_testbench_array(
        output_payload["data"], reference_outputs["out"].dtype
    )
    output_data = output_data.reshape(reference_outputs["out"].shape)
    np.testing.assert_allclose(
        output_data, reference_outputs["out"], rtol=1e-5, atol=1e-6
    )


OPERATOR_CASES = [
    {
        "name": "AndBool",
        "op_type": "And",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.BOOL,
        "attrs": {},
    },
    {
        "name": "NotBool",
        "op_type": "Not",
        "input_shapes": [[2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.BOOL,
        "attrs": {},
    },
    {
        "name": "BitwiseNotInt32",
        "op_type": "BitwiseNot",
        "input_shapes": [[2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.INT32,
        "attrs": {},
        "opset": 18,
    },
    {
        "name": "BitwiseNotUint16",
        "op_type": "BitwiseNot",
        "input_shapes": [[2, 3, 4]],
        "output_shape": [2, 3, 4],
        "dtype": TensorProto.UINT16,
        "attrs": {},
        "opset": 18,
    },
    {
        "name": "FlattenAxis1",
        "op_type": "Flatten",
        "input_shapes": [[2, 3, 4]],
        "output_shape": [2, 12],
        "dtype": TensorProto.FLOAT,
        "attrs": {"axis": 1},
    },
    {
        "name": "AddInt64",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.INT64,
        "attrs": {},
    },
    {
        "name": "AddInt32",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.INT32,
        "attrs": {},
    },
    {
        "name": "AddInt16",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.INT16,
        "attrs": {},
        "opset": 14,
    },
    {
        "name": "AddInt8",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.INT8,
        "attrs": {},
        "opset": 14,
    },
    {
        "name": "AddUint64",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.UINT64,
        "attrs": {},
        "opset": 14,
    },
    {
        "name": "AddUint32",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.UINT32,
        "attrs": {},
        "opset": 14,
    },
    {
        "name": "AddUint16",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.UINT16,
        "attrs": {},
        "opset": 14,
    },
    {
        "name": "AddUint8",
        "op_type": "Add",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.UINT8,
        "attrs": {},
        "opset": 14,
    },
    {
        "name": "Pow",
        "op_type": "Pow",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "Mod",
        "op_type": "Mod",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {"fmod": 1},
        "opset": 13,
    },
    {
        "name": "Min",
        "op_type": "Min",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "Max",
        "op_type": "Max",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "Mean",
        "op_type": "Mean",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "Sum",
        "op_type": "Sum",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "PRelu",
        "op_type": "PRelu",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "MatMul",
        "op_type": "MatMul",
        "input_shapes": [[2, 3], [3, 4]],
        "output_shape": [2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
    },
    {
        "name": "MatMulVectorVector",
        "op_type": "MatMul",
        "input_shapes": [[3], [3]],
        "output_shape": [],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
    },
    {
        "name": "MatMulVectorMatrix",
        "op_type": "MatMul",
        "input_shapes": [[3], [3, 4]],
        "output_shape": [4],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
    },
    {
        "name": "MatMulMatrixVector",
        "op_type": "MatMul",
        "input_shapes": [[2, 3], [3]],
        "output_shape": [2],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
    },
    {
        "name": "MatMulBatch",
        "op_type": "MatMul",
        "input_shapes": [[2, 3, 4], [2, 4, 5]],
        "output_shape": [2, 3, 5],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
    },
    {
        "name": "MatMulBroadcastBatch",
        "op_type": "MatMul",
        "input_shapes": [[1, 3, 4], [2, 4, 5]],
        "output_shape": [2, 3, 5],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
    },
    {
        "name": "EinsumReduceAll",
        "op_type": "Einsum",
        "input_shapes": [[]],
        "output_shape": [],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "->"},
    },
    {
        "name": "EinsumSumJ",
        "op_type": "Einsum",
        "input_shapes": [[3, 4]],
        "output_shape": [3],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "ij->i"},
    },
    {
        "name": "EinsumTranspose",
        "op_type": "Einsum",
        "input_shapes": [[3, 4]],
        "output_shape": [4, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "ij->ji"},
    },
    {
        "name": "EinsumDot",
        "op_type": "Einsum",
        "input_shapes": [[5], [5]],
        "output_shape": [],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "i,i"},
    },
    {
        "name": "EinsumBatchMatMul",
        "op_type": "Einsum",
        "input_shapes": [[2, 3, 4], [2, 4, 5]],
        "output_shape": [2, 3, 5],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "bij,bjk->bik"},
    },
    {
        "name": "EinsumBatchDiagonal",
        "op_type": "Einsum",
        "input_shapes": [[3, 5, 5]],
        "output_shape": [3, 5],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "...ii->...i"},
    },
    {
        "name": "EinsumSsmReadout",
        "op_type": "Einsum",
        "input_shapes": [[1, 4, 3, 5], [1, 4, 5]],
        "output_shape": [1, 4, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "bnhs,bns->bnh"},
    },
    {
        "name": "EinsumImplicitMatMul",
        "op_type": "Einsum",
        "input_shapes": [[2, 3], [3, 4]],
        "output_shape": [2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "ij,jk"},
    },
    {
        "name": "EinsumEllipsisBroadcast",
        "op_type": "Einsum",
        "input_shapes": [[2, 1, 3, 4], [1, 3, 4, 5]],
        "output_shape": [2, 3, 3, 5],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "...ij,...jk->...ik"},
    },
    {
        "name": "EinsumTrace",
        "op_type": "Einsum",
        "input_shapes": [[4, 4]],
        "output_shape": [],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "ii"},
    },
    {
        "name": "EinsumOuterOfThree",
        "op_type": "Einsum",
        "input_shapes": [[2], [3], [4]],
        "output_shape": [2, 3, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"equation": "i,j,k->ijk"},
    },
    {
        "name": "Gemm",
        "op_type": "Gemm",
        "input_shapes": [[2, 3], [3, 4]],
        "output_shape": [2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 13,
    },
    {
        "name": "GemmBiasBroadcast",
        "op_type": "Gemm",
        "input_shapes": [[3, 2], [3, 4], [4]],
        "output_shape": [2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"transA": 1, "alpha": 0.5, "beta": 1.5},
        "opset": 13,
    },
    {
        "name": "GemmScalarBias",
        "op_type": "Gemm",
        "input_shapes": [[2, 3], [3, 4], []],
        "output_shape": [2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"beta": 0.5},
        "opset": 13,
    },
    {
        "name": "GemmTransBColumnBias",
        "op_type": "Gemm",
        "input_shapes": [[2, 3], [4, 3], [2, 1]],
        "output_shape": [2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"transB": 1, "alpha": 2.0, "beta": 0.75},
        "opset": 13,
    },
    {
        "name": "ConcatAxis0",
        "op_type": "Concat",
        "input_shapes": [[2, 3], [1, 3]],
        "output_shape": [3, 3],
        "dtype": TensorProto.FLOAT,
        "attrs": {"axis": 0},
    },
    {
        "name": "ConcatAxis1MultipleInputs",
        "op_type": "Concat",
        "input_shapes": [[2, 1, 4], [2, 2, 4], [2, 3, 4]],
        "output_shape": [2, 6, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"axis": 1},
    },
    {
        "name": "ConcatAxisNegative",
        "op_type": "Concat",
        "input_shapes": [[1, 2, 3], [1, 2, 1]],
        "output_shape": [1, 2, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {"axis": -1},
    },
    {
        "name": "Attention",
        "op_type": "Attention",
        "input_shapes": [[1, 2, 3, 4], [1, 2, 5, 4], [1, 2, 5, 4]],
        "output_shape": [1, 2, 3, 4],
        "dtype": TensorProto.FLOAT,
        "attrs": {},
        "opset": 23,
    },
    {
        "name": "Attention3DGQAWithMask",
        "op_type": "Attention",
        "input_shapes": [[1, 4, 16], [1, 6, 8], [1, 6, 10], [4, 6]],
        "output_shape": [1, 4, 20],
        "dtype": TensorProto.FLOAT,
        "attrs": {"q_num_heads": 4, "kv_num_heads": 2},
        "opset": 23,
    },
]

VARIADIC_OP_CASES = [
    {
        "name": "SumFloat",
        "op_type": "Sum",
        "dtype": TensorProto.FLOAT,
        "input_shape": [2, 3],
        "input_count": 3,
    },
    {
        "name": "MeanFloat",
        "op_type": "Mean",
        "dtype": TensorProto.FLOAT,
        "input_shape": [2, 3],
        "input_count": 3,
    },
    {
        "name": "MaxFloat",
        "op_type": "Max",
        "dtype": TensorProto.FLOAT,
        "input_shape": [2, 3],
        "input_count": 3,
    },
    {
        "name": "MinFloat",
        "op_type": "Min",
        "dtype": TensorProto.FLOAT,
        "input_shape": [2, 3],
        "input_count": 3,
    },
    {
        "name": "AndBool",
        "op_type": "And",
        "dtype": TensorProto.BOOL,
        "input_shape": [2, 3],
        "input_count": 2,
    },
    {
        "name": "OrBool",
        "op_type": "Or",
        "dtype": TensorProto.BOOL,
        "input_shape": [2, 3],
        "input_count": 2,
    },
    {
        "name": "XorBool",
        "op_type": "Xor",
        "dtype": TensorProto.BOOL,
        "input_shape": [2, 3],
        "input_count": 2,
    },
    {
        "name": "BitwiseAndInt32",
        "op_type": "BitwiseAnd",
        "dtype": TensorProto.INT32,
        "input_shape": [2, 3],
        "input_count": 2,
        "opset": 18,
    },
    {
        "name": "BitwiseOrInt32",
        "op_type": "BitwiseOr",
        "dtype": TensorProto.INT32,
        "input_shape": [2, 3],
        "input_count": 2,
        "opset": 18,
    },
    {
        "name": "BitwiseXorInt32",
        "op_type": "BitwiseXor",
        "dtype": TensorProto.INT32,
        "input_shape": [2, 3],
        "input_count": 2,
        "opset": 18,
    },
]

COMPARE_CASES = [
    {
        "name": "EqualFloat",
        "op_type": "Equal",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "input_dtype": TensorProto.FLOAT,
        "opset": 13,
    },
    {
        "name": "GreaterFloat",
        "op_type": "Greater",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "input_dtype": TensorProto.FLOAT,
        "opset": 13,
    },
    {
        "name": "GreaterOrEqualFloat",
        "op_type": "GreaterOrEqual",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "input_dtype": TensorProto.FLOAT,
        "opset": 13,
    },
    {
        "name": "LessFloat",
        "op_type": "Less",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "input_dtype": TensorProto.FLOAT,
        "opset": 13,
    },
    {
        "name": "LessOrEqualFloat",
        "op_type": "LessOrEqual",
        "input_shapes": [[2, 3], [2, 3]],
        "output_shape": [2, 3],
        "input_dtype": TensorProto.FLOAT,
        "opset": 13,
    },
]

REDUCE_CASES = [
    {
        "name": "ReduceSumAxis1KeepDims",
        "op_type": "ReduceSum",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceSumAxis1NoKeepDims",
        "op_type": "ReduceSum",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 0,
    },
    {
        "name": "ReduceMeanAxis1",
        "op_type": "ReduceMean",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceMaxAxis1",
        "op_type": "ReduceMax",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceMinAxis1",
        "op_type": "ReduceMin",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceProdAxis1",
        "op_type": "ReduceProd",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceL1Axis1",
        "op_type": "ReduceL1",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceL2Axis1",
        "op_type": "ReduceL2",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceLogSumAxis1",
        "op_type": "ReduceLogSum",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceLogSumExpAxis1",
        "op_type": "ReduceLogSumExp",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
    {
        "name": "ReduceSumSquareAxis1",
        "op_type": "ReduceSumSquare",
        "input_shape": [2, 3, 4],
        "axes": [1],
        "keepdims": 1,
    },
]

ARG_REDUCE_CASES = [
    {
        "name": "ArgMaxAxis0Keepdims",
        "op_type": "ArgMax",
        "input_shape": [3, 4],
        "axis": 0,
        "keepdims": 1,
        "select_last_index": 0,
    },
    {
        "name": "ArgMinAxis1NoKeepdims",
        "op_type": "ArgMin",
        "input_shape": [2, 5],
        "axis": 1,
        "keepdims": 0,
        "select_last_index": 0,
    },
    {
        "name": "ArgMaxAxisNeg1",
        "op_type": "ArgMax",
        "input_shape": [2, 3, 4],
        "axis": -1,
        "keepdims": 0,
        "select_last_index": 0,
    },
]

TOPK_CASES = [
    {
        "name": "TopKLargestAxis1",
        "input_shape": [3, 4],
        "axis": 1,
        "k": 2,
        "largest": 1,
        "sorted": 1,
    },
    {
        "name": "TopKSmallestAxis0",
        "input_shape": [4, 3],
        "axis": 0,
        "k": 2,
        "largest": 0,
        "sorted": 1,
    },
    {
        "name": "TopKNegativeAxis",
        "input_shape": [2, 3, 4],
        "axis": -1,
        "k": 3,
        "largest": 1,
        "sorted": 1,
    },
]

AVG_POOL_CASES = [
    {
        "name": "Kernel2Stride2",
        "input_shape": [1, 1, 4, 4],
        "kernel_shape": [2, 2],
        "strides": [2, 2],
        "pads": [0, 0, 0, 0],
        "count_include_pad": 0,
    },
    {
        "name": "Kernel3Stride1Pad",
        "input_shape": [1, 2, 5, 5],
        "kernel_shape": [3, 3],
        "strides": [1, 1],
        "pads": [1, 1, 1, 1],
        "count_include_pad": 0,
    },
    {
        "name": "Kernel3x2Stride2x1Pad",
        "input_shape": [1, 1, 5, 4],
        "kernel_shape": [3, 2],
        "strides": [2, 1],
        "pads": [0, 1, 0, 1],
        "count_include_pad": 1,
    },
    {
        "name": "Kernel2Stride2_1d",
        "input_shape": [1, 2, 6],
        "kernel_shape": [2],
        "strides": [2],
        "pads": [0, 1],
        "count_include_pad": 0,
    },
    {
        "name": "Kernel2Stride2_3d",
        "input_shape": [1, 1, 4, 4, 4],
        "kernel_shape": [2, 2, 2],
        "strides": [2, 2, 2],
        "pads": [0, 0, 0, 0, 0, 0],
        "count_include_pad": 0,
    },
]

MAXPOOL_CASES = [
    {
        "name": "MaxPool2dBasic",
        "input_shape": [1, 1, 4, 4],
        "kernel_shape": [2, 2],
        "strides": [2, 2],
        "pads": [0, 0, 0, 0],
        "ceil_mode": 0,
    },
    {
        "name": "MaxPool2dPadCeil",
        "input_shape": [1, 1, 3, 3],
        "kernel_shape": [2, 2],
        "strides": [2, 2],
        "pads": [1, 1, 1, 1],
        "ceil_mode": 1,
    },
]

REARRANGE_ORT_CASES = [
    {
        "name": "Identity",
        "model": lambda: _make_operator_model(
            op_type="Identity",
            input_shapes=[[2, 3]],
            output_shape=[2, 3],
            dtype=TensorProto.FLOAT,
        ),
    },
    {
        "name": "EyeLike",
        "model": lambda: _make_eye_like_model(
            input_shape=[3, 4],
            dtype=TensorProto.FLOAT,
            k=0,
        ),
    },
    {
        "name": "Tile",
        "model": lambda: _make_tile_model(
            input_shape=[2, 1],
            repeats=[2, 3],
            dtype=TensorProto.FLOAT,
        ),
    },
    {
        "name": "CenterCropPadCrop",
        "model": lambda: _make_center_crop_pad_model(
            input_shape=[4, 6],
            target_shape=[2, 4],
            dtype=TensorProto.FLOAT,
        ),
    },
    {
        "name": "CenterCropPadPad",
        "model": lambda: _make_center_crop_pad_model(
            input_shape=[2, 3],
            target_shape=[4, 6],
            dtype=TensorProto.FLOAT,
        ),
    },
    {
        "name": "CenterCropPadMixed",
        "model": lambda: _make_center_crop_pad_model(
            input_shape=[6, 2],
            target_shape=[4, 6],
            dtype=TensorProto.FLOAT,
        ),
    },
    {
        "name": "PadConstant",
        "model": lambda: _make_pad_model(
            input_shape=[2, 3],
            pads=[1, 2, 3, 4],
            value=1.5,
            dtype=TensorProto.FLOAT,
        ),
    },
    {
        "name": "DepthToSpace",
        "model": lambda: _make_operator_model(
            op_type="DepthToSpace",
            input_shapes=[[1, 8, 2, 2]],
            output_shape=[1, 2, 4, 4],
            dtype=TensorProto.FLOAT,
            attrs={"blocksize": 2, "mode": "DCR"},
        ),
    },
    {
        "name": "SpaceToDepth",
        "model": lambda: _make_operator_model(
            op_type="SpaceToDepth",
            input_shapes=[[1, 2, 4, 4]],
            output_shape=[1, 8, 2, 2],
            dtype=TensorProto.FLOAT,
            attrs={"blocksize": 2},
        ),
    },
    {
        "name": "TriluUpperKInput",
        "model": lambda: _make_trilu_model(
            input_shape=[2, 3, 4],
            dtype=TensorProto.FLOAT,
            upper=True,
            include_k_input=True,
        ),
    },
    {
        "name": "ReverseSequence",
        "model": lambda: _make_reverse_sequence_model(
            input_shape=[4, 3, 2],
            sequence_lens=[4, 3, 2],
            batch_axis=1,
            time_axis=0,
            dtype=TensorProto.FLOAT,
        ),
    },
]

REARRANGE_UNIT_CASES = [
    {
        "name": "Identity",
        "model": REARRANGE_ORT_CASES[0]["model"],
        "input_name": "in0",
        "input_shape": (2, 3),
        "expected": lambda value: value,
    },
    {
        "name": "EyeLike",
        "model": REARRANGE_ORT_CASES[1]["model"],
        "input_name": "input",
        "input_shape": (3, 4),
        "expected": lambda value: np.eye(3, 4, dtype=value.dtype),
    },
    {
        "name": "Tile",
        "model": REARRANGE_ORT_CASES[2]["model"],
        "input_name": "input",
        "input_shape": (2, 1),
        "expected": lambda value: np.tile(value, (2, 3)),
    },
    {
        "name": "CenterCropPadCrop",
        "model": REARRANGE_ORT_CASES[3]["model"],
        "input_name": "input",
        "input_shape": (4, 6),
        "expected": lambda value: value[1:3, 1:5],
    },
    {
        "name": "CenterCropPadPad",
        "model": REARRANGE_ORT_CASES[4]["model"],
        "input_name": "input",
        "input_shape": (2, 3),
        "expected": lambda value: np.pad(value, ((1, 1), (1, 2))),
    },
    {
        "name": "CenterCropPadMixed",
        "model": REARRANGE_ORT_CASES[5]["model"],
        "input_name": "input",
        "input_shape": (6, 2),
        "expected": lambda value: np.pad(value[1:5, :], ((0, 0), (2, 2))),
    },
    {
        "name": "PadConstant",
        "model": REARRANGE_ORT_CASES[6]["model"],
        "input_name": "input",
        "input_shape": (2, 3),
        "expected": lambda value: np.pad(
            value, ((1, 3), (2, 4)), mode="constant", constant_values=1.5
        ),
    },
    {
        "name": "DepthToSpace",
        "model": REARRANGE_ORT_CASES[7]["model"],
        "input_name": "in0",
        "input_shape": (1, 8, 2, 2),
        "expected": lambda value: _depth_to_space_reference(
            value, blocksize=2, mode="DCR"
        ),
    },
    {
        "name": "SpaceToDepth",
        "model": REARRANGE_ORT_CASES[8]["model"],
        "input_name": "in0",
        "input_shape": (1, 2, 4, 4),
        "expected": lambda value: _space_to_depth_reference(value, blocksize=2),
    },
    {
        "name": "TriluUpper",
        "model": lambda: _make_trilu_model(
            input_shape=[3, 4],
            dtype=TensorProto.FLOAT,
            upper=True,
            k=1,
        ),
        "input_name": "input",
        "input_shape": (3, 4),
        "expected": lambda value: np.triu(value, k=1),
    },
    {
        "name": "ReverseSequence",
        "model": REARRANGE_ORT_CASES[10]["model"],
        "input_name": "input",
        "input_shape": (4, 3, 2),
        "expected": lambda value: _reverse_sequence_reference(
            value,
            sequence_lens=[4, 3, 2],
            batch_axis=1,
            time_axis=0,
        ),
    },
]


def test_lower_flatten_axis_default() -> None:
    model = _make_flatten_model([2, 3, 4], axis=1)
    graph = import_onnx(model)
    op = lower_flatten(graph, graph.nodes[0])
    assert op.input0 == "in0"
    op_ctx = OpContext(GraphContext(graph))
    op.infer_shapes(op_ctx)
    assert op_ctx.shape(op.output) == (2, 12)


def test_lower_flatten_negative_axis() -> None:
    model = _make_flatten_model([2, 3, 4], axis=-1)
    graph = import_onnx(model)
    op = lower_flatten(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_shapes(op_ctx)
    assert op_ctx.shape(op.output) == (6, 4)


def test_lower_onehot_axis_normalization() -> None:
    model = _make_onehot_model(
        indices_shape=[2, 3],
        depth=4,
        axis=-1,
        indices_dtype=TensorProto.INT64,
        values_dtype=TensorProto.FLOAT,
    )
    graph = import_onnx(model)
    op = lower_onehot(graph, graph.nodes[0])
    assert op.axis == 2
    assert graph.outputs[0].tensor_type.shape == (2, 3, 4)


def test_lower_sequence_at() -> None:
    graph = import_onnx(_make_sequence_at_model())
    op = lower_sequence_at(graph, graph.nodes[0])
    assert op.input_sequence == "sequence"
    assert op.position == "position"
    assert op.output == "output"


def test_lower_sequence_length() -> None:
    graph = import_onnx(_make_sequence_length_model())
    op = lower_sequence_length(graph, graph.nodes[0])
    assert op.input_sequence == "sequence"
    assert op.output == "output"


def test_lower_sequence_empty() -> None:
    graph = import_onnx(_make_sequence_empty_model())
    op = lower_sequence_empty(graph, graph.nodes[0])
    assert op.output_sequence == "output_sequence"


def test_lower_sequence_erase_without_position() -> None:
    graph = import_onnx(_make_sequence_erase_model(with_position=False))
    op = lower_sequence_erase(graph, graph.nodes[0])
    assert op.input_sequence == "sequence"
    assert op.position is None
    assert op.output_sequence == "output_sequence"


def test_lower_sequence_erase_with_position() -> None:
    graph = import_onnx(_make_sequence_erase_model(with_position=True))
    op = lower_sequence_erase(graph, graph.nodes[0])
    assert op.position == "position"


def test_lower_sequence_insert_without_position() -> None:
    graph = import_onnx(_make_sequence_insert_model(with_position=False))
    op = lower_sequence_insert(graph, graph.nodes[0])
    assert op.input_sequence == "sequence"
    assert op.tensor == "tensor"
    assert op.position is None
    assert op.output_sequence == "output_sequence"


def test_lower_sequence_insert_with_position() -> None:
    graph = import_onnx(_make_sequence_insert_model(with_position=True))
    op = lower_sequence_insert(graph, graph.nodes[0])
    assert op.position == "position"


def test_lower_sequence_insert_rejects_shape_mismatch() -> None:
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[2]
    )
    tensor = helper.make_tensor_value_info("tensor", TensorProto.FLOAT, [3])
    output_sequence = helper.make_tensor_sequence_value_info(
        "output_sequence", TensorProto.FLOAT, shape=[2]
    )
    node = helper.make_node(
        "SequenceInsert",
        inputs=["sequence", "tensor"],
        outputs=["output_sequence"],
    )
    model = helper.make_model(
        helper.make_graph(
            [node],
            "sequence_insert_shape_mismatch_graph",
            [sequence, tensor],
            [output_sequence],
        ),
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    graph = import_onnx(model)
    with pytest.raises(ShapeInferenceError, match="tensor shape"):
        lower_sequence_insert(graph, graph.nodes[0])


def test_lower_sequence_at_rejects_shape_mismatch() -> None:
    sequence = helper.make_tensor_sequence_value_info(
        "sequence", TensorProto.FLOAT, shape=[2]
    )
    position = helper.make_tensor("position", TensorProto.INT64, dims=[1], vals=[0])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [3])
    node = helper.make_node(
        "SequenceAt", inputs=["sequence", "position"], outputs=["output"]
    )
    model = helper.make_model(
        helper.make_graph(
            [node],
            "sequence_at_shape_mismatch_graph",
            [sequence],
            [output],
            initializer=[position],
        ),
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    graph = import_onnx(model)
    with pytest.raises(ShapeInferenceError, match="output shape"):
        lower_sequence_at(graph, graph.nodes[0])


def test_lower_split_to_sequence() -> None:
    graph = import_onnx(_make_split_to_sequence_model(with_split=True, keepdims=1))
    op = lower_split_to_sequence(graph, graph.nodes[0])
    assert op.input0 == "input"
    assert op.split == "split"
    assert op.output_sequence == "output_sequence"
    assert op.axis == 1
    assert op.keepdims is True
    assert op.split_sizes == (2, 2, 2)


def test_lower_split_to_sequence_with_runtime_split_input() -> None:
    graph = import_onnx(
        _make_split_to_sequence_model(with_split=True, keepdims=1, split_as_input=True)
    )
    op = lower_split_to_sequence(graph, graph.nodes[0])
    assert op.split == "split"
    assert op.split_sizes is None
    assert op.split_scalar is False


def test_lower_split_to_sequence_nokeepdims_default_split() -> None:
    graph = import_onnx(_make_split_to_sequence_model(with_split=False, keepdims=0))
    op = lower_split_to_sequence(graph, graph.nodes[0])
    assert op.keepdims is False
    assert op.split_sizes == (1, 1, 1, 1, 1, 1)


def test_lower_sequence_construct() -> None:
    graph = import_onnx(_make_sequence_construct_model())
    op = lower_sequence_construct(graph, graph.nodes[0])
    assert op.inputs == ("tensor0", "tensor1")
    assert op.output_sequence == "output_sequence"


def test_compile_prunes_unused_sequence_empty_state_from_sequence_map() -> None:
    model = onnx.load(
        PROJECT_ROOT
        / "onnx-backend-test-data/node/test_sequence_map_add_2_sequences/model.onnx"
    )
    generated = Compiler(
        CompilerOptions(
            sequence_element_shapes=parse_sequence_element_shape_hints(
                ["x0=[<=6]", "x1=[<=6]"]
            )
        )
    ).compile(model)
    assert "SequenceMap_0_state_0_empty" not in generated
    assert "tmp1_SequenceMap_0_state_0" not in generated


def test_compile_reduce_l2_empty_set_expanded_recovers_passthrough_shape() -> None:
    model = onnx.load(
        PROJECT_ROOT
        / "onnx-backend-test-data/node/test_reduce_l2_empty_set_expanded/model.onnx"
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "node1_reducesum" in generated
    assert "reduced[restrict 2][1][4]" in generated


def test_compile_reduce_log_sum_exp_expanded_recovers_passthrough_shape() -> None:
    model = onnx.load(
        PROJECT_ROOT
        / "onnx-backend-test-data/node/test_reduce_log_sum_exp_do_not_keepdims_example_expanded/model.onnx"
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "node2_reducesum" in generated
    assert "reduced[restrict 3][2]" in generated


def test_compile_dynamic_reshape_preserves_symbolic_batch() -> None:
    model = _make_symbolic_reshape_model(
        input_shape=["N", 1960],
        output_shape=["N", 49, 40, 1],
        target_shape=[0, 49, 40, 1],
    )

    generated = Compiler(CompilerOptions()).compile(model)

    assert "const float in0[restrict N][1960]" in generated
    assert "float out[restrict N][49][40][1]" in generated


def test_compile_micro_kws_dynamic_intermediates_use_symbolic_batch() -> None:
    model = onnx.load(PROJECT_ROOT / "tests/onnx/micro_kws_m_static_qdq.onnx")

    generated = Compiler(CompilerOptions()).compile(model)

    assert "for (idx_t n = 0; n < -1; ++n)" not in generated
    assert (
        "float (*tmp15_Relu__5_0)[16][49][40] = malloc("
        "sizeof(*tmp15_Relu__5_0) * unk__68);"
    ) in generated
    assert (
        "node24_micro_kws_average_pooling2d_avgpool("
        "int unk__68, int unk__69, "
        "const float input0[restrict unk__68][12][24][20], "
        "float output[restrict unk__68][12][12][10])"
    ) in generated


def test_lower_concat_from_sequence() -> None:
    graph = import_onnx(_make_concat_from_sequence_model(axis=-1, new_axis=0))
    op = lower_concat_from_sequence(graph, graph.nodes[1])
    assert op.output == "output"
    assert op.axis == 1
    assert getattr(op, "inputs", ()) == ("tensor0", "tensor1")


def test_lower_depth_space_ops_keep_only_explicit_attrs() -> None:
    depth_to_space_model = _make_operator_model(
        op_type="DepthToSpace",
        input_shapes=[[1, 8, 2, 2]],
        output_shape=[1, 2, 4, 4],
        dtype=TensorProto.FLOAT,
        attrs={"blocksize": 2, "mode": "DCR"},
    )
    depth_graph = import_onnx(depth_to_space_model)
    depth_op = lower_depth_to_space(depth_graph, depth_graph.nodes[0])
    assert depth_op.blocksize == 2
    assert depth_op.mode == "DCR"
    assert {item.name for item in fields(type(depth_op))} == {
        "input0",
        "output",
        "blocksize",
        "mode",
    }

    space_to_depth_model = _make_operator_model(
        op_type="SpaceToDepth",
        input_shapes=[[1, 2, 4, 4]],
        output_shape=[1, 8, 2, 2],
        dtype=TensorProto.FLOAT,
        attrs={"blocksize": 2},
    )
    space_graph = import_onnx(space_to_depth_model)
    space_op = lower_space_to_depth(space_graph, space_graph.nodes[0])
    assert space_op.blocksize == 2
    assert space_op.mode == "DCR"
    assert {item.name for item in fields(type(space_op))} == {
        "input0",
        "output",
        "blocksize",
        "mode",
    }


@pytest.mark.parametrize("blocksize", [2, 3])
@pytest.mark.parametrize("mode", ["DCR", "CRD"])
def test_space_to_depth_28_modes_match_reference(mode: str, blocksize: int) -> None:
    if onnx.defs.onnx_opset_version() < 28:
        pytest.skip("SpaceToDepth mode needs onnx >= 1.23")
    model = _make_operator_model(
        op_type="SpaceToDepth",
        input_shapes=[[2, 3, 2 * blocksize, 3 * blocksize]],
        output_shape=[2, 3 * blocksize * blocksize, 2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"blocksize": blocksize, "mode": mode},
        opset=28,
    )
    _run_reference_testbench_compare(model)


def test_lower_convinteger_per_channel_zero_point() -> None:
    model = _make_convinteger_model(per_channel_zero_point=True)
    graph = import_onnx(model)
    op = lower_conv_integer(graph, graph.nodes[0])
    assert op.dtype == ScalarType.I32
    assert op.input_dtype == ScalarType.U8
    assert op.weight_dtype == ScalarType.U8
    assert op.w_zero_point_per_channel is True
    assert op.out_spatial == (4, 4)


def test_lower_qlinearadd() -> None:
    model = _make_qlinearadd_model()
    graph = import_onnx(model)
    op = _lowering("QLinearAdd", "com.microsoft")(graph, graph.nodes[0])
    assert op.input0_dtype == ScalarType.U8
    assert op.input1_dtype == ScalarType.U8
    assert op.dtype == ScalarType.U8
    assert op.output_shape == (1, 2, 3)


def test_lower_qlinearadd_no_output_shape() -> None:
    model = _make_qlinearadd_model()
    # Remove output type/shape info to simulate missing shape inference
    del model.graph.value_info[:]
    del model.graph.output[:]
    graph = import_onnx(model)
    op = _lowering("QLinearAdd", "com.microsoft")(graph, graph.nodes[0])
    assert op.input0_dtype == ScalarType.U8
    assert op.input1_dtype == ScalarType.U8
    assert op.dtype == ScalarType.U8
    assert op.output_shape == (1, 2, 3)


def test_lower_qlinearsoftmax() -> None:
    model = _make_qlinearsoftmax_model()
    graph = import_onnx(model)
    op = _lowering("QLinearSoftmax", "com.microsoft")(graph, graph.nodes[0])
    assert op.input_dtype == ScalarType.U8
    assert op.dtype == ScalarType.U8
    assert op.axis == 2
    assert op.use_legacy_axis_semantics is False


def test_lower_qlinearconv_per_channel_weights() -> None:
    model = _make_qlinearconv_model(per_channel_weights=True)
    graph = import_onnx(model)
    op = _lowering("QLinearConv")(graph, graph.nodes[0])
    assert op.input_dtype == ScalarType.U8
    assert op.weight_dtype == ScalarType.U8
    assert op.dtype == ScalarType.U8
    assert op.weight_scale_per_channel is True
    assert op.weight_zero_per_channel is True


def test_lower_matmulinteger_with_zero_points() -> None:
    model = _make_matmulinteger_model()
    graph = import_onnx(model)
    op = lower_matmul_integer(graph, graph.nodes[0])
    assert op.dtype == ScalarType.I32
    assert op.input0_dtype == ScalarType.U8
    assert op.input1_dtype == ScalarType.U8
    assert op.output_shape == (2, 4)
    assert op.input0_zero_shape == ()
    assert op.input1_zero_shape == ()


def _make_qgemm_model(k: int, bias: int | None) -> onnx.ModelProto:
    """int8 QGemm (com.microsoft) with a [2, k] input, a constant [k, 3] weight and an optional bias."""
    input_info = helper.make_tensor_value_info("a", TensorProto.INT8, [2, k])
    output = helper.make_tensor_value_info("y", TensorProto.INT8, [2, 3])
    initializers = [
        helper.make_tensor("a_scale", TensorProto.FLOAT, dims=[], vals=[0.02]),
        helper.make_tensor("a_zero_point", TensorProto.INT8, dims=[], vals=[-3]),
        numpy_helper.from_array(np.ones((k, 3), dtype=np.int8), name="b"),
        helper.make_tensor("b_scale", TensorProto.FLOAT, dims=[], vals=[0.01]),
        helper.make_tensor("b_zero_point", TensorProto.INT8, dims=[], vals=[0]),
        helper.make_tensor("y_scale", TensorProto.FLOAT, dims=[], vals=[0.5]),
        helper.make_tensor("y_zero_point", TensorProto.INT8, dims=[], vals=[1]),
    ]
    if bias is not None:
        initializers.append(
            numpy_helper.from_array(np.full((3,), bias, dtype=np.int32), name="c")
        )
    node = helper.make_node(
        "QGemm",
        inputs=[
            "a",
            "a_scale",
            "a_zero_point",
            "b",
            "b_scale",
            "b_zero_point",
            "c" if bias is not None else "",
            "y_scale",
            "y_zero_point",
        ],
        outputs=[output.name],
        domain="com.microsoft",
    )
    graph = helper.make_graph(
        [node], "qgemm_graph", [input_info], [output], initializer=initializers
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


@pytest.mark.parametrize(
    ("k", "bias", "acc_type"),
    [
        (640, 1000, "int32_t"),
        (33_025, None, "int32_t"),
        (33_026, None, "int64_t"),
        (33_000, 2**30, "int64_t"),
    ],
)
def test_lower_qgemm_accumulator_type(k: int, bias: int | None, acc_type: str) -> None:
    graph = import_onnx(_make_qgemm_model(k, bias))
    op = _lowering("QGemm", "com.microsoft")(graph, graph.nodes[0])
    assert op.acc_type == acc_type


def test_lower_pad_dynamic_axes_input() -> None:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3])
    pads_info = helper.make_tensor_value_info("pads", TensorProto.INT64, [4])
    axes_info = helper.make_tensor_value_info("axes", TensorProto.INT64, [2])
    output_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])
    node = helper.make_node(
        "Pad",
        inputs=["input", "pads", "", "axes"],
        outputs=[output_info.name],
        mode="constant",
    )
    graph = helper.make_graph(
        [node],
        "pad_axes_graph",
        [input_info, pads_info, axes_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    graph = import_onnx(model)
    op = _lowering("Pad")(graph, graph.nodes[0])
    assert op.pads_input == "pads"
    assert op.axes_input == "axes"
    op_ctx = OpContext(GraphContext(graph))
    assert op_ctx.shape(op.pads_input) == (4,)
    assert op_ctx.shape(op.axes_input) == (2,)
    assert op.pads_begin is None
    assert op.pads_end is None


def test_lower_scatter_shapes() -> None:
    model = _make_scatter_model(
        data_shape=[2, 3],
        indices_shape=[2, 3],
        axis=1,
        dtype=TensorProto.FLOAT,
    )
    graph = import_onnx(model)
    op = lower_scatter(graph, graph.nodes[0])
    assert op.data == "data"
    assert op.indices == "indices"
    assert op.updates == "updates"
    assert op.output == "output"
    assert op.axis == 1


def test_lower_scatternd_shapes() -> None:
    indices = np.array([[0, 1], [1, 2]], dtype=np.int64)
    model = _make_scatternd_model(
        data_shape=[3, 3],
        indices=indices,
        updates_shape=[2],
        dtype=TensorProto.FLOAT,
        reduction="add",
    )
    graph = import_onnx(model)
    op = lower_scatternd(graph, graph.nodes[0])
    assert op.data == "data"
    assert op.indices == "indices"
    assert op.updates == "updates"
    assert op.output == "output"
    assert op.reduction == "add"


def test_lower_squeeze_axes_input() -> None:
    model = _make_squeeze_lowering_model(
        [1, 3, 1, 5],
        [3, 5],
        axes=[0, 2],
        include_axes_input=True,
    )
    graph = import_onnx(model)
    op = lower_squeeze(graph, graph.nodes[0])
    assert op.input0 == "in0"
    op_ctx = OpContext(GraphContext(graph))
    op.infer_shapes(op_ctx)
    assert op_ctx.shape(op.output) == (3, 5)


def test_lower_squeeze_default_axes() -> None:
    model = _make_squeeze_lowering_model([1, 3, 1, 5], [3, 5])
    graph = import_onnx(model)
    op = lower_squeeze(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_shapes(op_ctx)
    assert op_ctx.shape(op.output) == (3, 5)


def test_lower_gridsample_builds_spec() -> None:
    model = _make_gridsample_model(
        input_shape=[1, 2, 3, 4],
        grid_shape=[1, 5, 6, 2],
        output_shape=[1, 2, 5, 6],
    )
    graph = import_onnx(model)
    op = lower_grid_sample(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_types(op_ctx)
    op.infer_shapes(op_ctx)
    assert op_ctx.shape(op.input0)[2:] == (3, 4)
    assert op_ctx.shape(op.output)[2:] == (5, 6)
    assert op.mode == "linear"


def test_lower_roialign_builds_spec() -> None:
    model = _make_roi_align_model(
        input_shape=[2, 3, 8, 8],
        rois=np.array([[1.0, 1.0, 6.0, 6.0], [0.5, 0.5, 5.0, 7.0]], dtype=np.float32),
        batch_indices=np.array([0, 1], dtype=np.int64),
        output_height=3,
        output_width=2,
        sampling_ratio=2,
    )
    graph = import_onnx(model)
    op = lower_roi_align(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_types(op_ctx)
    op.infer_shapes(op_ctx)
    assert op.mode == "avg"
    assert op.coordinate_transformation_mode == "half_pixel"
    assert op_ctx.shape(op.output) == (2, 3, 3, 2)


def test_lower_affine_grid_2d_builds_spec() -> None:
    model = _make_affine_grid_model(
        theta_shape=[2, 2, 3],
        size=[2, 3, 5, 6],
        grid_shape=[2, 5, 6, 2],
    )
    graph = import_onnx(model)
    op = lower_affine_grid(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_types(op_ctx)
    op.infer_shapes(op_ctx)
    assert op.spatial_rank == 2
    assert op.align_corners is False
    assert op_ctx.shape(op.grid) == (2, 5, 6, 2)


def test_lower_affine_grid_3d_builds_spec() -> None:
    model = _make_affine_grid_model(
        theta_shape=[2, 3, 4],
        size=[2, 3, 4, 5, 6],
        grid_shape=[2, 4, 5, 6, 3],
        align_corners=1,
    )
    graph = import_onnx(model)
    op = lower_affine_grid(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_types(op_ctx)
    op.infer_shapes(op_ctx)
    assert op.spatial_rank == 3
    assert op.align_corners is True
    assert op_ctx.shape(op.grid) == (2, 4, 5, 6, 3)

    model = _make_upsample_model()
    graph = import_onnx(model)
    op = lower_upsample(graph, graph.nodes[0])
    assert isinstance(op, ResizeOp)
    assert op.scales == (1.0, 1.0, 2.0, 3.0)
    assert op.mode == "nearest"
    assert op.coordinate_transformation_mode == "asymmetric"
    assert op.nearest_mode == "floor"


def test_lower_variadic_sum_uses_multi_input_op() -> None:
    model = _make_operator_model(
        op_type="Sum",
        input_shapes=[[2, 2], [2, 2], [2, 2]],
        output_shape=[2, 2],
        dtype=TensorProto.FLOAT,
    )
    graph = import_onnx(model)
    lowering = _lowering("Sum")
    assert lowering is not None
    op = lowering(graph, graph.nodes[0])
    assert isinstance(op, MultiInputBinaryOp)
    assert op.inputs == ("in0", "in1", "in2")


def test_lower_einsum_transpose() -> None:
    model = _make_operator_model(
        op_type="Einsum",
        input_shapes=[[2, 3]],
        output_shape=[3, 2],
        dtype=TensorProto.FLOAT,
        attrs={"equation": "ij->ji"},
    )
    graph = import_onnx(model)
    lowering = _lowering("Einsum")
    assert lowering is not None
    op = lowering(graph, graph.nodes[0])
    assert isinstance(op, EinsumOp)
    assert op.input_labels == (("i", "j"),)
    assert op.output_labels == ("j", "i")
    assert op.output_shape == (3, 2)


def test_lower_shape_resolves_dim_params() -> None:
    model = _make_shape_dim_param_model()
    graph = import_onnx(model)
    op = lower_shape(graph, graph.nodes[1])
    assert op.input0 == "reshaped"
    assert op.output == "out"


def test_lower_shape_missing_value() -> None:
    output_value = Value(
        name="out",
        type=TensorType(
            dtype=ScalarType.I64,
            shape=(1,),
            dim_params=(None,),
        ),
    )
    node = Node(
        op_type="Shape",
        name=None,
        inputs=("missing",),
        outputs=("out",),
        attrs={},
    )
    graph = Graph(
        inputs=(),
        outputs=(output_value,),
        nodes=(node,),
        initializers=(),
    )
    with pytest.raises(ShapeInferenceError, match="Missing shape for value 'missing'"):
        lower_shape(graph, node)


def test_lower_adam_builds_spec() -> None:
    model = _make_adam_model(tensor_shape=[2, 3], tensor_count=2)
    graph = import_onnx(model)
    lowering = _lowering("Adam", "ai.onnx.preview.training")
    assert lowering is not None
    op = lowering(graph, graph.nodes[0])
    assert isinstance(op, AdamOp)
    assert len(op.inputs) == 2
    assert op.tensor_shapes == ((2, 3), (2, 3))


def test_adam_op_matches_onnxruntime() -> None:
    model = _make_adam_model(tensor_shape=[2, 3])
    _run_ort_compare_or_skip(
        model,
        skip_substrings=("NOT_IMPLEMENTED", "ai.onnx.preview.training:Adam"),
    )


def test_adam_op_compiles() -> None:
    model = _make_adam_model(tensor_shape=[2, 3])
    generated = Compiler(CompilerOptions()).compile(model)
    assert "EMX_NODE_FN void" in generated
    assert "sqrt" in generated


@pytest.mark.parametrize("case", OPERATOR_CASES, ids=lambda case: case["name"])
def test_operator_c_testbench_matches_onnxruntime(case: dict[str, Any]) -> None:
    model = _make_operator_model(
        op_type=case["op_type"],
        input_shapes=case["input_shapes"],
        output_shape=case["output_shape"],
        dtype=case["dtype"],
        attrs=case["attrs"],
        opset=case.get("opset", 13),
    )
    _run_ort_compare(model)


@pytest.mark.parametrize("case", COMPARE_CASES, ids=lambda case: case["name"])
def test_compare_ops_match_onnxruntime(case: dict[str, Any]) -> None:
    model = _make_compare_model(
        op_type=case["op_type"],
        input_shapes=case["input_shapes"],
        output_shape=case["output_shape"],
        input_dtype=case["input_dtype"],
        opset=case.get("opset", 13),
    )
    _run_ort_compare(model)


@pytest.mark.parametrize("case", VARIADIC_OP_CASES, ids=lambda case: case["name"])
def test_variadic_ops_match_onnxruntime(case: dict[str, Any]) -> None:
    input_shape = case["input_shape"]
    input_count = case["input_count"]
    model = _make_operator_model(
        op_type=case["op_type"],
        input_shapes=[input_shape for _ in range(input_count)],
        output_shape=input_shape,
        dtype=case["dtype"],
        attrs={},
        opset=case.get("opset", 13),
    )
    _run_ort_compare(model)


@pytest.mark.parametrize("case", REDUCE_CASES, ids=lambda case: case["name"])
def test_reduce_op_matches_onnxruntime(case: dict[str, Any]) -> None:
    output_shape = _reduce_output_shape(
        case["input_shape"], case["axes"], case["keepdims"]
    )
    model = _make_reduce_model(
        op_type=case["op_type"],
        input_shape=case["input_shape"],
        output_shape=output_shape,
        axes=case["axes"],
        keepdims=case["keepdims"],
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def _stable_logsumexp(rows: np.ndarray) -> np.ndarray:
    """log(sum(exp(x))) per row in float64, without overflow."""
    result = []
    for row in rows.astype(np.float64):
        maximum = np.max(row)
        if np.isnan(maximum) or np.isinf(maximum):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                result.append(np.log(np.sum(np.exp(row))))
        else:
            result.append(maximum + np.log(np.sum(np.exp(row - maximum))))
    return np.array(result, dtype=np.float32)


_REDUCE_EDGE_ROWS = np.array(
    [
        [100.0, 100.5, 99.0],  # exp overflows in float without the maximum
        [-np.inf, -np.inf, -np.inf],
        [np.inf, 1.0, 2.0],
        [1.0, np.nan, 2.0],
        [-1.0, 0.5, 0.25],
    ],
    dtype=np.float32,
)


@pytest.mark.parametrize(
    ("op_type", "expected"),
    [
        ("ReduceLogSumExp", _stable_logsumexp(_REDUCE_EDGE_ROWS)),
        # NaN propagates, as in numpy's maximum.reduce (ONNX reference).
        ("ReduceMax", np.array([100.5, -np.inf, np.inf, np.nan, 0.5], np.float32)),
        ("ReduceMin", np.array([99.0, -np.inf, 1.0, np.nan, -1.0], np.float32)),
    ],
)
@pytest.mark.parametrize("axes_input", [False, True], ids=["axes", "axes_input"])
def test_reduce_edge_values(
    op_type: str, expected: np.ndarray, axes_input: bool
) -> None:
    inputs = {"in0": _REDUCE_EDGE_ROWS}
    if axes_input:
        # The kernel with the axes as a runtime input.
        model = _make_reduce_model_with_axes_input(
            op_type=op_type,
            input_shape=[5, 3],
            output_shape=[5],
            axes_shape=[1],
            keepdims=0,
            dtype=TensorProto.FLOAT,
        )
        inputs["axes"] = np.array([1], np.int64)
    else:
        model = _make_reduce_model(
            op_type=op_type,
            input_shape=[5, 3],
            output_shape=[5],
            axes=[1],
            keepdims=0,
            dtype=TensorProto.FLOAT,
        )
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    (output_name,) = payload["outputs"]
    actual = decode_testbench_array(payload["outputs"][output_name]["data"], np.float32)
    np.testing.assert_allclose(actual.reshape(-1), expected, rtol=1e-6)


@pytest.mark.parametrize("case", ARG_REDUCE_CASES, ids=lambda case: case["name"])
def test_arg_reduce_matches_onnxruntime(case: dict[str, Any]) -> None:
    output_shape = _arg_reduce_output_shape(
        case["input_shape"], case["axis"], case["keepdims"]
    )
    model = _make_arg_reduce_model(
        op_type=case["op_type"],
        input_shape=case["input_shape"],
        output_shape=output_shape,
        axis=case["axis"],
        keepdims=case["keepdims"],
        select_last_index=case["select_last_index"],
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


@pytest.mark.parametrize("case", TOPK_CASES, ids=lambda case: case["name"])
def test_topk_matches_onnxruntime(case: dict[str, Any]) -> None:
    output_shape = _topk_output_shape(case["input_shape"], case["axis"], case["k"])
    model = _make_topk_model(
        input_shape=case["input_shape"],
        output_shape=output_shape,
        axis=case["axis"],
        k=case["k"],
        largest=case["largest"],
        sorted=case["sorted"],
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_det_op_matches_onnxruntime() -> None:
    model = _make_det_model(
        input_shape=[2, 3, 3],
        output_shape=[2],
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_det_op_compiles_2d() -> None:
    model = _make_det_model(
        input_shape=[3, 3],
        output_shape=[],
        dtype=TensorProto.DOUBLE,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "EMX_NODE_FN void" in generated
    assert "det_value" in generated
    assert "[i0][r0][c0]" not in generated


def test_cdist_metric_defaults_to_sqeuclidean() -> None:
    # The com.microsoft CDist schema defaults to "sqeuclidean": no square root.
    graph = helper.make_graph(
        [helper.make_node("CDist", ["a", "b"], ["y"], domain="com.microsoft")],
        "cdist",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 3]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 2])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 10
    generated = Compiler(CompilerOptions()).compile(model)
    assert "node0_cdist" in generated
    assert "sqrt" not in generated


def test_argmax_select_last_index_matches_numpy() -> None:
    input_shape = [2, 4]
    axis = 1
    keepdims = 1
    output_shape = _arg_reduce_output_shape(input_shape, axis, keepdims)
    model = _make_arg_reduce_model(
        op_type="ArgMax",
        input_shape=input_shape,
        output_shape=output_shape,
        axis=axis,
        keepdims=keepdims,
        select_last_index=1,
        dtype=TensorProto.FLOAT,
    )
    data = np.array(
        [[1.0, 3.0, 3.0, 2.0], [0.0, -1.0, -1.0, -2.0]],
        dtype=np.float32,
    )
    outputs = _run_reference(model, {"input": data})
    flipped = np.flip(data, axis=axis)
    expected = data.shape[axis] - 1 - np.argmax(flipped, axis=axis)
    expected = np.expand_dims(expected, axis=axis)
    np.testing.assert_array_equal(outputs["output"], expected.astype(np.int64))


def test_topk_tiebreaker_matches_numpy() -> None:
    input_shape = [1, 4]
    axis = 1
    k = 2
    output_shape = _topk_output_shape(input_shape, axis, k)
    model = _make_topk_model(
        input_shape=input_shape,
        output_shape=output_shape,
        axis=axis,
        k=k,
        largest=1,
        sorted=1,
        dtype=TensorProto.FLOAT,
    )
    data = np.array([[1.0, 2.0, 2.0, 0.5]], dtype=np.float32)
    outputs = _run_reference(model, {"input": data})
    order = np.argsort(-data, axis=axis, kind="stable")
    expected_indices = np.take(order, np.arange(k), axis=axis)
    expected_values = np.take_along_axis(data, expected_indices, axis=axis)
    np.testing.assert_allclose(outputs["values"], expected_values, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(outputs["indices"], expected_indices.astype(np.int64))


def test_reduce_op_axes_input_matches_numpy() -> None:
    input_shape = [2, 3, 4]
    axes = [1]
    keepdims = 0
    output_shape = _reduce_output_shape(input_shape, axes, keepdims)
    model = _make_reduce_model_with_axes_input(
        op_type="ReduceSum",
        input_shape=input_shape,
        output_shape=output_shape,
        axes_shape=[len(axes)],
        keepdims=keepdims,
        dtype=TensorProto.FLOAT,
    )
    rng = np.random.default_rng(0)
    data = rng.standard_normal(input_shape).astype(np.float32)
    outputs = _run_reference(
        model, {"in0": data, "axes": np.array(axes, dtype=np.int64)}
    )
    expected = np.sum(data, axis=tuple(axes), keepdims=bool(keepdims))
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_unique_matches_onnxruntime_without_axis() -> None:
    model = _make_unique_model(
        input_shape=[6],
        output_shapes=([4], [4], [6], [4]),
        dtype=TensorProto.FLOAT,
        sorted_output=0,
    )
    data = np.array([2.0, 1.0, 2.0, 3.0, 1.0, 4.0], dtype=np.float32)
    payload = _compile_and_run_testbench(model, testbench_inputs={"in0": data})
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_outputs = run_ort(session, {"in0": data})
    for output_info, ort_output in zip(model.graph.output, ort_outputs):
        output_payload = payload["outputs"].get(output_info.name)
        assert output_payload is not None
        output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
        output_data = output_data.reshape(ort_output.shape)
        np.testing.assert_array_equal(output_data, ort_output)


_UNIQUE_AXIS_CASES = {
    "2d_axis0": (
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        0,
        ([2, 3], [2], [3], [2]),
    ),
    "3d_axis1": (
        [[[1, 1], [0, 1], [2, 1], [0, 1]], [[1, 1], [0, 1], [2, 1], [0, 1]]],
        1,
        ([2, 3, 2], [3], [4], [3]),
    ),
    "2d_negative_axis": (
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 3.0, 3.0]],
        -1,
        ([3, 2], [2], [3], [2]),
    ),
}


@pytest.mark.parametrize("case", sorted(_UNIQUE_AXIS_CASES))
def test_unique_matches_onnxruntime_with_axis(case: str) -> None:
    values, axis, output_shapes = _UNIQUE_AXIS_CASES[case]
    data = np.array(values, dtype=np.float32)
    model = _make_unique_model(
        input_shape=list(data.shape),
        output_shapes=output_shapes,
        dtype=TensorProto.FLOAT,
        axis=axis,
        sorted_output=1,
    )
    payload = _compile_and_run_testbench(model, testbench_inputs={"in0": data})
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_outputs = run_ort(session, {"in0": data})
    for output_info, ort_output in zip(model.graph.output, ort_outputs):
        output_payload = payload["outputs"].get(output_info.name)
        assert output_payload is not None
        output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
        output_data = output_data.reshape(ort_output.shape)
        np.testing.assert_array_equal(output_data, ort_output)


_UNIQUE_DYNAMIC_CASES = {
    "flat_sorted": ([2.0, 1.0, 1.0, 3.0, 4.0, 3.0], None, 1),
    "flat_unsorted": ([2.0, 1.0, 1.0, 3.0, 4.0, 3.0], None, 0),
    "flat_single_value": ([5.0, 5.0, 5.0], None, 1),
    "axis1_3d": (
        [[[1, 1], [0, 1], [2, 1], [0, 1]], [[1, 1], [0, 1], [2, 1], [0, 1]]],
        1,
        1,
    ),
    "negative_axis": ([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 3.0, 3.0]], -1, 1),
}


@pytest.mark.parametrize("case", sorted(_UNIQUE_DYNAMIC_CASES))
def test_unique_with_data_dependent_output_lengths(case: str) -> None:
    """Outputs declared with unknown length report their extent at runtime."""
    values, axis, sorted_output = _UNIQUE_DYNAMIC_CASES[case]
    data = np.array(values, dtype=np.float32)
    y_shape: list[int | None] = [None]
    if axis is not None:
        y_shape = [*data.shape]
        y_shape[axis] = None
    model = _make_unique_model(
        input_shape=list(data.shape),
        output_shapes=(y_shape, [None], [None], [None]),
        axis=axis,
        sorted_output=sorted_output,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    unique_axis = 0 if axis is None else axis % data.ndim
    assert f"idx_t *y__dim_{unique_axis}" in generated
    assert "idx_t *counts__dim_0" in generated
    assert "inverse_indices__dim" not in generated

    expected = _run_reference(model, {"in0": data})
    payload = _compile_and_run_testbench(model, testbench_inputs={"in0": data})
    for name, reference in expected.items():
        output_payload = payload["outputs"][name]
        assert output_payload["shape"] == list(reference.shape)
        output = decode_testbench_array(output_payload["data"], reference.dtype)
        np.testing.assert_array_equal(output.reshape(reference.shape), reference)


def test_unique_data_dependent_unused_outputs_use_local_extents() -> None:
    """Outputs that are neither graph outputs nor consumed get local extents."""
    graph = helper.make_graph(
        [
            helper.make_node(
                "Unique", ["in0"], ["y", "indices", "inverse_indices", "counts"]
            )
        ],
        "unique_partial_outputs",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 7
    data = np.array([3.0, 1.0, 3.0, 2.0, 1.0], dtype=np.float32)

    generated = Compiler(CompilerOptions()).compile(model)
    assert "idx_t *y__dim_0" in generated
    assert "&tmp" in generated

    payload = _compile_and_run_testbench(model, testbench_inputs={"in0": data})
    assert payload["outputs"]["y"]["shape"] == [3]
    output = decode_testbench_array(payload["outputs"]["y"]["data"], np.float32)
    np.testing.assert_array_equal(output, np.array([1.0, 2.0, 3.0], np.float32))


def test_unique_data_dependent_output_rejects_internal_consumer() -> None:
    graph = helper.make_graph(
        [
            helper.make_node(
                "Unique", ["in0"], ["y", "indices", "inverse_indices", "counts"]
            ),
            helper.make_node("Relu", ["y"], ["out"]),
        ],
        "unique_consumed",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [5])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [None])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 7
    with pytest.raises(CodegenError, match="length is only known at runtime"):
        Compiler(CompilerOptions()).compile(model)


def test_nonzero_inference_stores_values_in_context() -> None:
    model = _make_nonzero_model(
        input_shape=[2, 2],
        output_shape=[2, 3],
        input_dtype=TensorProto.FLOAT,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    op = _lowering("NonZero")(graph, graph.nodes[0])
    assert isinstance(op, NonZeroOp)

    op_ctx = OpContext(GraphContext(graph))
    op.validate(op_ctx)
    op.infer_types(op_ctx)
    op.infer_shapes(op_ctx)

    assert op_ctx.dtype(op.output) == ScalarType.I64
    assert op_ctx.shape(op.output) == (2, 3)


def test_nonzero_op_is_immutable_after_construction() -> None:
    model = _make_nonzero_model(
        input_shape=[2, 2],
        output_shape=[2, 3],
        input_dtype=TensorProto.FLOAT,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    op = _lowering("NonZero")(graph, graph.nodes[0])

    with pytest.raises(FrozenInstanceError):
        op.output = "renamed"


def test_non_max_suppression_inference_uses_context_only() -> None:
    model = _make_non_max_suppression_model()
    graph = import_onnx(model)
    load_lowering_registry()
    op = _lowering("NonMaxSuppression")(graph, graph.nodes[0])
    assert isinstance(op, NonMaxSuppressionOp)

    op_ctx = OpContext(GraphContext(graph))
    op.validate(op_ctx)
    op.infer_types(op_ctx)
    op.infer_shapes(op_ctx)

    assert op_ctx.dtype(op.output) == ScalarType.I64
    assert op_ctx.shape(op.output) == (8, 3)


def test_nonzero_codegen_output_is_stable() -> None:
    model = _make_nonzero_model(
        input_shape=[2, 2],
        output_shape=[2, 3],
        input_dtype=TensorProto.FLOAT,
    )
    compiler = Compiler(CompilerOptions())
    assert compiler.compile(model) == compiler.compile(model)


def test_castlike_matches_onnxruntime() -> None:
    model = _make_castlike_model()
    _run_ort_compare(model)


def test_size_matches_onnxruntime() -> None:
    model = _make_size_model(input_shape=[2, 3, 4])
    _run_ort_compare(model)


def test_nonzero_matches_onnxruntime() -> None:
    model = _make_nonzero_model(
        input_shape=[2, 2],
        output_shape=[2, 3],
        input_dtype=TensorProto.FLOAT,
    )
    inputs = {"input": np.array([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32)}
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_output = run_ort(session, inputs)[0]
    reference_outputs = _run_reference(model, inputs)
    np.testing.assert_array_equal(reference_outputs["output"], ort_output)


def test_expand_matches_onnxruntime() -> None:
    model = _make_expand_model(
        input_shape=[3, 1],
        target_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_range_matches_onnxruntime() -> None:
    model = _make_range_model(
        start=1,
        limit=7,
        delta=2,
        dtype=TensorProto.INT32,
    )
    _run_ort_compare(model)


def test_onehot_matches_onnxruntime() -> None:
    model = _make_onehot_model(
        indices_shape=[2, 3],
        depth=4,
        axis=1,
        indices_dtype=TensorProto.INT64,
        values_dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_cumsum_matches_onnxruntime() -> None:
    model = _make_cumsum_model(
        input_shape=[2, 3],
        axis=1,
        dtype=TensorProto.FLOAT,
        exclusive=True,
        reverse=True,
    )
    _run_ort_compare(model)


def test_cumprod_matches_reference_testbench() -> None:
    model = _make_cumprod_model(
        input_shape=[2, 3],
        axis=1,
        dtype=TensorProto.FLOAT,
        exclusive=True,
        reverse=True,
    )
    _run_reference_testbench_compare(model)


def test_dft_stockham_forward_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[2, 8, 3, 2],
        axis=1,
        dtype=TensorProto.FLOAT,
        dft_length=8,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "stockham radix-4 stage" in generated
    assert "stockham radix-2 stage" in generated
    assert "twiddle_re" in generated
    _run_reference_testbench_compare(model)


def test_dft_stockham_inverse_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[2, 8, 3, 2],
        axis=1,
        dtype=TensorProto.FLOAT,
        dft_length=8,
        inverse=True,
    )
    _run_reference_testbench_compare(model)


def test_dft_onesided_real_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[2, 8, 3, 1],
        axis=1,
        dtype=TensorProto.FLOAT,
        dft_length=8,
        onesided=True,
    )
    _run_reference_testbench_compare(model)


def test_dft_irfft_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[2, 5, 3, 2],
        axis=1,
        dtype=TensorProto.FLOAT,
        dft_length=8,
        inverse=True,
        onesided=True,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "* 1;" in generated
    _run_reference_testbench_compare(model)


def test_dft_fallback_non_power_of_two_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[2, 10, 3, 2],
        axis=1,
        dtype=TensorProto.FLOAT,
        dft_length=10,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "stockham radix-4 stage" not in generated
    assert "stockham radix-2 stage" not in generated
    _run_reference_testbench_compare(model)


def test_dft_opset19_axis_attribute_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[2, 8, 2],
        axis=1,
        dtype=TensorProto.FLOAT,
        include_axis_input=False,
        opset=19,
    )
    _run_reference_testbench_compare(model)


def test_dft_runtime_axis_dispatch_matches_reference() -> None:
    model = _make_dft_model(
        input_shape=[1, 8, 8, 2],
        axis=1,
        dtype=TensorProto.FLOAT,
        include_axis_input=True,
        axis_as_initializer=False,
        opset=20,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "switch (axis)" in generated
    assert "case 0:" in generated
    assert "case 1:" in generated
    assert "case 2:" in generated

    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 8, 8, 2)).astype(np.float32)
    for axis_value in (1, 2, -2):
        axis_data = np.array(axis_value, dtype=np.int64)
        reference = _run_reference(model, {"x": x, "axis": axis_data})["y"]
        payload = _compile_and_run_testbench(
            model,
            testbench_inputs={"x": x, "axis": axis_data},
        )
        output_payload = payload["outputs"]["y"]
        output_data = decode_testbench_array(output_payload["data"], reference.dtype)
        output_data = output_data.reshape(reference.shape)
        np.testing.assert_allclose(
            output_data,
            reference,
            rtol=1e-4,
            atol=1e-5,
        )


def test_split_matches_onnxruntime() -> None:
    model = _make_split_model(
        input_shape=[2, 6],
        split_sizes=[2, 4],
        axis=1,
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_concat_from_sequence_matches_onnxruntime() -> None:
    model = _make_concat_from_sequence_model(axis=1, new_axis=0)
    _run_ort_compare(model)


@pytest.mark.parametrize("case", REARRANGE_ORT_CASES, ids=lambda case: case["name"])
def test_rearrange_ops_match_onnxruntime(case: dict[str, Any]) -> None:
    model = case["model"]()
    _run_ort_compare(model)


@pytest.mark.parametrize("case", REARRANGE_UNIT_CASES, ids=lambda case: case["name"])
def test_rearrange_ops_match_numpy(case: dict[str, Any]) -> None:
    model = case["model"]()
    rng = np.random.default_rng(0)
    input_data = rng.standard_normal(case["input_shape"]).astype(np.float32)
    outputs = _run_reference(model, {case["input_name"]: input_data})
    expected = case["expected"](input_data)
    np.testing.assert_allclose(
        outputs[model.graph.output[0].name],
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_trilu_k_input_matches_numpy() -> None:
    model = _make_trilu_model(
        input_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        upper=False,
        include_k_input=True,
    )
    rng = np.random.default_rng(0)
    input_data = rng.standard_normal((2, 3)).astype(np.float32)
    k = np.array(-1, dtype=np.int64)
    outputs = _run_reference(model, {"input": input_data, "k": k})
    expected = np.tril(input_data, k=int(k))
    np.testing.assert_allclose(
        outputs[model.graph.output[0].name],
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_expand_run_matches_numpy() -> None:
    model = _make_expand_model(
        input_shape=[3, 1],
        target_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
    )
    data = np.arange(3, dtype=np.float32).reshape(3, 1)
    outputs = _run_reference(model, {"input": data})
    expected_shape = _broadcast_shape([3, 1], [2, 3, 4])
    expected = np.broadcast_to(data, expected_shape)
    np.testing.assert_allclose(outputs["output"], expected, rtol=1e-5, atol=1e-6)


def test_range_run_matches_numpy() -> None:
    model = _make_range_model(start=1, limit=7, delta=2, dtype=TensorProto.INT32)
    outputs = _run_reference(model, {})
    expected = np.arange(1, 7, 2, dtype=np.int32)
    np.testing.assert_array_equal(outputs["output"], expected)


def test_random_uniform_run_within_bounds() -> None:
    model = _make_random_uniform_model(
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        low=-0.5,
        high=0.25,
        seed=7.0,
    )
    outputs = _run_reference(model, {})
    out = outputs["output"]
    assert out.shape == (2, 3)
    assert out.dtype == np.float32
    assert np.all(out >= np.float32(-0.5))
    assert np.all(out < np.float32(0.25))


def test_random_uniform_op_compiles() -> None:
    model = _make_random_uniform_model(
        output_shape=[2, 2],
        dtype=TensorProto.FLOAT16,
        low=1.0,
        high=2.0,
        seed=11.0,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "RandomUniform" in generated
    assert "_rng_next_u64" in generated


def test_random_uniform_like_run_within_bounds() -> None:
    model = _make_random_uniform_like_model(
        input_shape=[2, 3],
        input_dtype=TensorProto.INT32,
        output_dtype=TensorProto.FLOAT,
        low=-1.0,
        high=0.5,
        seed=3.0,
    )
    input_data = np.arange(6, dtype=np.int32).reshape(2, 3)
    outputs = _run_reference(model, {"input": input_data})
    out = outputs["output"]
    assert out.shape == (2, 3)
    assert out.dtype == np.float32
    assert np.all(out >= np.float32(-1.0))
    assert np.all(out < np.float32(0.5))


def test_random_uniform_like_op_compiles() -> None:
    model = _make_random_uniform_like_model(
        input_shape=[1, 4],
        input_dtype=TensorProto.FLOAT,
        low=1.0,
        high=2.0,
        seed=9.0,
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "RandomUniformLike" in generated
    assert "_rng_next_u64" in generated


@pytest.mark.parametrize(
    ("axis", "exclusive", "reverse"),
    [
        (0, False, False),
        (1, True, False),
        (-1, True, True),
    ],
)
def test_cumsum_run_matches_numpy(axis: int, exclusive: bool, reverse: bool) -> None:
    model = _make_cumsum_model(
        input_shape=[2, 3],
        axis=axis,
        dtype=TensorProto.FLOAT,
        exclusive=exclusive,
        reverse=reverse,
    )
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 3)).astype(np.float32)
    outputs = _run_reference(model, {"input": data})
    expected = _cumsum_numpy(data, axis=axis, exclusive=exclusive, reverse=reverse)
    np.testing.assert_allclose(outputs["output"], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("axis", "exclusive", "reverse"),
    [
        (0, False, False),
        (1, True, False),
        (-1, True, True),
    ],
)
def test_cumprod_run_matches_numpy(axis: int, exclusive: bool, reverse: bool) -> None:
    model = _make_cumprod_model(
        input_shape=[2, 3],
        axis=axis,
        dtype=TensorProto.FLOAT,
        exclusive=exclusive,
        reverse=reverse,
    )
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 3)).astype(np.float32)
    outputs = _run_reference(model, {"input": data})
    expected = _cumprod_numpy(data, axis=axis, exclusive=exclusive, reverse=reverse)
    np.testing.assert_allclose(outputs["output"], expected, rtol=1e-5, atol=1e-6)


def test_size_run() -> None:
    model = _make_size_model(input_shape=[2, 3, 4])
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    outputs = _run_reference(model, {"in0": data})
    expected = np.array(data.size, dtype=np.int64)
    np.testing.assert_array_equal(outputs["out"], expected)


def test_nonzero_run_matches_numpy() -> None:
    model = _make_nonzero_model(
        input_shape=[2, 2],
        output_shape=[2, 3],
        input_dtype=TensorProto.FLOAT,
    )
    data = np.array([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32)
    outputs = _run_reference(model, {"input": data})
    expected = np.stack(np.nonzero(data), axis=0).astype(np.int64)
    np.testing.assert_array_equal(outputs["output"], expected)


def test_constant_of_shape_run() -> None:
    model = _make_constant_of_shape_model()
    outputs = _run_reference(model, {})
    expected = np.full((2, 3, 4), 1.25, dtype=np.float32)
    np.testing.assert_allclose(outputs["out"], expected)


def test_split_run_matches_numpy() -> None:
    model = _make_split_model(
        input_shape=[2, 6],
        split_sizes=[2, 4],
        axis=1,
        dtype=TensorProto.FLOAT,
    )
    data = np.arange(12, dtype=np.float32).reshape(2, 6)
    outputs = _run_reference(model, {"input": data})
    expected = np.split(data, [2], axis=1)
    np.testing.assert_allclose(outputs["output_0"], expected[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(outputs["output_1"], expected[1], rtol=1e-5, atol=1e-6)


def test_gemm_run_matches_numpy() -> None:
    model = _make_operator_model(
        op_type="Gemm",
        input_shapes=[[3, 2], [4, 3], [4]],
        output_shape=[2, 4],
        dtype=TensorProto.FLOAT,
        attrs={"transA": 1, "transB": 1, "alpha": 0.5, "beta": 1.25},
    )
    a = np.arange(6, dtype=np.float32).reshape(3, 2)
    b = np.arange(12, dtype=np.float32).reshape(4, 3)
    c = np.arange(4, dtype=np.float32)
    outputs = _run_reference(model, {"in0": a, "in1": b, "in2": c})
    expected = 0.5 * (a.T @ b.T) + 1.25 * c
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("case", AVG_POOL_CASES, ids=lambda case: case["name"])
def test_average_pool_matches_onnxruntime(case: dict[str, Any]) -> None:
    output_shape = _average_pool_output_shape(
        case["input_shape"],
        case["kernel_shape"],
        case["strides"],
        case["pads"],
    )
    model = _make_operator_model(
        op_type="AveragePool",
        input_shapes=[case["input_shape"]],
        output_shape=output_shape,
        dtype=TensorProto.FLOAT,
        attrs={
            "kernel_shape": case["kernel_shape"],
            "strides": case["strides"],
            "pads": case["pads"],
            "count_include_pad": case["count_include_pad"],
        },
    )
    _run_ort_compare(model)


def test_average_pool_auto_pad_matches_onnxruntime() -> None:
    input_shape = [1, 1, 5, 5]
    kernel_shape = [3, 3]
    strides = [2, 2]
    auto_pad = "SAME_UPPER"
    output_shape = _average_pool_output_shape_auto_pad(
        input_shape,
        kernel_shape,
        strides,
        auto_pad,
    )
    model = _make_operator_model(
        op_type="AveragePool",
        input_shapes=[input_shape],
        output_shape=output_shape,
        dtype=TensorProto.FLOAT,
        attrs={
            "kernel_shape": kernel_shape,
            "strides": strides,
            "auto_pad": auto_pad,
        },
    )
    _run_ort_compare(model)


def test_global_average_pool_matches_onnxruntime() -> None:
    input_shape = [1, 2, 4, 3]
    model = _make_operator_model(
        op_type="GlobalAveragePool",
        input_shapes=[input_shape],
        output_shape=[input_shape[0], input_shape[1], 1, 1],
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_global_max_pool_matches_onnxruntime() -> None:
    model = _make_global_max_pool_model()
    _run_ort_compare(model)


def test_hardmax_matches_onnxruntime() -> None:
    model = _make_hardmax_model()
    _run_ort_compare(model)


def test_mish_matches_onnxruntime() -> None:
    model = _make_mish_model()
    _run_ort_compare(model)


def test_constant_op_matches_onnxruntime() -> None:
    model = _make_constant_add_model()
    _run_ort_compare(model)


def test_constant_of_shape_matches_onnxruntime() -> None:
    model = _make_constant_of_shape_model()
    _run_ort_compare(model)


def test_compress_matches_onnxruntime_with_axis() -> None:
    model = _make_compress_model(
        data_shape=[3, 4],
        condition_values=np.array([True, False, True], dtype=np.bool_),
        axis=0,
        condition_as_initializer=True,
    )
    _run_ort_compare(model)


def test_compress_matches_onnxruntime_default_axis() -> None:
    model = _make_compress_model(
        data_shape=[2, 3],
        condition_values=np.array(
            [True, False, True, True, False, False], dtype=np.bool_
        ),
        axis=None,
    )
    _run_ort_compare(model)


def test_compress_lowering_axis_defaults_to_none() -> None:
    model = _make_compress_model(
        data_shape=[2, 3],
        condition_values=np.array(
            [True, False, True, False, True, False], dtype=np.bool_
        ),
        axis=None,
        condition_as_initializer=True,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    op = _lowering("Compress")(graph, graph.nodes[0])
    assert isinstance(op, CompressOp)
    assert op.axis is None


def test_gather_elements_matches_onnxruntime() -> None:
    indices_values = np.array([[2, 0, 1], [1, 2, 0]], dtype=np.int64)
    model = _make_gather_elements_model(
        data_shape=[2, 3],
        indices_shape=[2, 3],
        axis=1,
        indices_values=indices_values,
        indices_as_initializer=True,
    )
    _run_ort_compare(model)


def test_gather_matches_onnxruntime() -> None:
    indices_values = np.array([2, 0], dtype=np.int64)
    model = _make_gather_model(
        data_shape=[2, 3, 4],
        indices_shape=[2],
        axis=1,
        indices_values=indices_values,
        indices_as_initializer=True,
    )
    _run_ort_compare(model)


def test_gathernd_matches_onnxruntime() -> None:
    indices_values = np.array([[0, 1], [1, 0]], dtype=np.int64)
    model = _make_gathernd_model(
        data_shape=[2, 2, 2],
        indices_shape=[2, 2],
        indices_values=indices_values,
        indices_as_initializer=True,
    )
    _run_ort_compare(model)


def test_scatter_matches_onnxruntime() -> None:
    model = _make_scatter_model(
        data_shape=[2, 3],
        indices_shape=[2, 3],
        axis=1,
        dtype=TensorProto.FLOAT,
    )
    _run_testbench_compare(model)


def test_scatternd_matches_onnxruntime() -> None:
    indices_values = np.array([[0, 1], [2, 2]], dtype=np.int64)
    model = _make_scatternd_model(
        data_shape=[3, 3],
        indices=indices_values,
        updates_shape=[2],
        dtype=TensorProto.FLOAT,
        reduction="add",
    )
    _run_ort_compare(model)


def test_lower_scatter_elements_shapes() -> None:
    model = _make_scatter_elements_model(
        data_shape=[2, 3],
        indices_shape=[2, 3],
        axis=1,
        dtype=TensorProto.FLOAT,
    )
    graph = import_onnx(model)
    op = lower_scatter_elements(graph, graph.nodes[0])
    assert op.data == "data"
    assert op.indices == "indices"
    assert op.updates == "updates"
    assert op.output == "output"
    assert op.axis == 1
    assert op.reduction == "none"


def test_lower_scatter_elements_reduction() -> None:
    model = _make_scatter_elements_model(
        data_shape=[2, 3],
        indices_shape=[2, 2],
        axis=0,
        dtype=TensorProto.FLOAT,
        reduction="add",
    )
    graph = import_onnx(model)
    op = lower_scatter_elements(graph, graph.nodes[0])
    assert op.axis == 0
    assert op.reduction == "add"


def test_scatter_elements_matches_onnxruntime() -> None:
    model = _make_scatter_elements_model(
        data_shape=[2, 3],
        indices_shape=[2, 3],
        axis=1,
        dtype=TensorProto.FLOAT,
    )
    _run_ort_compare(model)


def test_scatter_elements_add_reduction_matches_onnxruntime() -> None:
    model = _make_scatter_elements_model(
        data_shape=[2, 3],
        indices_shape=[2, 2],
        axis=0,
        dtype=TensorProto.FLOAT,
        reduction="add",
    )
    _run_ort_compare(model)


def test_reshape_op_matches_onnxruntime() -> None:
    model = _make_reshape_model()
    _run_ort_compare(model)


def test_squeeze_op_matches_onnxruntime() -> None:
    model = _make_squeeze_model()
    _run_ort_compare(model)


def test_cast_op_matches_onnxruntime() -> None:
    model = _make_cast_model()
    _run_ort_compare(model)


def test_bitcast_op_matches_reference() -> None:
    model = _make_bitcast_model()
    _run_reference_testbench_compare(model)


def test_resize_tf_half_pixel_for_nn_matches_onnxruntime() -> None:
    model = _make_resize_model(coordinate_transformation_mode="tf_half_pixel_for_nn")
    _run_testbench_compare(model)


def test_resize_op_matches_onnxruntime() -> None:
    model = _make_resize_model()
    _run_testbench_compare(model)


def test_upsample_op_matches_onnxruntime() -> None:
    model = _make_upsample_model()
    _run_testbench_compare(model)


def test_gridsample_op_matches_onnxruntime() -> None:
    model = _make_gridsample_model(
        input_shape=[1, 1, 3, 4],
        grid_shape=[1, 2, 3, 2],
        output_shape=[1, 1, 2, 3],
        mode="linear",
        padding_mode="zeros",
        align_corners=0,
    )
    _run_testbench_compare(model)


@pytest.mark.parametrize("mode", ["avg", "max"])
def test_roialign_op_matches_reference(mode: str) -> None:
    model = _make_roi_align_model(
        input_shape=[2, 2, 8, 8],
        rois=np.array(
            [[1.0, 1.0, 6.0, 6.0], [0.0, 0.0, 7.0, 7.0], [2.0, 1.0, 7.0, 5.0]],
            dtype=np.float32,
        ),
        batch_indices=np.array([0, 1, 0], dtype=np.int64),
        output_height=3,
        output_width=3,
        sampling_ratio=2,
        mode=mode,
        coordinate_transformation_mode="half_pixel",
    )
    _run_reference_testbench_compare(model)


def test_shape_op_matches_onnxruntime() -> None:
    model = _make_shape_model(input_shape=[2, 3, 4])
    _run_ort_compare(model)


def test_shape_slice_op_matches_onnxruntime() -> None:
    model = _make_shape_model(
        input_shape=[2, 3, 4, 5],
        start=1,
        end=3,
        opset=15,
    )
    _run_ort_compare(model)


def test_slice_op_matches_onnxruntime() -> None:
    model = _make_slice_model()
    _run_ort_compare(model)


def test_slice_with_dynamic_batch_compiles() -> None:
    """Slice over a static axis when the input has a symbolic batch dimension.

    The model is an opset-9 Slice that cuts axis=2 (static, size 4 → 2)
    while axis=0 carries the symbolic dim-param "batch".  The compiler must
    not reject this with "Dynamic dims are not supported".
    """
    model = onnx.load(PROJECT_ROOT / "tests/onnx/slice_dynamic_batch.onnx")
    Compiler(CompilerOptions()).compile(model)


@pytest.mark.parametrize("op_type", ["Softmax", "LogSoftmax", "Hardmax"])
def test_axis_normalization_with_dynamic_batch_matches_onnxruntime(
    op_type: str,
) -> None:
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["batch", 32]
    )
    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, ["batch", 32]
    )
    node = helper.make_node(op_type, ["input"], ["output"], axis=1)
    graph = helper.make_graph(
        [node], f"{op_type.lower()}_dynamic_batch", [input_info], [output_info]
    )
    model = helper.make_model_gen_version(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "model.onnx"
        onnx.save_model(model, model_path)
        env = os.environ.copy()
        python_path = str(PROJECT_ROOT / "src")
        if env.get("PYTHONPATH"):
            python_path = f"{python_path}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = python_path
        subprocess.run(
            [
                sys.executable,
                "-m",
                "emx_onnx_cgen",
                "verify",
                str(model_path),
                "--temp-dir-root",
                temp_dir,
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            env=env,
        )


def test_dropout_op_matches_onnxruntime() -> None:
    model = _make_dropout_model()
    _run_ort_compare(model)


def test_lstm_op_matches_onnxruntime() -> None:
    model = _make_lstm_model(
        seq_length=2,
        batch_size=2,
        input_size=3,
        hidden_size=4,
        dtype=TensorProto.FLOAT,
        include_optional_inputs=False,
        include_y=True,
        include_y_h=True,
        include_y_c=False,
        layout=0,
    )
    _run_ort_compare(model)


def test_rnn_op_matches_onnxruntime() -> None:
    model = _make_rnn_model(
        seq_length=2,
        batch_size=2,
        input_size=3,
        hidden_size=4,
        dtype=TensorProto.FLOAT,
        include_optional_inputs=False,
        include_y=True,
        include_y_h=True,
        layout=0,
    )
    _run_ort_compare(model)


def test_unsqueeze_op_matches_onnxruntime() -> None:
    model = _make_unsqueeze_model(input_shape=[2, 3], axes=[-1], opset=13)
    _run_ort_compare(model)


def test_conv_op_matches_onnxruntime() -> None:
    model = _make_conv_model()
    _run_ort_compare(model)


def test_lower_causal_conv_with_state() -> None:
    model = _make_causal_conv_with_state_model(
        with_bias=True,
        with_past_state=True,
        activation="swish",
    )
    graph = import_onnx(model)
    op = _lowering("CausalConvWithState", "com.microsoft")(graph, graph.nodes[0])
    assert op.bias == "bias"
    assert op.past_state == "past_state"
    assert op.kernel_size == 3
    assert op.pad == 2
    assert op.activation == "silu"


def test_lower_causal_conv_with_state_omits_optional_inputs() -> None:
    model = _make_causal_conv_with_state_model()
    graph = import_onnx(model)
    assert len(graph.nodes[0].inputs) == 2
    op = _lowering("CausalConvWithState", "com.microsoft")(graph, graph.nodes[0])
    assert op.bias is None
    assert op.past_state is None


def test_lower_causal_conv_with_state_bias_only() -> None:
    model = _make_causal_conv_with_state_model(with_bias=True)
    graph = import_onnx(model)
    assert len(graph.nodes[0].inputs) == 3
    op = _lowering("CausalConvWithState", "com.microsoft")(graph, graph.nodes[0])
    assert op.bias == "bias"
    assert op.past_state is None


def test_causal_conv_with_state_op_matches_onnxruntime() -> None:
    model = _make_causal_conv_with_state_model(
        with_bias=True,
        with_past_state=True,
        activation="silu",
    )
    _run_testbench_compare(model)


def test_causal_conv_with_state_no_state_op_matches_onnxruntime() -> None:
    model = _make_causal_conv_with_state_model()
    _run_testbench_compare(model)


def test_causal_conv_with_state_decode_op_matches_onnxruntime() -> None:
    model = _make_causal_conv_with_state_model(
        batch=2,
        channels=4,
        seq_len=1,
        kernel_size=4,
        with_bias=True,
        with_past_state=True,
        activation="silu",
    )
    _run_testbench_compare(model)


def test_convinteger_op_matches_onnxruntime() -> None:
    model = _make_convinteger_model(per_channel_zero_point=False)
    _run_testbench_compare(model)


def test_qlinearadd_codegen_smoke() -> None:
    model = _make_qlinearadd_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert "OpType: QLinearAdd" in generated


def test_lower_qlinearconcat() -> None:
    model = _make_qlinearconcat_model(n_inputs=2, axis=1)
    graph = import_onnx(model)
    op = _lowering("QLinearConcat", "com.microsoft")(graph, graph.nodes[0])
    assert op.dtype == ScalarType.U8
    assert op.axis == 1
    assert len(op.inputs) == 2
    assert op.output_shape == (2, 4, 4)  # axis=1: 3+1=4


def test_lower_qlinearconcat_int8() -> None:
    model = _make_qlinearconcat_model(dtype=TensorProto.INT8, n_inputs=3, axis=2)
    graph = import_onnx(model)
    op = _lowering("QLinearConcat", "com.microsoft")(graph, graph.nodes[0])
    assert op.dtype == ScalarType.I8
    assert op.axis == 2
    assert len(op.inputs) == 3


def test_qlinearconcat_codegen_smoke() -> None:
    model = _make_qlinearconcat_model(n_inputs=2, axis=1)
    generated = Compiler(CompilerOptions()).compile(model)
    assert "OpType: QLinearConcat" in generated


def test_qlinearconcat_op_matches_onnxruntime() -> None:
    model = _make_qlinearconcat_model(n_inputs=2, axis=1)
    _run_testbench_compare(model)


def test_qlinearconcat_3inputs_op_matches_onnxruntime() -> None:
    model = _make_qlinearconcat_model(n_inputs=3, axis=1)
    _run_testbench_compare(model)


def test_qlinearconcat_int8_op_matches_onnxruntime() -> None:
    model = _make_qlinearconcat_model(dtype=TensorProto.INT8, n_inputs=2, axis=2)
    _run_testbench_compare(model)


def test_qlinearsoftmax_op_matches_onnxruntime() -> None:
    model = _make_qlinearsoftmax_model()
    _run_testbench_compare(model)


def test_qlinearconv_op_matches_onnxruntime() -> None:
    model = _make_qlinearconv_model(per_channel_weights=True, include_bias=False)
    _run_testbench_compare(model)


def _make_qlinear_global_average_pool_model(
    *,
    input_shape: list[int],
    output_shape: list[int],
    dtype: int,
    channels_last: int,
    x_scale: float = 1.0,
    x_zero: int = 0,
    y_scale: float = 1.0,
    y_zero: int = 0,
) -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("X", dtype, input_shape)
    output_info = helper.make_tensor_value_info("Y", dtype, output_shape)
    x_scale_t = helper.make_tensor(
        "x_scale", TensorProto.FLOAT, dims=[], vals=[x_scale]
    )
    x_zero_t = helper.make_tensor("x_zero_point", dtype, dims=[], vals=[x_zero])
    y_scale_t = helper.make_tensor(
        "y_scale", TensorProto.FLOAT, dims=[], vals=[y_scale]
    )
    y_zero_t = helper.make_tensor("y_zero_point", dtype, dims=[], vals=[y_zero])
    node = helper.make_node(
        "QLinearGlobalAveragePool",
        inputs=["X", "x_scale", "x_zero_point", "y_scale", "y_zero_point"],
        outputs=["Y"],
        domain="com.microsoft",
        channels_last=channels_last,
    )
    graph = helper.make_graph(
        [node],
        "qlinear_global_avg_pool_graph",
        [input_info],
        [output_info],
        initializer=[x_scale_t, x_zero_t, y_scale_t, y_zero_t],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 15),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


@pytest.mark.parametrize(
    "channels_last, input_shape, output_shape, dtype, x_scale, x_zero, y_scale, y_zero",
    [
        (0, [1, 4, 3, 3], [1, 4, 1, 1], TensorProto.UINT8, 0.5, 5, 1.0, 10),
        (1, [1, 3, 3, 4], [1, 1, 1, 4], TensorProto.UINT8, 0.5, 5, 1.0, 10),
        (0, [2, 3, 5, 5], [2, 3, 1, 1], TensorProto.INT8, 1.0, -1, 2.0, 1),
        (1, [2, 5, 5, 3], [2, 1, 1, 3], TensorProto.INT8, 1.0, -1, 2.0, 1),
    ],
    ids=["nchw_uint8", "nhwc_uint8", "nchw_int8", "nhwc_int8"],
)
def test_qlinear_global_average_pool_matches_onnxruntime(
    channels_last: int,
    input_shape: list[int],
    output_shape: list[int],
    dtype: int,
    x_scale: float,
    x_zero: int,
    y_scale: float,
    y_zero: int,
) -> None:
    model = _make_qlinear_global_average_pool_model(
        input_shape=input_shape,
        output_shape=output_shape,
        dtype=dtype,
        channels_last=channels_last,
        x_scale=x_scale,
        x_zero=x_zero,
        y_scale=y_scale,
        y_zero=y_zero,
    )
    _run_testbench_compare(model)


def test_conv_transpose_op_matches_onnxruntime() -> None:
    model = _make_conv_transpose_model()
    _run_ort_compare(model)


def test_conv_transpose_output_shape_op_matches_onnxruntime() -> None:
    model = _make_conv_transpose_with_output_shape_model()
    _run_ort_compare(model)


def test_deform_conv_op_matches_onnxruntime() -> None:
    model = _make_deform_conv_model()
    _run_reference_testbench_compare(model)


def test_deform_conv_with_mask_bias_matches_onnxruntime() -> None:
    model = _make_deform_conv_model(with_mask_bias=True)
    _run_reference_testbench_compare(model)


def test_deform_conv_with_multiple_offset_groups_matches_onnxruntime() -> None:
    model = _make_deform_conv_model(with_multiple_offset_groups=True)
    _run_reference_testbench_compare(model)


@pytest.mark.parametrize(
    "model",
    [
        _make_lp_pool_model(),
        _make_lp_pool_model(
            input_shape=[1, 2, 9],
            kernel_shape=[3],
            strides=[2],
            pads=[1, 1],
            p=3,
        ),
        _make_lp_pool_model(
            input_shape=[1, 1, 5, 6],
            kernel_shape=[3, 2],
            strides=[2, 1],
            auto_pad="SAME_UPPER",
            p=1,
        ),
        _make_lp_pool_model(
            input_shape=[1, 1, 7, 7],
            kernel_shape=[2, 3],
            strides=[2, 2],
            pads=[1, 0, 1, 0],
            dilations=[2, 1],
            ceil_mode=1,
            p=2,
        ),
        _make_lp_pool_model(
            input_shape=[1, 1, 4, 5, 6],
            kernel_shape=[2, 2, 3],
            strides=[1, 2, 2],
            pads=[0, 1, 1, 0, 1, 0],
            p=2,
        ),
    ],
    ids=["2d_basic", "1d", "2d_same_upper", "2d_dilated_ceil", "3d"],
)
def test_lp_pool_matches_onnxruntime(model: onnx.ModelProto) -> None:
    _run_ort_compare(model)


def test_quantize_linear_matches_onnxruntime() -> None:
    model = _make_quantize_linear_model()
    _run_ort_compare(model)


def test_quantize_linear_blocked_matches_onnxruntime() -> None:
    model = _make_quantize_linear_blocked_model()
    _run_ort_compare(model)


def test_dynamic_quantize_linear_matches_onnxruntime() -> None:
    model = _make_dynamic_quantize_linear_model()
    _run_ort_compare(model)


def test_dequantize_linear_int32_matches_onnxruntime() -> None:
    model = _make_dequantize_linear_int32_model()
    _run_ort_compare(model)


def test_dequantize_linear_uint32_codegen_smoke() -> None:
    model = _make_dequantize_linear_uint32_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert "OpType: DequantizeLinear" in generated


def test_batchnorm_op_matches_onnxruntime() -> None:
    model, _ = _make_batchnorm_model()
    _run_ort_compare(model)


def test_batchnorm_training_mode_matches_onnxruntime() -> None:
    model = _make_batchnorm_training_model()
    _run_testbench_compare(model)


def test_instance_normalization_op_matches_onnxruntime() -> None:
    model = _make_instance_normalization_model(input_shape=[1, 3, 2, 2])
    _run_ort_compare(model)


def test_group_normalization_op_matches_onnxruntime() -> None:
    model = _make_group_normalization_model(input_shape=[1, 4, 2, 2], num_groups=2)
    _run_ort_compare(model)


def test_layer_normalization_op_matches_onnxruntime() -> None:
    model = _make_layer_normalization_model(input_shape=[2, 3, 4], axis=1)
    _run_ort_compare(model)


def test_mean_variance_normalization_op_matches_onnxruntime() -> None:
    model = _make_mean_variance_normalization_model(input_shape=[2, 3, 2, 2])
    _run_ort_compare(model)


@pytest.mark.parametrize(
    "run_name",
    [
        pytest.param(
            "MeanVarianceNormalizationCPUTest_Version1_TO_8_run0",
            id="legacy-across-channels-with-variance",
        ),
        pytest.param(
            "MeanVarianceNormalizationCPUTest_Version1_TO_8_run1",
            id="legacy-across-channels-no-variance",
        ),
        pytest.param(
            "MeanVarianceNormalizationCPUTest_Version1_TO_8_run2",
            id="legacy-per-channel-no-variance",
        ),
        pytest.param(
            "MeanVarianceNormalizationCPUTest_Version1_TO_8_run3",
            id="legacy-per-channel-with-variance",
        ),
    ],
)
def test_legacy_mean_variance_normalization_op_matches_onnxruntime(
    run_name: str,
) -> None:
    model_dir = (
        PROJECT_ROOT
        / "emx-ort-test-artifacts-org"
        / "artifacts"
        / "onnxruntime"
        / "test"
        / "contrib_ops"
        / "tensor_op_test"
        / run_name
    )
    model = onnx.load(model_dir / "model.onnx")
    inputs = {
        value_info.name: _load_test_data_tensor(
            model_dir / "test_data_set_0" / f"input_{index}.pb"
        )
        for index, value_info in enumerate(model.graph.input)
    }
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    outputs_payload = payload.get("outputs", {})
    for index, output_info in enumerate(model.graph.output):
        expected = _load_test_data_tensor(
            model_dir / "test_data_set_0" / f"output_{index}.pb"
        )
        output_payload = outputs_payload.get(output_info.name)
        if output_payload is None:
            raise AssertionError(f"Missing output {output_info.name} in testbench data")
        output_data = decode_testbench_array(output_payload["data"], expected.dtype)
        output_data = output_data.reshape(expected.shape)
        if np.issubdtype(expected.dtype, np.floating):
            np.testing.assert_allclose(output_data, expected, rtol=1e-6, atol=1e-6)
        else:
            np.testing.assert_array_equal(output_data, expected)


def test_rms_normalization_op_matches_onnxruntime() -> None:
    model = _make_rms_normalization_model(input_shape=[2, 3, 4], axis=1)
    _run_ort_compare(model)


@pytest.mark.parametrize("case", MAXPOOL_CASES, ids=lambda case: case["name"])
def test_maxpool_op_matches_onnxruntime(case: dict[str, Any]) -> None:
    model = _make_maxpool_model(
        input_shape=case["input_shape"],
        kernel_shape=case["kernel_shape"],
        strides=case["strides"],
        pads=case["pads"],
        ceil_mode=case["ceil_mode"],
    )
    _run_ort_compare(model)


@pytest.mark.parametrize(
    ("input_shape", "kernel_shape", "strides", "pads", "dilations"),
    [
        ([1, 1, 9], [3], [1], [2, 2], [2]),
        ([1, 2, 7, 6], [2, 3], [2, 1], [1, 2, 1, 2], [3, 2]),
        ([1, 1, 5, 5], [3, 3], [2, 2], [2, 1, 2, 1], [1, 1]),
        ([1, 1, 4, 5, 4], [2, 2, 2], [1, 2, 1], [1, 1, 1, 1, 1, 1], [2, 1, 3]),
    ],
)
def test_maxpool_starts_at_the_first_window_position_inside_the_input(
    input_shape, kernel_shape, strides, pads, dilations
) -> None:
    """The running maximum starts at the first element of the window inside
    the input (MaxPoolOp.first_inside), also with padding and dilation."""
    rank = len(kernel_shape)
    output_shape = input_shape[:2] + [
        (
            input_shape[2 + axis]
            + pads[axis]
            + pads[rank + axis]
            - dilations[axis] * (kernel_shape[axis] - 1)
            - 1
        )
        // strides[axis]
        + 1
        for axis in range(rank)
    ]
    node = helper.make_node(
        "MaxPool",
        ["in0"],
        ["out"],
        kernel_shape=kernel_shape,
        strides=strides,
        pads=pads,
        dilations=dilations,
    )
    graph = helper.make_graph(
        [node],
        "maxpool_graph",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, output_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 7
    generated = Compiler(CompilerOptions()).compile(model)
    assert "max_value = -INFINITY" not in generated
    _run_testbench_compare(model)


@pytest.mark.parametrize(
    "with_output_shape", [False, True], ids=["inferred", "explicit"]
)
def test_maxunpool_op_matches_onnxruntime(with_output_shape: bool) -> None:
    model = _make_maxunpool_model(with_output_shape=with_output_shape)
    _run_ort_compare(model)


def test_gather_elements_run_matches_numpy() -> None:
    model = _make_gather_elements_model(
        data_shape=[2, 3],
        indices_shape=[2, 3],
        axis=1,
    )
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    indices = np.array([[2, 0, 1], [-1, 1, 0]], dtype=np.int64)
    outputs = _run_reference(model, {"data": data, "indices": indices})
    expected = np.take_along_axis(data, indices, axis=1)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_gather_run_matches_numpy() -> None:
    model = _make_gather_model(
        data_shape=[2, 3, 4],
        indices_shape=[2, 1],
        axis=2,
    )
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    indices = np.array([[1], [-1]], dtype=np.int64)
    outputs = _run_reference(model, {"data": data, "indices": indices})
    expected = np.take(data, indices, axis=2)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_gathernd_run_matches_numpy() -> None:
    model = _make_gathernd_model(
        data_shape=[2, 3, 4],
        indices_shape=[2, 2, 1],
        batch_dims=1,
    )
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    indices = np.array([[[0], [2]], [[-1], [1]]], dtype=np.int64)
    outputs = _run_reference(model, {"data": data, "indices": indices})
    expected = _gathernd_numpy(data, indices, batch_dims=1)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_dropout_run_matches_numpy() -> None:
    model = _make_dropout_model()
    input_data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    outputs = _run_reference(model, {"in0": input_data})
    np.testing.assert_allclose(outputs["out"], input_data, rtol=1e-6, atol=1e-6)


def test_dropout_mask_run_matches_numpy() -> None:
    model = _make_dropout_model(with_mask_output=True)
    input_data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    outputs = _run_reference(model, {"in0": input_data})
    np.testing.assert_allclose(outputs["out"], input_data, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(
        outputs["mask"], np.ones_like(input_data, dtype=np.bool_)
    )


def test_training_dropout_run_matches_numpy() -> None:
    model = _make_dropout_model(
        with_ratio=True, with_training_mode=True, ratio=0.75, training_mode=True
    )
    input_data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    outputs = _run_reference(model, {"in0": input_data})
    rng = np.random.RandomState(0)
    mask = rng.rand(*input_data.shape) >= 0.75
    expected = input_data * mask / 0.25
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-6, atol=1e-6)


def test_unsqueeze_run_matches_numpy() -> None:
    model = _make_unsqueeze_model(input_shape=[2, 3], axes=[0, 2], opset=11)
    input_data = np.arange(6, dtype=np.float32).reshape(2, 3)
    outputs = _run_reference(model, {"in0": input_data})
    expected = np.expand_dims(np.expand_dims(input_data, axis=0), axis=2)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-6, atol=1e-6)


def test_instance_normalization_run_matches_numpy() -> None:
    model = _make_instance_normalization_model(input_shape=[1, 2, 2, 3])
    data = np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3)
    scale = np.array([1.0, 1.5], dtype=np.float32)
    bias = np.array([0.5, -0.25], dtype=np.float32)
    outputs = _run_reference(model, {"in0": data, "in1": scale, "in2": bias})
    mean = np.mean(data, axis=(2, 3), keepdims=True)
    var = np.mean((data - mean) ** 2, axis=(2, 3), keepdims=True)
    scale_reshaped = scale.reshape(1, 2, 1, 1)
    bias_reshaped = bias.reshape(1, 2, 1, 1)
    expected = (data - mean) / np.sqrt(var + 1e-5) * scale_reshaped + bias_reshaped
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_group_normalization_run_matches_numpy() -> None:
    model = _make_group_normalization_model(input_shape=[1, 4, 2, 2], num_groups=2)
    data = np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2)
    scale = np.array([1.0, 1.5, 0.5, -1.0], dtype=np.float32)
    bias = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float32)
    outputs = _run_reference(model, {"in0": data, "in1": scale, "in2": bias})
    grouped = data.reshape(1, 2, 2, 2, 2)
    mean = np.mean(grouped, axis=(2, 3, 4), keepdims=True)
    var = np.mean((grouped - mean) ** 2, axis=(2, 3, 4), keepdims=True)
    normalized = (grouped - mean) / np.sqrt(var + 1e-5)
    normalized = normalized.reshape(data.shape)
    scale_reshaped = scale.reshape(1, 4, 1, 1)
    bias_reshaped = bias.reshape(1, 4, 1, 1)
    expected = normalized * scale_reshaped + bias_reshaped
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_layer_normalization_run_matches_numpy() -> None:
    model = _make_layer_normalization_model(input_shape=[2, 3, 4], axis=-1)
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    scale = np.linspace(0.5, 1.5, num=4, dtype=np.float32)
    bias = np.linspace(-0.5, 0.5, num=4, dtype=np.float32)
    outputs = _run_reference(model, {"in0": data, "in1": scale, "in2": bias})
    mean = np.mean(data, axis=2, keepdims=True)
    var = np.mean((data - mean) ** 2, axis=2, keepdims=True)
    expected = (data - mean) / np.sqrt(var + 1e-5)
    expected = expected * scale.reshape(1, 1, 4) + bias.reshape(1, 1, 4)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_mean_variance_normalization_run_matches_numpy() -> None:
    model = _make_mean_variance_normalization_model(
        input_shape=[2, 3, 2, 2], axes=[0, 2, 3]
    )
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
    outputs = _run_reference(model, {"in0": data})
    mean = np.mean(data, axis=(0, 2, 3), keepdims=True)
    var = np.mean((data - mean) ** 2, axis=(0, 2, 3), keepdims=True)
    expected = (data - mean) / (np.sqrt(var) + 1e-9)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_rms_normalization_run_matches_numpy() -> None:
    model = _make_rms_normalization_model(input_shape=[2, 3, 4], axis=-1)
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    scale = np.linspace(0.25, 1.0, num=4, dtype=np.float32)
    outputs = _run_reference(model, {"in0": data, "in1": scale})
    mean_square = np.mean(data * data, axis=2, keepdims=True)
    expected = data / np.sqrt(mean_square + 1e-5)
    expected = expected * scale.reshape(1, 1, 4)
    np.testing.assert_allclose(outputs["out"], expected, rtol=1e-5, atol=1e-6)


def test_skip_layer_normalization_op_matches_onnxruntime() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4], skip_shape=[2, 3, 4]
    )
    _run_testbench_compare(model)


def test_skip_layer_normalization_no_beta_op_matches_onnxruntime() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4], skip_shape=[2, 3, 4], with_beta=False
    )
    _run_testbench_compare(model)


def test_skip_layer_normalization_with_bias_op_matches_onnxruntime() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4], skip_shape=[2, 3, 4], with_bias=True
    )
    _run_testbench_compare(model)


def test_skip_layer_normalization_with_skip_output_op_matches_onnxruntime() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4],
        skip_shape=[2, 3, 4],
        with_bias=True,
        with_skip_output=True,
    )
    _run_testbench_compare(model)


def test_skip_layer_normalization_broadcast_skip_op_matches_onnxruntime() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4], skip_shape=[1, 3, 4]
    )
    _run_testbench_compare(model)


def test_skip_layer_normalization_run_matches_numpy() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4], skip_shape=[2, 3, 4]
    )
    rng = np.random.default_rng(0)
    data = rng.normal(size=(2, 3, 4)).astype(np.float32)
    skip = rng.normal(size=(2, 3, 4)).astype(np.float32)
    gamma = rng.normal(size=(4,)).astype(np.float32)
    beta = rng.normal(size=(4,)).astype(np.float32)
    payload = _compile_and_run_testbench(
        model,
        testbench_inputs={"input": data, "skip": skip, "gamma": gamma, "beta": beta},
    )
    output_data = decode_testbench_array(
        payload["outputs"]["output"]["data"], np.float32
    ).reshape(2, 3, 4)
    x = data.astype(np.float64) + skip.astype(np.float64)
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    expected = ((x - mean) / np.sqrt(var + 1e-12)) * gamma + beta
    np.testing.assert_allclose(
        output_data, expected.astype(np.float32), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"with_bias": True},
        {"with_bias": True, "with_skip_output": True},
        {"skip_shape": [1, 3, 4]},
        {"input_shape": [3, 4], "skip_shape": [3, 4], "epsilon": 1e-6},
    ],
    ids=["plain", "bias", "skip_output", "broadcast_skip", "token_count"],
)
def test_skip_simplified_layer_normalization_matches_onnxruntime(
    options: dict[str, Any],
) -> None:
    shapes: dict[str, Any] = {"input_shape": [2, 3, 4], "skip_shape": [2, 3, 4]}
    model = _make_skip_layer_normalization_model(
        **{**shapes, **options}, with_beta=False, simplified=True
    )
    _run_testbench_compare(model)


_NORM_DTYPE_TOLERANCES = {
    "float16": (TensorProto.FLOAT16, 2e-3, 2e-3),
    "double": (TensorProto.DOUBLE, 1e-10, 1e-12),
}


# ORT's SkipSimplifiedLayerNormalization schema accepts float and float16 only.
@pytest.mark.parametrize("dtype_name", ["float16"])
def test_skip_simplified_layer_normalization_dtypes_match_onnxruntime(
    dtype_name: str,
) -> None:
    dtype, rtol, atol = _NORM_DTYPE_TOLERANCES[dtype_name]
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 64],
        skip_shape=[2, 3, 64],
        with_beta=False,
        with_bias=True,
        simplified=True,
        dtype=dtype,
    )
    _run_testbench_compare(model, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype_name", sorted(_NORM_DTYPE_TOLERANCES))
def test_simplified_layer_normalization_dtypes_match_onnxruntime(
    dtype_name: str,
) -> None:
    dtype, rtol, atol = _NORM_DTYPE_TOLERANCES[dtype_name]
    model = _make_simplified_layer_normalization_model(
        input_shape=[2, 3, 64], dtype=dtype
    )
    _run_testbench_compare(model, rtol=rtol, atol=atol)


def test_simplified_layer_normalization_fp16_sums_squares_in_float() -> None:
    # The sum of squares exceeds the fp16 maximum (65504); ORT stashes in float.
    model = _make_simplified_layer_normalization_model(
        input_shape=[2, 1024], dtype=TensorProto.FLOAT16
    )
    rng = np.random.default_rng(0)
    inputs = {
        "in0": (rng.normal(size=(2, 1024)) * 16).astype(np.float16),
        "scale": rng.normal(size=(1024,)).astype(np.float16),
    }
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (expected,) = run_ort(session, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    output = decode_testbench_array(
        payload["outputs"]["out"]["data"], np.float16
    ).reshape(2, 1024)
    np.testing.assert_allclose(output, expected, rtol=2e-3, atol=2e-3)


def test_skip_simplified_layer_normalization_rejects_a_fifth_input() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4],
        skip_shape=[2, 3, 4],
        with_beta=False,
        with_bias=True,
        simplified=True,
    )
    model.graph.node[0].input.append("bias")
    with pytest.raises(UnsupportedOpError, match="at most 4 inputs"):
        Compiler().compile(model)


def test_skip_simplified_layer_normalization_run_matches_numpy() -> None:
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4],
        skip_shape=[2, 3, 4],
        with_beta=False,
        with_bias=True,
        simplified=True,
    )
    rng = np.random.default_rng(0)
    data = rng.normal(size=(2, 3, 4)).astype(np.float32)
    skip = rng.normal(size=(2, 3, 4)).astype(np.float32)
    gamma = rng.normal(size=(4,)).astype(np.float32)
    bias = rng.normal(size=(4,)).astype(np.float32)
    payload = _compile_and_run_testbench(
        model,
        testbench_inputs={"input": data, "skip": skip, "gamma": gamma, "bias": bias},
    )
    output_data = decode_testbench_array(
        payload["outputs"]["output"]["data"], np.float32
    ).reshape(2, 3, 4)
    x = data.astype(np.float64) + skip.astype(np.float64) + bias
    mean_square = np.mean(x * x, axis=-1, keepdims=True)
    expected = x / np.sqrt(mean_square + 1e-12) * gamma
    np.testing.assert_allclose(
        output_data, expected.astype(np.float32), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("op_type", ["SkipLayerNormalization", "SkipSimplified"])
def test_skip_layer_normalization_rejects_training_outputs(op_type: str) -> None:
    simplified = op_type == "SkipSimplified"
    model = _make_skip_layer_normalization_model(
        input_shape=[2, 3, 4],
        skip_shape=[2, 3, 4],
        with_beta=False,
        simplified=simplified,
    )
    node = model.graph.node[0]
    node.output.extend(["mean"])
    model.graph.output.append(
        helper.make_tensor_value_info("mean", TensorProto.FLOAT, [2, 3, 1])
    )
    with pytest.raises(UnsupportedOpError, match=r"output 1 \(mean\)"):
        Compiler().compile(model)


@pytest.mark.parametrize(
    "options",
    [{}, {"axis": 1, "epsilon": 1e-6}, {"input_shape": [2, 8]}],
    ids=["last_axis", "two_axes", "rank2"],
)
def test_simplified_layer_normalization_matches_onnxruntime(
    options: dict[str, Any],
) -> None:
    kwargs: dict[str, Any] = {"input_shape": [2, 3, 4], **options}
    model = _make_simplified_layer_normalization_model(**kwargs)
    _run_testbench_compare(model)


def test_untyped_simplified_norm_outputs_get_the_input_type() -> None:
    """ONNX shape inference leaves outputs of ORT contrib ops untyped."""

    hidden = [2, 3, 4]
    nodes = [
        helper.make_node("SimplifiedLayerNormalization", ["in0", "scale"], ["n0"]),
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            ["n0", "in0", "scale"],
            ["n1", "", "", "sum"],
            domain="com.microsoft",
        ),
        helper.make_node("Add", ["n1", "sum"], ["out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "untyped_norm_outputs",
        [
            helper.make_tensor_value_info("in0", TensorProto.FLOAT, hidden),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, [4]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, hidden)],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 14),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    _run_testbench_compare(model)


def test_simplified_layer_normalization_rejects_inv_std_output() -> None:
    model = _make_simplified_layer_normalization_model(
        input_shape=[2, 3, 4], with_inv_std_output=True
    )
    with pytest.raises(UnsupportedOpError, match="inv_std_var"):
        Compiler().compile(model)


def test_softmax_uses_legacy_axis_semantics_before_opset13() -> None:
    model = _make_operator_model(
        op_type="Softmax",
        input_shapes=[[2, 3, 4]],
        output_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=11,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    op = _lowering("Softmax")(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_shapes(op_ctx)

    assert op.use_legacy_axis_semantics is True
    assert op_ctx.require_derived(op, "outer") == 2
    assert op_ctx.require_derived(op, "axis_size") == 12
    assert op_ctx.require_derived(op, "inner") == 1


def test_softmax_uses_axis_dimension_from_opset13() -> None:
    model = _make_operator_model(
        op_type="Softmax",
        input_shapes=[[2, 3, 4]],
        output_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=13,
    )
    graph = import_onnx(model)
    load_lowering_registry()
    op = _lowering("Softmax")(graph, graph.nodes[0])
    op_ctx = OpContext(GraphContext(graph))
    op.infer_shapes(op_ctx)

    assert op.use_legacy_axis_semantics is False
    assert op_ctx.require_derived(op, "outer") == 2
    assert op_ctx.require_derived(op, "axis_size") == 3
    assert op_ctx.require_derived(op, "inner") == 4


def test_lower_hardsigmoid_accepts_custom_alpha_beta() -> None:
    model = _make_operator_model(
        op_type="HardSigmoid",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"alpha": 0.25, "beta": 0.4},
    )
    graph = import_onnx(model)
    load_lowering_registry()

    op = _lowering("HardSigmoid")(graph, graph.nodes[0])

    assert op.function == ScalarFunction.HARDSIGMOID
    assert op.params == pytest.approx((0.25, 0.4))


def test_lower_hardsigmoid_rejects_integer_input() -> None:
    model = _make_operator_model(
        op_type="HardSigmoid",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.INT32,
    )
    graph = import_onnx(model)
    load_lowering_registry()

    with pytest.raises(UnsupportedOpError, match="floating-point inputs"):
        _lowering("HardSigmoid")(graph, graph.nodes[0])


def test_lower_thresholded_relu_accepts_custom_alpha() -> None:
    model = _make_operator_model(
        op_type="ThresholdedRelu",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"alpha": 0.25},
    )
    graph = import_onnx(model)
    load_lowering_registry()

    op = _lowering("ThresholdedRelu")(graph, graph.nodes[0])

    assert op.function == ScalarFunction.THRESHOLDED_RELU
    assert op.params == pytest.approx((0.25,))


def test_lower_thresholded_relu_rejects_integer_input() -> None:
    model = _make_operator_model(
        op_type="ThresholdedRelu",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.INT32,
    )
    graph = import_onnx(model)
    load_lowering_registry()

    with pytest.raises(UnsupportedOpError, match="floating-point inputs"):
        _lowering("ThresholdedRelu")(graph, graph.nodes[0])


def test_lower_binarizer_accepts_custom_threshold() -> None:
    model = _make_binarizer_model(
        input_shape=[2, 3],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        threshold=0.25,
    )
    graph = import_onnx(model)
    load_lowering_registry()

    op = _lowering("Binarizer", "ai.onnx.ml")(graph, graph.nodes[0])

    assert op.function == ScalarFunction.BINARIZER
    assert op.params == pytest.approx((0.25,))


def test_lower_binarizer_rejects_unsupported_dtype() -> None:
    model = _make_binarizer_model(
        input_shape=[2, 3],
        output_shape=[2, 3],
        dtype=TensorProto.INT16,
    )
    graph = import_onnx(model)
    load_lowering_registry()

    with pytest.raises(
        UnsupportedOpError, match="only supports float, int32, and int64"
    ):
        _lowering("Binarizer", "ai.onnx.ml")(graph, graph.nodes[0])


def test_array_feature_extractor_lowering() -> None:
    model = _make_array_feature_extractor_model(
        data_shape=[3, 4],
        indices_shape=[2],
        output_shape=[3, 2],
    )
    graph = import_onnx(model)
    load_lowering_registry()
    lowering = _lowering("ArrayFeatureExtractor", "ai.onnx.ml")
    op = lowering(graph, graph.nodes[0])
    assert op.data == "in0"
    assert op.indices == "in1"
    assert op.output == "out"


def test_array_feature_extractor_codegen_emits_index_projection() -> None:
    model = _make_array_feature_extractor_model(
        data_shape=[3, 4],
        indices_shape=[2],
        output_shape=[3, 2],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert "feature_index" in generated
    assert "flat_index" in generated


def test_array_feature_extractor_reference_compare() -> None:
    model = _make_array_feature_extractor_model(
        data_shape=[3, 4],
        indices_shape=[2],
        output_shape=[3, 2],
    )
    _run_reference_testbench_compare(model)


def test_array_feature_extractor_of_a_vector_gives_one_row() -> None:
    model = _make_array_feature_extractor_model(
        data_shape=[5],
        indices_shape=[2, 2],
        output_shape=[1, 4],
    )
    _run_reference_testbench_compare(model)


def _make_fused_matmul_model(
    *,
    input_a_shape: list[int],
    input_b_shape: list[int],
    output_shape: list[int],
    attrs: dict[str, Any] | None = None,
    dtype: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    input_a = helper.make_tensor_value_info("in0", dtype, input_a_shape)
    input_b = helper.make_tensor_value_info("in1", dtype, input_b_shape)
    output = helper.make_tensor_value_info("out", dtype, output_shape)
    node = helper.make_node(
        "FusedMatMul",
        inputs=["in0", "in1"],
        outputs=["out"],
        domain="com.microsoft",
        **(attrs or {}),
    )
    graph = helper.make_graph([node], "fusedmatmul_graph", [input_a, input_b], [output])
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 13),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_fused_matmul_basic_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3],
        input_b_shape=[3, 4],
        output_shape=[2, 4],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_trans_a_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[3, 2],
        input_b_shape=[3, 4],
        output_shape=[2, 4],
        attrs={"transA": 1},
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_trans_b_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3],
        input_b_shape=[4, 3],
        output_shape=[2, 4],
        attrs={"transB": 1},
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_alpha_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3],
        input_b_shape=[3, 4],
        output_shape=[2, 4],
        attrs={"alpha": 0.5},
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_trans_a_and_b_with_alpha_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[3, 2],
        input_b_shape=[4, 3],
        output_shape=[2, 4],
        attrs={"transA": 1, "transB": 1, "alpha": 2.0},
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_batched_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3, 4],
        input_b_shape=[2, 4, 5],
        output_shape=[2, 3, 5],
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_batched_trans_a_compiles() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 4, 3],
        input_b_shape=[2, 4, 5],
        output_shape=[2, 3, 5],
        attrs={"transA": 1},
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_batched_trans_batch_a_compiles() -> None:
    # A(4,3,2,5) with transBatchA: cyclic -> (3,2,4,5) x B(3,2,5,6) -> (3,2,4,6)
    model = _make_fused_matmul_model(
        input_a_shape=[4, 3, 2, 5],
        input_b_shape=[3, 2, 5, 6],
        output_shape=[3, 2, 4, 6],
        attrs={"transBatchA": 1},
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_fused_matmul_basic_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3],
        input_b_shape=[3, 4],
        output_shape=[2, 4],
    )
    _run_testbench_compare(model)


def test_fused_matmul_trans_a_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[3, 2],
        input_b_shape=[3, 4],
        output_shape=[2, 4],
        attrs={"transA": 1},
    )
    _run_testbench_compare(model)


def test_fused_matmul_trans_b_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3],
        input_b_shape=[4, 3],
        output_shape=[2, 4],
        attrs={"transB": 1},
    )
    _run_testbench_compare(model)


def test_fused_matmul_alpha_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3],
        input_b_shape=[3, 4],
        output_shape=[2, 4],
        attrs={"alpha": 0.5},
    )
    _run_testbench_compare(model)


def test_fused_matmul_trans_a_b_alpha_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[3, 2],
        input_b_shape=[4, 3],
        output_shape=[2, 4],
        attrs={"transA": 1, "transB": 1, "alpha": 2.0},
    )
    _run_testbench_compare(model)


def test_fused_matmul_batched_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3, 4],
        input_b_shape=[2, 4, 5],
        output_shape=[2, 3, 5],
    )
    _run_testbench_compare(model)


def test_fused_matmul_batched_trans_a_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 4, 3],
        input_b_shape=[2, 4, 5],
        output_shape=[2, 3, 5],
        attrs={"transA": 1},
    )
    _run_testbench_compare(model)


def test_fused_matmul_batched_broadcast_testbench() -> None:
    model = _make_fused_matmul_model(
        input_a_shape=[2, 3, 4],
        input_b_shape=[4, 5],
        output_shape=[2, 3, 5],
    )
    _run_testbench_compare(model)


def test_fused_matmul_batched_trans_batch_a_testbench() -> None:
    # A(4,3,2,5) with transBatchA: cyclic -> (3,2,4,5) x B(3,2,5,6) -> (3,2,4,6)
    model = _make_fused_matmul_model(
        input_a_shape=[4, 3, 2, 5],
        input_b_shape=[3, 2, 5, 6],
        output_shape=[3, 2, 4, 6],
        attrs={"transBatchA": 1},
    )
    rng = np.random.default_rng(42)
    a = rng.standard_normal((4, 3, 2, 5)).astype(np.float32)
    b = rng.standard_normal((3, 2, 5, 6)).astype(np.float32)
    # transBatchA applies cyclic rotation of all dims except last:
    # A_eff = A.transpose(1, 2, 0, 3)  i.e. (4,3,2,5) -> (3,2,4,5)
    a_eff = a.transpose(1, 2, 0, 3)
    expected = np.matmul(a_eff, b)
    payload = _compile_and_run_testbench(model, testbench_inputs={"in0": a, "in1": b})
    output_data = decode_testbench_array(
        payload["outputs"]["out"]["data"], expected.dtype
    )
    output_data = output_data.reshape(expected.shape)
    np.testing.assert_allclose(output_data, expected, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# DynamicQuantizeMatMul tests
# ---------------------------------------------------------------------------


def _make_dynamic_quantize_matmul_model(
    m: int = 4,
    k: int = 8,
    n: int = 6,
    b_dtype: int = TensorProto.UINT8,
    b_scale_per_column: bool = False,
    with_b_zero: bool = False,
    b_zero_per_column: bool = False,
    with_bias: bool = False,
) -> onnx.ModelProto:
    """Build a com.microsoft::DynamicQuantizeMatMul model."""
    rng = np.random.default_rng(42)
    a_info = helper.make_tensor_value_info("A", TensorProto.FLOAT, [m, k])
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])

    b_scale_shape = [n] if b_scale_per_column else [1]
    b_scale_vals = rng.uniform(0.005, 0.02, size=b_scale_shape).astype(np.float32)
    b_scale_tensor = helper.make_tensor(
        "b_scale", TensorProto.FLOAT, dims=b_scale_shape, vals=b_scale_vals.tolist()
    )

    b_vals = rng.integers(0, 128, size=(k, n), dtype=np.uint8)
    b_np_dtype = np.uint8 if b_dtype == TensorProto.UINT8 else np.int8
    if b_np_dtype == np.int8:
        b_vals = (b_vals - 64).astype(np.int8)
    b_tensor = helper.make_tensor(
        "B", b_dtype, dims=[k, n], vals=b_vals.flatten().tolist()
    )

    inputs = ["A", "B", "b_scale"]

    # b_zero_point
    b_zero_tensor = None
    if with_b_zero:
        b_zero_shape = [n] if b_zero_per_column else [1]
        b_zero_val = 10
        b_zero_vals = [b_zero_val] * (n if b_zero_per_column else 1)
        b_zero_np = np.array(b_zero_vals, dtype=b_np_dtype)
        b_zero_tensor = helper.make_tensor(
            "b_zero", b_dtype, dims=b_zero_shape, vals=b_zero_np.tolist()
        )
        inputs.append("b_zero")
    else:
        inputs.append("")

    # bias
    bias_tensor = None
    if with_bias:
        bias_vals = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
        bias_tensor = helper.make_tensor(
            "bias", TensorProto.FLOAT, dims=[n], vals=bias_vals.tolist()
        )
        inputs.append("bias")
    else:
        inputs.append("")

    node = helper.make_node(
        "DynamicQuantizeMatMul",
        inputs=inputs,
        outputs=["Y"],
        domain="com.microsoft",
    )
    initializers = [b_tensor, b_scale_tensor]
    if b_zero_tensor is not None:
        initializers.append(b_zero_tensor)
    if bias_tensor is not None:
        initializers.append(bias_tensor)

    graph = helper.make_graph(
        [node],
        "dynamic_quantize_matmul_graph",
        [a_info],
        [output],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 18),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def _make_matmul_nbits_model(
    *,
    m: int = 2,
    k: int = 17,
    n: int = 3,
    bits: int = 4,
    block_size: int = 8,
    g_idx_values: np.ndarray | None = None,
) -> onnx.ModelProto:
    a_info = helper.make_tensor_value_info("A", TensorProto.FLOAT, [m, k])
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])

    n_blocks_per_col = math.ceil(k / block_size)
    blob_size = block_size * bits // 8
    b_values = np.arange(n * n_blocks_per_col * blob_size, dtype=np.uint8).reshape(
        n, n_blocks_per_col, blob_size
    )
    scales = np.linspace(0.25, 1.0, num=n * n_blocks_per_col, dtype=np.float32).reshape(
        n, n_blocks_per_col
    )
    if g_idx_values is None:
        g_idx_values = np.repeat(
            np.arange(n_blocks_per_col, dtype=np.int32), block_size
        )
    g_idx_values = np.asarray(g_idx_values, dtype=np.int32)

    node = helper.make_node(
        "MatMulNBits",
        inputs=["A", "B", "scales", "", "g_idx", ""],
        outputs=["Y"],
        domain="com.microsoft",
        K=k,
        N=n,
        bits=bits,
        block_size=block_size,
    )
    graph = helper.make_graph(
        [node],
        "matmul_nbits_graph",
        [a_info],
        [output],
        initializer=[
            numpy_helper.from_array(b_values, name="B"),
            numpy_helper.from_array(scales, name="scales"),
            numpy_helper.from_array(g_idx_values, name="g_idx"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[
            helper.make_operatorsetid("", 18),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_dynamic_quantize_matmul_uint8_compiles() -> None:
    model = _make_dynamic_quantize_matmul_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_dynamic_quantize_matmul_int8_compiles() -> None:
    model = _make_dynamic_quantize_matmul_model(b_dtype=TensorProto.INT8)
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_dynamic_quantize_matmul_per_column_scale_compiles() -> None:
    model = _make_dynamic_quantize_matmul_model(b_scale_per_column=True)
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_dynamic_quantize_matmul_with_b_zero_point_compiles() -> None:
    model = _make_dynamic_quantize_matmul_model(with_b_zero=True)
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_dynamic_quantize_matmul_with_bias_compiles() -> None:
    model = _make_dynamic_quantize_matmul_model(with_bias=True)
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_dynamic_quantize_matmul_per_column_b_zero_compiles() -> None:
    model = _make_dynamic_quantize_matmul_model(
        b_scale_per_column=True, with_b_zero=True, b_zero_per_column=True
    )
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_dynamic_quantize_matmul_uint8_testbench() -> None:
    model = _make_dynamic_quantize_matmul_model()
    _run_testbench_compare(model)


def test_dynamic_quantize_matmul_int8_testbench() -> None:
    model = _make_dynamic_quantize_matmul_model(b_dtype=TensorProto.INT8)
    _run_testbench_compare(model)


def test_dynamic_quantize_matmul_per_column_scale_testbench() -> None:
    model = _make_dynamic_quantize_matmul_model(b_scale_per_column=True)
    _run_testbench_compare(model)


def test_dynamic_quantize_matmul_with_b_zero_and_bias_testbench() -> None:
    model = _make_dynamic_quantize_matmul_model(with_b_zero=True, with_bias=True)
    _run_testbench_compare(model)


def test_dynamic_quantize_matmul_per_column_b_zero_testbench() -> None:
    model = _make_dynamic_quantize_matmul_model(
        b_scale_per_column=True, with_b_zero=True, b_zero_per_column=True
    )
    _run_testbench_compare(model)


def test_lower_matmul_nbits_accepts_canonical_g_idx() -> None:
    model = _make_matmul_nbits_model()
    graph = import_onnx(model)
    op = lower_matmul_nbits(graph, graph.nodes[0])
    assert op.input0 == "A"
    assert op.input1 == "B"
    assert op.scales == "scales"
    assert op.output == "Y"
    assert op.n_blocks_per_col == 3
    assert op.output_shape == (2, 3)
    assert op.zero_points is None
    assert op.bias is None


def test_lower_matmul_nbits_rejects_noncanonical_g_idx() -> None:
    g_idx_values = np.repeat(np.arange(3, dtype=np.int32), 8)
    g_idx_values[3] = 1
    model = _make_matmul_nbits_model(g_idx_values=g_idx_values)
    graph = import_onnx(model)
    with pytest.raises(UnsupportedOpError, match="only supports canonical g_idx"):
        lower_matmul_nbits(graph, graph.nodes[0])


def test_matmul_nbits_with_canonical_g_idx_compiles() -> None:
    model = _make_matmul_nbits_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


_MOE_CASES = {
    # activation, k, normalize_routing_weights, transposed weights
    "relu_k1_transposed": ("relu", 1, 0, True),
    "gelu_k2_normalized_transposed": ("gelu", 2, 1, True),
    "silu_k2_legacy": ("silu", 2, 0, False),
    "identity_k2_normalized_legacy": ("identity", 2, 1, False),
}


@pytest.mark.parametrize("case", sorted(_MOE_CASES))
def test_moe_activations_match_onnxruntime(case: str) -> None:
    """com.microsoft::MoE: activations, softmax routing and both weight layouts."""
    activation, k, normalize, transposed = _MOE_CASES[case]
    batch, hidden, inter, experts = 3, 4, 6, 3
    fc1_shape = [experts, inter, hidden] if transposed else [experts, hidden, inter]
    fc2_shape = [experts, hidden, inter] if transposed else [experts, inter, hidden]
    shapes = {
        "input": [batch, hidden],
        "router_probs": [batch, experts],
        "fc1_experts_weights": fc1_shape,
        "fc1_experts_bias": [experts, inter],
        "fc2_experts_weights": fc2_shape,
        "fc2_experts_bias": [experts, hidden],
    }
    graph = helper.make_graph(
        [
            helper.make_node(
                "MoE",
                list(shapes),
                ["output"],
                domain="com.microsoft",
                activation_type=activation,
                k=k,
                normalize_routing_weights=normalize,
            )
        ],
        "moe_graph",
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in shapes.items()
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch, hidden])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    rng = np.random.default_rng(3)
    feeds = {
        name: rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        for name, shape in shapes.items()
    }
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (expected,) = run_ort(session, feeds)

    payload = _compile_and_run_testbench(model, testbench_inputs=feeds)
    output = decode_testbench_array(payload["outputs"]["output"]["data"], np.float32)
    np.testing.assert_allclose(
        output.reshape(expected.shape), expected, rtol=1e-5, atol=1e-6
    )


# ---------------------------------------------------------------------------
# QMoE
# ---------------------------------------------------------------------------


def _make_qmoe_model(
    *,
    batch: int = 2,
    model_dim: int = 16,
    num_experts: int = 2,
    fc1_out_size: int = 32,
    k: int = 2,
    normalize_routing_weights: int = 0,
    with_fc1_bias: bool = False,
    with_fc2_bias: bool = True,
    with_router_weights: bool = True,
) -> onnx.ModelProto:
    """Build a minimal com.microsoft::QMoE model with FLOAT16 input and UINT8 weights."""
    fc2_in_size = fc1_out_size // 2

    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT16, [batch, model_dim]
    )
    router_probs_info = helper.make_tensor_value_info(
        "router_probs", TensorProto.FLOAT16, [batch, num_experts]
    )
    fc1_w_info = helper.make_tensor_value_info(
        "fc1_experts_weights", TensorProto.UINT8, [num_experts, fc1_out_size, model_dim]
    )
    fc1_s_info = helper.make_tensor_value_info(
        "fc1_scales", TensorProto.FLOAT, [num_experts, fc1_out_size]
    )
    fc2_w_info = helper.make_tensor_value_info(
        "fc2_experts_weights", TensorProto.UINT8, [num_experts, fc2_in_size, model_dim]
    )
    fc2_s_info = helper.make_tensor_value_info(
        "fc2_scales", TensorProto.FLOAT, [num_experts, fc2_in_size]
    )

    graph_inputs = [input_info, router_probs_info, fc1_w_info, fc1_s_info]
    node_inputs = [
        "input",
        "router_probs",
        "fc1_experts_weights",
        "fc1_scales",
    ]

    # position 4: fc1_bias (optional)
    if with_fc1_bias:
        fc1_b_info = helper.make_tensor_value_info(
            "fc1_experts_bias", TensorProto.FLOAT16, [num_experts, fc1_out_size]
        )
        graph_inputs.append(fc1_b_info)
        node_inputs.append("fc1_experts_bias")
    else:
        node_inputs.append("")

    graph_inputs.extend([fc2_w_info, fc2_s_info])
    node_inputs.extend(["fc2_experts_weights", "fc2_scales"])

    # position 7: fc2_bias (optional)
    if with_fc2_bias:
        fc2_b_info = helper.make_tensor_value_info(
            "fc2_experts_bias", TensorProto.FLOAT16, [num_experts, model_dim]
        )
        graph_inputs.append(fc2_b_info)
        node_inputs.append("fc2_experts_bias")
    else:
        node_inputs.append("")

    # positions 8-13: reserved, absent
    for _ in range(6):
        node_inputs.append("")

    # position 14: router_weights (optional)
    if with_router_weights:
        rw_info = helper.make_tensor_value_info(
            "router_weights", TensorProto.FLOAT16, [batch, num_experts]
        )
        graph_inputs.append(rw_info)
        node_inputs.append("router_weights")

    output_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT16, [batch, model_dim]
    )
    node = helper.make_node(
        "QMoE",
        inputs=node_inputs,
        outputs=["output"],
        domain="com.microsoft",
        k=k,
        normalize_routing_weights=normalize_routing_weights,
        activation_type="swiglu",
        swiglu_fusion=1,
        activation_alpha=1.0,
        activation_beta=0.0,
        expert_weight_bits=8,
        use_sparse_mixer=0,
    )
    graph = helper.make_graph(
        [node],
        "qmoe_graph",
        graph_inputs,
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 7
    return model


def test_lower_qmoe_produces_correct_op() -> None:
    from emx_onnx_cgen.ir.ops import QMoEOp
    from emx_onnx_cgen.lowering.qmoe import lower_qmoe

    model = _make_qmoe_model(
        batch=2,
        model_dim=16,
        num_experts=2,
        fc1_out_size=32,
        k=2,
        normalize_routing_weights=0,
        with_fc2_bias=True,
        with_router_weights=True,
    )
    graph = import_onnx(model)
    op = lower_qmoe(graph, graph.nodes[0])
    assert isinstance(op, QMoEOp)
    assert op.batch == 2
    assert op.model_dim == 16
    assert op.num_experts == 2
    assert op.fc1_out_size == 32
    assert op.fc2_in_size == 16
    assert op.k == 2
    assert op.normalize_routing_weights == 0
    assert op.fc2_bias is not None
    assert op.router_weights is not None
    assert op.fc1_bias is None


def test_lower_qmoe_normalize_routing_weights() -> None:
    from emx_onnx_cgen.ir.ops import QMoEOp
    from emx_onnx_cgen.lowering.qmoe import lower_qmoe

    model = _make_qmoe_model(normalize_routing_weights=1)
    graph = import_onnx(model)
    op = lower_qmoe(graph, graph.nodes[0])
    assert isinstance(op, QMoEOp)
    assert op.normalize_routing_weights == 1


def test_lower_qmoe_without_router_weights() -> None:
    from emx_onnx_cgen.ir.ops import QMoEOp
    from emx_onnx_cgen.lowering.qmoe import lower_qmoe

    model = _make_qmoe_model(with_router_weights=False)
    graph = import_onnx(model)
    op = lower_qmoe(graph, graph.nodes[0])
    assert isinstance(op, QMoEOp)
    assert op.router_weights is None


def test_qmoe_compiles() -> None:
    model = _make_qmoe_model()
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_qmoe_no_router_weights_compiles() -> None:
    model = _make_qmoe_model(with_router_weights=False)
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_qmoe_normalize_routing_weights_compiles() -> None:
    model = _make_qmoe_model(normalize_routing_weights=1)
    generated = Compiler(CompilerOptions()).compile(model)
    assert generated


def test_qmoe_matches_onnxruntime() -> None:
    """Run the QMoE op against ORT using the ORT test artifact model and inputs."""
    artifact_base = (
        PROJECT_ROOT
        / "emx-ort-test-artifacts-org"
        / "artifacts"
        / "onnxruntime"
        / "test"
        / "contrib_ops"
        / "moe_test"
        / "QMoETest_CPU_RouterWeights_run0"
    )
    model_path = artifact_base / "model.onnx"
    data_dir = artifact_base / "test_data_set_0"
    if not model_path.exists():
        pytest.skip("QMoE test artifact not found")

    model = onnx.load(str(model_path))
    names = [vi.name for vi in model.graph.input]
    inputs: dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        pb_path = data_dir / f"input_{i}.pb"
        tensor = onnx.TensorProto()
        tensor.ParseFromString(pb_path.read_bytes())
        inputs[name] = onnx.numpy_helper.to_array(tensor)

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    ort_outputs = run_ort(session, inputs)
    payload = _compile_and_run_testbench(model, testbench_inputs=inputs)
    outputs_payload = payload.get("outputs", {})
    for output_info, ort_output in zip(model.graph.output, ort_outputs):
        output_payload = outputs_payload.get(output_info.name)
        assert output_payload is not None, f"Missing output {output_info.name}"
        output_data = decode_testbench_array(output_payload["data"], ort_output.dtype)
        output_data = output_data.reshape(ort_output.shape)
        np.testing.assert_allclose(
            output_data.astype(np.float32),
            ort_output.astype(np.float32),
            rtol=1e-3,
            atol=0.05,
        )


@pytest.mark.parametrize(
    "op_type", ["Add", "Sub", "Mul", "Div", "Sqrt", "Exp", "Neg", "Abs", "Floor", "Pow"]
)
def test_bfloat16_elementwise_matches_reference(op_type: str) -> None:
    """bfloat16 elementwise ops, fed and read back through float32 Casts."""
    binary = op_type in {"Add", "Sub", "Mul", "Div", "Pow"}
    inputs = ["x", "y"] if binary else ["x"]
    nodes = [
        helper.make_node("Cast", [name], [f"{name}_bf16"], to=TensorProto.BFLOAT16)
        for name in inputs
    ]
    nodes.append(
        helper.make_node(op_type, [f"{name}_bf16" for name in inputs], ["z_bf16"])
    )
    nodes.append(helper.make_node("Cast", ["z_bf16"], ["z"], to=TensorProto.FLOAT))
    shape = [2, 4]
    graph = helper.make_graph(
        nodes,
        "bfloat16_elementwise_graph",
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name in inputs
        ],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    rng = np.random.default_rng(0)
    feeds = {
        name: (
            rng.uniform(0.25, 4.0, size=shape) * rng.choice([-1, 1], size=shape)
        ).astype(np.float32)
        for name in inputs
    }
    if op_type in {"Sqrt", "Pow"}:
        feeds["x"] = np.abs(feeds["x"])
    (expected,) = _reference_outputs(model, feeds)

    payload = _compile_and_run_testbench(model, testbench_inputs=feeds)
    output = decode_testbench_array(payload["outputs"]["z"]["data"], np.float32)
    np.testing.assert_array_equal(output.reshape(expected.shape), expected)


_BITSHIFT_DTYPES: dict[type[np.integer], ScalarType] = {
    np.int8: ScalarType.I8,
    np.int16: ScalarType.I16,
    np.int32: ScalarType.I32,
    np.int64: ScalarType.I64,
    np.uint8: ScalarType.U8,
    np.uint32: ScalarType.U32,
    np.uint64: ScalarType.U64,
}


def _bitshift_operands(dtype: type[np.integer]) -> tuple[np.ndarray, np.ndarray]:
    info = np.iinfo(dtype)
    bits = info.bits
    values = [1, 3, info.max, info.min, 0x55]
    shifts = [0, 1, bits - 1, bits, bits + 3]
    if info.min < 0:
        values += [-1, -7, -128]
        shifts += [-1, -bits, 2]
    x = np.array([v for v in values for _ in shifts], dtype=dtype)
    y = np.array([s for _ in values for s in shifts], dtype=dtype)
    return x, y


@pytest.mark.parametrize("direction", ["LEFT", "RIGHT"])
@pytest.mark.parametrize("dtype", _BITSHIFT_DTYPES, ids=lambda d: np.dtype(d).name)
def test_bitshift_28_out_of_range_shifts_match_reference(
    dtype: type[np.integer], direction: str
) -> None:
    """Negative shifts and shifts >= bit width are defined by BitShift-28 but UB in C."""
    if onnx.defs.onnx_opset_version() < 28:
        pytest.skip("BitShift-28 needs onnx >= 1.23")
    x, y = _bitshift_operands(dtype)
    elem_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    graph = helper.make_graph(
        [helper.make_node("BitShift", ["x", "y"], ["z"], direction=direction)],
        "bitshift_graph",
        [
            helper.make_tensor_value_info("x", elem_type, list(x.shape)),
            helper.make_tensor_value_info("y", elem_type, list(y.shape)),
        ],
        [helper.make_tensor_value_info("z", elem_type, list(x.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 28)])
    model.ir_version = 11
    (expected,) = _reference_outputs(model, {"x": x, "y": y})

    function = (
        ScalarFunction.BITWISE_LEFT_SHIFT
        if direction == "LEFT"
        else ScalarFunction.BITWISE_RIGHT_SHIFT
    )
    op_spec = binary_op_symbol(function, dtype=_BITSHIFT_DTYPES[dtype])
    assert op_spec is not None
    np.testing.assert_array_equal(apply_binary_op(op_spec, x, y), expected)

    payload = _compile_and_run_testbench(model, testbench_inputs={"x": x, "y": y})
    output = decode_testbench_array(payload["outputs"]["z"]["data"], np.dtype(dtype))
    np.testing.assert_array_equal(output.reshape(expected.shape), expected)


_INT_ELEMENTWISE_GAP_CASES = [
    *(
        (op, dtype)
        for op in ("Abs", "Sign")
        for dtype in ("uint8", "uint16", "uint32", "uint64")
    ),
    *(("Relu", dtype) for dtype in ("int8", "int16", "int32", "int64")),
    *(("PRelu", dtype) for dtype in ("int32", "int64", "uint32", "uint64")),
    *(
        ("Shrink", dtype)
        for dtype in (
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
        )
    ),
]


@pytest.mark.parametrize(("op_type", "dtype_name"), _INT_ELEMENTWISE_GAP_CASES)
def test_integer_elementwise_matches_reference(op_type: str, dtype_name: str) -> None:
    dtype = np.dtype(dtype_name)
    elem_type = helper.np_dtype_to_tensor_dtype(dtype)
    rng = np.random.default_rng(0)
    low = 0 if dtype.kind == "u" else -9
    x = rng.integers(low, 10, size=[3, 4]).astype(dtype)
    feeds = {"x": x}
    inputs = [helper.make_tensor_value_info("x", elem_type, [3, 4])]
    attrs: dict[str, Any] = {}
    if op_type == "PRelu":
        feeds["slope"] = rng.integers(0, 4, size=[4]).astype(dtype)
        inputs.append(helper.make_tensor_value_info("slope", elem_type, [4]))
    if op_type == "Shrink":
        attrs = {"bias": 1.5, "lambd": 2.0}
    graph = helper.make_graph(
        [helper.make_node(op_type, list(feeds), ["y"], **attrs)],
        "integer_elementwise_graph",
        inputs,
        [helper.make_tensor_value_info("y", elem_type, [3, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    (expected,) = _reference_outputs(model, feeds)

    payload = _compile_and_run_testbench(model, testbench_inputs=feeds)
    output = decode_testbench_array(payload["outputs"]["y"]["data"], dtype)
    np.testing.assert_array_equal(output.reshape(expected.shape), expected)


@pytest.mark.parametrize(
    "op_type",
    [
        "ReduceSum",
        "ReduceMean",
        "ReduceMax",
        "ReduceMin",
        "ReduceProd",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceSumSquare",
    ],
)
def test_bfloat16_reduce_matches_reference(op_type: str) -> None:
    """bfloat16 reductions, fed and read back through float32 Casts."""
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["x"], ["x_bf16"], to=TensorProto.BFLOAT16),
            helper.make_node(op_type, ["x_bf16", "axes"], ["y_bf16"], keepdims=1),
            helper.make_node("Cast", ["y_bf16"], ["y"], to=TensorProto.FLOAT),
        ],
        "bfloat16_reduce_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1, 4])],
        initializer=[helper.make_tensor("axes", TensorProto.INT64, [1], [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    rng = np.random.default_rng(0)
    feeds = {"x": rng.uniform(0.25, 2.0, size=[2, 3, 4]).astype(np.float32)}
    (expected,) = _reference_outputs(model, feeds)

    payload = _compile_and_run_testbench(model, testbench_inputs=feeds)
    output = decode_testbench_array(payload["outputs"]["y"]["data"], np.float32)
    # The reference accumulates step by step in bfloat16; the kernel's accumulator
    # differs, so allow one bfloat16 ulp.
    np.testing.assert_allclose(output.reshape(expected.shape), expected, rtol=2.0**-7)


_ATTENTION_MASK_CASES: dict[str, dict[str, Any]] = {
    "bidirectional_window": dict(attrs={"left_window_size": 1, "right_window_size": 2}),
    "causal_window_rank3_float_mask": dict(
        attrs={"is_causal": 1, "left_window_size": 2}, mask=((3, 4, 6), "float")
    ),
    # The reference only accepts a rank-1 mask with is_causal on its window path.
    "causal_window_nonpad_rank1_bool_mask": dict(
        attrs={"is_causal": 1, "left_window_size": 3},
        mask=((6,), "bool"),
        nonpad=[3, 6],
    ),
    "causal_window_nonpad_gqa": dict(
        attrs={"is_causal": 1, "left_window_size": 1}, nonpad=[5, 6], kv_heads=1
    ),
}


@pytest.mark.parametrize("dtype", [np.float32, "bfloat16"])
@pytest.mark.parametrize("case", sorted(_ATTENTION_MASK_CASES))
def test_attention_masks_match_reference(case: str, dtype: object) -> None:
    """Attention-25: sliding window, nonpad causal offset, right-aligned masks."""
    if onnx.defs.onnx_opset_version() < 25:
        pytest.skip("Attention window attributes need onnx >= 1.23")
    import ml_dtypes

    spec = _ATTENTION_MASK_CASES[case]
    np_dtype = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
    elem_type = helper.np_dtype_to_tensor_dtype(np.dtype(np_dtype))
    batch, q_heads, q_seq, kv_seq, head = 2, 3, 4, 6, 8
    kv_heads = spec.get("kv_heads", q_heads)
    rng = np.random.default_rng(0)
    feeds = {
        "Q": rng.standard_normal((batch, q_heads, q_seq, head)),
        "K": rng.standard_normal((batch, kv_heads, kv_seq, head)),
        "V": rng.standard_normal((batch, kv_heads, kv_seq, head)),
    }
    feeds = {name: value.astype(np_dtype) for name, value in feeds.items()}
    input_names = ["Q", "K", "V"]
    if "mask" in spec:
        mask_shape, mask_kind = spec["mask"]
        if mask_kind == "bool":
            feeds["mask"] = rng.random(mask_shape) < 0.7
        else:
            feeds["mask"] = rng.standard_normal(mask_shape).astype(np_dtype)
        input_names.append("mask")
    if "nonpad" in spec:
        feeds["nonpad"] = np.array(spec["nonpad"], dtype=np.int64)
        input_names += [""] * (6 - len(input_names)) + ["nonpad"]
    graph = helper.make_graph(
        [helper.make_node("Attention", input_names, ["Y"], **spec["attrs"])],
        "attention_masks",
        [
            helper.make_tensor_value_info(
                name,
                helper.np_dtype_to_tensor_dtype(feeds[name].dtype),
                feeds[name].shape,
            )
            for name in input_names
            if name
        ],
        [helper.make_tensor_value_info("Y", elem_type, (batch, q_heads, q_seq, head))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 25)])
    model.ir_version = 11
    (expected,) = _reference_outputs(model, feeds)

    payload = _compile_and_run_testbench(model, testbench_inputs=feeds)
    output = decode_testbench_array(payload["outputs"]["Y"]["data"], expected.dtype)
    output = output.reshape(expected.shape)
    if dtype == "bfloat16":
        np.testing.assert_array_equal(output, expected)
    else:
        np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-6)


def _swiglu_model(
    elem_type: int, shape_a: tuple[int, ...], shape_b: tuple[int, ...], **attrs: Any
) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("SwiGLU", ["A", "B"], ["Y"], **attrs)],
        "swiglu",
        [
            helper.make_tensor_value_info("A", elem_type, shape_a),
            helper.make_tensor_value_info("B", elem_type, shape_b),
        ],
        [helper.make_tensor_value_info("Y", elem_type, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 28)])
    model.ir_version = 11
    return model


@pytest.mark.parametrize("alpha", [None, 1.702])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.float64, "bfloat16"])
def test_swiglu_matches_reference(dtype: object, alpha: float | None) -> None:
    """SwiGLU-28: Y = Swish_alpha(A) * B."""
    if onnx.defs.onnx_opset_version() < 28:
        pytest.skip("SwiGLU needs onnx >= 1.23")
    import ml_dtypes

    np_dtype = np.dtype(ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype)
    attrs = {} if alpha is None else {"alpha": alpha}
    shape = (2, 3, 4)
    model = _swiglu_model(
        helper.np_dtype_to_tensor_dtype(np_dtype), shape, shape, **attrs
    )
    rng = np.random.default_rng(0)
    feeds = {name: rng.uniform(-4.0, 4.0, size=shape).astype(np_dtype) for name in "AB"}
    (expected,) = _reference_outputs(model, feeds)

    payload = _compile_and_run_testbench(model, testbench_inputs=feeds)
    output = decode_testbench_array(payload["outputs"]["Y"]["data"], np_dtype)
    output = output.reshape(expected.shape).astype(np.float64)
    # The reference rounds every intermediate step to the 16-bit input dtype
    # (up to ~0.9 ulp off the exact value), so allow a few ulp there.
    rtol = {"bfloat16": 3 * 2.0**-7, "float16": 3 * 2.0**-10}.get(np_dtype.name, 1e-6)
    np.testing.assert_allclose(output, expected.astype(np.float64), rtol=rtol, atol=0)


def test_swiglu_rejects_broadcasting() -> None:
    if onnx.defs.onnx_opset_version() < 28:
        pytest.skip("SwiGLU needs onnx >= 1.23")
    model = _swiglu_model(TensorProto.FLOAT, (2, 3), (1, 3))
    with pytest.raises((ShapeInferenceError, onnx.shape_inference.InferenceError)):
        Compiler().compile(model)
