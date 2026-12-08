from __future__ import annotations

import inspect
from pathlib import Path
from typing import Callable

import onnx
from onnx import TensorProto, helper

from golden_utils import assert_golden, describe
from emx_onnx_cgen import Compiler
from emx_onnx_cgen.compiler import CompilerOptions
from test_ops import (
    _make_affine_grid_model,
    _make_arg_reduce_model,
    _make_batchnorm_model,
    _make_binarizer_model,
    _make_cast_model,
    _make_causal_conv_with_state_model,
    _make_constant_of_shape_model,
    _make_conv_model,
    _make_cumprod_model,
    _make_cumsum_model,
    _make_dft_model,
    _make_deform_conv_model,
    _make_expand_model,
    _make_gather_elements_model,
    _make_gather_model,
    _make_gridsample_model,
    _make_layer_normalization_model,
    _make_linear_attention_model,
    _make_lp_normalization_model,
    _make_lstm_model,
    _make_maxpool_model,
    _make_mean_variance_normalization_model,
    _make_multihead_attention_model,
    _make_group_query_attention_model,
    _make_gqa_separate_buffers_model,
    _make_operator_model,
    _make_pad_model,
    _make_range_model,
    _make_reduce_model,
    _make_reshape_model,
    _make_scatter_model,
    _make_resize_model,
    _make_rnn_model,
    _make_rms_normalization_model,
    _make_shape_model,
    _make_simplified_layer_normalization_model,
    _make_skip_layer_normalization_model,
    _make_size_model,
    _make_slice_model,
    _make_split_model,
    _make_tile_model,
    _make_eye_like_model,
    _make_instance_normalization_model,
    _make_group_normalization_model,
    _make_global_max_pool_model,
    _make_hardmax_model,
    _make_mish_model,
)


def _make_where_model() -> onnx.ModelProto:
    condition = helper.make_tensor_value_info("condition", TensorProto.BOOL, [2, 3])
    input_x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    input_y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    output = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    node = helper.make_node(
        "Where", inputs=["condition", "x", "y"], outputs=[output.name]
    )
    graph = helper.make_graph(
        [node], "where_graph", [condition, input_x, input_y], [output]
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_clip_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3])
    min_info = helper.make_tensor_value_info("min", TensorProto.FLOAT, [])
    max_info = helper.make_tensor_value_info("max", TensorProto.FLOAT, [])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])
    min_tensor = helper.make_tensor("min", TensorProto.FLOAT, dims=[], vals=[0.0])
    max_tensor = helper.make_tensor("max", TensorProto.FLOAT, dims=[], vals=[6.0])
    node = helper.make_node(
        "Clip", inputs=["input", "min", "max"], outputs=[output.name]
    )
    graph = helper.make_graph(
        [node],
        "clip_graph",
        [input_info, min_info, max_info],
        [output],
        initializer=[min_tensor, max_tensor],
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
    return _make_operator_model(
        op_type="MatMul",
        input_shapes=[[2, 3], [3, 4]],
        output_shape=[2, 4],
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _make_matmulinteger_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT8, [2, 3])
    input1_values = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
    ]
    input1 = helper.make_tensor(
        "in1", TensorProto.UINT8, dims=[3, 4], vals=input1_values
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
        initializer=[input1, a_zero_point, b_zero_point],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 10)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_optional_has_element_model() -> onnx.ModelProto:
    elem_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [4])
    optional_type = helper.make_optional_type_proto(elem_type)
    input_info = helper.make_value_info("optional_input", optional_type)
    output = helper.make_tensor_value_info("output", TensorProto.BOOL, [])
    node = helper.make_node(
        "OptionalHasElement",
        inputs=[input_info.name],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "optional_has_element_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_optional_has_element_no_input_model() -> onnx.ModelProto:
    output = helper.make_tensor_value_info("output", TensorProto.BOOL, [])
    node = helper.make_node(
        "OptionalHasElement",
        inputs=[],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "optional_has_element_no_input_graph",
        [],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_optional_get_element_model() -> onnx.ModelProto:
    elem_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [4])
    optional_type = helper.make_optional_type_proto(elem_type)
    input_info = helper.make_value_info("optional_input", optional_type)
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4])
    node = helper.make_node(
        "OptionalGetElement",
        inputs=[input_info.name],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "optional_get_element_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_optional_get_element_tensor_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("tensor_input", TensorProto.FLOAT, [4])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4])
    node = helper.make_node(
        "OptionalGetElement",
        inputs=[input_info.name],
        outputs=[output.name],
    )
    graph = helper.make_graph(
        [node],
        "optional_get_element_tensor_graph",
        [input_info],
        [output],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_optional_get_element_sequence_model() -> onnx.ModelProto:
    seq_elem_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [4])
    seq_type = helper.make_sequence_type_proto(seq_elem_type)
    input_info = helper.make_value_info("seq_input", seq_type)
    output_info = helper.make_value_info("output", seq_type)
    node = helper.make_node(
        "OptionalGetElement",
        inputs=[input_info.name],
        outputs=[output_info.name],
    )
    graph = helper.make_graph(
        [node],
        "optional_get_element_seq_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_optional_get_element_optional_sequence_model() -> onnx.ModelProto:
    seq_elem_type = helper.make_tensor_type_proto(TensorProto.FLOAT, [4])
    seq_type = helper.make_sequence_type_proto(seq_elem_type)
    optional_seq_type = helper.make_optional_type_proto(seq_type)
    input_info = helper.make_value_info("optional_seq_input", optional_seq_type)
    output_seq_type = helper.make_sequence_type_proto(seq_elem_type)
    output_info = helper.make_value_info("output", output_seq_type)
    node = helper.make_node(
        "OptionalGetElement",
        inputs=[input_info.name],
        outputs=[output_info.name],
    )
    graph = helper.make_graph(
        [node],
        "optional_get_element_opt_seq_graph",
        [input_info],
        [output_info],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 18)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _make_gemm_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Gemm",
        input_shapes=[[2, 3], [3, 4], [2, 4]],
        output_shape=[2, 4],
        dtype=TensorProto.FLOAT,
        attrs={"alpha": 1.0, "beta": 1.0},
        opset=13,
    )


def _make_attention_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Attention",
        input_shapes=[[1, 2, 3, 4], [1, 2, 5, 4], [1, 2, 5, 4]],
        output_shape=[1, 2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={},
        opset=23,
    )


def _make_ms_attention_model() -> onnx.ModelProto:
    """Build a com.microsoft::Attention model with fused QKV projection."""
    batch, seq_len, input_hidden = 1, 2, 4
    num_heads = 2
    hidden = 4
    total_qkv = 3 * hidden
    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [batch, seq_len, input_hidden]
    )
    weight_info = helper.make_tensor_value_info(
        "weight", TensorProto.FLOAT, [input_hidden, total_qkv]
    )
    bias_info = helper.make_tensor_value_info("bias", TensorProto.FLOAT, [total_qkv])
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [batch, seq_len, hidden]
    )
    node = helper.make_node(
        "Attention",
        inputs=["input", "weight", "bias"],
        outputs=[output.name],
        domain="com.microsoft",
        num_heads=num_heads,
    )
    graph = helper.make_graph(
        [node],
        "ms_attention_graph",
        [input_info, weight_info, bias_info],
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


def _make_average_pool_model() -> onnx.ModelProto:
    input_shape = [1, 1, 4, 4]
    output_shape = [1, 1, 2, 2]
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)
    node = helper.make_node(
        "AveragePool",
        inputs=["input"],
        outputs=[output.name],
        kernel_shape=[2, 2],
        strides=[2, 2],
    )
    graph = helper.make_graph([node], "average_pool_graph", [input_info], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_softmax_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Softmax",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=13,
    )


def _make_softmax_inner_axis_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Softmax",
        input_shapes=[[2, 3, 4]],
        output_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=13,
    )


def _make_softmax_legacy_axis_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Softmax",
        input_shapes=[[2, 3, 4]],
        output_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=11,
    )


def _make_logsoftmax_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="LogSoftmax",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=13,
    )


def _make_axis_op_model(op_type: str, opset: int) -> onnx.ModelProto:
    """A 2x3x4 tensor with axis 1: the reduced axis lies between kept axes."""
    return _make_operator_model(
        op_type=op_type,
        input_shapes=[[2, 3, 4]],
        output_shape=[2, 3, 4],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 1},
        opset=opset,
    )


def _make_qlinear_softmax_model(*, opset: int) -> onnx.ModelProto:
    """QLinearSoftmax over axis 1 of a 2x3x4 tensor; `opset` selects the Softmax semantics."""
    input_info = helper.make_tensor_value_info("in0", TensorProto.UINT8, [2, 3, 4])
    output = helper.make_tensor_value_info("out", TensorProto.UINT8, [2, 3, 4])
    initializers = [
        helper.make_tensor("x_scale", TensorProto.FLOAT, dims=[], vals=[0.125]),
        helper.make_tensor("x_zero_point", TensorProto.UINT8, dims=[], vals=[3]),
        helper.make_tensor("y_scale", TensorProto.FLOAT, dims=[], vals=[1.0 / 256.0]),
        helper.make_tensor("y_zero_point", TensorProto.UINT8, dims=[], vals=[0]),
    ]
    node = helper.make_node(
        "QLinearSoftmax",
        inputs=["in0", "x_scale", "x_zero_point", "y_scale", "y_zero_point"],
        outputs=[output.name],
        domain="com.microsoft",
        axis=1,
        opset=opset,
    )
    graph = helper.make_graph(
        [node],
        "qlinear_softmax_graph",
        [input_info],
        [output],
        initializer=initializers,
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


def _make_cumprod_runtime_axis_model() -> onnx.ModelProto:
    """CumProd whose axis is a graph input, so the kernel dispatches on it at runtime."""
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    axis_info = helper.make_tensor_value_info("axis", TensorProto.INT64, [])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 4])
    node = helper.make_node(
        "CumProd", ["input", "axis"], ["output"], exclusive=1, reverse=1
    )
    graph = helper.make_graph(
        [node], "cumprod_runtime_axis_graph", [input_info, axis_info], [output]
    )
    model = helper.make_model(
        graph,
        producer_name="onnx2c",
        opset_imports=[helper.make_operatorsetid("", 26)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_negative_log_likelihood_loss_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3])
    target_info = helper.make_tensor_value_info("target", TensorProto.INT64, [2])
    output = helper.make_tensor_value_info("loss", TensorProto.FLOAT, [])
    node = helper.make_node(
        "NegativeLogLikelihoodLoss",
        inputs=["input", "target"],
        outputs=[output.name],
        reduction="mean",
    )
    graph = helper.make_graph(
        [node],
        "nllloss_graph",
        [input_info, target_info],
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


def _make_softmax_cross_entropy_loss_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [2, 3])
    target_info = helper.make_tensor_value_info("labels", TensorProto.INT64, [2])
    output = helper.make_tensor_value_info("loss", TensorProto.FLOAT, [])
    log_prob = helper.make_tensor_value_info("log_prob", TensorProto.FLOAT, [2, 3])
    node = helper.make_node(
        "SoftmaxCrossEntropyLoss",
        inputs=["scores", "labels"],
        outputs=[output.name, log_prob.name],
        reduction="mean",
    )
    graph = helper.make_graph(
        [node],
        "softmax_cross_entropy_loss_graph",
        [input_info, target_info],
        [output, log_prob],
    )
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _make_lrn_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="LRN",
        input_shapes=[[1, 3, 4, 4]],
        output_shape=[1, 3, 4, 4],
        dtype=TensorProto.FLOAT,
        attrs={"size": 3, "alpha": 0.0001, "beta": 0.75, "bias": 1.0},
        opset=13,
    )


def _make_concat_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Concat",
        input_shapes=[[1, 2, 3], [1, 2, 1]],
        output_shape=[1, 2, 4],
        dtype=TensorProto.FLOAT,
        attrs={"axis": 2},
        opset=13,
    )


def _make_transpose_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Transpose",
        input_shapes=[[2, 3, 4]],
        output_shape=[4, 2, 3],
        dtype=TensorProto.FLOAT,
        attrs={"perm": [2, 0, 1]},
        opset=13,
    )


def _make_identity_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Identity",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _make_regex_full_match_golden_model() -> onnx.ModelProto:
    input_info = helper.make_tensor_value_info("in0", TensorProto.STRING, [2])
    output = helper.make_tensor_value_info("out", TensorProto.BOOL, [2])
    node = helper.make_node(
        "RegexFullMatch",
        inputs=["in0"],
        outputs=[output.name],
        pattern="ab",
    )
    graph = helper.make_graph([node], "regex_full_match_graph", [input_info], [output])
    model = helper.make_model(
        graph,
        producer_name="emx-onnx-cgen",
        opset_imports=[helper.make_operatorsetid("", 20)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def _make_depth_to_space_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="DepthToSpace",
        input_shapes=[[1, 4, 2, 2]],
        output_shape=[1, 1, 4, 4],
        dtype=TensorProto.FLOAT,
        attrs={"blocksize": 2, "mode": "DCR"},
        opset=13,
    )


def _make_space_to_depth_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="SpaceToDepth",
        input_shapes=[[1, 1, 4, 4]],
        output_shape=[1, 4, 2, 2],
        dtype=TensorProto.FLOAT,
        attrs={"blocksize": 2},
        opset=13,
    )


def _make_binary_mul_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Mul",
        input_shapes=[[2, 3], [2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _make_multi_input_sum_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Sum",
        input_shapes=[[2, 3], [2, 3], [2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _make_unary_tanh_model() -> onnx.ModelProto:
    return _make_operator_model(
        op_type="Tanh",
        input_shapes=[[2, 3]],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _make_binarizer_golden_model() -> onnx.ModelProto:
    return _make_binarizer_model(
        input_shape=[2, 3],
        output_shape=[2, 3],
        dtype=TensorProto.FLOAT,
        threshold=0.25,
    )


def _make_lstm_golden_model() -> onnx.ModelProto:
    return _make_lstm_model(
        seq_length=1,
        batch_size=1,
        input_size=2,
        hidden_size=3,
        dtype=TensorProto.FLOAT,
        include_optional_inputs=False,
        include_y=True,
        include_y_h=True,
        include_y_c=True,
    )


def _make_rnn_golden_model() -> onnx.ModelProto:
    return _make_rnn_model(
        seq_length=1,
        batch_size=1,
        input_size=2,
        hidden_size=3,
        dtype=TensorProto.FLOAT,
        include_optional_inputs=False,
        include_y=True,
        include_y_h=True,
    )


def _make_reduce_mean_model() -> onnx.ModelProto:
    return _make_reduce_model(
        op_type="ReduceMean",
        input_shape=[2, 3, 4],
        output_shape=[2, 1, 4],
        axes=[1],
        keepdims=1,
        dtype=TensorProto.FLOAT,
        opset=18,
    )


def _make_argmax_model() -> onnx.ModelProto:
    return _make_arg_reduce_model(
        op_type="ArgMax",
        input_shape=[2, 3, 4],
        output_shape=[2, 1, 4],
        axis=1,
        keepdims=1,
        select_last_index=0,
        dtype=TensorProto.FLOAT,
        opset=13,
    )


def _compile_and_assert_golden(
    model: onnx.ModelProto,
    filename: str,
    *,
    options: CompilerOptions | None = None,
) -> None:
    compiler = Compiler(options) if options is not None else Compiler()
    generated = compiler.compile(model)
    golden_path = Path(__file__).parent / "golden" / filename
    assert_golden(generated, golden_path)


def _make_test_case(
    model_fn: Callable[[], onnx.ModelProto],
    filename: str,
    test_name: str,
    description: str,
) -> Callable[[], None]:
    def _test() -> None:
        _compile_and_assert_golden(describe(model_fn(), description), filename)

    _test.__name__ = test_name
    return _test


def test_codegen_golden_conv_simple_accumulation(golden_description: str) -> None:
    """Conv with simple float32 accumulation (`--fp32-accumulation-strategy simple`)."""
    model = _make_conv_model()
    options = CompilerOptions(fp32_accumulation_strategy="simple")
    _compile_and_assert_golden(
        describe(model, golden_description),
        "op_conv_conv_simple.c",
        options=options,
    )


def test_codegen_golden_causal_conv_with_state(golden_description: str) -> None:
    """CausalConvWithState with bias, past state and SiLU activation."""
    model = _make_causal_conv_with_state_model(
        with_bias=True,
        with_past_state=True,
        activation="silu",
    )
    _compile_and_assert_golden(
        describe(model, golden_description), "op_causal_conv_with_state.c"
    )


def test_codegen_golden_matmul_fp64_accumulation(golden_description: str) -> None:
    """MatMul with float64 accumulation (`--fp32-accumulation-strategy fp64`)."""
    model = _make_matmul_model()
    options = CompilerOptions(fp32_accumulation_strategy="fp64")
    _compile_and_assert_golden(
        describe(model, golden_description),
        "op_matmul_matmul_fp64.c",
        options=options,
    )


# Each entry is (class_name, op_name, model_factory). class_name must be a single
# token without underscores; filenames and test names are generated as:
#   test_op_<class_name>_<op_name> and op_<class_name>_<op_name>.c
OP_GOLDEN_CASES = [
    ("binary", "mul", _make_binary_mul_model),
    ("multiinputbinary", "sum", _make_multi_input_sum_model),
    ("where", "where", _make_where_model),
    ("unary", "tanh", _make_unary_tanh_model),
    ("binarizer", "binarizer", _make_binarizer_golden_model),
    ("clip", "clip", _make_clip_model),
    ("cast", "cast", _make_cast_model),
    ("matmul", "matmul", _make_matmul_model),
    ("matmulinteger", "matmul_integer", _make_matmulinteger_model),
    ("optionalhaselement", "optional_has_element", _make_optional_has_element_model),
    (
        "optionalhaselement",
        "optional_has_element_no_input",
        _make_optional_has_element_no_input_model,
    ),
    ("optionalgetelement", "optional_get_element", _make_optional_get_element_model),
    (
        "optionalgetelement",
        "optional_get_element_tensor",
        _make_optional_get_element_tensor_model,
    ),
    (
        "optionalgetelement",
        "optional_get_element_sequence",
        _make_optional_get_element_sequence_model,
    ),
    (
        "optionalgetelement",
        "optional_get_element_optional_sequence",
        _make_optional_get_element_optional_sequence_model,
    ),
    ("gemm", "gemm", _make_gemm_model),
    ("attention", "attention", _make_attention_model),
    (
        "linear_attention",
        "linear_attention",
        lambda: _make_linear_attention_model(
            q_heads=4,
            kv_heads=2,
            qk_head_size=2,
            v_head_size=3,
            update_rule="gated_delta",
            use_past=True,
            decay_last_dim=2,
            beta_last_dim=2,
        ),
    ),
    ("ms_attention", "ms_attention", _make_ms_attention_model),
    ("multihead_attention", "multihead_attention", _make_multihead_attention_model),
    (
        "group_query_attention",
        "group_query_attention",
        _make_group_query_attention_model,
    ),
    ("conv", "conv", _make_conv_model),
    ("deformconv", "deform_conv", _make_deform_conv_model),
    ("averagepool", "average_pool", _make_average_pool_model),
    ("softmax", "softmax", _make_softmax_model),
    ("softmax", "softmax_inner_axis", _make_softmax_inner_axis_model),
    ("softmax", "softmax_legacy_axis", _make_softmax_legacy_axis_model),
    (
        "qlinearsoftmax",
        "qlinear_softmax_inner_axis",
        lambda: _make_qlinear_softmax_model(opset=13),
    ),
    (
        "qlinearsoftmax",
        "qlinear_softmax_legacy_axis",
        lambda: _make_qlinear_softmax_model(opset=11),
    ),
    ("logsoftmax", "logsoftmax", _make_logsoftmax_model),
    (
        "logsoftmax",
        "logsoftmax_inner_axis",
        lambda: _make_axis_op_model("LogSoftmax", opset=13),
    ),
    (
        "logsoftmax",
        "logsoftmax_legacy_axis",
        lambda: _make_axis_op_model("LogSoftmax", opset=11),
    ),
    ("hardmax", "hardmax", _make_hardmax_model),
    (
        "hardmax",
        "hardmax_inner_axis",
        lambda: _make_axis_op_model("Hardmax", opset=13),
    ),
    (
        "hardmax",
        "hardmax_legacy_axis",
        lambda: _make_axis_op_model("Hardmax", opset=11),
    ),
    (
        "negativeloglikelihoodloss",
        "negative_log_likelihood_loss",
        _make_negative_log_likelihood_loss_model,
    ),
    (
        "softmaxcrossentropyloss",
        "softmax_cross_entropy_loss",
        _make_softmax_cross_entropy_loss_model,
    ),
    ("batchnorm", "batch_normalization", lambda: _make_batchnorm_model()[0]),
    (
        "lpnormalization",
        "lp_normalization",
        lambda: _make_lp_normalization_model(input_shape=[2, 3], axis=-1, p=1),
    ),
    (
        "lpnormalization",
        "lp_normalization_inner_axis",
        lambda: _make_lp_normalization_model(input_shape=[2, 3, 4], axis=1, p=2),
    ),
    (
        "instancenormalization",
        "instance_normalization",
        lambda: _make_instance_normalization_model(input_shape=[1, 3, 2, 2]),
    ),
    (
        "groupnormalization",
        "group_normalization",
        lambda: _make_group_normalization_model(input_shape=[1, 4, 2, 2], num_groups=2),
    ),
    (
        "layernormalization",
        "layer_normalization",
        lambda: _make_layer_normalization_model(input_shape=[2, 3, 4], axis=1),
    ),
    (
        "meanvariancenormalization",
        "mean_variance_normalization",
        lambda: _make_mean_variance_normalization_model(
            input_shape=[2, 3, 4], axes=[-1]
        ),
    ),
    (
        "rmsnormalization",
        "rms_normalization",
        lambda: _make_rms_normalization_model(input_shape=[2, 3, 4], axis=-1),
    ),
    ("lrn", "lrn", _make_lrn_model),
    ("lstm", "lstm", _make_lstm_golden_model),
    ("rnn", "rnn", _make_rnn_golden_model),
    (
        "maxpool",
        "maxpool",
        lambda: _make_maxpool_model(
            input_shape=[1, 1, 4, 4],
            kernel_shape=[2, 2],
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            ceil_mode=0,
        ),
    ),
    ("globalmaxpool", "global_max_pool", _make_global_max_pool_model),
    ("concat", "concat", _make_concat_model),
    (
        "gatherelements",
        "gather_elements",
        lambda: _make_gather_elements_model(
            data_shape=[2, 3], indices_shape=[2, 3], axis=0
        ),
    ),
    (
        "gather",
        "gather",
        lambda: _make_gather_model(data_shape=[3, 2], indices_shape=[2], axis=0),
    ),
    (
        "scatter",
        "scatter",
        lambda: _make_scatter_model(
            data_shape=[2, 3], indices_shape=[2, 3], axis=1, dtype=TensorProto.FLOAT
        ),
    ),
    ("transpose", "transpose", _make_transpose_model),
    ("reshape", "reshape", _make_reshape_model),
    ("identity", "identity", _make_identity_model),
    ("regexfullmatch", "regex_full_match", _make_regex_full_match_golden_model),
    (
        "eyelike",
        "eye_like",
        lambda: _make_eye_like_model(input_shape=[3, 3], dtype=TensorProto.FLOAT),
    ),
    (
        "tile",
        "tile",
        lambda: _make_tile_model(
            input_shape=[2, 3], repeats=[2, 1], dtype=TensorProto.FLOAT
        ),
    ),
    (
        "pad",
        "pad",
        lambda: _make_pad_model(
            input_shape=[2, 3], pads=[0, 1, 0, 1], value=0.0, dtype=TensorProto.FLOAT
        ),
    ),
    ("depthtospace", "depth_to_space", _make_depth_to_space_model),
    ("spacetodepth", "space_to_depth", _make_space_to_depth_model),
    ("slice", "slice", _make_slice_model),
    ("resize", "resize", _make_resize_model),
    (
        "gridsample",
        "grid_sample",
        lambda: _make_gridsample_model(
            input_shape=[1, 1, 2, 2],
            grid_shape=[1, 2, 2, 2],
            output_shape=[1, 1, 2, 2],
        ),
    ),
    (
        "affinegrid",
        "affine_grid",
        lambda: _make_affine_grid_model(
            theta_shape=[2, 2, 3],
            size=[2, 3, 5, 6],
            grid_shape=[2, 5, 6, 2],
        ),
    ),
    ("reduce", "reduce_mean", _make_reduce_mean_model),
    (
        "groupqueryattention",
        "group_query_attention_separate_buffers",
        lambda: _make_gqa_separate_buffers_model(batch=1, seq=1, past=4, present=5),
    ),
    (
        "rmsnormalization",
        "simplified_layer_normalization",
        lambda: _make_simplified_layer_normalization_model(input_shape=[2, 3, 4]),
    ),
    (
        "skiplayernormalization",
        "skip_simplified_layer_normalization",
        lambda: _make_skip_layer_normalization_model(
            input_shape=[2, 3, 4],
            skip_shape=[2, 3, 4],
            with_beta=False,
            with_bias=True,
            with_skip_output=True,
            simplified=True,
        ),
    ),
    ("argreduce", "arg_max", _make_argmax_model),
    ("constantofshape", "constant_of_shape", _make_constant_of_shape_model),
    ("shape", "shape", lambda: _make_shape_model(input_shape=[2, 3, 4])),
    ("size", "size", lambda: _make_size_model(input_shape=[2, 3, 4])),
    (
        "expand",
        "expand",
        lambda: _make_expand_model(
            input_shape=[1, 3], target_shape=[2, 3], dtype=TensorProto.FLOAT
        ),
    ),
    (
        "cumprod",
        "cumprod",
        lambda: _make_cumprod_model(
            input_shape=[2, 3], axis=1, dtype=TensorProto.FLOAT
        ),
    ),
    ("cumprod", "cumprod_runtime_axis", _make_cumprod_runtime_axis_model),
    (
        "cumsum",
        "cumsum",
        lambda: _make_cumsum_model(input_shape=[2, 3], axis=1, dtype=TensorProto.FLOAT),
    ),
    (
        "dft",
        "dft_stockham",
        lambda: _make_dft_model(
            input_shape=[1, 8, 2],
            axis=1,
            dtype=TensorProto.FLOAT,
            dft_length=8,
        ),
    ),
    (
        "range",
        "range",
        lambda: _make_range_model(start=0, limit=4, delta=1, dtype=TensorProto.INT64),
    ),
    ("mish", "mish", _make_mish_model),
    (
        "split",
        "split",
        lambda: _make_split_model(
            input_shape=[2, 6], split_sizes=[2, 2, 2], axis=1, dtype=TensorProto.FLOAT
        ),
    ),
]


def _case_description(op_class: str, op_name: str, model_fn: Callable) -> str:
    description = f"Hand-written golden case {op_name!r} of the {op_class} kernel."
    model_doc = inspect.getdoc(model_fn)
    return f"{description}\n{model_doc}" if model_doc else description


for op_class, op_name, model_fn in OP_GOLDEN_CASES:
    test_name = f"test_op_{op_class}_{op_name}"
    filename = f"op_{op_class}_{op_name}.c"
    test_fn = _make_test_case(
        model_fn, filename, test_name, _case_description(op_class, op_name, model_fn)
    )
    globals()[test_name] = test_fn
