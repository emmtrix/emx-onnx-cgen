from __future__ import annotations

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


# Each entry is (class_name, op_name, model_factory, description); the description
# goes into the header of the golden file. class_name must be a single
# token without underscores; filenames and test names are generated as:
#   test_op_<class_name>_<op_name> and op_<class_name>_<op_name>.c
OP_GOLDEN_CASES = [
    (
        "binary",
        "mul",
        _make_binary_mul_model,
        "Mul of two float[2,3] tensors: the binary elementwise kernel.",
    ),
    (
        "multiinputbinary",
        "sum",
        _make_multi_input_sum_model,
        "Sum of three float[2,3] tensors: the variadic elementwise kernel.",
    ),
    (
        "where",
        "where",
        _make_where_model,
        "Where of two float[2,3] tensors with a bool[2,3] condition.",
    ),
    (
        "unary",
        "tanh",
        _make_unary_tanh_model,
        "Tanh of a float[2,3] tensor: the unary elementwise kernel.",
    ),
    (
        "binarizer",
        "binarizer",
        _make_binarizer_golden_model,
        "ai.onnx.ml Binarizer with the threshold 0.25 on a float[2,3] tensor.",
    ),
    (
        "clip",
        "clip",
        _make_clip_model,
        "Clip of a float[2,3] tensor to [0, 6], with min and max as rank-0 initializers.",
    ),
    ("cast", "cast", _make_cast_model, "Cast of a float[2,3] tensor to int32."),
    ("matmul", "matmul", _make_matmul_model, "MatMul of float[2,3] and float[3,4]."),
    (
        "matmulinteger",
        "matmul_integer",
        _make_matmulinteger_model,
        "MatMulInteger of a uint8[2,3] input and a constant [3,4] weight with rank-0 zero points, accumulated in int32.",
    ),
    (
        "optionalhaselement",
        "optional_has_element",
        _make_optional_has_element_model,
        "OptionalHasElement of an optional tensor graph input.",
    ),
    (
        "optionalhaselement",
        "optional_has_element_no_input",
        _make_optional_has_element_no_input_model,
        "OptionalHasElement without an input: the result is false.",
    ),
    (
        "optionalgetelement",
        "optional_get_element",
        _make_optional_get_element_model,
        "OptionalGetElement of an optional float[4] graph input.",
    ),
    (
        "optionalgetelement",
        "optional_get_element_tensor",
        _make_optional_get_element_tensor_model,
        "OptionalGetElement of a plain float[4] tensor, which passes it through.",
    ),
    (
        "optionalgetelement",
        "optional_get_element_sequence",
        _make_optional_get_element_sequence_model,
        "OptionalGetElement of a tensor sequence, which passes it through.",
    ),
    (
        "optionalgetelement",
        "optional_get_element_optional_sequence",
        _make_optional_get_element_optional_sequence_model,
        "OptionalGetElement of an optional tensor sequence.",
    ),
    (
        "gemm",
        "gemm",
        _make_gemm_model,
        "Gemm of float[2,3] and float[3,4] plus a float[2,4] C, with alpha = beta = 1.",
    ),
    (
        "attention",
        "attention",
        _make_attention_model,
        "Attention (opset 23) with 2 heads: 3 query and 5 key/value positions of size 4.",
    ),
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
        "com.microsoft LinearAttention with the gated delta update rule: 4 query and 2 key/value heads, 2 positions, past and present state.",
    ),
    (
        "ms_attention",
        "ms_attention",
        _make_ms_attention_model,
        "com.microsoft Attention with 2 heads: a packed QKV weight [4,12] with bias on a float[1,2,4] input.",
    ),
    (
        "multihead_attention",
        "multihead_attention",
        _make_multihead_attention_model,
        "com.microsoft MultiHeadAttention with 2 heads: 2 query and 3 key/value positions, with QKV bias.",
    ),
    (
        "group_query_attention",
        "group_query_attention",
        _make_group_query_attention_model,
        "com.microsoft GroupQueryAttention with 2 query heads and 1 key/value head: one new token, past and present KV cache of the same capacity 4 (shared buffer).",
    ),
    (
        "conv",
        "conv",
        _make_conv_model,
        "Conv of a float[1,1,4,4] input with a 3x3 kernel and bias, padding 1, stride 1.",
    ),
    (
        "deformconv",
        "deform_conv",
        _make_deform_conv_model,
        "DeformConv (opset 19) with a 2x2 kernel on a float[1,1,3,3] input and per-position offsets.",
    ),
    (
        "averagepool",
        "average_pool",
        _make_average_pool_model,
        "AveragePool with a 2x2 kernel and stride 2 on a float[1,1,4,4] input.",
    ),
    (
        "softmax",
        "softmax",
        _make_softmax_model,
        "Softmax over the last axis of a float[2,3] tensor.",
    ),
    (
        "softmax",
        "softmax_inner_axis",
        _make_softmax_inner_axis_model,
        "Softmax over the inner axis 1 of a float[2,3,4] tensor (opset 13).",
    ),
    (
        "softmax",
        "softmax_legacy_axis",
        _make_softmax_legacy_axis_model,
        "Softmax with axis 1 on a float[2,3,4] tensor in opset 11: over the axes 1 and 2 together.",
    ),
    (
        "qlinearsoftmax",
        "qlinear_softmax_inner_axis",
        lambda: _make_qlinear_softmax_model(opset=13),
        "com.microsoft QLinearSoftmax over the inner axis 1 of a uint8[2,3,4] tensor (opset 13 semantics).",
    ),
    (
        "qlinearsoftmax",
        "qlinear_softmax_legacy_axis",
        lambda: _make_qlinear_softmax_model(opset=11),
        "com.microsoft QLinearSoftmax with axis 1 on a uint8[2,3,4] tensor in opset 11 semantics: over the axes 1 and 2 together.",
    ),
    (
        "logsoftmax",
        "logsoftmax",
        _make_logsoftmax_model,
        "LogSoftmax over the last axis of a float[2,3] tensor.",
    ),
    (
        "logsoftmax",
        "logsoftmax_inner_axis",
        lambda: _make_axis_op_model("LogSoftmax", opset=13),
        "LogSoftmax over the inner axis 1 of a float[2,3,4] tensor (opset 13).",
    ),
    (
        "logsoftmax",
        "logsoftmax_legacy_axis",
        lambda: _make_axis_op_model("LogSoftmax", opset=11),
        "LogSoftmax with axis 1 on a float[2,3,4] tensor in opset 11: over the axes 1 and 2 together.",
    ),
    (
        "hardmax",
        "hardmax",
        _make_hardmax_model,
        "Hardmax over the last axis of a float[2,3] tensor.",
    ),
    (
        "hardmax",
        "hardmax_inner_axis",
        lambda: _make_axis_op_model("Hardmax", opset=13),
        "Hardmax over the inner axis 1 of a float[2,3,4] tensor (opset 13).",
    ),
    (
        "hardmax",
        "hardmax_legacy_axis",
        lambda: _make_axis_op_model("Hardmax", opset=11),
        "Hardmax with axis 1 on a float[2,3,4] tensor in opset 11: over the axes 1 and 2 together.",
    ),
    (
        "negativeloglikelihoodloss",
        "negative_log_likelihood_loss",
        _make_negative_log_likelihood_loss_model,
        "NegativeLogLikelihoodLoss with mean reduction: float[2,3] input, int64[2] targets, a rank-0 loss.",
    ),
    (
        "softmaxcrossentropyloss",
        "softmax_cross_entropy_loss",
        _make_softmax_cross_entropy_loss_model,
        "SoftmaxCrossEntropyLoss with mean reduction: a rank-0 loss and the float[2,3] log probabilities.",
    ),
    (
        "batchnorm",
        "batch_normalization",
        lambda: _make_batchnorm_model()[0],
        "BatchNormalization (inference) of a float[2,3,2,2] tensor with constant scale, bias, mean and variance.",
    ),
    (
        "lpnormalization",
        "lp_normalization",
        lambda: _make_lp_normalization_model(input_shape=[2, 3], axis=-1, p=1),
        "LpNormalization with p = 1 over the last axis of a float[2,3] tensor.",
    ),
    (
        "lpnormalization",
        "lp_normalization_inner_axis",
        lambda: _make_lp_normalization_model(input_shape=[2, 3, 4], axis=1, p=2),
        "LpNormalization with p = 2 over the inner axis 1 of a float[2,3,4] tensor.",
    ),
    (
        "instancenormalization",
        "instance_normalization",
        lambda: _make_instance_normalization_model(input_shape=[1, 3, 2, 2]),
        "InstanceNormalization of a float[1,3,2,2] tensor.",
    ),
    (
        "groupnormalization",
        "group_normalization",
        lambda: _make_group_normalization_model(input_shape=[1, 4, 2, 2], num_groups=2),
        "GroupNormalization with 2 groups of a float[1,4,2,2] tensor.",
    ),
    (
        "layernormalization",
        "layer_normalization",
        lambda: _make_layer_normalization_model(input_shape=[2, 3, 4], axis=1),
        "LayerNormalization over the axes 1 and 2 of a float[2,3,4] tensor.",
    ),
    (
        "meanvariancenormalization",
        "mean_variance_normalization",
        lambda: _make_mean_variance_normalization_model(
            input_shape=[2, 3, 4], axes=[-1]
        ),
        "MeanVarianceNormalization over the last axis of a float[2,3,4] tensor.",
    ),
    (
        "rmsnormalization",
        "rms_normalization",
        lambda: _make_rms_normalization_model(input_shape=[2, 3, 4], axis=-1),
        "RMSNormalization (opset 23) over the last axis of a float[2,3,4] tensor.",
    ),
    (
        "lrn",
        "lrn",
        _make_lrn_model,
        "LRN with size 3 across the channels of a float[1,3,4,4] tensor.",
    ),
    (
        "lstm",
        "lstm",
        _make_lstm_golden_model,
        "LSTM with hidden size 3: one step of one sequence with input size 2, outputs Y, Y_h and Y_c.",
    ),
    (
        "rnn",
        "rnn",
        _make_rnn_golden_model,
        "RNN with hidden size 3: one step of one sequence with input size 2, outputs Y and Y_h.",
    ),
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
        "MaxPool with a 2x2 kernel and stride 2 on a float[1,1,4,4] input.",
    ),
    (
        "globalmaxpool",
        "global_max_pool",
        _make_global_max_pool_model,
        "GlobalMaxPool of a float[1,2,4,3] tensor.",
    ),
    (
        "concat",
        "concat",
        _make_concat_model,
        "Concat along axis 2 of float[1,2,3] and float[1,2,1].",
    ),
    (
        "gatherelements",
        "gather_elements",
        lambda: _make_gather_elements_model(
            data_shape=[2, 3], indices_shape=[2, 3], axis=0
        ),
        "GatherElements along axis 0 of a float[2,3] tensor with int64[2,3] indices.",
    ),
    (
        "gather",
        "gather",
        lambda: _make_gather_model(data_shape=[3, 2], indices_shape=[2], axis=0),
        "Gather along axis 0 of a float[3,2] tensor with int64[2] indices.",
    ),
    (
        "scatter",
        "scatter",
        lambda: _make_scatter_model(
            data_shape=[2, 3], indices_shape=[2, 3], axis=1, dtype=TensorProto.FLOAT
        ),
        "Scatter (opset 10) along axis 1 of a float[2,3] tensor with constant indices.",
    ),
    (
        "transpose",
        "transpose",
        _make_transpose_model,
        "Transpose of a float[2,3,4] tensor with perm [2, 0, 1].",
    ),
    (
        "reshape",
        "reshape",
        _make_reshape_model,
        "Reshape of a float[2,3,4] tensor with the constant shape [0, -1] to [2,12].",
    ),
    ("identity", "identity", _make_identity_model, "Identity of a float[2,3] tensor."),
    (
        "regexfullmatch",
        "regex_full_match",
        _make_regex_full_match_golden_model,
        "RegexFullMatch of a string[2] tensor against the pattern 'ab'.",
    ),
    (
        "eyelike",
        "eye_like",
        lambda: _make_eye_like_model(input_shape=[3, 3], dtype=TensorProto.FLOAT),
        "EyeLike of a float[3,3] tensor with k = 0.",
    ),
    (
        "tile",
        "tile",
        lambda: _make_tile_model(
            input_shape=[2, 3], repeats=[2, 1], dtype=TensorProto.FLOAT
        ),
        "Tile of a float[2,3] tensor with the repeats [2, 1].",
    ),
    (
        "pad",
        "pad",
        lambda: _make_pad_model(
            input_shape=[2, 3], pads=[0, 1, 0, 1], value=0.0, dtype=TensorProto.FLOAT
        ),
        "Constant Pad of a float[2,3] tensor by one column on each side, to [2,5].",
    ),
    (
        "depthtospace",
        "depth_to_space",
        _make_depth_to_space_model,
        "DepthToSpace (DCR) with block size 2: float[1,4,2,2] to [1,1,4,4].",
    ),
    (
        "spacetodepth",
        "space_to_depth",
        _make_space_to_depth_model,
        "SpaceToDepth with block size 2: float[1,1,4,4] to [1,4,2,2].",
    ),
    (
        "slice",
        "slice",
        _make_slice_model,
        "Slice of a float[2,3,4] tensor on the axes 0 and 2, the latter with step 2, to [2,3,1].",
    ),
    (
        "resize",
        "resize",
        _make_resize_model,
        "Resize (nearest, asymmetric, floor) of a float[1,1,2,2] tensor to the constant sizes [1,1,4,4].",
    ),
    (
        "gridsample",
        "grid_sample",
        lambda: _make_gridsample_model(
            input_shape=[1, 1, 2, 2],
            grid_shape=[1, 2, 2, 2],
            output_shape=[1, 1, 2, 2],
        ),
        "GridSample (linear, zero padding) of a float[1,1,2,2] tensor on a [1,2,2,2] grid.",
    ),
    (
        "affinegrid",
        "affine_grid",
        lambda: _make_affine_grid_model(
            theta_shape=[2, 2, 3],
            size=[2, 3, 5, 6],
            grid_shape=[2, 5, 6, 2],
        ),
        "AffineGrid (opset 20) of 2D float[2,2,3] thetas for a 5x6 output.",
    ),
    (
        "reduce",
        "reduce_mean",
        _make_reduce_mean_model,
        "ReduceMean over axis 1 of a float[2,3,4] tensor with keepdims = 1 and constant axes.",
    ),
    (
        "groupqueryattention",
        "group_query_attention_separate_buffers",
        lambda: _make_gqa_separate_buffers_model(batch=1, seq=1, past=4, present=5),
        "com.microsoft GroupQueryAttention with 4 query and 2 key/value heads: one new token, the present KV cache (5 positions) one longer than the past (4), separate buffers.",
    ),
    (
        "rmsnormalization",
        "simplified_layer_normalization",
        lambda: _make_simplified_layer_normalization_model(input_shape=[2, 3, 4]),
        "SimplifiedLayerNormalization (RMS normalization of ONNX Runtime exports) over the last axis of a float[2,3,4] tensor.",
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
        "com.microsoft SkipSimplifiedLayerNormalization: input + skip + bias, RMS-normalized; also outputs the sum.",
    ),
    (
        "argreduce",
        "arg_max",
        _make_argmax_model,
        "ArgMax over axis 1 of a float[2,3,4] tensor with keepdims = 1.",
    ),
    (
        "constantofshape",
        "constant_of_shape",
        _make_constant_of_shape_model,
        "ConstantOfShape with the value 1.0 and the constant shape [2, 3, 4].",
    ),
    (
        "shape",
        "shape",
        lambda: _make_shape_model(input_shape=[2, 3, 4]),
        "Shape of a float[2,3,4] tensor.",
    ),
    (
        "size",
        "size",
        lambda: _make_size_model(input_shape=[2, 3, 4]),
        "Size of a float[2,3,4] tensor: a rank-0 int64 output.",
    ),
    (
        "expand",
        "expand",
        lambda: _make_expand_model(
            input_shape=[1, 3], target_shape=[2, 3], dtype=TensorProto.FLOAT
        ),
        "Expand of a float[1,3] tensor to [2,3].",
    ),
    (
        "cumprod",
        "cumprod",
        lambda: _make_cumprod_model(
            input_shape=[2, 3], axis=1, dtype=TensorProto.FLOAT
        ),
        "CumProd along axis 1 of a float[2,3] tensor.",
    ),
    (
        "cumprod",
        "cumprod_runtime_axis",
        _make_cumprod_runtime_axis_model,
        "Exclusive, reverse CumProd of a float[2,3,4] tensor along an axis that is a graph input.",
    ),
    (
        "cumsum",
        "cumsum",
        lambda: _make_cumsum_model(input_shape=[2, 3], axis=1, dtype=TensorProto.FLOAT),
        "CumSum along axis 1 of a float[2,3] tensor.",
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
        "DFT of length 8 over axis 1 of a complex float[1,8,2] tensor: the Stockham FFT.",
    ),
    (
        "range",
        "range",
        lambda: _make_range_model(start=0, limit=4, delta=1, dtype=TensorProto.INT64),
        "Range from 0 to 4 with step 1 (int64), all three inputs constant.",
    ),
    ("mish", "mish", _make_mish_model, "Mish of a float[2,3] tensor."),
    (
        "split",
        "split",
        lambda: _make_split_model(
            input_shape=[2, 6], split_sizes=[2, 2, 2], axis=1, dtype=TensorProto.FLOAT
        ),
        "Split of a float[2,6] tensor along axis 1 into three [2,2] parts.",
    ),
]


for op_class, op_name, model_fn, description in OP_GOLDEN_CASES:
    test_name = f"test_op_{op_class}_{op_name}"
    filename = f"op_{op_class}_{op_name}.c"
    test_fn = _make_test_case(model_fn, filename, test_name, description)
    globals()[test_name] = test_fn
