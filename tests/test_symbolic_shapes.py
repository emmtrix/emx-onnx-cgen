from __future__ import annotations

import onnx
from onnx import TensorProto, helper, shape_inference

from emx_onnx_cgen.symbolic_shapes import _SymbolicEvaluator, infer_symbolic_shapes


def _dims(value_info: onnx.ValueInfoProto) -> list[object]:
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.HasField("dim_value") else dim.dim_param)
    return dims


def _value_info(model: onnx.ModelProto, name: str) -> onnx.ValueInfoProto:
    for value_info in (*model.graph.value_info, *model.graph.output):
        if value_info.name == name:
            return value_info
    raise KeyError(name)


def test_reshape_target_resolved_from_static_output() -> None:
    # `r` is reshaped using the runtime `size` input, so ONNX leaves its shape
    # dynamic. The declared static output pins the symbols and the pass fills it.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [12])
    size = helper.make_tensor_value_info("size", TensorProto.INT64, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 4])
    nodes = [
        helper.make_node("Reshape", ["x", "size"], ["r"]),
        helper.make_node("Relu", ["r"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "reshape_graph", [x, size], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 9
    model = shape_inference.infer_shapes(model, data_prop=True)

    # Precondition: the intermediate is dynamic before the pass.
    assert any(isinstance(d, str) for d in _dims(_value_info(model, "r")))

    model, changed = infer_symbolic_shapes(model)
    assert changed
    assert _dims(_value_info(model, "r")) == [3, 4]


def test_dynamic_batch_is_left_untouched() -> None:
    # A genuinely dynamic dimension (no runtime integer input feeds it) must not
    # be pinned to a concrete value.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "dyn_graph", [x], [y]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 9
    model = shape_inference.infer_shapes(model, data_prop=True)

    model, changed = infer_symbolic_shapes(model)
    assert not changed
    assert _dims(model.graph.output[0]) == ["batch", 4]


def test_existing_static_dim_is_never_overwritten() -> None:
    # The pass only fills dynamic dims; concrete dims declared on outputs stay.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [12])
    size = helper.make_tensor_value_info("size", TensorProto.INT64, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 4])
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["x", "size"], ["y"])],
        "reshape_out_graph",
        [x, size],
        [y],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 9
    model = shape_inference.infer_shapes(model, data_prop=True)

    model, _ = infer_symbolic_shapes(model)
    assert _dims(model.graph.output[0]) == [3, 4]


def test_reshape_zero_copies_the_input_dim_or_stays_unknown() -> None:
    # A 0 in the target copies the input dim (allowzero=0); when the input
    # shape is unknown (here: a Split output) the dim is unknown, not 0.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 6])
    target = helper.make_tensor("target", TensorProto.INT64, [3], [0, 3, 1])
    nodes = [
        helper.make_node("Split", ["x"], ["a", "b"], axis=1, num_outputs=2),
        helper.make_node("Reshape", ["a", "target"], ["from_split"]),
        helper.make_node("Reshape", ["x", "target"], ["from_input"]),
    ]
    graph = helper.make_graph(nodes, "reshape_zero", [x], [], initializer=[target])
    evaluator = _SymbolicEvaluator(graph)

    assert evaluator.eval_shape("from_split") is None
    # allowzero=1: the 0 is a size of 0, the input shape is not needed.
    graph.node.append(
        helper.make_node("Reshape", ["a", "target"], ["zero_sized"], allowzero=1)
    )
    evaluator = _SymbolicEvaluator(graph)
    zero_sized = evaluator.eval_shape("zero_sized")
    from_input = evaluator.eval_shape("from_input")
    assert zero_sized is not None and from_input is not None
    assert tuple(int(dim) for dim in zero_sized) == (0, 3, 1)
    assert tuple(int(dim) for dim in from_input) == (2, 3, 1)


def test_negative_integer_division_in_shape_truncates_toward_zero() -> None:
    # ONNX integer Div truncates toward zero: -5 / 2 = -2.
    # Python floor division would incorrectly produce -3.
    size = helper.make_tensor_value_info("size", TensorProto.INT64, [1])
    y1 = helper.make_tensor_value_info("y1", TensorProto.FLOAT, [4])
    y2 = helper.make_tensor_value_info("y2", TensorProto.FLOAT, [None])

    initializers = [
        helper.make_tensor("a", TensorProto.INT64, [1], [-5]),
        helper.make_tensor("b", TensorProto.INT64, [1], [2]),
        helper.make_tensor("c", TensorProto.INT64, [1], [5]),
    ]

    nodes = [
        helper.make_node("Div", ["a", "b"], ["d"]),
        helper.make_node("Add", ["d", "c"], ["offset"]),
        helper.make_node("Add", ["size", "offset"], ["n"]),
        helper.make_node("ConstantOfShape", ["size"], ["y1"]),
        helper.make_node("ConstantOfShape", ["n"], ["y2"]),
    ]

    graph = helper.make_graph(
        nodes, "negative_div_shape", [size], [y1, y2], initializer=initializers
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", 18)]
    )
    model.ir_version = 10

    model, changed = infer_symbolic_shapes(model)
    assert changed

    # size = 4, so the expected dimension is 4 + (-2 + 5) = 7.
    actual = _dims(_value_info(model, "y2"))
    assert actual == [7], f"Expected y2 shape [7], got {actual}"
