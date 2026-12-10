"""Interval rules of If, Loop and Scan (``sound_control.py``), against ONNX
Runtime on sampled inputs, and the bounds of the tensors of their
subgraphs."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from unit_spec_bounds import checked_bounds

from emx_onnx_cgen.unit_spec.onnx_spec import build_onnx_spec
from emx_onnx_cgen.unit_spec.sound import sound_bounds

pytest.importorskip("onnxruntime")

_FLOAT = TensorProto.FLOAT


def _value(name: str, elem_type: int = _FLOAT, shape=None):
    return helper.make_tensor_value_info(name, elem_type, shape)


def _branches() -> dict[str, onnx.GraphProto]:
    then_branch = helper.make_graph(
        [
            helper.make_node("Mul", ["x", "two"], ["doubled"]),
            helper.make_node("Add", ["doubled", "one"], ["then_y"]),
        ],
        "then",
        [],
        [_value("then_y")],
        [
            helper.make_tensor("two", _FLOAT, [], [2.0]),
            helper.make_tensor("one", _FLOAT, [], [1.0]),
        ],
    )
    else_branch = helper.make_graph(
        [helper.make_node("Neg", ["x"], ["else_y"])], "else", [], [_value("else_y")]
    )
    return {"then_branch": then_branch, "else_branch": else_branch}


_X = {"x": ((2, 3), np.float32, -1.0, 2.0)}


def test_if_with_a_computed_condition_joins_both_branches() -> None:
    nodes = [
        helper.make_node("ReduceSum", ["x"], ["total"], keepdims=0),
        helper.make_node("Greater", ["total", "zero"], ["condition"]),
        helper.make_node("If", ["condition"], ["y"], **_branches()),
    ]
    constants = {"zero": np.array(0.0, np.float32)}
    bounds = checked_bounds(
        nodes, _X, constants, types={"condition": np.bool_}, samples=40
    )
    # then: 2x + 1 within [-1, 5]; else: -x within [-2, 1].
    assert bounds["y"] == (-2.0, 5.0)


@pytest.mark.parametrize(
    ("condition", "expected"), [(True, (-1.0, 5.0)), (False, (-2.0, 1.0))]
)
def test_if_with_a_constant_condition_takes_its_branch(condition, expected) -> None:
    node = helper.make_node("If", ["condition"], ["y"], **_branches())
    constants = {"condition": np.array(condition)}
    assert checked_bounds([node], _X, constants)["y"] == expected


def _model(nodes, inputs, outputs, initializers=()) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, "g", inputs, outputs, list(initializers))
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 21)])
    model.ir_version = 10
    return model


def test_the_tensors_of_both_branches_get_bounds() -> None:
    node = helper.make_node("If", ["condition"], ["y"], **_branches())
    bounds = sound_bounds(
        helper.make_graph([node], "g", [], []),
        {"x": (-1.0, 2.0), "condition": (0.0, 1.0)},
        {},
        {"x": (2, 3), "condition": ()},
        {"x": "float", "condition": "bool"},
        21,
    )
    assert bounds["doubled"] == (-2.0, 4.0)
    assert bounds["then_y"] == (-1.0, 5.0)
    assert bounds["else_y"] == (-2.0, 1.0)


def test_the_spec_lists_the_tensors_of_subgraphs_with_their_bounds() -> None:
    node = helper.make_node("If", ["condition"], ["y"], **_branches())
    model = _model(
        [node],
        [_value("x", shape=[2, 3]), _value("condition", TensorProto.BOOL, [])],
        [_value("y", shape=[2, 3])],
    )
    for name, low, high in (("x", -1, 2), ("condition", 0, 1)):
        info = next(value for value in model.graph.input if value.name == name)
        info.metadata_props.add(key="com.emmtrix.spec.range", value=f"[{low}..{high}]")
    spec = build_onnx_spec(model)
    assert spec.tensors["doubled"].sound_range == (-2.0, 4.0)
    assert spec.tensors["doubled"].producer == "If#0/then_branch/Mul#0"
    assert spec.tensors["y"].sound_range == (-2.0, 5.0)


def _cumulative_sum_body() -> onnx.GraphProto:
    return helper.make_graph(
        [
            helper.make_node("Add", ["sum_in", "row"], ["sum_out"]),
            helper.make_node("Identity", ["sum_out"], ["scanned"]),
        ],
        "body",
        [_value("sum_in", shape=[3]), _value("row", shape=[3])],
        [_value("sum_out", shape=[3]), _value("scanned", shape=[3])],
    )


@pytest.mark.parametrize("direction", [0, 1])
@pytest.mark.parametrize("axis", [0, 1])
def test_scan_runs_the_body_per_slice(direction, axis) -> None:
    node = helper.make_node(
        "Scan",
        ["initial", "x"],
        ["final", "scanned_all"],
        body=_cumulative_sum_body(),
        num_scan_inputs=1,
        scan_input_axes=[axis],
        scan_input_directions=[direction],
        scan_output_directions=[direction],
    )
    shape = (4, 3) if axis == 0 else (3, 4)
    ranges = {"x": (shape, np.float32, -1.0, 2.0)}
    constants = {"initial": np.zeros(3, np.float32)}
    bounds = checked_bounds([node], ranges, constants)
    assert bounds == {"final": (-4.0, 8.0), "scanned_all": (-4.0, 8.0)}


def test_scan_bounds_the_body_over_all_iterations() -> None:
    node = helper.make_node(
        "Scan",
        ["initial", "x"],
        ["final", "scanned_all"],
        body=_cumulative_sum_body(),
        num_scan_inputs=1,
    )
    bounds = sound_bounds(
        helper.make_graph([node], "g", [], []),
        {"x": (-1.0, 2.0)},
        {"initial": np.zeros(3, np.float32)},
        {"x": (4, 3)},
        {"x": "float"},
        21,
    )
    assert bounds["sum_out"] == (-4.0, 8.0)
    assert bounds["row"] == (-1.0, 2.0)


def _loop_body(*, stop_on: str | None = None, counted: bool = True) -> onnx.GraphProto:
    """v + x + i (or v + x) per iteration; the condition stays or becomes
    v < limit."""
    nodes = [
        helper.make_node("Cast", ["i"], ["i_float"], to=_FLOAT),
        helper.make_node("Add", ["v_in", "x"], ["v_plus_x"]),
        helper.make_node(
            "Add", ["v_plus_x", "i_float" if counted else "zero_float"], ["v_out"]
        ),
        helper.make_node("Identity", ["v_out"], ["scanned"]),
    ]
    if stop_on is None:
        nodes.append(helper.make_node("Identity", ["condition_in"], ["condition_out"]))
    else:
        nodes.append(helper.make_node("ReduceMax", ["v_out"], ["largest"], keepdims=0))
        nodes.append(helper.make_node("Less", ["largest", stop_on], ["condition_out"]))
    return helper.make_graph(
        nodes,
        "body",
        [
            _value("i", TensorProto.INT64, []),
            _value("condition_in", TensorProto.BOOL, []),
            _value("v_in", shape=[2, 3]),
        ],
        [
            _value("condition_out", TensorProto.BOOL, []),
            _value("v_out", shape=[2, 3]),
            _value("scanned", shape=[2, 3]),
        ],
    )


def test_loop_with_a_trip_count() -> None:
    node = helper.make_node(
        "Loop", ["trips", "go", "v"], ["final", "scanned_all"], body=_loop_body()
    )
    constants = {
        "trips": np.array(3, np.int64),
        "go": np.array(True),
        "v": np.zeros((2, 3), np.float32),
    }
    bounds = checked_bounds([node], _X, constants)
    # Three times x within [-1, 2], plus 0 + 1 + 2.
    assert bounds["final"] == (0.0, 9.0)
    # After 1, 2 and 3 iterations.
    assert bounds["scanned_all"] == (-1.0, 9.0)


def test_loop_with_a_condition_joins_every_stop() -> None:
    node = helper.make_node(
        "Loop",
        ["trips", "go", "v"],
        ["final", "scanned_all"],
        body=_loop_body(stop_on="limit"),
    )
    constants = {
        "trips": np.array(4, np.int64),
        "go": np.array(True),
        "v": np.zeros((2, 3), np.float32),
        "limit": np.array(3.0, np.float32),
    }
    bounds = checked_bounds([node], _X, constants, samples=60)
    # It stops after 1 to 4 iterations.
    assert bounds["final"] == (-1.0, 14.0)


def test_loop_without_a_trip_count_ends_where_its_condition_does() -> None:
    node = helper.make_node(
        "Loop",
        ["", "go", "v"],
        ["final", "scanned_all"],
        body=_loop_body(stop_on="limit"),
    )
    constants = {
        "go": np.array(True),
        "v": np.zeros((2, 3), np.float32),
        "limit": np.array(3.0, np.float32),
    }
    # v grows by at least i - 1: certainly beyond the limit after 5 steps.
    assert checked_bounds([node], _X, constants, samples=60)["final"] == (-1.0, 20.0)


def test_loop_without_an_end_has_no_bound() -> None:
    node = helper.make_node(
        "Loop",
        ["", "go", "v"],
        ["final", "scanned_all"],
        body=_loop_body(stop_on="limit", counted=False),
    )
    constants = {
        "zero_float": np.array(0.0, np.float32),
        "go": np.array(True),
        "v": np.zeros((2, 3), np.float32),
        "limit": np.array(3.0, np.float32),
    }
    graph = helper.make_graph([node], "g", [], [])
    bounds = sound_bounds(
        graph,
        {"x": (-1.0, 2.0)},
        constants,
        {"x": (2, 3)},
        {"x": "float"},
        21,
    )
    assert "final" not in bounds
    # A loop the rule gives up on bounds none of the tensors of its body.
    assert "v_out" not in bounds


def test_loop_that_never_runs_keeps_its_initial_values() -> None:
    node = helper.make_node(
        "Loop", ["trips", "go", "v"], ["final", "scanned_all"], body=_loop_body()
    )
    constants = {
        "trips": np.array(3, np.int64),
        "go": np.array(False),
        "v": np.full((2, 3), 7.0, np.float32),
    }
    assert checked_bounds([node], _X, constants)["final"] == (7.0, 7.0)


def test_if_inside_a_loop() -> None:
    inner_if = helper.make_node(
        "If",
        ["condition_in"],
        ["v_out"],
        **{
            "then_branch": helper.make_graph(
                [helper.make_node("Add", ["v_in", "x"], ["inner_sum"])],
                "then",
                [],
                [_value("inner_sum", shape=[2, 3])],
            ),
            "else_branch": helper.make_graph(
                [helper.make_node("Identity", ["v_in"], ["inner_same"])],
                "else",
                [],
                [_value("inner_same", shape=[2, 3])],
            ),
        },
    )
    body = helper.make_graph(
        [
            inner_if,
            helper.make_node("Identity", ["condition_in"], ["condition_out"]),
        ],
        "body",
        [
            _value("i", TensorProto.INT64, []),
            _value("condition_in", TensorProto.BOOL, []),
            _value("v_in", shape=[2, 3]),
        ],
        [_value("condition_out", TensorProto.BOOL, []), _value("v_out", shape=[2, 3])],
    )
    node = helper.make_node("Loop", ["trips", "go", "v"], ["final"], body=body)
    constants = {
        "trips": np.array(2, np.int64),
        "go": np.array(True),
        "v": np.zeros((2, 3), np.float32),
    }
    assert checked_bounds([node], _X, constants)["final"] == (-2.0, 4.0)


def _bounds(nodes, ranges, constants, shapes, types):
    graph = helper.make_graph(nodes, "g", [], [])
    return sound_bounds(graph, ranges, constants, shapes, types, 21)


def test_an_if_in_a_loop_without_an_end_bounds_none_of_its_tensors() -> None:
    inner_if = helper.make_node(
        "If",
        ["condition_in"],
        ["v_out"],
        then_branch=helper.make_graph(
            [helper.make_node("Add", ["v_in", "x"], ["inner_sum"])],
            "then",
            [],
            [_value("inner_sum", shape=[2, 3])],
        ),
        else_branch=helper.make_graph(
            [helper.make_node("Identity", ["v_in"], ["inner_same"])],
            "else",
            [],
            [_value("inner_same", shape=[2, 3])],
        ),
    )
    body = helper.make_graph(
        [inner_if, helper.make_node("Identity", ["condition_in"], ["condition_out"])],
        "body",
        [
            _value("i", TensorProto.INT64, []),
            _value("condition_in", TensorProto.BOOL, []),
            _value("v_in", shape=[2, 3]),
        ],
        [_value("condition_out", TensorProto.BOOL, []), _value("v_out", shape=[2, 3])],
    )
    node = helper.make_node("Loop", ["", "go", "v"], ["final"], body=body)
    constants = {"go": np.array(True), "v": np.zeros((2, 3), np.float32)}
    bounds = _bounds(
        [node], {"x": (-1.0, 2.0)}, constants, {"x": (2, 3)}, {"x": "float"}
    )
    assert "final" not in bounds
    assert "inner_sum" not in bounds and "v_out" not in bounds


def test_a_constant_node_in_a_branch() -> None:
    then_branch = helper.make_graph(
        [
            helper.make_node("Constant", [], ["three"], value_float=3.0),
            helper.make_node("Mul", ["x", "three"], ["tripled"]),
        ],
        "then",
        [],
        [_value("tripled")],
    )
    node = helper.make_node(
        "If", ["condition"], ["y"], then_branch=then_branch, else_branch=then_branch
    )
    constants = {"condition": np.array(True)}
    assert checked_bounds([node], _X, constants)["y"] == (-3.0, 6.0)


def test_both_branches_get_bounds_where_the_lowering_computes_both() -> None:
    """A computed condition that is always true: the output takes the then
    branch alone, but the lowered model computes both branches."""
    nodes = [
        helper.make_node("Abs", ["x"], ["size"]),
        helper.make_node("ReduceMin", ["size"], ["smallest"], keepdims=0),
        helper.make_node("GreaterOrEqual", ["smallest", "zero"], ["condition"]),
        helper.make_node("If", ["condition"], ["y"], **_branches()),
    ]
    constants = {"zero": np.array(0.0, np.float32)}
    bounds = checked_bounds(nodes, _X, constants, types={"condition": np.bool_})
    assert bounds["y"] == (-1.0, 5.0)
    full = _bounds(
        nodes,
        {"x": (-1.0, 2.0)},
        constants,
        {"x": (2, 3)},
        {"x": "float", "condition": "bool"},
    )
    assert full["else_y"] == (-2.0, 1.0)


def test_an_empty_tensor_has_no_bound() -> None:
    nodes = [
        helper.make_node("Slice", ["x", "start", "end", "axis"], ["empty"]),
        helper.make_node("Relu", ["x"], ["y"]),
    ]
    constants = {
        "start": np.array([1], np.int64),
        "end": np.array([1], np.int64),
        "axis": np.array([0], np.int64),
    }
    bounds = _bounds(
        nodes, {"x": (-1.0, 2.0)}, constants, {"x": (2, 3)}, {"x": "float"}
    )
    assert "empty" not in bounds
    assert bounds["y"] == (0.0, 2.0)


def test_constants_inside_subgraphs_get_their_values() -> None:
    then_branch = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["three"],
                value=helper.make_tensor("t", _FLOAT, [], [3.0]),
            ),
            helper.make_node("Mul", ["three", "two"], ["six"]),
            helper.make_node("Mul", ["x", "six"], ["then_y"]),
        ],
        "then",
        [],
        [_value("then_y")],
        [helper.make_tensor("two", _FLOAT, [], [2.0])],
    )
    # The other branch uses the name three for another value.
    else_branch = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["three"],
                value=helper.make_tensor("t", _FLOAT, [], [-1.0]),
            ),
            helper.make_node("Neg", ["three"], ["one"]),
            helper.make_node("Mul", ["x", "one"], ["else_y"]),
        ],
        "else",
        [],
        [_value("else_y")],
    )
    node = helper.make_node(
        "If", ["condition"], ["y"], then_branch=then_branch, else_branch=else_branch
    )
    model = _model(
        [node],
        [_value("x", shape=[2, 3]), _value("condition", TensorProto.BOOL, [])],
        [_value("y", shape=[2, 3])],
    )
    spec = build_onnx_spec(model)
    assert spec.tensors["two"].kind == "initializer"
    assert spec.tensors["six"].kind == "constant"
    # Each branch computes from its own three.
    assert spec.tensors["six"].value_range.text == "[6.0..6.0]"
    assert spec.tensors["one"].value_range.text == "[1.0..1.0]"
