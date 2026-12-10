"""Interval rules of comparisons, logic and the mask and index ops
(``sound_logic.py``), against ONNX Runtime on sampled inputs."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from emx_onnx_cgen.unit_spec.sound import sound_bounds

ort = pytest.importorskip("onnxruntime")

_TYPE_NAMES = {
    np.float32: "float",
    np.int64: "int64",
    np.int32: "int32",
    np.bool_: "bool",
}

Ranges = dict[str, tuple[tuple[int, ...], type, float, float]]


def _bounds(
    nodes: list[onnx.NodeProto],
    ranges: Ranges,
    constants: dict[str, np.ndarray] | None = None,
    *,
    types: dict[str, type] | None = None,
    reference: bool = False,
    samples: int = 30,
) -> dict[str, tuple[float, float]]:
    """The bounds of the outputs of ``nodes``, checked to hold for the
    outputs of ONNX Runtime (or of onnx.reference) on the bounds of the
    ranges and on random inputs within them. ``types`` gives the type of
    each output (float by default)."""
    constants = constants or {}
    types = types or {}
    outputs = [name for node in nodes for name in node.output if name]
    graph = helper.make_graph(
        nodes,
        "g",
        [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(np.dtype(dtype)), shape
            )
            for name, (shape, dtype, _, _) in ranges.items()
        ],
        [
            helper.make_tensor_value_info(
                name,
                helper.np_dtype_to_tensor_dtype(np.dtype(types.get(name, np.float32))),
                None,
            )
            for name in outputs
        ],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 21)])
    model.ir_version = 10
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {
        info.name: tuple(dim.dim_value for dim in info.type.tensor_type.shape.dim)
        for info in (*inferred.graph.value_info, *inferred.graph.output)
        if info.type.tensor_type.HasField("shape")
        and all(dim.HasField("dim_value") for dim in info.type.tensor_type.shape.dim)
    }
    bounds = sound_bounds(
        model.graph,
        {name: (low, high) for name, (_, _, low, high) in ranges.items()},
        constants,
        shapes
        | {name: shape for name, (shape, _, _, _) in ranges.items()}
        | {name: value.shape for name, value in constants.items()},
        {name: _TYPE_NAMES[dtype] for name, (_, dtype, _, _) in ranges.items()}
        | {name: _TYPE_NAMES[value.dtype.type] for name, value in constants.items()}
        | {name: _TYPE_NAMES[types.get(name, np.float32)] for name in outputs},
        21,
    )
    if reference:
        evaluator = ReferenceEvaluator(model)
        run = lambda feeds: evaluator.run(outputs, feeds)  # noqa: E731
    else:
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        run = lambda feeds: session.run(outputs, feeds)  # noqa: E731
    rng = np.random.default_rng(0)

    def sample(shape: tuple[int, ...], dtype: type, low: float, high: float):
        if dtype is np.float32:
            return rng.uniform(low, high, shape).astype(np.float32)
        return rng.integers(int(low), int(high), shape, endpoint=True).astype(dtype)

    feeds_list = [
        {
            name: np.full(shape, low, dtype)
            for name, (shape, dtype, low, _) in ranges.items()
        },
        {
            name: np.full(shape, high, dtype)
            for name, (shape, dtype, _, high) in ranges.items()
        },
    ] + [{name: sample(*spec) for name, spec in ranges.items()} for _ in range(samples)]
    for feeds in feeds_list:
        for name, value in zip(outputs, run(feeds)):
            value = np.asarray(value, np.float64)
            if name not in bounds or value.size == 0:
                continue
            low, high = bounds[name]
            tolerance = 1e-6 * max(1.0, abs(low), abs(high))
            assert low - tolerance <= value.min(), (name, value.min(), bounds[name])
            assert value.max() <= high + tolerance, (name, value.max(), bounds[name])
    return {name: bounds[name] for name in outputs if name in bounds}


_FLOAT_X = {"x": ((2, 3), np.float32, -1.0, 1.0)}


@pytest.mark.parametrize(
    ("op_type", "above", "below", "overlapping"),
    [
        ("Less", (1.0, 1.0), (0.0, 0.0), (0.0, 1.0)),
        ("LessOrEqual", (1.0, 1.0), (0.0, 0.0), (0.0, 1.0)),
        ("Greater", (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        ("GreaterOrEqual", (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        ("Equal", (0.0, 0.0), (0.0, 0.0), (0.0, 1.0)),
    ],
)
def test_comparisons_decide_where_the_bounds_do_not_overlap(
    op_type, above, below, overlapping
) -> None:
    constants = {
        "above": np.full((3,), 2.0, np.float32),
        "below": np.full((3,), -2.0, np.float32),
        "inside": np.array([-0.5, 0.0, 0.5], np.float32),
    }
    nodes = [
        helper.make_node(op_type, ["x", name], [f"{name}_out"])
        for name in ("above", "below", "inside")
    ]
    bounds = _bounds(
        nodes,
        _FLOAT_X,
        constants,
        types={f"{name}_out": np.bool_ for name in constants},
    )
    assert bounds == {
        "above_out": above,
        "below_out": below,
        "inside_out": overlapping,
    }


@pytest.mark.parametrize(
    ("op_type", "expected"),
    [
        ("Equal", 1.0),
        ("Less", 0.0),
        ("LessOrEqual", 1.0),
        ("Greater", 0.0),
        ("GreaterOrEqual", 1.0),
    ],
)
def test_comparison_of_a_tensor_with_itself(op_type, expected) -> None:
    node = helper.make_node(op_type, ["x", "x"], ["y"])
    assert _bounds([node], _FLOAT_X, types={"y": np.bool_}) == {
        "y": (expected, expected)
    }


def test_equal_of_integers() -> None:
    ranges = {"i": ((4,), np.int64, 0.0, 3.0)}
    constants = {"five": np.array(5, np.int64), "two": np.array(2, np.int64)}
    nodes = [
        helper.make_node("Equal", ["i", "five"], ["never"]),
        helper.make_node("Equal", ["i", "two"], ["maybe"]),
    ]
    bounds = _bounds(
        nodes, ranges, constants, types={"never": np.bool_, "maybe": np.bool_}
    )
    assert bounds == {"never": (0.0, 0.0), "maybe": (0.0, 1.0)}


def test_logic_combines_decided_bounds() -> None:
    constants = {
        "two": np.array(2.0, np.float32),
        "zero": np.array(0.0, np.float32),
    }
    nodes = [
        helper.make_node("Less", ["x", "two"], ["true"]),
        helper.make_node("Less", ["x", "zero"], ["open"]),
        helper.make_node("Not", ["true"], ["false"]),
        helper.make_node("And", ["true", "open"], ["and_open"]),
        helper.make_node("And", ["false", "open"], ["and_false"]),
        helper.make_node("Or", ["true", "open"], ["or_true"]),
        helper.make_node("Or", ["false", "open"], ["or_open"]),
        helper.make_node("Xor", ["true", "false"], ["xor_true"]),
        helper.make_node("Xor", ["true", "open"], ["xor_open"]),
        helper.make_node("Xor", ["open", "open"], ["xor_self"]),
    ]
    types = {name: np.bool_ for node in nodes for name in node.output}
    bounds = _bounds(nodes, _FLOAT_X, constants, types=types)
    assert bounds == {
        "true": (1.0, 1.0),
        "open": (0.0, 1.0),
        "false": (0.0, 0.0),
        "and_open": (0.0, 1.0),
        "and_false": (0.0, 0.0),
        "or_true": (1.0, 1.0),
        "or_open": (0.0, 1.0),
        "xor_true": (1.0, 1.0),
        "xor_open": (0.0, 1.0),
        "xor_self": (0.0, 0.0),
    }


def test_where_takes_the_input_its_computed_condition_picks() -> None:
    ranges = {
        **_FLOAT_X,
        "a": ((2, 3), np.float32, 10.0, 11.0),
        "b": ((2, 3), np.float32, -11.0, -10.0),
    }
    constants = {
        "limits": np.array([2.0, -2.0, 0.0], np.float32),
    }
    nodes = [
        helper.make_node("Less", ["x", "limits"], ["condition"]),
        helper.make_node("Where", ["condition", "a", "b"], ["picked"]),
        helper.make_node("Slice", ["picked", "start", "end", "axis"], ["first"]),
    ]
    constants |= {
        "start": np.array([0], np.int64),
        "end": np.array([1], np.int64),
        "axis": np.array([1], np.int64),
    }
    bounds = _bounds(nodes, ranges, constants, types={"condition": np.bool_})
    assert bounds["picked"] == (-11.0, 11.0)
    # Column 0 is always below its limit: only ``a``.
    assert bounds["first"] == (10.0, 11.0)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [(1.0, 2.0, (1.0, 1.0)), (-2.0, -1.0, (1.0, 1.0)), (-1.0, 1.0, (0.0, 1.0))],
)
def test_cast_to_bool(low, high, expected) -> None:
    node = helper.make_node("Cast", ["x"], ["y"], to=onnx.TensorProto.BOOL)
    ranges = {"x": ((2, 3), np.float32, low, high)}
    assert _bounds([node], ranges, types={"y": np.bool_}) == {"y": expected}


def test_cast_of_a_comparison_to_float() -> None:
    constants = {"two": np.array(2.0, np.float32)}
    nodes = [
        helper.make_node("Less", ["x", "two"], ["mask"]),
        helper.make_node("Cast", ["mask"], ["y"], to=onnx.TensorProto.FLOAT),
    ]
    bounds = _bounds(nodes, _FLOAT_X, constants, types={"mask": np.bool_})
    assert bounds["y"] == (1.0, 1.0)


@pytest.mark.parametrize(
    ("dtype", "fmod", "low", "high", "divisor", "expected"),
    [
        (np.int64, 0, 5, 7, 4, (1.0, 3.0)),
        (np.int64, 0, -7, 7, 4, (0.0, 4.0)),
        (np.int64, 0, -7, 7, -4, (-4.0, 0.0)),
        (np.int64, 0, 0, 2, 4, (0.0, 2.0)),
        (np.int64, 0, -7, -5, 4, (1.0, 3.0)),
        (np.int64, 1, -7, 7, 4, (-4.0, 4.0)),
        (np.int64, 1, -7, 7, -4, (-4.0, 4.0)),
        (np.int64, 1, 1, 3, 4, (1.0, 3.0)),
        (np.float32, 1, -7.5, 7.5, 2.5, (-2.5, 2.5)),
        (np.float32, 1, 5.5, 7.0, 2.5, (0.5, 2.0)),
        (np.float32, 0, -7.5, 7.5, 2.5, (0.0, 2.5)),
        (np.float32, 0, -7.5, 7.5, -2.5, (-2.5, 0.0)),
    ],
)
def test_mod(dtype, fmod, low, high, divisor, expected) -> None:
    node = helper.make_node("Mod", ["x", "divisor"], ["y"], fmod=fmod)
    bounds = _bounds(
        [node],
        {"x": ((16,), dtype, low, high)},
        {"divisor": np.array(divisor, dtype)},
        types={"y": dtype},
        # ONNX Runtime has no floating Mod with fmod 0.
        reference=dtype is np.float32 and fmod == 0,
    )
    assert bounds == {"y": expected}


def test_mod_by_a_divisor_range() -> None:
    node = helper.make_node("Mod", ["x", "d"], ["y"])
    ranges = {"x": ((8,), np.int64, -20, 20), "d": ((8,), np.int64, 2, 5)}
    assert _bounds([node], ranges, types={"y": np.int64}) == {"y": (0.0, 5.0)}


def test_mod_by_a_divisor_around_zero_has_no_bound() -> None:
    node = helper.make_node("Mod", ["x", "d"], ["y"], fmod=1)
    ranges = {"x": ((8,), np.float32, -20, 20), "d": ((8,), np.float32, -1, 5)}
    assert _bounds([node], ranges) == {}


def test_trilu_keeps_the_values_or_zero() -> None:
    ranges = {"x": ((3, 3), np.float32, 1.0, 2.0)}
    nodes = [
        helper.make_node("Trilu", ["x"], ["upper"]),
        helper.make_node("Trilu", ["x", "k"], ["below"], upper=0),
    ]
    bounds = _bounds(nodes, ranges, {"k": np.array(-5, np.int64)})
    # k = -5 leaves no element of a 3x3 matrix.
    assert bounds == {"upper": (0.0, 2.0), "below": (0.0, 0.0)}


def test_trilu_of_a_mask_of_unknown_shape() -> None:
    ranges = {"shape": ((2,), np.int64, 1, 4)}
    value = numpy_helper.from_array(np.array([-3.0], np.float32))
    nodes = [
        helper.make_node("ConstantOfShape", ["shape"], ["filled"], value=value),
        helper.make_node("Trilu", ["filled"], ["mask"]),
    ]
    bounds = _bounds(nodes, ranges)
    assert bounds == {"filled": (-3.0, -3.0), "mask": (-3.0, 0.0)}


def test_constant_of_shape_default_is_zero() -> None:
    ranges = {"shape": ((1,), np.int64, 1, 4)}
    node = helper.make_node("ConstantOfShape", ["shape"], ["y"])
    assert _bounds([node], ranges) == {"y": (0.0, 0.0)}


@pytest.mark.parametrize(
    ("reduction", "expected"),
    [("none", (0.0, 6.0)), ("max", (0.0, 6.0)), ("add", None)],
)
def test_scatter_nd(reduction, expected) -> None:
    ranges = {
        "data": ((4, 2), np.float32, 0.0, 1.0),
        "updates": ((2, 2), np.float32, 5.0, 6.0),
    }
    node = helper.make_node(
        "ScatterND", ["data", "indices", "updates"], ["y"], reduction=reduction
    )
    bounds = _bounds([node], ranges, {"indices": np.array([[1], [3]], np.int64)})
    assert bounds.get("y") == expected


def test_scatter_elements() -> None:
    ranges = {
        "data": ((3, 3), np.float32, -1.0, 1.0),
        "updates": ((1, 2), np.float32, 4.0, 5.0),
    }
    node = helper.make_node(
        "ScatterElements", ["data", "indices", "updates"], ["y"], axis=1
    )
    bounds = _bounds([node], ranges, {"indices": np.array([[0, 2]], np.int64)})
    assert bounds == {"y": (-1.0, 5.0)}


def test_range() -> None:
    ranges = {"limit": ((), np.int64, 1, 10)}
    constants = {"start": np.array(0, np.int64), "delta": np.array(1, np.int64)}
    node = helper.make_node("Range", ["start", "limit", "delta"], ["y"])
    bounds = _bounds([node], ranges, constants, types={"y": np.int64})
    assert bounds == {"y": (0.0, 10.0)}


@pytest.mark.parametrize("op_type", ["ArgMax", "ArgMin"])
def test_arg_extremes_index_the_reduced_axis(op_type) -> None:
    ranges = {"x": ((2, 5), np.float32, -1.0, 1.0)}
    node = helper.make_node(op_type, ["x"], ["y"], axis=-1)
    bounds = _bounds([node], ranges, types={"y": np.int64})
    assert bounds == {"y": (0.0, 4.0)}


def test_cast_like() -> None:
    ranges = {"x": ((2, 3), np.float32, -1.5, 2.5)}
    constants = {
        "int_like": np.array(0, np.int32),
        "bool_like": np.array(False, np.bool_),
    }
    nodes = [
        helper.make_node("CastLike", ["x", "int_like"], ["as_int"]),
        helper.make_node("CastLike", ["x", "bool_like"], ["as_bool"]),
    ]
    bounds = _bounds(
        nodes, ranges, constants, types={"as_int": np.int32, "as_bool": np.bool_}
    )
    assert bounds == {"as_int": (-1.0, 2.0), "as_bool": (0.0, 1.0)}


def test_shape_and_size_of_a_known_shape() -> None:
    ranges = {"x": ((2, 5, 3), np.float32, -1.0, 1.0)}
    nodes = [
        helper.make_node("Shape", ["x"], ["dims"]),
        helper.make_node("Shape", ["x"], ["last"], start=-1),
        helper.make_node("Size", ["x"], ["size"]),
    ]
    types = {"dims": np.int64, "last": np.int64, "size": np.int64}
    bounds = _bounds(nodes, ranges, types=types)
    assert bounds == {"dims": (2.0, 5.0), "last": (3.0, 3.0), "size": (30.0, 30.0)}


def test_range_with_a_computed_step() -> None:
    ranges = {"delta": ((), np.int64, 1, 3)}
    constants = {"start": np.array(2, np.int64), "limit": np.array(9, np.int64)}
    node = helper.make_node("Range", ["start", "limit", "delta"], ["y"])
    bounds = _bounds([node], ranges, constants, types={"y": np.int64})
    assert bounds == {"y": (2.0, 9.0)}


def test_bool_constant_in_a_mask() -> None:
    constants = {"keep": np.array([True, False, True], np.bool_)}
    nodes = [
        helper.make_node("Not", ["keep"], ["hidden"]),
        helper.make_node("Where", ["hidden", "x", "zero"], ["y"]),
    ]
    constants["zero"] = np.array(0.0, np.float32)
    bounds = _bounds(nodes, _FLOAT_X, constants, types={"hidden": np.bool_})
    assert bounds == {"hidden": (0.0, 1.0), "y": (-1.0, 1.0)}
