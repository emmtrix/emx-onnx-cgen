"""Sound and derived ranges of the unit specification."""

from __future__ import annotations

import itertools
import json
import math
import re

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from shared.scalar_functions import onnx_scalar_functions

from emx_onnx_cgen.codegen.binding import function_bodies
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.helper_calls import (
    Constant,
    InputElement,
    Magnitude,
    MinusMaximum,
    SumOfExpMinusMaximum,
    SumOfTerms,
)
from emx_onnx_cgen.unit_spec.onnx_spec import build_onnx_spec
from emx_onnx_cgen.unit_spec.ranges import derived_range, sound_range, union_range
from emx_onnx_cgen.unit_spec import zonotope
from emx_onnx_cgen.unit_spec.sound import sound_bounds

from test_unit_spec import _meta, _mlp_model, _model, _unit_spec


def _needs(spec) -> dict[str, dict]:
    return json.loads(spec.to_json())["versions"]["1.0"]["needs"]


# -- spelling of sound ranges --------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "integer", "expected"),
    [
        # One decimal, rounded outward; exact bounds stay.
        (0.0, 2.04, False, "[0.0..2.1]"),
        (-0.74, 0.75, False, "[-0.8..0.8]"),
        # A narrow span gets more decimals until it has 10 steps.
        (0.0, 0.5, False, "[0.00..0.50]"),
        (2.0, 7.5, True, "[2..8]"),
        (1.5, 1.5, False, "[1.5..1.5]"),
    ],
)
def test_sound_range(low, high, integer, expected) -> None:
    value_range = sound_range(low, high, integer=integer)
    assert value_range.text == expected
    assert value_range.source == "sound"
    assert value_range.low <= low and value_range.high >= high


def test_single_sound_value_in_the_element_type() -> None:
    value = float(np.float32(0.1))
    value_range = sound_range(value, value, integer=False, dtype=np.dtype(np.float32))
    assert value_range.text == "[0.1..0.1]"


def test_sound_range_of_large_values() -> None:
    value_range = sound_range(-3.0e38, 3.0e38, integer=False)
    assert value_range.low <= -3.0e38 and value_range.high >= 3.0e38


def test_union_of_ranges_with_many_decimals() -> None:
    """An exact value with more decimals than any step does not break it."""
    exact = sound_range(0.1234567890123456, 0.1234567890123456, integer=False)
    wide = sound_range(0.0, 2.0, integer=False)
    assert union_range([exact, wide]).text == "[0.0..2.0]"


def test_derived_single_values_are_exact() -> None:
    third = float(np.float32(1) / np.float32(3))
    assert (
        derived_range(third, third, 1).text
        == "[0.3333333432674408..0.3333333432674408]"
    )
    # The union of single values steps as finely as it needs to.
    union = union_range([derived_range(third, third, 1), derived_range(3.0, 3.0, 1)])
    assert union.text == "[0.3..3.0]"


# -- ranges in the spec --------------------------------------------------------


def test_intermediate_tensors_get_sound_ranges() -> None:
    _, _, spec = _unit_spec(_mlp_model(), "mlp")
    needs = _needs(spec)
    relu_input = needs["IF-MLP-NODE1-INPUT0"]
    assert relu_input["range_source"] == "sound"
    assert relu_input["constraint"].startswith("Range: [")
    assert "by interval and zonotope propagation" in relu_input["content"]


def test_spec_names_the_op_where_propagation_stops() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    model = _model(
        [
            helper.make_node("Bernoulli", ["x"], ["s"], name="bernoulli"),
            helper.make_node("Relu", ["s"], ["r"], name="relu"),
            helper.make_node("Exp", ["r"], ["y"], name="exp"),
        ],
        [x],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    _meta(model.graph.input[0], range="[-1.0..1.0]")
    _, _, spec = _unit_spec(model, "bernoulli")
    needs = _needs(spec)
    relu_input = needs["IF-BERNOULLI-NODE1-INPUT0"]
    assert relu_input["constraint"] is None
    assert (
        "interval propagation has no rule for Bernoulli bernoulli"
        in relu_input["content"]
    )
    second = needs["IF-BERNOULLI-NODE2-INPUT0"]
    assert "an input of Relu relu has no range" in second["content"]


# -- derived ranges of helper arguments ----------------------------------------


def test_helper_argument_bounds() -> None:
    x = (-2.0, 3.0)
    assert MinusMaximum().bound([x]) == (-5.0, 0.0)
    assert SumOfExpMinusMaximum(10).bound([x]) == (1.0, 10.0)
    assert SumOfExpMinusMaximum(None).bound([x]) is None
    assert SumOfExpMinusMaximum(0).bound([x]) is None
    assert InputElement((0, 2)).bound([x, None, (-4.0, 1.0)]) == (-4.0, 3.0)
    # Every input it names needs a bound.
    assert InputElement((0, 1)).bound([x, None]) is None
    assert InputElement((1,)).bound([x]) is None
    assert MinusMaximum().bound([None]) is None
    assert Constant(0.5).bound([None]) == (0.5, 0.5)
    assert Magnitude().bound([x]) == (0.0, 3.0)
    assert Magnitude().bound([(-4.0, -1.0)]) == (1.0, 4.0)
    limit = float(np.finfo(np.float32).max)
    assert SumOfTerms(4, "x", limit).bound([x]) == (-8.0, 12.0)
    assert SumOfTerms(2, "power", limit, power=2.0).bound([x]) == (0.0, 18.0)
    assert SumOfTerms(2, "power", limit, power=2.0).bound([(1.0, 3.0)]) == (2.0, 18.0)
    # Fewer terms at the border of a pooling window: from 0.
    assert SumOfTerms(2, "power", limit, power=2.0, every_term=False).bound(
        [(1.0, 3.0)]
    ) == (0.0, 18.0)
    assert SumOfTerms(3, "exp", limit).bound([(0.0, 1.0)]) == (3.0, 3 * math.e)
    # exp overflows the type the kernel adds in: the argument is inf.
    assert SumOfTerms(3, "exp", limit).bound([(0.0, 100.0)]) is None
    assert SumOfTerms(3, "exp", limit).bound([(0.0, 1000.0)]) is None
    assert SumOfTerms(None, "x", limit).bound([x]) is None


def _op_model(op_type: str, inputs: int, **attributes) -> onnx.ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    op_type, [f"x{i}" for i in range(inputs)], ["y"], **attributes
                )
            ],
            "g",
            [
                helper.make_tensor_value_info(f"x{i}", TensorProto.FLOAT, [2, 3])
                for i in range(inputs)
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_operatorsetid("", 20)],
        ir_version=10,
    )


def _node_function(model: onnx.ModelProto):
    """The body and the binding of the model's only node function."""
    code, _, binding = Compiler(
        CompilerOptions(model_name="m")
    ).compile_with_weight_data_and_binding(model)
    function = binding.by_kind("node")[0]
    return function_bodies(code)[function.name], function


_UNARY_OPS = (
    "Abs Acos Acosh Asin Asinh Atan Atanh Ceil Cos Cosh Elu Erf Exp Floor Gelu "
    "HardSigmoid HardSwish LeakyRelu Log Mish Neg Reciprocal Relu Round Selu "
    "Sigmoid Sign Sin Sinh Softplus Softsign Sqrt Tan Tanh"
).split()
_ELEMENT = r"input{}\[i0\]\[i1\]"
_KERNEL_CASES = [
    *((op, 1, {}, _ELEMENT.format(0)) for op in _UNARY_OPS),
    *(
        (
            op,
            2,
            {"fmod": 1} if op == "Mod" else {},
            _ELEMENT.format(0) + ", " + _ELEMENT.format(1),
        )
        for op in ("Add", "Sub", "Mul", "Div", "Pow", "Mod")
    ),
    *((op, 3, {}, "acc, " + _ELEMENT.format(r"[12]")) for op in ("Max", "Min")),
]


@pytest.mark.parametrize(
    ("op_type", "inputs", "attributes", "arguments"), _KERNEL_CASES
)
def test_declared_helper_calls_match_the_kernels(
    op_type, inputs, attributes, arguments
):
    """The kernel declares a call of every helper it calls, with the
    arguments it passes: check it in the generated code."""
    body, function = _node_function(_op_model(op_type, inputs, **attributes))
    calls = re.findall(r"(ref_scalar_\w+)\((.*)\);", body)
    assert calls
    declared = {item.helper: item for item in function.helper_arguments}
    for name, args in calls:
        assert name in declared, (name, declared)
        assert len(declared[name].arguments) == args.count(",") + 1
        assert re.fullmatch(arguments, args), (name, args)
    if op_type in ("Max", "Min"):
        # The fold starts at an input element.
        assert re.search(r"acc = " + _ELEMENT.format(0) + ";", body)


@pytest.mark.parametrize("op_type", ["Softmax", "LogSoftmax"])
def test_softmax_helper_calls_match_the_kernel(op_type: str) -> None:
    body, function = _node_function(_op_model(op_type, 1, axis=1))
    declared = {item.helper: item.arguments for item in function.helper_arguments}
    # The running maximum starts at an input element, not at -inf.
    assert re.search(r"max_value = input0\[i0\]\[0\];", body)
    assert re.search(r"ref_scalar_f32_maximum\(max_value, input0\[i0\]\[i1\]\)", body)
    assert declared["ref_scalar_f32_maximum"] == (InputElement((0,)),) * 2
    assert re.search(r"ref_scalar_f32_exp\(input0\[i0\]\[i1\] - max_value\)", body)
    assert declared["ref_scalar_f32_exp"] == (MinusMaximum(),)
    if op_type == "LogSoftmax":
        assert re.search(r"ref_scalar_f32_log\(sum\)", body)
        assert declared["ref_scalar_f32_log"] == (SumOfExpMinusMaximum(3),)
    else:
        assert "ref_scalar_f32_log" not in declared


def _reduce_model(op_type: str, **attributes) -> onnx.ModelProto:
    axes = numpy_helper.from_array(np.array([1], np.int64), "axes")
    model = _model(
        [helper.make_node(op_type, ["x", "axes"], ["y"], name="r", **attributes)],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1])],
        [axes],
        opset=18,
    )
    _meta(model.graph.input[0], range="[-1.0..2.0]")
    return model


@pytest.mark.parametrize(
    ("op_type", "calls", "ranges"),
    [
        ("ReduceL1", {"abs": r"input0\[i0\]\[r0\]"}, {"ABS-A": "[-1.0..2.0]"}),
        ("ReduceL2", {"sqrt": "acc"}, {"SQRT-A": "[0.0..12.0]"}),
        ("ReduceLogSum", {"log": "acc"}, {"LOG-A": "[-3.0..6.0]"}),
        (
            # The maximum first, so that exp gets x - max(x) <= 0.
            "ReduceLogSumExp",
            {
                "maximum": r"max_value, input0\[i0\]\[r0\]",
                "exp": r"input0\[i0\]\[r0\] - max_value",
                "log": "acc",
            },
            {
                "MAXIMUM-A": "[-1.0..2.0]",
                "EXP-A": "[-3.0..0.0]",
                "LOG-A": "[1.0..3.0]",
            },
        ),
        ("ReduceSum", {}, {}),
        # The running maximum starts at the first element, not at -inf.
        (
            "ReduceMax",
            {"max_or_nan": r"acc, input0\[i0\]\[r0\]"},
            {"MAX_OR_NAN-A": "[-1.0..2.0]", "MAX_OR_NAN-B": "[-1.0..2.0]"},
        ),
        (
            "ReduceMin",
            {"min_or_nan": r"acc, input0\[i0\]\[r0\]"},
            {"MIN_OR_NAN-A": "[-1.0..2.0]"},
        ),
    ],
)
def test_reduction_helper_calls_match_the_kernel(op_type, calls, ranges) -> None:
    model = _reduce_model(op_type, keepdims=1)
    body, function = _node_function(model)
    found = dict(re.findall(r"ref_scalar_f32_(\w+)\(([^()]*)\)", body))
    assert set(found) == set(calls)
    for name, argument in calls.items():
        assert re.fullmatch(argument, found[name]), (name, found[name])
    declared = {item.helper for item in function.helper_arguments}
    assert declared == {f"ref_scalar_f32_{name}" for name in calls}
    _, _, spec = _unit_spec(model, "r")
    needs = _needs(spec)
    for key, expected in ranges.items():
        assert needs[f"IF-R-REF_F32_{key}"]["constraint"].startswith(
            f"Range: {expected}"
        )


def test_lp_pool_helper_calls_match_the_kernel() -> None:
    model = _model(
        [helper.make_node("LpPool", ["x"], ["y"], name="p", kernel_shape=[2], p=3)],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 3])],
        opset=18,
    )
    _meta(model.graph.input[0], range="[-1.0..2.0]")
    body, function = _node_function(model)
    assert re.search(
        r"ref_scalar_f32_pow\(ref_scalar_f32_abs\(value\), \(float\)3\.0\)", body
    )
    assert re.search(
        r"= ref_scalar_f32_pow\(acc, \(float\)1\.0 / \(float\)3\.0\);", body
    )
    assert re.search(r"acc \+= ref_scalar_f32_pow", body)
    declared = [(item.helper, item.arguments) for item in function.helper_arguments]
    assert [name for name, _ in declared] == [
        "ref_scalar_f32_abs",
        "ref_scalar_f32_pow",
        "ref_scalar_f32_pow",
    ]
    _, _, spec = _unit_spec(model, "p")
    needs = _needs(spec)
    # |x|^3 up to 8, two terms per window: up to 16; the exponents 3 and 1/3.
    assert needs["IF-P-REF_F32_POW-A"]["constraint"] == "Range: [0.0..16.0]"
    assert needs["IF-P-REF_F32_POW-B"]["constraint"] == "Range: [0.3..3.0]"


def test_helper_without_a_rule_for_one_caller_has_no_range() -> None:
    """Hardmax declares no helper calls: no rule, no range."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    model = _model(
        [
            helper.make_node("Softmax", ["x"], ["s"], name="softmax"),
            helper.make_node("Hardmax", ["s"], ["y"], name="hard"),
        ],
        [x],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    _meta(model.graph.input[0], range="[-1.0..1.0]")
    _, _, spec = _unit_spec(model, "hard")
    needs = _needs(spec)
    maximum = needs["IF-HARD-REF_F32_MAXIMUM-A"]
    assert maximum["constraint"] is None
    assert "no rule for the arguments Hardmax hard passes" in maximum["content"]
    exp = needs["IF-HARD-REF_F32_EXP-A"]
    assert exp["constraint"] == "Range: [-2.0..0.0]"
    assert exp["range_source"] == "derived"


# -- sound ranges --------------------------------------------------------------


def _bounds(
    nodes, inputs, constants, shapes=None, opset=17, elem_types=None, **options
):
    graph = helper.make_graph(nodes, "g", [], [])
    names = {name for node in nodes for name in (*node.input, *node.output)}
    types = {name: "float" for name in names} | (elem_types or {})
    return sound_bounds(graph, inputs, constants, shapes or {}, types, opset, **options)


# The domain of the functions that are not defined on all reals.
_DOMAINS = {
    "Log": (0.05, 4.0),
    "Sqrt": (0.05, 4.0),
    "Asin": (-1.0, 1.0),
    "Acos": (-1.0, 1.0),
    "Atanh": (-0.95, 0.95),
    "Acosh": (1.0, 4.0),
}


@pytest.mark.parametrize(
    ("op_type", "function"),
    [
        (op, function)
        for op, function in sorted(onnx_scalar_functions().items())
        if function.monotonicity is not None
    ],
)
def test_scalar_monotonicity_holds_for_the_onnx_op(op_type, function) -> None:
    """ScalarFunction.monotonicity, which the interval rules use for the
    elementwise ops, against the ONNX reference of the op."""
    arity = len(function.monotonicity)
    grid = np.linspace(*_DOMAINS.get(op_type, (-4.0, 4.0)), 81)
    others = np.array([-1.5, 0.25, 2.0])
    model = _op_model(op_type, arity)
    evaluator = ReferenceEvaluator(model)
    for argument, sign in enumerate(function.monotonicity):
        for other in others:
            feeds = {f"x{i}": np.full((2, 3), other, np.float32) for i in range(arity)}
            values = []
            for value in grid:
                feeds[f"x{argument}"] = np.full((2, 3), value, np.float32)
                values.append(float(evaluator.run(None, feeds)[0][0, 0]))
            steps = np.diff(values) * sign
            assert (steps >= 0).all(), (argument, other)


def test_matmul_with_a_constant_is_exact_per_column() -> None:
    weights = np.array([[1, -2], [3, 4], [-1, 0]], dtype=np.float32)
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["m"]),
        helper.make_node("Relu", ["m"], ["r"]),
        helper.make_node("Softmax", ["r"], ["s"]),
    ]
    shapes = {"x": (1, 3), "m": (1, 2), "r": (1, 2)}
    arguments = ({"x": (-1.0, 1.0)}, {"w": weights}, shapes)
    bounds = _bounds(nodes, *arguments, zonotopes=False)
    # Column 0: |1| + |3| + |-1| = 5, column 1: 6.
    assert bounds["m"] == (-6.0, 6.0)
    assert bounds["r"] == (0.0, 6.0)
    # Softmax of [r0, r1] with r0 in [0..5], r1 in [0..6].
    assert bounds["s"] == pytest.approx((1 / (1 + math.exp(6)), 1 / (1 + math.exp(-6))))
    # r0 and r1 depend on the same x: r1 = 6 needs x = [-1, 1, ...], where
    # r0 >= 1. The zonotopes keep that.
    narrow = _bounds(nodes, *arguments)["s"]
    assert bounds["s"][0] < narrow[0] and narrow[1] < bounds["s"][1]


def test_bounds_are_kept_per_element() -> None:
    """A second layer sees the bound of each element, not their hull."""
    bounds = _bounds(
        [
            helper.make_node("MatMul", ["x", "w1"], ["h"]),
            helper.make_node("MatMul", ["h", "w2"], ["y"]),
        ],
        {"x": (0.0, 1.0)},
        {
            "w1": np.array([[1.0, 0.0]], dtype=np.float32),
            "w2": np.array([[1.0], [1.0]], dtype=np.float32),
        },
        shapes={"x": (1, 1), "h": (1, 2)},
    )
    # h = [x, 0]: h0 in [0..1], h1 exactly 0, so y = x in [0..1] (the hull
    # [0..1] for both would give [0..2]).
    assert bounds["y"] == (0.0, 1.0)


def test_unsupported_ops_and_division_by_zero_have_no_bound() -> None:
    bounds = _bounds(
        [
            helper.make_node("Div", ["x", "x"], ["q"]),
            helper.make_node("Tan", ["x"], ["s"]),
            helper.make_node("Relu", ["s"], ["r"]),
            helper.make_node("Pad", ["x", "pads"], ["p"]),
        ],
        {"x": (1.0, 2.0)},
        {"pads": np.array([1, 1], dtype=np.int64)},
        shapes={"x": (3,)},
    )
    assert bounds["q"] == (0.5, 2.0)
    assert "s" not in bounds and "r" not in bounds
    # Padding adds zeros.
    assert bounds["p"] == (0.0, 2.0)
    bounds = _bounds(
        [helper.make_node("Div", ["x", "x"], ["q"])], {"x": (-1.0, 1.0)}, {}
    )
    assert "q" not in bounds


def test_integer_division_and_training_dropout_have_no_bound() -> None:
    bounds = _bounds(
        [
            helper.make_node("Div", ["x", "two"], ["q"]),
            helper.make_node("Div", ["x", "two"], ["f"]),
            helper.make_node("Dropout", ["x", "ratio", "training"], ["d"]),
            helper.make_node("Dropout", ["x"], ["e"]),
        ],
        {"x": (5.0, 7.0)},
        {
            "two": np.array(2, dtype=np.int64),
            "ratio": np.array(0.5, dtype=np.float32),
            "training": np.array(True),
        },
        elem_types={"q": "int64"},
    )
    # 5 // 2 = 2 is below 5 / 2.
    assert "q" not in bounds
    assert bounds["f"] == (2.5, 3.5)
    assert "d" not in bounds
    assert bounds["e"] == (5.0, 7.0)


def test_integer_bounds_beyond_the_type_are_dropped() -> None:
    """uint8 arithmetic wraps around: 250 + 10 is 4."""
    bounds = _bounds(
        [
            helper.make_node("Add", ["x", "ten"], ["wrapped"]),
            helper.make_node("Sub", ["x", "ten"], ["kept"]),
            helper.make_node("Cast", ["half"], ["truncated"], to=TensorProto.INT32),
        ],
        {"x": (200.0, 250.0), "half": (0.5, 2.5)},
        {"ten": np.array(10, dtype=np.uint8)},
        elem_types={"wrapped": "uint8", "kept": "uint8", "truncated": "int32"},
    )
    assert "wrapped" not in bounds
    assert bounds["kept"] == (190.0, 240.0)
    assert bounds["truncated"] == (0.0, 2.0)


def test_conv_counts_the_padding_zeros() -> None:
    weights = np.array([[[1.0, -2.0, 0.5]]], dtype=np.float32)
    bounds = _bounds(
        [helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1])],
        {"x": (1.0, 2.0)},
        {"w": weights, "b": np.array([0.25], dtype=np.float32)},
        shapes={"x": (1, 1, 3)},
    )
    # Per output element, with a zero at either end:
    # y0 = -2 x0 + 0.5 x1, y1 = x0 - 2 x1 + 0.5 x2, y2 = x1 - 2 x2.
    assert bounds["y"] == (-3.5 + 0.25, 1.0 + 0.25)


def test_values_of_unknown_shape_keep_one_interval() -> None:
    bounds = _bounds(
        [
            helper.make_node("Reshape", ["x", "shape"], ["r"]),
            helper.make_node("Gather", ["r", "index"], ["g"]),
            helper.make_node("ReduceSum", ["g"], ["s"]),
        ],
        {"x": (-1.0, 3.0), "index": (0.0, 5.0)},
        {"shape": np.array([-1], dtype=np.int64)},
    )
    assert bounds["r"] == (-1.0, 3.0)
    # The indices are not constant: still values of r.
    assert bounds["g"] == (-1.0, 3.0)
    # A sum needs the shape.
    assert "s" not in bounds


def _random_model() -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """Many ops on x of shape [2, 3], with constants."""
    rng = np.random.default_rng(5)
    constants = {
        "w": rng.standard_normal((3, 4)).astype(np.float32),
        "bias": rng.standard_normal(4).astype(np.float32),
        "idx": np.array([2, 0], dtype=np.int64),
        "axes": np.array([1], dtype=np.int64),
        "cond": np.array([[True, False, True, False]] * 2),
        "den": np.array([0.5, 2.0, 4.0], dtype=np.float32),
        "pads": np.array([0, 1, 0, 1], dtype=np.int64),
        "starts": np.array([1], dtype=np.int64),
        "ends": np.array([4], dtype=np.int64),
        "kernel": rng.standard_normal((2, 1, 2)).astype(np.float32),
    }
    nodes = [
        helper.make_node("Transpose", ["x"], ["t"]),
        helper.make_node("Gather", ["t", "idx"], ["g"]),
        helper.make_node("Exp", ["g"], ["e"]),
        helper.make_node("Sub", ["e", "g"], ["d"]),
        helper.make_node("ReduceSum", ["d", "axes"], ["rs"]),
        helper.make_node("Softmax", ["x"], ["sm"], axis=1),
        helper.make_node("LogSoftmax", ["x"], ["ls"], axis=1),
        helper.make_node("Mul", ["sm", "ls"], ["entropy"]),
        helper.make_node("Gemm", ["x", "w", "bias"], ["mm"]),
        helper.make_node("Tanh", ["mm"], ["th"]),
        helper.make_node("Where", ["cond", "mm", "th"], ["wh"]),
        helper.make_node("Abs", ["x"], ["a"]),
        helper.make_node("Div", ["x", "den"], ["q"]),
        helper.make_node("Pad", ["x", "pads"], ["p"]),
        helper.make_node("Slice", ["p", "starts", "ends", "axes"], ["sl"]),
        helper.make_node("Concat", ["sl", "a"], ["cat"], axis=0),
        helper.make_node("Neg", ["cat"], ["neg"]),
        helper.make_node("Max", ["neg", "den"], ["mx"]),
        helper.make_node("Unsqueeze", ["x", "axes"], ["u"]),
        helper.make_node("Conv", ["u", "kernel"], ["cv"], pads=[1, 0]),
        helper.make_node("MaxPool", ["cv"], ["mp"], kernel_shape=[2]),
        helper.make_node("Sigmoid", ["mp"], ["sg"]),
    ]
    outputs = [name for node in nodes for name in node.output]
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
            for name in outputs
        ],
        [numpy_helper.from_array(values, name) for name, values in constants.items()],
    )
    return model, constants


def test_sound_bounds_hold_for_sampled_inputs() -> None:
    """Every value for inputs in the box (corners included) is within the
    bounds, and every op of the model has one."""
    model, constants = _random_model()
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {
        info.name: tuple(dim.dim_value for dim in info.type.tensor_type.shape.dim)
        for info in (
            *inferred.graph.input,
            *inferred.graph.value_info,
            *inferred.graph.output,
        )
    }
    shapes |= {name: values.shape for name, values in constants.items()}
    bounds = sound_bounds(
        model.graph,
        {"x": (-1.0, 2.0)},
        constants,
        shapes,
        {name: "float" for name in shapes} | {"cond": "bool", "idx": "int64"},
        17,
    )
    outputs = [output.name for output in model.graph.output]
    assert set(outputs) <= set(bounds)
    evaluator = ReferenceEvaluator(model)
    rng = np.random.default_rng(0)
    corners = [
        np.array(c).reshape(2, 3) for c in itertools.product([-1.0, 2.0], repeat=6)
    ]
    samples = corners + [rng.uniform(-1.0, 2.0, (2, 3)) for _ in range(300)]
    for sample in samples:
        values = evaluator.run(None, {"x": sample.astype(np.float32)})
        for name, value in zip(outputs, values):
            low, high = bounds[name]
            assert low - 1e-5 <= value.min() and value.max() <= high + 1e-5, name


def _shapes(model: onnx.ModelProto, constants) -> dict[str, tuple[int, ...]]:
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {
        info.name: tuple(dim.dim_value for dim in info.type.tensor_type.shape.dim)
        for info in (
            *inferred.graph.input,
            *inferred.graph.value_info,
            *inferred.graph.output,
        )
        if info.type.tensor_type.HasField("shape")
    }
    return shapes | {name: values.shape for name, values in constants.items()}


def _zonotope_model() -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """The ops with a zonotope rule, on x of shape [2, 3]."""
    rng = np.random.default_rng(11)
    f32 = np.float32
    constants = {
        "w1": rng.standard_normal((3, 4)).astype(f32),
        "b1": rng.standard_normal(4).astype(f32),
        "cmin": np.array(-0.5, f32),
        "cmax": np.array(0.7, f32),
        "wl": rng.standard_normal((3, 2)).astype(f32),
        "w2": rng.standard_normal((5, 4)).astype(f32),
        "wa": rng.standard_normal((2, 2)).astype(f32),
        "shape3": np.array([1, 2, 5], np.int64),
        "expand": np.array([3, 2, 5], np.int64),
        "repeats": np.array([2, 1], np.int64),
        "shape_c": np.array([1, 2, 4], np.int64),
        "shape_d": np.array([1, 4, 1, 2], np.int64),
        "scale": np.array([0.5, -2.0], f32),
        "shift": np.array([0.1, 0.3], f32),
        "mean": np.array([0.2, -0.4], f32),
        "var": np.array([1.5, 0.25], f32),
        "one": np.array(1.0, f32),
        "zero": np.array([0], np.int64),
        "gidx": np.array([[3, 0], [1, 1]], np.int64),
        "ndidx": np.array([[1, 2], [0, 0]], np.int64),
    }
    node = helper.make_node
    nodes = [
        node("MatMul", ["x", "w1"], ["r1"]),
        node("Add", ["r1", "b1"], ["r2"]),
        node("Relu", ["r2"], ["h"]),
        node("LeakyRelu", ["r2"], ["lr"], alpha=0.2),
        node("Clip", ["r2", "cmin", "cmax"], ["cl"]),
        node("Max", ["h", "lr"], ["mx"]),
        node("Min", ["lr", "cl", "r2"], ["mn"]),
        node("Mul", ["h", "cl"], ["prod"]),
        node("Mul", ["r2", "r2"], ["sq"]),
        node("Sigmoid", ["r2"], ["sig"]),
        node("Tanh", ["prod"], ["th"]),
        node("Atan", ["sq"], ["at"]),
        node("Asinh", ["r2"], ["ash"]),
        node("Softsign", ["r2"], ["ss"]),
        node("Erf", ["r2"], ["er"]),
        node("Exp", ["cl"], ["ex"]),
        node("Softplus", ["r2"], ["sp"]),
        node("Sinh", ["cl"], ["sh"]),
        node("Sqrt", ["h"], ["sr"]),
        node("Log", ["sp"], ["lg"]),
        node("Sum", ["sig", "th", "at"], ["sm"]),
        node("Mean", ["ss", "er"], ["me"]),
        node("Sub", ["sm", "me"], ["df"]),
        node("Neg", ["df"], ["ng"]),
        node("Div", ["ng", "one"], ["dv"]),
        node("MatMul", ["wl", "r2"], ["lm"]),
        node("Gemm", ["r2", "w2"], ["gm"], transB=1),
        node("Gemm", ["wa", "r2"], ["ga"], transA=1, alpha=0.5),
        node("Reshape", ["gm", "shape3"], ["rs"]),
        node("Expand", ["rs", "expand"], ["xp"]),
        node("Tile", ["r2", "repeats"], ["tl"]),
        node("Flatten", ["xp"], ["fl"], axis=1),
        node("Split", ["r2"], ["s1", "s2"], axis=1),
        node("Reshape", ["r2", "shape_c"], ["u"]),
        node("BatchNormalization", ["u", "scale", "shift", "mean", "var"], ["bn"]),
        node("AveragePool", ["bn"], ["ap"], kernel_shape=[2]),
        node("GlobalAveragePool", ["bn"], ["gp"]),
        node("ReduceMean", ["bn"], ["rm"], axes=[2]),
        node("Reshape", ["r2", "shape_d"], ["v"]),
        node("DepthToSpace", ["v"], ["dts"], blocksize=2),
        node("SpaceToDepth", ["dts"], ["std"], blocksize=2),
        node("Identity", ["std"], ["idn"]),
        node("Squeeze", ["u", "zero"], ["sqz"]),
        node("GatherElements", ["r2", "gidx"], ["ge"], axis=1),
        node("GatherND", ["r2", "ndidx"], ["gnd"]),
        node("Concat", ["r2", "tl"], ["cc"], axis=0),
        node("Dropout", ["r2"], ["do"]),
        node("Cast", ["r2"], ["cast"], to=TensorProto.DOUBLE),
    ]
    outputs = [name for n in nodes for name in n.output]
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info(
                name,
                TensorProto.DOUBLE if name == "cast" else TensorProto.FLOAT,
                None,
            )
            for name in outputs
        ],
        [numpy_helper.from_array(values, name) for name, values in constants.items()],
    )
    return model, constants


def _sampled_bounds_hold(model, constants, bounds, box) -> None:
    outputs = [output.name for output in model.graph.output]
    assert set(outputs) <= set(bounds), set(outputs) - set(bounds)
    evaluator = ReferenceEvaluator(model)
    rng = np.random.default_rng(0)
    low, high = box
    corners = [
        np.array(c).reshape(2, 3) for c in itertools.product([low, high], repeat=6)
    ]
    samples = corners + [rng.uniform(low, high, (2, 3)) for _ in range(300)]
    for sample in samples:
        values = evaluator.run(None, {"x": sample.astype(np.float32)})
        for name, value in zip(outputs, values):
            low_bound, high_bound = bounds[name]
            assert low_bound - 1e-5 <= value.min(), name
            assert value.max() <= high_bound + 1e-5, name


def _model_bounds(model, constants, box, types=None, **options) -> dict:
    shapes = _shapes(model, constants)
    types = {name: "float" for name in shapes} | {"cast": "double"} | (types or {})
    opset = model.opset_import[0].version
    return sound_bounds(
        model.graph, {"x": box}, constants, shapes, types, opset, **options
    )


@pytest.mark.parametrize("budget", [None, 40])
def test_zonotope_bounds_hold_for_sampled_inputs(monkeypatch, budget) -> None:
    """Every op with a zonotope rule, also with order reduction (a budget of
    40 generator entries)."""
    if budget is not None:
        monkeypatch.setattr(zonotope, "MAX_GENERATOR_ENTRIES", budget)
    model, constants = _zonotope_model()
    bounds = _model_bounds(model, constants, (-1.0, 2.0))
    _sampled_bounds_hold(model, constants, bounds, (-1.0, 2.0))


def _more_ops_model() -> tuple[onnx.ModelProto, dict[str, np.ndarray], dict]:
    """Pow, Sin/Cos, LayerNormalization, the quantization ops and attention
    (as the Attention op and as MatMul/Softmax/MatMul) on x of shape [2, 3]."""
    rng = np.random.default_rng(3)
    f32 = np.float32
    constants = {
        "two": np.array(2.0, f32),
        "three": np.array(3, np.int64),
        "half": np.array(0.5, f32),
        "minus_one": np.array(-1.0, f32),
        "powers": np.array([1.0, 2.0, 0.5], f32),
        "ten": np.array(10.0, f32),
        "gamma": np.array([0.5, -1.5, 2.0], f32),
        "beta": np.array([0.1, 0.0, -0.3], f32),
        "qscale": np.array(0.03, f32),
        "qzero": np.array(3, np.int8),
        "wq": rng.standard_normal((3, 4)).astype(f32),
        "wk": rng.standard_normal((3, 4)).astype(f32),
        "wv": rng.standard_normal((3, 4)).astype(f32),
        "wk1": rng.standard_normal((3, 2)).astype(f32),
        "wv1": rng.standard_normal((3, 2)).astype(f32),
        "heads4": np.array([1, 2, 2, 2], np.int64),
        "seq3": np.array([1, 2, 4], np.int64),
        "seq3kv": np.array([1, 2, 2], np.int64),
        "mask": np.array([[False, False], [True, False]]),
        "past": rng.standard_normal((1, 2, 1, 2)).astype(f32),
    }
    node = helper.make_node
    nodes = [
        node("Pow", ["x", "two"], ["p2"]),
        node("Pow", ["x", "three"], ["p3"]),
        node("Relu", ["x"], ["r"]),
        node("Pow", ["r", "half"], ["p_half"]),
        node("Sigmoid", ["x"], ["sig"]),
        node("Pow", ["sig", "minus_one"], ["p_inv"]),
        node("Pow", ["r", "powers"], ["p_vec"]),
        node("Sin", ["x"], ["sin"]),
        node("Mul", ["x", "ten"], ["wide"]),
        node("Cos", ["wide"], ["cos"]),
        node("Cos", ["x"], ["cos_narrow"]),
        node(
            "LayerNormalization",
            ["x", "gamma", "beta"],
            ["ln", "ln_mean", "ln_inv"],
            epsilon=1e-3,
        ),
        node("QuantizeLinear", ["x", "qscale", "qzero"], ["q"]),
        node("DequantizeLinear", ["q", "qscale", "qzero"], ["dq"]),
        node("MatMul", ["x", "wq"], ["q2"]),
        node("MatMul", ["x", "wk"], ["k2"]),
        node("MatMul", ["x", "wv"], ["v2"]),
        node("Transpose", ["k2"], ["k2t"]),
        node("MatMul", ["q2", "k2t"], ["scores"]),
        node("Softmax", ["scores"], ["weights"]),
        node("LogSoftmax", ["scores"], ["log_weights"], axis=0),
        node("MatMul", ["weights", "v2"], ["mixed"]),
        node("Reshape", ["q2", "heads4"], ["q4"]),
        node("Reshape", ["k2", "heads4"], ["k4"]),
        node("Reshape", ["v2", "heads4"], ["v4"]),
        node(
            "Attention",
            ["q4", "k4", "v4", "mask", "past", "past"],
            ["att4", "present_k", "present_v"],
        ),
        node("Reshape", ["q2", "seq3"], ["q3"]),
        node("MatMul", ["x", "wk1"], ["k1"]),
        node("MatMul", ["x", "wv1"], ["v1"]),
        node("Reshape", ["k1", "seq3kv"], ["k3"]),
        node("Reshape", ["v1", "seq3kv"], ["v3"]),
        node(
            "Attention",
            ["q3", "k3", "v3"],
            ["att3"],
            q_num_heads=2,
            kv_num_heads=1,
            is_causal=1,
        ),
    ]
    outputs = [name for n in nodes for name in n.output]
    types = {"q": "int8", "mask": "bool", "three": "int64"}
    elem = {"q": TensorProto.INT8}
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [
            helper.make_tensor_value_info(name, elem.get(name, TensorProto.FLOAT), None)
            for name in outputs
        ],
        [numpy_helper.from_array(values, name) for name, values in constants.items()],
        opset=23,
    )
    return model, constants, types


@pytest.mark.parametrize("zonotopes", [True, False])
def test_more_op_bounds_hold_for_sampled_inputs(zonotopes) -> None:
    model, constants, types = _more_ops_model()
    bounds = _model_bounds(
        model, constants, (-1.0, 2.0), types=types, zonotopes=zonotopes
    )
    _sampled_bounds_hold(model, constants, bounds, (-1.0, 2.0))


def test_more_op_bounds() -> None:
    model, constants, types = _more_ops_model()
    bounds = _model_bounds(model, constants, (-1.0, 2.0), types=types)
    assert bounds["p2"] == (0.0, 4.0)
    assert bounds["p3"] == (-1.0, 8.0)
    assert bounds["sin"] == pytest.approx((math.sin(-1.0), 1.0))
    assert bounds["cos"] == (-1.0, 1.0)
    assert bounds["cos_narrow"] == pytest.approx((math.cos(2.0), 1.0))
    # Three elements: |x_i - mean| / std is at most sqrt(2); |gamma| up to 2.
    low, high = bounds["ln"]
    assert -2 * math.sqrt(2) - 0.3 <= low and high <= 2 * math.sqrt(2) + 0.1
    assert bounds["ln_mean"] == (-1.0, 2.0)
    # One step wider for the rounding of the float32 division.
    assert bounds["q"] == (-31.0, 71.0)
    assert bounds["dq"] == pytest.approx((-1.02, 2.04))
    # A fully masked query row gives 0.
    assert bounds["att4"][0] <= 0.0 <= bounds["att4"][1]


@pytest.mark.parametrize("op_type", ["Softmax", "LogSoftmax"])
def test_softmax_before_opset_13_flattens_the_trailing_axes(op_type) -> None:
    """Before opset 13, axis 1 of a [1, 2, 3] tensor normalizes over all 6
    elements. onnx.reference normalizes over axis 1 alone (a bug), so the
    samples come from onnxruntime."""
    ort = pytest.importorskip("onnxruntime")
    w = np.random.default_rng(8).standard_normal((3, 3)).astype(np.float32)
    model = _model(
        [
            helper.make_node("MatMul", ["x", "w"], ["m"]),
            helper.make_node("Unsqueeze", ["m"], ["u"], axes=[0]),
            helper.make_node(op_type, ["u"], ["y"], axis=1),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(w, "w")],
        opset=11,
    )
    box = (0.0, 0.5)
    low, high = _model_bounds(model, {"w": w}, box)["y"]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(0)
    for _ in range(300):
        sample = rng.uniform(*box, (2, 3)).astype(np.float32)
        (value,) = session.run(None, {"x": sample})
        assert low - 1e-5 <= value.min() and value.max() <= high + 1e-5
    interval = _model_bounds(model, {"w": w}, box, zonotopes=False)["y"]
    assert high - low < interval[1] - interval[0]


def test_dequantize_keeps_out_of_range_bounds_in_the_type() -> None:
    """An int8 range of [-200..200] holds every int8 value: the bounds are
    clipped to [-128..127] before they go into the evaluation (a cast would
    wrap -200 to 56). Opset 13, as most quantized models."""
    bounds = _bounds(
        [
            helper.make_node("DequantizeLinear", ["x", "scale", "zero"], ["y"]),
            helper.make_node("QuantizeLinear", ["y", "scale", "zero"], ["q"]),
        ],
        {"x": (-200.0, 200.0)},
        {"scale": np.array(0.5, np.float32), "zero": np.array(0, np.int8)},
        shapes={"x": (2,), "y": (2,)},
        opset=13,  # onnx.reference implements both from opset 19 on
        elem_types={"x": "int8", "q": "int8"},
    )
    assert bounds["y"] == (-64.0, 63.5)
    assert bounds["q"] == (-128.0, 127.0)


def test_attention_output_needs_only_the_values() -> None:
    """K comes from an op without a rule: Y still lies within the values."""
    q = np.zeros((1, 1, 2, 2), np.float32)
    bounds = _bounds(
        [
            helper.make_node("Bernoulli", ["k_in"], ["k"]),
            helper.make_node("Attention", ["q", "k", "v"], ["y", "pk", "pv"]),
        ],
        {"k_in": (0.0, 1.0), "v": (-2.0, 3.0)},
        {"q": q},
        shapes={
            "q": q.shape,
            "k_in": (1, 1, 2, 2),
            "k": (1, 1, 2, 2),
            "v": (1, 1, 2, 2),
        },
        opset=23,
    )
    assert bounds["y"] == (-2.0, 3.0)
    assert bounds["pv"] == (-2.0, 3.0)
    assert "pk" not in bounds


def test_zonotopes_narrow_attention() -> None:
    """The scores as a product of two zonotopes and their Softmax: sound,
    and narrower than by interval propagation. Their product with V is a
    convex combination of V, which the interval rule bounds already."""
    model, constants, types = _more_ops_model()
    box = (0.0, 0.5)
    both = _model_bounds(model, constants, box, types=types)
    interval = _model_bounds(model, constants, box, types=types, zonotopes=False)
    _sampled_bounds_hold(model, constants, both, box)
    for name in ("scores", "weights", "log_weights"):
        width = both[name][1] - both[name][0]
        assert width < interval[name][1] - interval[name][0], name
    assert both["mixed"] == interval["mixed"]


def test_zonotope_bounds_are_within_the_interval_bounds() -> None:
    model, constants = _zonotope_model()
    both = _model_bounds(model, constants, (-1.0, 2.0))
    interval = _model_bounds(model, constants, (-1.0, 2.0), zonotopes=False)
    for name, (low, high) in interval.items():
        assert low <= both[name][0] and both[name][1] <= high, name
    width = sum(high - low for low, high in both.values())
    assert width < 0.9 * sum(high - low for low, high in interval.values())


def test_zonotopes_keep_the_dependencies() -> None:
    """2x - (x + 1) is x - 1 for every element: [-2..0] for x in [-1..1],
    where intervals give [-4..2]."""
    model = _model(
        [
            helper.make_node("Mul", ["x", "two"], ["a"]),
            helper.make_node("Add", ["x", "one"], ["b"]),
            helper.make_node("Sub", ["a", "b"], ["d"]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("d", TensorProto.FLOAT, [2, 3])],
    )
    constants = {"two": np.array(2.0, np.float32), "one": np.array(1.0, np.float32)}
    assert _model_bounds(model, constants, (-1.0, 1.0))["d"] == (-2.0, 0.0)
    assert _model_bounds(model, constants, (-1.0, 1.0), zonotopes=False)["d"] == (
        -4.0,
        2.0,
    )


def test_zonotopes_narrow_a_relu_network() -> None:
    """A 3-layer ReLU MLP: sound for sampled inputs, and at the last layer
    much narrower than interval propagation."""
    rng = np.random.default_rng(7)
    sizes = [3, 16, 16, 4]
    constants = {}
    nodes = []
    current = "x"
    for layer, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
        constants[f"w{layer}"] = (
            rng.standard_normal((fan_in, fan_out)) / np.sqrt(fan_in)
        ).astype(np.float32)
        nodes.append(helper.make_node("MatMul", [current, f"w{layer}"], [f"m{layer}"]))
        current = f"m{layer}"
        if layer < len(sizes) - 2:
            nodes.append(helper.make_node("Relu", [current], [f"r{layer}"]))
            current = f"r{layer}"
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info(current, TensorProto.FLOAT, None)],
        [numpy_helper.from_array(values, name) for name, values in constants.items()],
    )
    both = _model_bounds(model, constants, (-1.0, 1.0))
    interval = _model_bounds(model, constants, (-1.0, 1.0), zonotopes=False)
    _sampled_bounds_hold(model, constants, both, (-1.0, 1.0))
    narrow = both[current][1] - both[current][0]
    assert narrow < 0.8 * (interval[current][1] - interval[current][0])


def test_large_inputs_keep_the_interval_bounds() -> None:
    """An image of 3x48x48 elements needs more generators than the budget:
    the bounds are the interval bounds, computed without the zonotopes."""
    rng = np.random.default_rng(2)
    constants = {"kernel": rng.standard_normal((4, 3, 3, 3)).astype(np.float32)}
    model = _model(
        [
            helper.make_node("Conv", ["img", "kernel"], ["c"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c"], ["r"]),
        ],
        [helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, 3, 48, 48])],
        [helper.make_tensor_value_info("r", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(values, name) for name, values in constants.items()],
    )
    shapes = _shapes(model, constants)
    types = {name: "float" for name in shapes}
    both = sound_bounds(model.graph, {"img": (0.0, 1.0)}, constants, shapes, types, 17)
    interval = sound_bounds(
        model.graph, {"img": (0.0, 1.0)}, constants, shapes, types, 17, zonotopes=False
    )
    assert both == interval and "r" in both


def test_zonotopes_keep_the_rounding_of_a_narrowing_cast() -> None:
    """1000.3 is 1000.5 in float16: the bound includes the rounded value."""
    model = _model(
        [helper.make_node("Cast", ["x"], ["h"], to=TensorProto.FLOAT16)],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("h", TensorProto.FLOAT16, [2])],
    )
    shapes = {"x": (2,), "h": (2,)}
    types = {"x": "float", "h": "float16"}
    bounds = sound_bounds(model.graph, {"x": (1000.3, 1000.3)}, {}, shapes, types, 17)
    assert bounds["h"] == (1000.5, 1000.5)


def test_integer_inputs_get_no_zonotope() -> None:
    """Integer division truncates; an output of unknown type keeps the
    interval rule (none for Div), not the real quotient."""
    model = _model(
        [helper.make_node("Div", ["x", "three"], ["q"])],
        [helper.make_tensor_value_info("x", TensorProto.INT64, [2])],
        [helper.make_tensor_value_info("q", TensorProto.INT64, [2])],
    )
    constants = {"three": np.array(3, np.int64)}
    shapes = {"x": (2,), "q": (2,), "three": ()}
    types = {"x": "int64", "three": "int64"}
    bounds = sound_bounds(model.graph, {"x": (4.0, 4.0)}, constants, shapes, types, 17)
    assert "q" not in bounds


def test_sound_ranges_hold_for_inputs_in_the_specified_range() -> None:
    """Sampled inputs (corners included) stay within the sound bounds."""
    model = _mlp_model()
    spec = build_onnx_spec(model)
    weights = {
        init.name: numpy_helper.to_array(init).astype(np.float64)
        for init in model.graph.initializer
    }
    rng = np.random.default_rng(3)
    corners = np.array(np.meshgrid(*[[-4.0, 4.0]] * 3)).reshape(3, -1).T
    samples = np.concatenate([corners, rng.uniform(-4.0, 4.0, (500, 3))])
    h = samples @ weights["fc1.weight"].T + weights["fc1.bias"]
    r = np.maximum(h, 0.0)
    logits = r @ weights["fc2.weight"].T
    for name, values in (("h", h), ("r", r), ("logits", logits)):
        low, high = spec.tensor(name).sound_range
        assert low <= values.min() and values.max() <= high, name
    # Tight at the corners for the first layer (constant weight and bias).
    low, high = spec.tensor("h").sound_range
    assert low == pytest.approx(h.min()) and high == pytest.approx(h.max())


def test_float_bounds_beyond_the_type_are_dropped() -> None:
    """exp(12) overflows float16 (largest value 65504) to inf."""
    bounds = _bounds(
        [
            helper.make_node("Exp", ["x"], ["half"]),
            helper.make_node("Exp", ["x"], ["single"]),
        ],
        {"x": (0.0, 12.0)},
        {},
        elem_types={"half": "float16", "single": "float"},
    )
    assert "half" not in bounds
    assert bounds["single"] == pytest.approx((1.0, math.exp(12)))


def test_square_is_not_negative() -> None:
    """x * x is a square: a variance stays non-negative, so Sqrt has a bound."""
    bounds = _bounds(
        [
            helper.make_node("Mul", ["x", "x"], ["sq"]),
            helper.make_node("Sqrt", ["sq"], ["root"]),
            helper.make_node("Mul", ["x", "y"], ["product"]),
        ],
        {"x": (-2.0, 1.0), "y": (-2.0, 1.0)},
        {},
    )
    assert bounds["sq"] == (0.0, 4.0)
    assert bounds["root"] == (0.0, 2.0)
    assert bounds["product"] == (-2.0, 4.0)


def test_cast_to_an_integer_type_only_within_its_limits() -> None:
    """A cast to uint8 wraps -1 to 255: no bound for inputs below 0."""
    bounds = _bounds(
        [
            helper.make_node("Cast", ["x"], ["wraps"], to=TensorProto.UINT8),
            helper.make_node("Cast", ["y"], ["fits"], to=TensorProto.UINT8),
        ],
        {"x": (-1.5, 2.0), "y": (0.0, 200.7)},
        {},
        elem_types={"wraps": "uint8", "fits": "uint8"},
    )
    assert "wraps" not in bounds
    assert bounds["fits"] == (0.0, 200.0)


def test_secondary_outputs_say_why_they_have_no_range() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4])
    model = _model(
        [
            helper.make_node(
                "MaxPool", ["x"], ["y", "indices"], name="pool", kernel_shape=[2]
            ),
            helper.make_node("Cast", ["indices"], ["z"], name="cast", to=1),
        ],
        [x],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 3]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 1, 3]),
        ],
    )
    _meta(model.graph.input[0], range="[-1.0..1.0]")
    _, _, spec = _unit_spec(model, "pool")
    content = _needs(spec)["IF-POOL-NODE1-INPUT0"]["content"]
    assert "bounds only the first output of MaxPool pool" in content


def _quantized_model() -> tuple[onnx.ModelProto, dict[str, np.ndarray], dict]:
    """QLinearMatMul, MatMulInteger, QLinearConv, ConvInteger and
    DynamicQuantizeLinear on x of shape [2, 3], quantized to int8."""
    rng = np.random.default_rng(5)
    f32 = np.float32
    constants = {
        "xs": np.array(0.02, f32),
        "xz": np.array(-5, np.int8),
        "w": rng.integers(-120, 120, (3, 4)).astype(np.int8),
        "ws": np.array([0.01, 0.02, 0.005, 0.03], f32),
        "wz": np.array([1, -2, 0, 3], np.int8),
        "ys": np.array(0.05, f32),
        "yz": np.array(10, np.int8),
        "wu": rng.integers(0, 255, (3, 4)).astype(np.uint8),
        "wuz": np.array(128, np.uint8),
        "shape4": np.array([1, 1, 2, 3], np.int64),
        "cw": rng.integers(-100, 100, (2, 1, 2, 2)).astype(np.int8),
        "cws": np.array([0.01, 0.04], f32),
        "cwz": np.array([0, 0], np.int8),
        "cb": np.array([300, -200], np.int32),
        "cys": np.array(0.03, f32),
        "cyz": np.array(-20, np.int8),
    }
    node = helper.make_node
    nodes = [
        node("QuantizeLinear", ["x", "xs", "xz"], ["qx"]),
        node("QLinearMatMul", ["qx", "xs", "xz", "w", "ws", "wz", "ys", "yz"], ["qmm"]),
        node("MatMulInteger", ["qx", "w", "xz", "wz"], ["mmi"]),
        node("DynamicQuantizeLinear", ["x"], ["dy", "dys", "dyz"]),
        node("MatMulInteger", ["dy", "wu", "dyz", "wuz"], ["dmi"]),
        node("Reshape", ["qx", "shape4"], ["qx4"]),
        node(
            "QLinearConv",
            ["qx4", "xs", "xz", "cw", "cws", "cwz", "cys", "cyz", "cb"],
            ["qconv"],
            pads=[1, 0, 1, 1],
        ),
        node("ConvInteger", ["qx4", "cw", "xz"], ["iconv"], pads=[0, 1, 0, 1]),
    ]
    outputs = [name for n in nodes for name in n.output]
    elem = {
        "qx": TensorProto.INT8,
        "qmm": TensorProto.INT8,
        "mmi": TensorProto.INT32,
        "dy": TensorProto.UINT8,
        "dys": TensorProto.FLOAT,
        "dyz": TensorProto.UINT8,
        "dmi": TensorProto.INT32,
        "qx4": TensorProto.INT8,
        "qconv": TensorProto.INT8,
        "iconv": TensorProto.INT32,
    }
    types = {
        name: onnx.helper.tensor_dtype_to_np_dtype(t).name for name, t in elem.items()
    }
    types = {
        name: "float" if value == "float32" else value for name, value in types.items()
    }
    types |= {name: values.dtype.name for name, values in constants.items()}
    types = {
        name: "float" if value == "float32" else value for name, value in types.items()
    }
    model = _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info(name, elem[name], None) for name in outputs],
        [numpy_helper.from_array(values, name) for name, values in constants.items()],
        opset=21,
    )
    return model, constants, types


@pytest.mark.parametrize("zonotopes", [True, False])
def test_quantized_op_bounds_hold_for_sampled_inputs(zonotopes) -> None:
    model, constants, types = _quantized_model()
    bounds = _model_bounds(
        model, constants, (-1.0, 2.0), types=types, zonotopes=zonotopes
    )
    _sampled_bounds_hold(model, constants, bounds, (-1.0, 2.0))


def test_quantized_op_bounds() -> None:
    model, constants, types = _quantized_model()
    bounds = _model_bounds(model, constants, (-1.0, 2.0), types=types)
    # x / 0.02 - 5 in [-55..95], one step wider.
    assert bounds["qx"] == (-56.0, 96.0)
    assert bounds["dy"] == (0.0, 255.0)
    assert bounds["dys"] == pytest.approx((0.0, 3.0 / 255))
    assert bounds["dyz"] == (0.0, 255.0)
    for name in ("qmm", "mmi", "dmi", "qconv", "iconv"):
        assert name in bounds, name
    # Products up to 2 * 3 * 120 * 0.03 / 0.05: saturated at the int8 limits.
    assert bounds["qmm"] == (-128.0, 127.0)
    # (qx - xz) in [-51..101] times the constant columns of w - wz.
    w = constants["w"].astype(np.float64) - constants["wz"]
    high = (np.where(w > 0, 101.0, -51.0) * w).sum(axis=0).max()
    assert bounds["mmi"][1] == high


def test_saturated_quantization_stays_at_the_type_limit() -> None:
    """All of x maps beyond int8: the bound is the limit, not an empty box."""
    model = _model(
        [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("q", TensorProto.INT8, None)],
        [
            numpy_helper.from_array(np.array(0.01, np.float32), "s"),
            numpy_helper.from_array(np.array(0, np.int8), "z"),
        ],
        opset=21,
    )
    constants = {"s": np.array(0.01, np.float32), "z": np.array(0, np.int8)}
    bounds = _model_bounds(
        model, constants, (10.0, 20.0), types={"q": "int8", "z": "int8"}
    )
    assert bounds["q"] == (126.0, 127.0)


def test_clip_helper_calls_match_the_kernel() -> None:
    low = numpy_helper.from_array(np.array(0.0, np.float32), "low")
    high = numpy_helper.from_array(np.array(1.0, np.float32), "high")
    model = _model(
        [helper.make_node("Clip", ["x", "low", "high"], ["y"], name="c")],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        initializers=[low, high],
    )
    _meta(model.graph.input[0], range="[-1.0..2.0]")
    body, function = _node_function(model)
    assert re.search(r"value = ref_scalar_f32_maximum\(value, min_value\);", body)
    assert re.search(r"value = ref_scalar_f32_minimum\(value, max_value\);", body)
    declared = [item.helper for item in function.helper_arguments]
    assert declared == ["ref_scalar_f32_maximum", "ref_scalar_f32_minimum"]
    _, _, spec = _unit_spec(model, "c")
    needs = _needs(spec)
    assert needs["IF-C-REF_F32_MAXIMUM-A"]["constraint"] == "Range: [-1.0..2.0]"
    assert needs["IF-C-REF_F32_MAXIMUM-B"]["constraint"] == "Range: [0.0..0.0]"
    # max(x, 0) in [0..2] goes on to minimum.
    assert needs["IF-C-REF_F32_MINIMUM-A"]["constraint"] == "Range: [0.0..2.0]"
    assert needs["IF-C-REF_F32_MINIMUM-B"]["constraint"] == "Range: [1.0..1.0]"


def test_clip_without_max_passes_an_infinite_value() -> None:
    low = numpy_helper.from_array(np.array(0.0, np.float32), "low")
    model = _model(
        [helper.make_node("Clip", ["x", "low"], ["y"], name="c")],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        initializers=[low],
    )
    _meta(model.graph.input[0], range="[-1.0..2.0]")
    _, _, spec = _unit_spec(model, "c")
    needs = _needs(spec)
    assert needs["IF-C-REF_F32_MAXIMUM-B"]["constraint"] == "Range: [0.0..0.0]"
    minimum = needs["IF-C-REF_F32_MINIMUM-B"]
    assert minimum["constraint"] is None
    assert "Clip c passes an infinite value" in minimum["content"]


def test_integer_clip_passes_the_limits_of_its_type() -> None:
    model = _model(
        [helper.make_node("Clip", ["x"], ["y"], name="c")],
        [helper.make_tensor_value_info("x", TensorProto.INT8, [4])],
        [helper.make_tensor_value_info("y", TensorProto.INT8, [4])],
    )
    _meta(model.graph.input[0], range="[-3..5]")
    _, _, spec = _unit_spec(model, "c")
    needs = _needs(spec)
    assert needs["IF-C-REF_I8_MAXIMUM-B"]["constraint"] == "Range: [-128..-128]"
    assert needs["IF-C-REF_I8_MINIMUM-B"]["constraint"] == "Range: [127..127]"


@pytest.mark.parametrize("with_indices", [False, True], ids=["values", "indices"])
def test_max_pool_helper_calls_match_the_kernel(with_indices: bool) -> None:
    outputs = ["y", "i"] if with_indices else ["y"]
    model = _model(
        [
            helper.make_node(
                "MaxPool", ["x"], outputs, name="p", kernel_shape=[3], pads=[1, 1]
            )
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4]),
            *(
                [helper.make_tensor_value_info("i", TensorProto.INT64, [1, 1, 4])]
                if with_indices
                else []
            ),
        ],
        opset=18,
    )
    _meta(model.graph.input[0], range="[-1.0..2.0]")
    body, function = _node_function(model)
    assert re.search(r"ref_scalar_f32_maximum\(max_value, val\)", body)
    declared = {item.helper: item.arguments for item in function.helper_arguments}
    _, _, spec = _unit_spec(model, "p")
    needs = _needs(spec)
    running = needs["IF-P-REF_F32_MAXIMUM-A"]
    element = needs["IF-P-REF_F32_MAXIMUM-B"]
    if with_indices:
        # The fold of the indices starts below every element, at -inf.
        assert "max_value = -INFINITY;" in body
        assert running["constraint"] is None
        assert "passes an infinite value" in running["content"]
    else:
        # The running maximum starts at the first window position inside
        # the input.
        assert re.search(
            r"max_value = input0\[n\]\[c\]\[\(ox < 1 \? 0 : ox - 1\)\];", body
        )
        assert declared["ref_scalar_f32_maximum"] == (InputElement((0,)),) * 2
        assert running["constraint"] == "Range: [-1.0..2.0]"
        assert element["constraint"] == "Range: [-1.0..2.0]"
