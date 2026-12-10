"""Requirement templates, scalar helpers and code guarantees of --spec-out."""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess

import numpy as np
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen.codegen.binding import CallGraph, function_bodies
from shared.scalar_functions import (
    ScalarFunction,
    ScalarFunctionKey,
    ScalarFunctionRegistry,
)
from shared.scalar_types import ScalarType
from emx_onnx_cgen.unit_spec.helper_templates import helper_requirement
from emx_onnx_cgen.unit_spec.onnx_spec import OnnxNode
from emx_onnx_cgen.unit_spec.pooling_templates import _window
from emx_onnx_cgen.unit_spec.templates import (
    TemplateInput,
    TensorArg,
    register_requirement_template,
    requirement_template,
    template_ops,
)
from test_unit_spec import _model, _unit_spec


def _arg(name: str, shape, elem_type: str = "float", param: str | None = None):
    return TensorArg(name=name, param=param or name, shape=shape, elem_type=elem_type)


def _render(
    op_type: str,
    inputs: list[TensorArg],
    outputs: list[TensorArg],
    attributes: dict[str, object] | None = None,
    opset: int = 17,
):
    node = OnnxNode(
        path="n",
        name="n",
        op_type=op_type,
        domain="",
        opset=opset,
        attributes=attributes or {},
        inputs=tuple(arg.name for arg in inputs),
        outputs=tuple(arg.name for arg in outputs),
    )
    template = requirement_template(node)
    assert template is not None
    return template(
        TemplateInput(
            node=node, function="f", inputs=tuple(inputs), outputs=tuple(outputs)
        )
    )


def _formula(result) -> str:
    assert result is not None
    return result.paragraphs[0].split("``")[1]


@pytest.mark.parametrize(
    ("a_shape", "b_shape", "y_shape", "expected"),
    [
        ((2, 3), (3,), (2, 3), "y[i0, i1] = a[i0, i1] + b[i1]"),
        ((2, 1), (1, 3), (2, 3), "y[i0, i1] = a[i0, 0] + b[0, i1]"),
        ((), (2,), (2,), "y[i0] = a + b[i0]"),
        (("N", 3), (3,), ("N", 3), "y[i0, i1] = a[i0, i1] + b[i1]"),
    ],
)
def test_binary_broadcasting(a_shape, b_shape, y_shape, expected) -> None:
    result = _render(
        "Add", [_arg("a", a_shape), _arg("b", b_shape)], [_arg("y", y_shape)]
    )
    assert _formula(result) == expected


def test_binary_without_float_types_is_generic() -> None:
    result = _render(
        "Div",
        [_arg("a", (2,), "int32"), _arg("b", (2,), "int32")],
        [_arg("y", (2,), "int32")],
    )
    assert result is None


def test_unknown_shape_is_generic() -> None:
    assert _render("Relu", [_arg("x", None)], [_arg("y", (2,))]) is None


def test_unary_formula_and_constant_input() -> None:
    result = _render("Exp", [TensorArg("w", None, (2,), "float")], [_arg("y", (2,))])
    assert _formula(result) == 'y[i0] = exp("w"[i0])'


def test_gemm_transposed_without_c() -> None:
    result = _render(
        "Gemm",
        [_arg("a", (3, 2)), _arg("b", (3, 4))],
        [_arg("y", (2, 4))],
        {"transA": 1, "transB": 0, "alpha": 0.5, "beta": 1.0},
    )
    assert _formula(result) == "y[i, j] = 0.5 * sum(k = 0 .. 2) a[k, i] * b[k, j]"
    assert "no C term" in result.paragraphs[2]


def test_gemm_beta_scales_broadcast_c() -> None:
    result = _render(
        "Gemm",
        [_arg("a", (2, 3)), _arg("b", (3, 4)), _arg("c", (2, 1))],
        [_arg("y", (2, 4))],
        {"transA": 0, "transB": 0, "alpha": 1.0, "beta": 2.0},
    )
    assert _formula(result).endswith("+ 2.0 * c[i, 0]")


@pytest.mark.parametrize(
    ("a_shape", "b_shape", "y_shape", "expected"),
    [
        (
            (2, 1, 3, 4),
            (5, 4, 6),
            (2, 5, 3, 6),
            "y[b0, b1, i, j] = sum(k = 0 .. 3) a[b0, 0, i, k] * b[b1, k, j]",
        ),
        ((4,), (4, 6), (6,), "y[j] = sum(k = 0 .. 3) a[k] * b[k, j]"),
        ((3, 4), (4,), (3,), "y[i] = sum(k = 0 .. 3) a[i, k] * b[k]"),
        ((4,), (4,), (), "y = sum(k = 0 .. 3) a[k] * b[k]"),
    ],
)
def test_matmul_shapes(a_shape, b_shape, y_shape, expected) -> None:
    result = _render(
        "MatMul", [_arg("a", a_shape), _arg("b", b_shape)], [_arg("y", y_shape)]
    )
    assert _formula(result) == expected


def test_softmax_before_opset_13_sums_over_trailing_axes() -> None:
    result = _render(
        "Softmax", [_arg("x", (2, 3, 4))], [_arg("y", (2, 3, 4))], {"axis": 1}, 11
    )
    assert _formula(result) == (
        "y[i0, i1, i2] = exp(x[i0, i1, i2]) / "
        "sum(m1 = 0 .. 2, m2 = 0 .. 3) exp(x[i0, m1, m2])"
    )
    assert result.precondition == "every element of x finite"


def test_log_softmax_formula() -> None:
    result = _render(
        "LogSoftmax", [_arg("x", (2, 3))], [_arg("y", (2, 3))], {"axis": 0}
    )
    assert _formula(result) == (
        "y[i0, i1] = x[i0, i1] - log(sum(m0 = 0 .. 1) exp(x[m0, i1]))"
    )


def test_registry_rejects_a_second_template() -> None:
    assert {"Gemm", "MatMul", "Relu", "Softmax", "Add"} <= set(template_ops())
    with pytest.raises(ValueError, match="exists"):
        register_requirement_template("Gemm", attributes=())(lambda data: None)


@pytest.mark.parametrize(
    ("name", "params", "expected", "defined"),
    [
        ("ref_scalar_f32_exp", ("a",), "return expf(a) as C99", True),
        ("ref_scalar_f64_maximum", ("a", "b"), "return fmax(a, b)", True),
        ("ref_scalar_f32_mul", ("a", "b"), "return a * b, the IEEE 754", True),
        ("ref_scalar_f32_sigmoid", ("a",), "1 / (1 + expf(-a))", True),
        ("ref_scalar_f32_max_or_nan", ("a", "b"), "NaN if a or b is NaN", True),
        ("ref_scalar_f16_min_or_nan", ("a", "b"), "the smaller of a and b", True),
        ("ref_scalar_u8_max_or_nan", ("a", "b"), "the larger of a and b", True),
        ("ref_scalar_bool_relu", ("a",), "has no definition", False),
        ("ref_scalar_f32_gelu", ("a",), "has no definition", False),
        ("ref_scalar_f16_exp", ("a",), "rounds the result to _Float16", True),
        ("ref_scalar_bf16_add", ("a", "b"), "operation in __bf16", True),
        ("ref_scalar_i8_add", ("a", "b"), "wraps modulo 2^8", True),
        ("ref_scalar_i32_mul", ("a", "b"), "Precondition: the result", True),
        ("ref_scalar_u16_mul", ("a", "b"), "a * b modulo 2^16", True),
        ("ref_scalar_i64_abs", ("a",), "returns INT64_MIN", True),
        ("ref_scalar_bool_logical_xor", ("a", "b"), "exactly one", True),
        ("ref_scalar_i4_add", ("a", "b"), "has no definition", False),
        ("ref_scalar_i32_div", ("a", "b"), "has no definition", False),
    ],
)
def test_helper_requirements(name, params, expected, defined) -> None:
    text = helper_requirement(name, params)
    assert expected in text.text
    assert text.defined is defined


def _wrap(value: int, bits: int, signed: bool) -> int:
    value %= 1 << bits
    if signed and value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


# What the definitions of helper_templates say: function -> (arity,
# result for the arguments, the bits and the signedness).
_INTEGER_DEFINITIONS = {
    "maximum": (2, lambda a, b, bits, signed: max(a, b)),
    "minimum": (2, lambda a, b, bits, signed: min(a, b)),
    "max_or_nan": (2, lambda a, b, bits, signed: max(a, b)),
    "min_or_nan": (2, lambda a, b, bits, signed: min(a, b)),
    "add": (2, lambda a, b, bits, signed: _wrap(a + b, bits, signed)),
    "sub": (2, lambda a, b, bits, signed: _wrap(a - b, bits, signed)),
    "mul": (2, lambda a, b, bits, signed: _wrap(a * b, bits, signed)),
    "neg": (1, lambda a, bits, signed: _wrap(-a, bits, signed)),
    "abs": (1, lambda a, bits, signed: _wrap(abs(a), bits, signed)),
    "relu": (1, lambda a, bits, signed: max(a, 0)),
}
_BOOL_DEFINITIONS = {
    "logical_and": (2, lambda a, b: a and b),
    "logical_or": (2, lambda a, b: a or b),
    "logical_xor": (2, lambda a, b: a != b),
    "logical_not": (1, lambda a: not a),
}
_INTEGER_TYPES = {
    ScalarType.I8: (8, True),
    ScalarType.I16: (16, True),
    ScalarType.I32: (32, True),
    ScalarType.I64: (64, True),
    ScalarType.U8: (8, False),
    ScalarType.U16: (16, False),
    ScalarType.U32: (32, False),
    ScalarType.U64: (64, False),
}


def _integer_cases(bits: int, signed: bool) -> list[int]:
    if signed:
        low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        low, high = 0, (1 << bits) - 1
    return sorted({low, low + 1, -1 if signed else 1, 0, 1, 2, high - 1, high})


def _c_literal(value: int, signed: bool) -> str:
    if not signed:
        return f"{value}ULL"
    # -9223372036854775808LL would negate a constant that overflows.
    return f"({value + 1}LL - 1)" if value < 0 else f"{value}LL"


def _exact(function: str, args: tuple[int, ...]) -> int | None:
    """The unwrapped result of add, sub and mul."""
    if function == "add":
        return args[0] + args[1]
    if function == "sub":
        return args[0] - args[1]
    if function == "mul":
        return args[0] * args[1]
    return None


def test_integer_and_bool_helpers_follow_their_definitions(tmp_path) -> None:
    """Runs the generated helpers and compares them with their definitions.

    int32 and int64 add, sub and mul have the precondition that the result
    is in range, so only those cases run.
    """
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler")
    registry = ScalarFunctionRegistry()
    checks = []
    for scalar_type, (bits, signed) in _INTEGER_TYPES.items():
        values = _integer_cases(bits, signed)
        for function, (arity, definition) in _INTEGER_DEFINITIONS.items():
            name = registry.request(
                ScalarFunctionKey(ScalarFunction(function), scalar_type)
            )
            assert helper_requirement(name, ("a", "b")[:arity]).defined
            for args in itertools.product(values, repeat=arity):
                exact = _exact(function, args)
                if signed and bits >= 32 and exact is not None:
                    if exact != _wrap(exact, bits, signed):
                        continue
                literals = ", ".join(_c_literal(value, signed) for value in args)
                checks.append(
                    (f"{name}({literals})", definition(*args, bits, signed), signed)
                )
    for function, (arity, definition) in _BOOL_DEFINITIONS.items():
        name = registry.request(
            ScalarFunctionKey(ScalarFunction(function), ScalarType.BOOL)
        )
        assert helper_requirement(name, ("a", "b")[:arity]).defined
        for args in itertools.product((False, True), repeat=arity):
            literals = ", ".join(str(int(value)) for value in args)
            checks.append((f"{name}({literals})", int(definition(*args)), True))
    lines = [
        "#include <stdbool.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <math.h>",
        *registry.render(),
        "int main(void) {",
    ]
    for call, _, signed in checks:
        if signed:
            lines.append(f'    printf("%lld\\n", (long long)({call}));')
        else:
            lines.append(f'    printf("%llu\\n", (unsigned long long)({call}));')
    lines += ["    return 0;", "}"]
    (tmp_path / "helpers.c").write_text("\n".join(lines) + "\n", encoding="utf-8")
    build = subprocess.run(
        [compiler, "-std=c99", "helpers.c", "-o", "helpers"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run(
        [str(tmp_path / "helpers")], capture_output=True, text=True, check=True
    )
    results = [int(line) for line in run.stdout.split()]
    mismatches = [
        (call, expected, actual)
        for (call, expected, _), actual in zip(checks, results)
        if expected != actual
    ]
    assert len(results) == len(checks)
    assert not mismatches


def test_mismatching_broadcast_shapes_are_generic() -> None:
    result = _render(
        "Add", [_arg("a", (1, 2, 3)), _arg("b", (3,))], [_arg("y", (2, 3))]
    )
    assert result is None
    result = _render("Add", [_arg("a", (4,)), _arg("b", (3,))], [_arg("y", (3,))])
    assert result is None


_C_TEXT = """
static inline float ref_scalar_f32_exp(float a) {
    return expf(a);
}

static void support(void) {
    char *p = malloc(4);
    (void)p;
}

EMX_NODE_FN void node0_a(const float x[restrict 2], float y[restrict 2]) {
    /* } not the end */
    const char *s = "{ } \\" }";
    y[0] = ref_scalar_f32_exp(x[0]);
    support();
}

EMX_NODE_FN void node1_b(const float x[restrict 2], float y[restrict 2]) {
    /* malloc(1) is not called here */
    y[0] = x['}' == 0];
}

static void cycle_a(int n) {
    if (n) { cycle_b(n - 1); }
    free(malloc(1));
}

static void cycle_b(int n) {
    cycle_a(n);
}

static inline float ref_scalar_f32_neg(float a) {
    return -a;
}
"""


def test_call_graph_reads_helpers_and_allocation() -> None:
    bodies = function_bodies(_C_TEXT)
    assert "support();" in bodies["node0_a"]
    graph = CallGraph(bodies)
    assert graph.helpers("node0_a") == ("ref_scalar_f32_exp",)
    assert graph.allocates("node0_a")
    assert not graph.allocates("node1_b")
    # Evaluated from inside the cycle first, then from its other member.
    assert graph.allocates("cycle_a")
    assert graph.allocates("cycle_b")
    reachable = graph.reachable(["node0_a", "node1_b"])
    assert "ref_scalar_f32_neg" not in reachable
    assert "ref_scalar_f32_exp" in reachable


def test_spec_lists_helpers_and_guarantees() -> None:
    model = _model(
        [helper.make_node("Softmax", ["x"], ["y"], name="softmax")],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    _, binding, spec = _unit_spec(model, "sm")
    helpers = {function.name for function in binding.by_kind("helper")}
    assert helpers == {"ref_scalar_f32_exp", "ref_scalar_f32_maximum"}
    needs = {need.id: need for need in spec.content.needs}
    exp_req = needs["REQ-SM-REF_F32_EXP-001"]
    assert exp_req.fields["semantics_source"] == "helper"
    assert "Called by node0_softmax" in exp_req.content
    node_req = needs["REQ-SM-NODE0-001"]
    assert "generic-template" not in node_req.tags
    assert "writes every output element once" in node_req.content


@pytest.mark.parametrize(
    ("strategy", "c_type"), [("simple", "float"), ("fp64", "double")]
)
def test_accumulation_type_follows_the_strategy(strategy: str, c_type: str) -> None:
    model = _model(
        [helper.make_node("MatMul", ["a", "b"], ["y"], name="mm")],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [3, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    _, _, spec = _unit_spec(model, "mm", fp32_accumulation_strategy=strategy)
    node_req = next(
        need for need in spec.content.needs if need.id == "REQ-MM-NODE0-001"
    )
    assert f"declares its accumulators as {c_type} " in node_req.content
    assert "adds up its sums in ascending order of k" in node_req.content


def test_scatter_does_not_write_its_output_once() -> None:
    model = _model(
        [
            helper.make_node(
                "ScatterElements", ["data", "idx", "upd"], ["y"], name="scatter"
            )
        ],
        [
            helper.make_tensor_value_info("data", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("upd", TensorProto.FLOAT, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
    )
    _, binding, spec = _unit_spec(model, "sc")
    assert binding.by_kind("node")[0].guarantees.writes_outputs_once is False
    node_req = next(
        need for need in spec.content.needs if need.id == "REQ-SC-NODE0-001"
    )
    assert "more than once" in node_req.content


# -- Conv, pooling and reductions -----------------------------------------------


def test_conv_with_groups_and_same_padding() -> None:
    result = _render(
        "Conv",
        [_arg("x", (1, 4, 5, 5)), _arg("w", (6, 2, 3, 3)), _arg("b", (6,))],
        [_arg("y", (1, 6, 3, 3))],
        {"group": 2, "strides": [2, 2], "auto_pad": "SAME_LOWER"},
    )
    assert _formula(result) == (
        "y[n, m, o0, o1] = b[m] + sum(c = 0 .. 1, k0 = 0 .. 2, k1 = 0 .. 2) "
        "x[n, m / 3 * 2 + c, o0 * 2 + k0 - 1, o1 * 2 + k1 - 1] * w[m, c, k0, k1]"
    )
    assert "pads = [1, 1, 1, 1] (from auto_pad = SAME_LOWER" in result.paragraphs[2]


def test_same_padding_with_dilation_is_generic() -> None:
    node = {"auto_pad": "SAME_UPPER", "kernel_shape": [2], "dilations": [2]}
    assert (
        _render("MaxPool", [_arg("x", (1, 1, 5))], [_arg("y", (1, 1, 5))], node) is None
    )


def test_max_pool_with_indices_is_generic() -> None:
    result = _render(
        "MaxPool",
        [_arg("x", (1, 1, 4))],
        [_arg("y", (1, 1, 3)), _arg("i", (1, 1, 3), "int64")],
        {"kernel_shape": [2]},
    )
    assert result is None


@pytest.mark.parametrize(
    ("count_include_pad", "count_text"),
    [(0, "inside the input"), (1, "inside the padded input, [-1..6] per")],
)
def test_average_pool_count(count_include_pad, count_text) -> None:
    result = _render(
        "AveragePool",
        [_arg("x", ("N", 3, 6))],
        [_arg("y", ("N", 3, 3))],
        {
            "kernel_shape": [3],
            "strides": [2],
            "pads": [1, 1],
            "ceil_mode": 1,
            "count_include_pad": count_include_pad,
        },
    )
    assert (
        _formula(result)
        == "y[n, c, o0] = sum(k0 = 0 .. 2) x[n, c, o0 * 2 + k0 - 1] / count"
    )
    assert count_text in result.paragraphs[2]


def test_lp_pool_and_global_pool() -> None:
    lp = _render(
        "LpPool",
        [_arg("x", (1, 3, 6))],
        [_arg("y", (1, 3, 5))],
        {"kernel_shape": [2], "p": 3},
    )
    assert _formula(lp) == "y[n, c, o0] = (sum(k0 = 0 .. 1) |x[n, c, o0 + k0]|^3)^(1/3)"
    assert lp.postcondition == "every element of y >= 0 or NaN"
    average = _render(
        "GlobalAveragePool", [_arg("x", (1, 3, "H", 4))], [_arg("y", (1, 3, 1, 1))]
    )
    assert _formula(average) == (
        "y[n, c, 0, 0] = sum(m0 = 0 .. H - 1, m1 = 0 .. 3) x[n, c, m0, m1] / (H * 4)"
    )
    assert average.paragraphs[0].startswith(
        "For every element of y (shape [1, 3, 1, 1]), that is for 0 <= n < 1 and "
        "0 <= c < 3:"
    )


def _axes(*values: int) -> TensorArg:
    return TensorArg("axes", None, (len(values),), "int64", values)


@pytest.mark.parametrize(
    ("op_type", "inputs", "y_shape", "attributes", "opset", "expected"),
    [
        (
            "ReduceLogSumExp",
            [_arg("x", (2, 3, 4)), _axes(-1, 1)],
            (2, 1, 1),
            {"keepdims": 1},
            18,
            "y[i0, 0, 0] = log(sum(m1 = 0 .. 2, m2 = 0 .. 3) exp(x[i0, m1, m2]))",
        ),
        (
            "ReduceMean",
            [_arg("x", (2, 3, "N"))],
            (2,),
            {"keepdims": 0, "axes": [1, 2]},
            13,
            "y[i0] = sum(m1 = 0 .. 2, m2 = 0 .. N - 1) x[i0, m1, m2] / (3 * N)",
        ),
        (
            "ReduceSum",
            [_arg("x", (2, 3))],
            (1, 1),
            {"keepdims": 1},
            13,
            "y[0, 0] = sum(m0 = 0 .. 1, m1 = 0 .. 2) x[m0, m1]",
        ),
        (
            "ReduceSum",
            [_arg("x", (2, 3))],
            (2, 3),
            {"keepdims": 1, "noop_with_empty_axes": 1},
            13,
            "y[i0, i1] = x[i0, i1]",
        ),
        (
            "ReduceMax",
            [_arg("x", (2, 3), "int8"), _axes(0)],
            (3,),
            {"keepdims": 0},
            20,
            "y[i1] = max(m0 = 0 .. 1) x[m0, i1]",
        ),
        (
            "ReduceL2",
            [_arg("x", (2, 3)), _axes(1)],
            (2, 1),
            {"keepdims": 1},
            18,
            "y[i0, 0] = sqrt(sum(m1 = 0 .. 2) x[i0, m1]^2)",
        ),
    ],
)
def test_reductions(op_type, inputs, y_shape, attributes, opset, expected) -> None:
    result = _render(op_type, inputs, [_arg("y", y_shape)], attributes, opset)
    assert _formula(result) == expected


@pytest.mark.parametrize(
    ("op_type", "inputs", "y_shape"),
    [
        # The axes are not constant.
        ("ReduceSum", [_arg("x", (2, 3)), _arg("axes", (1,), "int64")], (2, 1)),
        # An empty reduction has a value per op.
        ("ReduceProd", [_arg("x", (2, 0)), _axes(1)], (2, 1)),
        # An integer sum would need a statement on overflow.
        ("ReduceSum", [_arg("x", (2, 3), "int32"), _axes(1)], (2, 1)),
    ],
)
def test_reductions_kept_generic(op_type, inputs, y_shape) -> None:
    assert _render(op_type, inputs, [_arg("y", y_shape)], {"keepdims": 1}, 18) is None


def _window_semantics(op_type: str, x, y_shape, attributes, w=None):
    """Evaluate what the template states: the input index of every window
    position from the pads it works out, padding, and the AveragePool count."""
    node = OnnxNode("n", "n", op_type, "", 22, attributes, ("x",), ("y",))
    data = TemplateInput(node, "f", (_arg("x", x.shape),), (_arg("y", tuple(y_shape)),))
    window = _window(
        data, data.inputs[0], data.outputs[0], w.shape[2:] if w is not None else None
    )
    rank = len(window.kernel)
    y = np.zeros(y_shape)
    for index in itertools.product(*(range(dim) for dim in y_shape)):
        n, channel, out = index[0], index[1], index[2:]
        terms, inside_count, padded_count = [], 0, 0
        for kernel in itertools.product(*(range(k) for k in window.kernel)):
            position = [
                out[a] * window.strides[a]
                + kernel[a] * window.dilations[a]
                - window.begin[a]
                for a in range(rank)
            ]
            inside = all(0 <= position[a] < window.in_spatial[a] for a in range(rank))
            inside_count += inside
            padded_count += all(
                -window.begin[a] <= position[a] < window.in_spatial[a] + window.end[a]
                for a in range(rank)
            )
            if w is not None:
                terms += [
                    (x[(n, c, *position)] if inside else 0.0) * w[(channel, c, *kernel)]
                    for c in range(w.shape[1])
                ]
            elif inside:
                terms.append(x[(n, channel, *position)])
        if op_type == "MaxPool":
            y[index] = max(terms)
        elif op_type == "AveragePool":
            count = (
                padded_count if attributes.get("count_include_pad") else inside_count
            )
            y[index] = sum(terms) / count
        else:
            y[index] = sum(terms)
    return y


@pytest.mark.parametrize(
    ("op_type", "attributes"),
    [
        ("Conv", {"strides": [2, 2], "auto_pad": "SAME_LOWER"}),
        ("Conv", {"dilations": [2, 1], "pads": [1, 0, 2, 1]}),
        ("MaxPool", {"kernel_shape": [2, 2], "pads": [1, 0, 1, 1]}),
        (
            "MaxPool",
            {"kernel_shape": [3, 2], "strides": [2, 3], "auto_pad": "SAME_UPPER"},
        ),
        (
            "AveragePool",
            {
                "kernel_shape": [3, 3],
                "strides": [2, 2],
                "pads": [1, 1, 1, 1],
                "ceil_mode": 1,
                "count_include_pad": 1,
            },
        ),
        (
            "AveragePool",
            {"kernel_shape": [2, 3], "strides": [2, 2], "auto_pad": "SAME_LOWER"},
        ),
    ],
)
def test_window_semantics_match_onnxruntime(op_type, attributes) -> None:
    """The input index and padding the pooling templates state, worked out,
    give the outputs of ONNX Runtime (onnx.reference has MaxPool wrong for
    asymmetric pads)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 2, 6, 7)).astype(np.float32)
    w = (
        rng.standard_normal((2, 2, 3, 2)).astype(np.float32)
        if op_type == "Conv"
        else None
    )
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)]
    initializers = [] if w is None else [numpy_helper.from_array(w, "w")]
    node = helper.make_node(
        op_type, ["x", "w"] if w is not None else ["x"], ["y"], **attributes
    )
    model = helper.make_model(
        helper.make_graph(
            [node],
            "g",
            inputs,
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            initializers,
        ),
        opset_imports=[helper.make_operatorsetid("", 21)],
        ir_version=10,
    )
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    expected = session.run(None, {"x": x})[0]
    actual = _window_semantics(op_type, x, expected.shape, attributes, w)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("op_type", "x_shape", "y_shape", "attributes", "expected", "position"),
    [
        (
            "Reshape",
            (2, 3, 4),
            (4, 6),
            {},
            "y[i0, i1] = x[p / 12, p / 4 % 3, p % 4]",
            "p = i0 * 6 + i1",
        ),
        ("Squeeze", (1, 3, 4), (3, 4), {}, "y[i0, i1] = x[0, i0, i1]", None),
        ("Unsqueeze", (3,), (3, 1), {}, "y[i0, i1] = x[i0]", None),
        (
            "Flatten",
            (2, 1, 3),
            (2, 3),
            {"axis": 1},
            "y[i0, i1] = x[i0, 0, i1]",
            None,
        ),
        ("Reshape", (6,), (2, 3), {}, "y[i0, i1] = x[p]", "p = i0 * 3 + i1"),
    ],
)
def test_reshape(op_type, x_shape, y_shape, attributes, expected, position) -> None:
    result = _render(
        op_type, [_arg("x", x_shape)], [_arg("y", y_shape)], attributes, opset=21
    )
    assert _formula(result) == expected
    if position is not None:
        assert result.paragraphs[1].startswith(f"``{position}``")


def test_reshape_with_dynamic_dims_is_generic() -> None:
    assert _render("Reshape", [_arg("x", ("N", 4))], [_arg("y", (4, "N"))]) is None


def test_transpose() -> None:
    default = _render("Transpose", [_arg("x", (2, "N", 4))], [_arg("y", (4, "N", 2))])
    assert _formula(default) == "y[i0, i1, i2] = x[i2, i1, i0]"
    assert "(default: the axes reversed)" in default.paragraphs[2]
    perm = _render(
        "Transpose",
        [_arg("x", (2, 3, 4))],
        [_arg("y", (3, 4, 2))],
        {"perm": [1, 2, 0]},
    )
    assert _formula(perm) == "y[i0, i1, i2] = x[i2, i0, i1]"


def test_concat() -> None:
    result = _render(
        "Concat",
        [_arg("a", ("N", 2)), _arg("b", ("N", 0)), _arg("c", ("N", 3))],
        [_arg("y", ("N", 5))],
        {"axis": -1},
    )
    assert result is not None
    assert result.paragraphs[0].endswith(
        ": ``y[i0, i1] = a[i0, i1]`` for i1 < 2; "
        "``y[i0, i1] = c[i0, i1 - 2]`` for 2 <= i1 < 5."
    )
    assert "inputs of extent 0" in result.paragraphs[2]


def test_quantize_linear() -> None:
    per_axis = _render(
        "QuantizeLinear",
        [_arg("x", (2, 3)), _arg("s", (3,)), _arg("z", (3,), "int8")],
        [_arg("y", (2, 3), "int8")],
        {"axis": 1},
        opset=21,
    )
    assert (
        _formula(per_axis) == "y[i0, i1] = saturate(round(x[i0, i1] / s[i1]) + z[i1])"
    )
    assert "[-128..127], the range of int8" in per_axis.paragraphs[2]
    blocked = _render(
        "DequantizeLinear",
        [_arg("x", (4, 3), "uint8"), _arg("s", (2, 3))],
        [_arg("y", (4, 3))],
        {"axis": 0, "block_size": 2},
        opset=21,
    )
    assert _formula(blocked) == "y[i0, i1] = x[i0, i1] * s[i0 / 2, i1]"
    assert "no zero point" in blocked.paragraphs[2]


def test_single_zero_point_of_another_rank() -> None:
    result = _render(
        "DequantizeLinear",
        [_arg("x", (2,), "int8"), _arg("s", ()), _arg("z", (1,), "int8")],
        [_arg("y", (2,))],
        opset=21,
    )
    assert _formula(result) == "y[i0] = (x[i0] - z[0]) * s"


def test_quantize_to_float8_is_generic() -> None:
    result = _render(
        "QuantizeLinear",
        [_arg("x", (2,)), _arg("s", ())],
        [_arg("y", (2,), "float8e4m3fn")],
        opset=21,
    )
    assert result is None


_ONNX_TYPES = {
    "float": TensorProto.FLOAT,
    "int8": TensorProto.INT8,
    "uint8": TensorProto.UINT8,
    "int16": TensorProto.INT16,
    "int32": TensorProto.INT32,
}


def _template_semantics(result, arrays, y_shape, y_dtype, limits=None):
    """Evaluate what a template states, element by element: its formulas
    (with their conditions) and the definition of p; / in a subscript is the
    integer division. The result is rounded to the type of the output
    (the scales are powers of 2, so that a product rounds the same)."""
    cases = re.findall(r"``([^`]+)``(?: for ([^;.]+))?", result.paragraphs[0])
    position = None
    if len(result.paragraphs) > 1 and result.paragraphs[1].startswith("``p = "):
        position = result.paragraphs[1].split("``")[1].removeprefix("p = ")
    functions = {"round": np.round}
    if limits is not None:
        functions["saturate"] = lambda value: np.clip(value, *limits)

    def integer_subscripts(text: str) -> str:
        return re.sub(
            r"\[([^\]]*)\]", lambda m: "[" + m.group(1).replace("/", "//") + "]", text
        )

    y = np.zeros(y_shape, y_dtype)
    for index in np.ndindex(*y_shape):
        names = {f"i{axis}": value for axis, value in enumerate(index)}
        if position is not None:
            names["p"] = eval(integer_subscripts(position), {}, names)
        for formula, condition in cases:
            if condition and not eval(condition, {}, names):
                continue
            expression = integer_subscripts(formula.split(" = ", 1)[1])
            y[index] = eval(expression, {**functions, **arrays}, names)
            break
        else:
            raise AssertionError(f"no case for {index}")
    return y


_SEMANTICS_CASES = [
    ("Reshape", {}, [("x", (2, 3, 4), "float")], (4, 6), "float"),
    ("Flatten", {"axis": 2}, [("x", (2, 3, 4), "float")], (6, 4), "float"),
    ("Transpose", {}, [("x", (2, 3, 4), "float")], (4, 3, 2), "float"),
    ("Transpose", {"perm": [1, 2, 0]}, [("x", (2, 3, 4), "float")], (3, 4, 2), "float"),
    (
        "Concat",
        {"axis": 1},
        [
            ("a", (2, 2, 3), "float"),
            ("b", (2, 0, 3), "float"),
            ("c", (2, 3, 3), "float"),
        ],
        (2, 5, 3),
        "float",
    ),
    (
        "QuantizeLinear",
        {},
        [("x", (2, 6), "float"), ("s", (), "float"), ("z", (), "int8")],
        (2, 6),
        "int8",
    ),
    (
        "QuantizeLinear",
        {"axis": 1},
        [("x", (2, 6), "float"), ("s", (6,), "float"), ("z", (6,), "uint8")],
        (2, 6),
        "uint8",
    ),
    (
        "QuantizeLinear",
        {"axis": 1, "block_size": 4},
        [("x", (2, 6), "float"), ("s", (2, 2), "float"), ("z", (2, 2), "int16")],
        (2, 6),
        "int16",
    ),
    (
        "DequantizeLinear",
        {"axis": 0},
        [("x", (2, 6), "int8"), ("s", (2,), "float"), ("z", (2,), "int8")],
        (2, 6),
        "float",
    ),
    (
        "DequantizeLinear",
        {"axis": 1, "block_size": 3},
        [("x", (2, 6), "int32"), ("s", (2, 2), "float")],
        (2, 6),
        "float",
    ),
]


def _semantics_values(name: str, shape, elem_type: str, rng) -> np.ndarray:
    if elem_type == "float" and name == "s":
        return rng.choice([0.5, 0.25, 2.0], size=shape).astype(np.float32)
    if elem_type == "float":
        # Multiples of 0.125: x / s has many halfway cases.
        return (rng.integers(-1200, 1200, size=shape) / 8).astype(np.float32)
    dtype = np.dtype(elem_type)
    low, high = (-5, 5) if name == "z" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
    return rng.integers(low, high, size=shape, endpoint=True).astype(dtype)


@pytest.mark.parametrize(
    ("op_type", "attributes", "inputs", "y_shape", "y_type"), _SEMANTICS_CASES
)
def test_layout_and_quantize_semantics_match_onnxruntime(
    op_type, attributes, inputs, y_shape, y_type
) -> None:
    """The formulas the templates state, evaluated, give the outputs of
    ONNX Runtime."""
    rng = np.random.default_rng(0)
    arrays = {
        name: _semantics_values(name, shape, elem_type, rng)
        for name, shape, elem_type in inputs
    }
    graph_inputs = [name for name, _, _ in inputs]
    initializers = []
    if op_type in ("Reshape", "Flatten"):
        if op_type == "Reshape":
            graph_inputs.append("shape")
            initializers.append(
                numpy_helper.from_array(np.array(y_shape, np.int64), "shape")
            )
    node = helper.make_node(op_type, graph_inputs, ["y"], **attributes)
    model = helper.make_model(
        helper.make_graph(
            [node],
            "g",
            [
                helper.make_tensor_value_info(name, _ONNX_TYPES[elem_type], shape)
                for name, shape, elem_type in inputs
            ],
            [helper.make_tensor_value_info("y", _ONNX_TYPES[y_type], None)],
            initializers,
        ),
        opset_imports=[helper.make_operatorsetid("", 21)],
        ir_version=10,
    )
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    expected = session.run(None, arrays)[0]
    result = _render(
        op_type,
        [_arg(name, shape, elem_type) for name, shape, elem_type in inputs],
        [_arg("y", y_shape, y_type)],
        attributes,
        opset=21,
    )
    assert result is not None
    limits = None
    if op_type == "QuantizeLinear":
        info = np.iinfo(np.dtype(y_type))
        limits = (info.min, info.max)
    actual = _template_semantics(result, arrays, y_shape, expected.dtype, limits)
    np.testing.assert_array_equal(actual, expected)


def test_spec_states_quantize_and_transpose_of_a_model() -> None:
    scale = numpy_helper.from_array(np.array(0.5, np.float32), "scale")
    zero = numpy_helper.from_array(np.array(3, np.int8), "zero")
    model = _model(
        [
            helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["d"]),
            helper.make_node("Transpose", ["d"], ["y"], perm=[1, 0]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 2])],
        [scale, zero],
        opset=21,
    )
    _, _, spec = _unit_spec(model, "q")
    texts = [
        need.content
        for need in spec.content.needs
        if need.kind == "req" and need.fields.get("semantics_source") == "onnx"
    ]
    assert any(
        "saturate(round(input0[i0, i1] / scale) + zero_point)" in text for text in texts
    )
    assert any("Attribute perm = [1, 0]" in text for text in texts)
