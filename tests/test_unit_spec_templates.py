"""Requirement templates, scalar helpers and code guarantees of --spec-out."""

from __future__ import annotations

import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen.codegen.binding import CallGraph, function_bodies
from emx_onnx_cgen.unit_spec.helper_templates import helper_requirement
from emx_onnx_cgen.unit_spec.onnx_spec import OnnxNode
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
        ("ref_scalar_bool_relu", ("a",), "has no definition", False),
        ("ref_scalar_f32_gelu", ("a",), "has no definition", False),
    ],
)
def test_helper_requirements(name, params, expected, defined) -> None:
    text = helper_requirement(name, params)
    assert expected in text.text
    assert text.defined is defined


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
