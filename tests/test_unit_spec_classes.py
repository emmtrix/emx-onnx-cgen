"""Equivalence classes of the unit specification (``unit_spec/classes.py``)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.unit_spec import SpecOptions, build_unit_spec
from emx_onnx_cgen.unit_spec.classes import (
    ends_lower,
    helper_boundaries,
    split_classes,
    starts_upper,
)
from emx_onnx_cgen.unit_spec.metadata import Interval
from emx_onnx_cgen.unit_spec.needs import Need
from emx_onnx_cgen.unit_spec.ranges import ValueRange

SPEC = "com.emmtrix.spec."


def _range(text: str, *classes: str) -> ValueRange:
    def interval(item: str) -> Interval:
        low, high = item.strip("[]").split("..")
        return Interval(item, float(low), float(high))

    bounds = interval(text)
    return ValueRange(
        text, bounds.low, bounds.high, "sound", tuple(map(interval, classes))
    )


def _classes(value_range: ValueRange) -> list[str]:
    return [item.text for item in value_range.classes]


def test_a_boundary_inside_the_range_splits_it_one_step_apart() -> None:
    zero = starts_upper(Decimal(0), "below 0")
    result, reasons = split_classes(_range("[-1.0..2.5]"), [zero])
    assert result.text == "[-1.0..2.5]"
    assert _classes(result) == ["[-1.0..-0.1]", "[0.0..2.5]"]
    assert reasons == ("below 0",)
    integer, _ = split_classes(_range("[-5..5]"), [zero])
    assert _classes(integer) == ["[-5..-1]", "[0..5]"]


def test_a_boundary_at_or_outside_the_range_leaves_one_class() -> None:
    zero = starts_upper(Decimal(0), "below 0")
    for text in ("[0.0..1.0]", "[-2.0..-1.0]"):
        result, reasons = split_classes(_range(text), [zero])
        assert result == _range(text)
        assert reasons == ()
    # The value 0 belongs to the upper class: [-1.0..-0.1], [0.0..0.0].
    result, _ = split_classes(_range("[-1.0..0.0]"), [zero])
    assert _classes(result) == ["[-1.0..-0.1]", "[0.0..0.0]"]
    result, _ = split_classes(_range("[-1.0..0.5]"), [ends_lower(Decimal("0.5"), "")])
    assert result.classes == ()


def test_a_finer_boundary_respells_range_and_classes() -> None:
    result, _ = split_classes(
        _range("[-1.0..1.0]"),
        [
            starts_upper(Decimal("-0.25"), "min"),
            ends_lower(Decimal("0.5"), "max"),
        ],
    )
    assert result.text == "[-1.00..1.00]"
    assert _classes(result) == ["[-1.00..-0.26]", "[-0.25..0.50]", "[0.51..1.00]"]


def test_bounds_up_to_the_float64_limit_are_split_exactly() -> None:
    result, _ = split_classes(
        _range("[-1.8e308..3.4e38]"),
        [
            starts_upper(Decimal("-3.4028235e38"), "min"),
            ends_lower(Decimal("0.125"), "max"),
        ],
    )
    assert _classes(result)[1] == (
        "[-340282350000000000000000000000000000000.000..0.125]"
    )
    assert result.classes[0].low == -1.8e308


def test_specified_classes_are_split_where_they_contain_the_boundary() -> None:
    specified = _range("[-4.0..4.0]", "[-4.0..-3.1]", "[-3.0..3.0]", "[3.1..4.0]")
    result, _ = split_classes(specified, [starts_upper(Decimal(0), "")])
    assert _classes(result) == [
        "[-4.0..-3.1]",
        "[-3.0..-0.1]",
        "[0.0..3.0]",
        "[3.1..4.0]",
    ]


def test_exp_classes_stay_on_their_side_of_the_float32_limits() -> None:
    boundaries = helper_boundaries("ref_scalar_f32_exp", 0)
    result, reasons = split_classes(_range("[-200.0..100.0]"), boundaries)
    assert _classes(result) == [
        "[-200.0000..-103.9721]",
        "[-103.9720..-87.3366]",
        "[-87.3365..88.7228]",
        "[88.7229..100.0000]",
    ]
    assert len(reasons) == 3
    with np.errstate(over="ignore", under="ignore"):
        exp = [np.exp(np.float32([item.low, item.high])) for item in result.classes]
    tiny = np.finfo(np.float32).tiny
    assert np.all(exp[0] == 0)
    assert np.all((exp[1] > 0) & (exp[1] < tiny))
    assert np.all((exp[2] >= tiny) & np.isfinite(exp[2]))
    assert np.all(np.isinf(exp[3]))


def _spec_needs(model: onnx.ModelProto) -> list[Need]:
    compiler = Compiler(CompilerOptions(model_name="m"))
    _, _, binding = compiler.compile_with_weight_data_and_binding(model)
    spec = build_unit_spec(model, binding, SpecOptions(model_name="m"))
    return [need for need in spec.content.needs if need.kind == "spec"]


def _node_input(needs: list[Need], tensor: str) -> Need:
    return next(
        need
        for need in needs
        if need.fields.get("onnx_tensor") == tensor
        and need.fields["function"].startswith("node")
    )


def _model(
    node: onnx.NodeProto,
    *,
    opset: int = 17,
    initializers: list[onnx.TensorProto] = (),
    **meta: str,
) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    model = helper.make_model(
        helper.make_graph([node], "g", [x], [y], list(initializers)),
        opset_imports=[helper.make_operatorsetid("", opset)],
        ir_version=10,
    )
    for key, value in {"range": "[-1.0..1.0]", **meta}.items():
        entry = model.graph.input[0].metadata_props.add()
        entry.key, entry.value = SPEC + key, value
    return model


def _scalar(name: str, value: float) -> onnx.TensorProto:
    return numpy_helper.from_array(np.array(value, np.float32), name)


def test_clip_splits_its_input_at_constant_min_and_max() -> None:
    model = _model(
        helper.make_node("Clip", ["x", "low", "high"], ["y"], name="clip"),
        initializers=[_scalar("low", -0.25), _scalar("high", 0.5)],
    )
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"] == (
        "Range: [-1.00..1.00]; Classes: [-1.00..-0.26], [-0.25..0.50], [0.51..1.00]"
    )
    assert "Clip outputs min below min = -0.25" in need.content
    assert "Clip outputs max above max = 0.5" in need.content


def test_clip_before_opset_11_takes_min_and_max_from_its_attributes() -> None:
    model = _model(
        helper.make_node("Clip", ["x"], ["y"], name="clip", min=0.0, max=0.5),
        opset=6,
    )
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"].endswith(
        "Classes: [-1.0..-0.1], [0.0..0.5], [0.6..1.0]"
    )


def test_clip_before_opset_11_without_limits_keeps_one_class() -> None:
    model = _model(helper.make_node("Clip", ["x"], ["y"], name="clip"), opset=6)
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"] == "Range: [-1.0..1.0]"


def test_thresholded_relu_puts_alpha_into_the_lower_class() -> None:
    model = _model(
        helper.make_node("ThresholdedRelu", ["x"], ["y"], name="t", alpha=0.5)
    )
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"].endswith("Classes: [-1.0..0.5], [0.6..1.0]")


def test_split_specified_classes_drop_their_names() -> None:
    model = _model(
        helper.make_node("Relu", ["x"], ["y"], name="relu"),
        classes="[-1.0..-0.6], [-0.5..1.0]",
        class_names="low, rest",
    )
    needs = _spec_needs(model)
    node = _node_input(needs, "x")
    assert node.fields["constraint"] == (
        "Range: [-1.0..1.0]; Classes: [-1.0..-0.6], [-0.5..-0.1], [0.0..1.0]"
    )
    assert "class_names" not in node.fields
    api = next(need for need in needs if need.fields["function"] == "m")
    assert api.fields["class_names"] == "low, rest"


def test_softmax_exp_argument_gets_the_float32_limits() -> None:
    model = _model(
        helper.make_node("Softmax", ["x"], ["y"], name="softmax"),
        range="[-60.0..60.0]",
    )
    needs = _spec_needs(model)
    exp = next(
        need for need in needs if need.fields["function"] == "ref_scalar_f32_exp"
    )
    assert exp.fields["constraint"] == (
        "Range: [-120.0000..0.0000]; Classes: [-120.0000..-103.9721], "
        "[-103.9720..-87.3366], [-87.3365..0.0000]"
    )
    assert "exp returns 0 up to -103.9721" in exp.content


def test_sigmoid_and_tanh_classes_stay_on_their_side_of_the_saturation() -> None:
    """The classes of the ops round to 0 or 1 (Sigmoid) and -1 or 1 (Tanh) in
    float32 exactly where the rules say, for the exact function rounded
    once."""
    tanh = helper_boundaries("ref_scalar_f32_tanh", 0)
    result, _ = split_classes(_range("[-20.0..20.0]"), tanh)
    assert _classes(result) == [
        "[-20.0000..-9.0110]",
        "[-9.0109..9.0109]",
        "[9.0110..20.0000]",
    ]

    def sigmoid_f32(text: str) -> np.float32:
        x = Decimal(float(np.float32(text)))
        return np.float32(float(1 / (1 + (-x).exp())))

    def tanh_f32(text: str) -> np.float32:
        two = (2 * Decimal(float(np.float32(text)))).exp()
        return np.float32(float((two - 1) / (two + 1)))

    assert sigmoid_f32("-103.9721") == 0 < sigmoid_f32("-103.9720")
    assert sigmoid_f32("17.3286") < 1 == sigmoid_f32("17.3287")
    assert tanh_f32("-9.0110") == -1 < tanh_f32("-9.0109")
    assert tanh_f32("9.0109") < 1 == tanh_f32("9.0110")


def test_sigmoid_helper_classes_follow_its_definition() -> None:
    """The helper computes 1 / (1 + exp(-a)) in float: it saturates before
    the exact function does."""
    boundaries = helper_boundaries("ref_scalar_f32_sigmoid", 0)
    result, reasons = split_classes(_range("[-200.0..50.0]"), boundaries)
    assert _classes(result) == [
        "[-200.0000..-88.7229]",
        "[-88.7228..16.6355]",
        "[16.6356..50.0000]",
    ]
    assert len(reasons) == 2

    def sigmoid(text: str) -> np.float32:
        a = np.float32(text)
        with np.errstate(over="ignore"):
            return np.float32(1) / (np.float32(1) + np.exp(-a))

    assert sigmoid("-88.7229") == 0 < sigmoid("-88.7228")
    assert sigmoid("16.6355") < 1 == sigmoid("16.6356")


def test_log_input_gets_a_class_for_nan_and_one_for_zero() -> None:
    model = _model(helper.make_node("Log", ["x"], ["y"], name="log"))
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"] == (
        "Range: [-1.0..1.0]; Classes: [-1.0..-0.1], [0.0..0.0], [0.1..1.0]"
    )
    assert "Log returns NaN below 0" in need.content
    assert "Log returns -inf at 0" in need.content


def test_sqrt_input_gets_a_class_for_nan() -> None:
    model = _model(helper.make_node("Sqrt", ["x"], ["y"], name="sqrt"))
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"] == (
        "Range: [-1.0..1.0]; Classes: [-1.0..-0.1], [0.0..1.0]"
    )


def test_sigmoid_input_gets_the_float32_saturation() -> None:
    model = _model(
        helper.make_node("Sigmoid", ["x"], ["y"], name="sigmoid"),
        range="[-20.0..20.0]",
    )
    need = _node_input(_spec_needs(model), "x")
    assert need.fields["constraint"] == (
        "Range: [-20.0000..20.0000]; Classes: [-20.0000..17.3286], [17.3287..20.0000]"
    )
    assert "Sigmoid rounds to 1 from 17.3287 on" in need.content
