from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.input_dim_overrides import (
    apply_input_dim_overrides,
    collect_dynamic_input_dims,
    parse_input_dim_overrides,
)


def _relu_model(*, input_dims: list, output_dims: list) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, input_dims)
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, output_dims)
    node = helper.make_node("Relu", ["x"], ["out"])
    graph = helper.make_graph([node], "g", [x], [out])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def _input_dims(model: onnx.ModelProto, name: str) -> list:
    for value_info in model.graph.input:
        if value_info.name == name:
            return [
                dim.dim_value if dim.HasField("dim_value") else dim.dim_param
                for dim in value_info.type.tensor_type.shape.dim
            ]
    raise AssertionError(name)


def _output_dims(model: onnx.ModelProto, name: str) -> list:
    for value_info in model.graph.output:
        if value_info.name == name:
            return [
                dim.dim_value if dim.HasField("dim_value") else dim.dim_param
                for dim in value_info.type.tensor_type.shape.dim
            ]
    raise AssertionError(name)


def test_parse_param_and_position_forms() -> None:
    overrides = parse_input_dim_overrides(["batch=4", "images:0=1"])
    assert overrides.by_param == {"batch": 4}
    assert overrides.by_position == {("images", 0): 1}


@pytest.mark.parametrize(
    "spec",
    ["batch", "batch=0", "batch=-1", ":0=1", "1bad=2"],
)
def test_parse_rejects_invalid_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_input_dim_overrides([spec])


def test_parse_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        parse_input_dim_overrides(["batch=1", "batch=2"])
    with pytest.raises(ValueError):
        parse_input_dim_overrides(["x:0=1", "x:0=2"])


def test_collect_dynamic_input_dims_reports_param_and_unknown() -> None:
    model = _relu_model(input_dims=["batch", 3, None], output_dims=["batch", 3, None])
    dims = collect_dynamic_input_dims(model)
    assert [(d.input_name, d.axis, d.dim_param) for d in dims] == [
        ("x", 0, "batch"),
        ("x", 2, None),
    ]


def test_collect_dynamic_input_dims_skips_initializers() -> None:
    model = _relu_model(input_dims=["batch", 2], output_dims=["batch", 2])
    weight = helper.make_tensor("x", TensorProto.FLOAT, [2, 2], [0.0] * 4)
    model.graph.initializer.append(weight)
    assert collect_dynamic_input_dims(model) == []


def test_apply_param_override_fixes_inputs_and_outputs() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    applied = apply_input_dim_overrides(model, parse_input_dim_overrides(["batch=8"]))
    assert [a.format() for a in applied] == ["x[0]=8"]
    assert _input_dims(model, "x") == [8, 3]
    assert _output_dims(model, "out") == [8, 3]


def test_apply_position_override_pins_param_graph_wide() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    apply_input_dim_overrides(model, parse_input_dim_overrides(["x:0=2"]))
    # The axis carries dim_param "batch", so the output is pinned too.
    assert _input_dims(model, "x") == [2, 3]
    assert _output_dims(model, "out") == [2, 3]


def test_apply_position_override_fixes_unknown_axis_only() -> None:
    model = _relu_model(input_dims=[None, 3], output_dims=[None, 3])
    apply_input_dim_overrides(model, parse_input_dim_overrides(["x:0=5"]))
    assert _input_dims(model, "x") == [5, 3]
    # The unknown output axis is left dynamic (no shared dim_param).
    assert _output_dims(model, "out")[1] == 3


def test_apply_rejects_unknown_param() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    with pytest.raises(ValueError, match="no dynamic input dimension"):
        apply_input_dim_overrides(model, parse_input_dim_overrides(["seq=4"]))


def test_apply_rejects_unknown_input_name() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    with pytest.raises(ValueError, match="no model input named"):
        apply_input_dim_overrides(model, parse_input_dim_overrides(["missing:0=4"]))


def test_apply_rejects_static_axis() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    with pytest.raises(ValueError, match="not a dynamic dimension"):
        apply_input_dim_overrides(model, parse_input_dim_overrides(["x:1=4"]))


def test_apply_clears_stale_dynamic_value_info() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    # An intermediate left dynamic by some unrelated axis must be dropped so
    # shape inference recomputes it from the now-static inputs.
    dynamic_vi = helper.make_tensor_value_info(
        "intermediate", TensorProto.FLOAT, ["other", 3]
    )
    static_vi = helper.make_tensor_value_info("fixed", TensorProto.FLOAT, [2, 3])
    model.graph.value_info.extend([dynamic_vi, static_vi])
    apply_input_dim_overrides(model, parse_input_dim_overrides(["batch=4"]))
    remaining = {vi.name for vi in model.graph.value_info}
    assert "intermediate" not in remaining
    assert "fixed" in remaining


def test_apply_keeps_declared_contrib_shapes() -> None:
    # A contrib op's declared output is its only type; pinning rewrites the
    # dim on every axis, so a declaration named by interface dims stays.
    # Schema ops are re-inferred, as are unk__ and unnamed dims.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 3])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", "seq", 3])
    nodes = [
        helper.make_node("FastGelu", ["x"], ["inner"], domain="com.microsoft"),
        helper.make_node("FastGelu", ["inner"], ["derived"], domain="com.microsoft"),
        helper.make_node("FastGelu", ["derived"], ["unknown"], domain="com.microsoft"),
        helper.make_node("Relu", ["unknown"], ["onnx_op"]),
        helper.make_node("Relu", ["onnx_op"], ["out"]),
    ]
    graph = helper.make_graph(nodes, "g", [x], [out])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 18),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    model.graph.value_info.extend(
        [
            helper.make_tensor_value_info(
                "inner", TensorProto.FLOAT, ["batch", "seq", 3]
            ),
            helper.make_tensor_value_info(
                "derived", TensorProto.FLOAT, ["batch", "seq + 1", 3]
            ),
            helper.make_tensor_value_info(
                "unknown", TensorProto.FLOAT, [1, "unk__0", 3]
            ),
            helper.make_tensor_value_info(
                "onnx_op", TensorProto.FLOAT, ["batch", "seq", 3]
            ),
        ]
    )
    apply_input_dim_overrides(model, parse_input_dim_overrides(["batch=1", "seq<=8"]))
    remaining = {
        vi.name: [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param
            for dim in vi.type.tensor_type.shape.dim
        ]
        for vi in model.graph.value_info
    }
    assert remaining == {"inner": [1, "seq", 3], "derived": [1, "seq + 1", 3]}


def test_parse_lower_bounds() -> None:
    ranged = parse_input_dim_overrides(["1<=seq<=64", "past>=0", "n<=8"])
    assert ranged.lower_bounds == {"seq": 1, "past": 0}
    assert ranged.upper_bounds == {"seq": 64, "n": 8}
    with pytest.raises(ValueError, match="lower bound exceeds"):
        parse_input_dim_overrides(["9<=seq<=8"])
    with pytest.raises(ValueError, match="both pinned and bounded"):
        parse_input_dim_overrides(["seq=4", "seq>=1"])
    with pytest.raises(ValueError, match="Duplicate"):
        parse_input_dim_overrides(["seq>=1", "1<=seq<=4"])


def test_apply_noop_without_overrides() -> None:
    model = _relu_model(input_dims=["batch", 3], output_dims=["batch", 3])
    assert apply_input_dim_overrides(model, parse_input_dim_overrides([])) == []
    assert _input_dims(model, "x") == ["batch", 3]


def test_parse_upper_bound_form() -> None:
    overrides = parse_input_dim_overrides(["past<=2047", "batch=1"])
    assert overrides.upper_bounds == {"past": 2047}
    assert overrides.by_param == {"batch": 1}
    assert not overrides.is_empty()


@pytest.mark.parametrize(
    "specs",
    [
        ["past<=0"],
        ["past<=x"],
        ["p:0<=4"],
        ["past<=4", "past<=5"],
        ["past=4", "past<=5"],
    ],
)
def test_parse_rejects_invalid_upper_bounds(specs: list[str]) -> None:
    with pytest.raises(ValueError):
        parse_input_dim_overrides(specs)


def test_apply_upper_bound_keeps_dimension_dynamic() -> None:
    # A bound may name a symbol inside an expression dim_param.
    model = _relu_model(input_dims=["past + 1", 3], output_dims=["past + 1", 3])
    applied = apply_input_dim_overrides(model, parse_input_dim_overrides(["past<=7"]))
    assert applied == []
    assert _input_dims(model, "x") == ["past + 1", 3]


def test_apply_rejects_upper_bound_for_unknown_param() -> None:
    model = _relu_model(input_dims=["past_len", 3], output_dims=["past_len", 3])
    with pytest.raises(ValueError, match="no dynamic input dimension"):
        apply_input_dim_overrides(model, parse_input_dim_overrides(["past<=7"]))


def _kv_step_model() -> onnx.ModelProto:
    """past[p] and mask[t] -> present[t], as in ORT GenAI decode steps."""

    past = helper.make_tensor_value_info("past", TensorProto.FLOAT, [1, "p", 2])
    mask = helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, "t"])
    present = helper.make_tensor_value_info("present", TensorProto.FLOAT, [1, "t", 2])
    node = helper.make_node("Relu", ["past"], ["present"])
    graph = helper.make_graph([node], "g", [past, mask], [present])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_parse_alias_form() -> None:
    overrides = parse_input_dim_overrides(["t=p+1", "p<=7"])
    assert overrides.aliases == {"t": "p + 1"}
    assert overrides.upper_bounds == {"p": 7}


def test_parse_alias_of_a_bounded_name() -> None:
    # A prompt without past: the total length is the bounded prompt length.
    overrides = parse_input_dim_overrides(["t=s", "2<=s<=64"])
    assert overrides.aliases == {"t": "s"}
    assert overrides.lower_bounds == {"s": 2}


@pytest.mark.parametrize(
    ("specs", "match"),
    [
        (["t=t+1"], "must not use t"),
        (["t=p+1", "t<=4"], "also pins or bounds t"),
        (["t=p+1", "p=3"], "p, which is pinned"),
        (["t=p+1", "p=q*2"], "uses p, which is itself an expression"),
        (["t=p+1", "t=p+2"], "Duplicate"),
    ],
)
def test_parse_rejects_invalid_aliases(specs: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_input_dim_overrides(specs)


def test_apply_alias_rewrites_the_dim_graph_wide() -> None:
    model = _kv_step_model()
    applied = apply_input_dim_overrides(model, parse_input_dim_overrides(["t=p+1"]))
    assert applied == []
    assert _input_dims(model, "mask") == [1, "p + 1"]
    assert _output_dims(model, "present") == [1, "p + 1", 2]
    assert _input_dims(model, "past") == [1, "p", 2]


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ("u=p+1", "parameter 'u'"),
        ("t=q+1", "parameter 'q', so its value"),
        # A bare name that is no dim of the model is a typo, not an alias.
        ("t=q", "parameter 'q', so its value"),
    ],
)
def test_apply_rejects_alias_of_unknown_params(spec: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        apply_input_dim_overrides(_kv_step_model(), parse_input_dim_overrides([spec]))


def _decode_or_prompt_model() -> onnx.ModelProto:
    """``If(len(x) == 1)``: the then branch only type-checks for one row."""

    then_branch = helper.make_graph(
        [
            helper.make_node("Squeeze", ["x", "zero"], ["row"]),
            helper.make_node("Unsqueeze", ["row", "zero"], ["then_y"]),
        ],
        "decode",
        [],
        [helper.make_tensor_value_info("then_y", TensorProto.FLOAT, None)],
    )
    else_branch = helper.make_graph(
        [helper.make_node("Neg", ["x"], ["else_y"])],
        "prompt",
        [],
        [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, None)],
    )
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Gather", ["shape", "zero_scalar"], ["rows"]),
        helper.make_node("Equal", ["rows", "one"], ["is_decode"]),
        helper.make_node(
            "If",
            ["is_decode"],
            ["y"],
            then_branch=then_branch,
            else_branch=else_branch,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "decode_or_prompt",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["s", 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["s", 4])],
        [
            numpy_helper.from_array(np.array([0], dtype=np.int64), "zero"),
            numpy_helper.from_array(np.array(0, dtype=np.int64), "zero_scalar"),
            numpy_helper.from_array(np.array(1, dtype=np.int64), "one"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    return model


@pytest.mark.parametrize(
    "extra",
    [["--input-dim", "s=3"], ["--input-dim", "2<=s<=8", "--per-node-accuracy"]],
)
def test_verify_runs_the_reference_on_the_model_before_the_overrides(
    tmp_path: Path, extra: list[str]
) -> None:
    # With s pinned to 3, ORT would type-check the then branch and reject its
    # Squeeze; the reference runs the model as exported.
    onnx.save(_decode_or_prompt_model(), tmp_path / "model.onnx")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    (data_dir / "input_0.pb").write_bytes(
        numpy_helper.from_array(x, "x").SerializeToString()
    )
    result = cli.run_cli_command(
        [
            "verify",
            "--model-base-dir",
            str(tmp_path),
            "model.onnx",
            "--test-data-dir",
            "data",
            "--test-data-inputs-only",
            *extra,
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.result is not None and result.result.startswith("OK")


def test_verify_imports_with_the_bounds_like_compile() -> None:
    # verify's own import (output names, per-node accuracy) must keep only the
    # branch the bounds decide, as the compiler does.
    args = argparse.Namespace(input_dim=["2<=s<=8"])
    graph = cli._import_with_bounds(_decode_or_prompt_model(), args)
    op_types = {node.op_type for node in graph.nodes}
    assert "Neg" in op_types
    assert not op_types & {"Squeeze", "Where"}
