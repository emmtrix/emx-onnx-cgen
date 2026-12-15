"""Unit specification (--spec-out): stage 1, binding and the needs files."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen.binding_manifest import BindingManifest, NodeCall
from emx_onnx_cgen import cli
from emx_onnx_cgen.codegen.binding import parse_param, parse_signatures
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.errors import UnitSpecError
from emx_onnx_cgen.node_paths import iter_node_paths
from emx_onnx_cgen.unit_spec import SpecOptions, UnitSpec, build_unit_spec
from emx_onnx_cgen.unit_spec.metadata import ValueMetadata, parse_classes
from emx_onnx_cgen.unit_spec.needs import rst_escape
from emx_onnx_cgen.unit_spec.ranges import exact_range, outward_range

from golden_utils import assert_golden

GOLDEN_DIR = Path(__file__).parent / "golden" / "unit_spec"
SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "emx_onnx_cgen"
SPEC = "com.emmtrix.spec."


def _meta(container, **values: str) -> None:
    for key, value in values.items():
        entry = container.metadata_props.add()
        entry.key = SPEC + key
        entry.value = value


def _array(name: str, shape: tuple[int, ...], seed: int) -> onnx.TensorProto:
    values = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    return numpy_helper.from_array(values, name)


def _model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto] = (),
    *,
    name: str = "g",
    opset: int = 17,
) -> onnx.ModelProto:
    return helper.make_model(
        helper.make_graph(nodes, name, inputs, outputs, list(initializers)),
        opset_imports=[helper.make_operatorsetid("", opset)],
        ir_version=10,
    )


def _mlp_model() -> onnx.ModelProto:
    """Gemm, Relu, a Transpose of a weight, MatMul and Softmax, annotated."""
    x = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 2])
    model = _model(
        [
            helper.make_node(
                "Gemm",
                ["features", "fc1.weight", "fc1.bias"],
                ["h"],
                name="/fc1/Gemm",
                transB=1,
            ),
            helper.make_node("Relu", ["h"], ["r"], name="/relu/Relu"),
            helper.make_node("Transpose", ["fc2.weight"], ["w2t"], name="/fc2/T"),
            helper.make_node("MatMul", ["r", "w2t"], ["logits"], name="/fc2/MatMul"),
            helper.make_node("Softmax", ["logits"], ["probabilities"], name="/softmax"),
        ],
        [x],
        [y],
        [
            _array("fc1.weight", (4, 3), 0),
            _array("fc1.bias", (4,), 1),
            _array("fc2.weight", (2, 4), 2),
        ],
        name="mlp",
    )
    model.doc_string = "Classifies three features into two classes."
    _meta(
        model,
        id_prefix="MLP",
        title="MLP classifier - unit specification",
        class_labels="0=rest, 1=motion",
        reference_tolerance_abs="1e-5",
        satisfies="SYS-1, SYS-2",
    )
    model.graph.input[0].doc_string = "Three z-score normalized features."
    _meta(
        model.graph.input[0],
        range="[-4.0..4.0]",
        classes="[-4.0..-3.1], [-3.0..3.0], [3.1..4.0]",
        class_names="low, typical, high",
        units="z-score",
        precondition="every element finite",
        range_rationale="covers all recorded windows",
    )
    _meta(model.graph.output[0], invariant="each element in [0..1]; sum == 1")
    return model


def _shared_model() -> onnx.ModelProto:
    """Two Relu and two Add nodes; each pair shares one node function."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    model = _model(
        [
            helper.make_node("Add", ["x", "bias_a"], ["a"], name="add_a"),
            helper.make_node("Relu", ["a"], ["ra"], name="relu_a"),
            helper.make_node("Add", ["ra", "bias_b"], ["b"], name="add_b"),
            helper.make_node("Relu", ["b"], ["y"], name="relu_b"),
        ],
        [x],
        [y],
        [_array("bias_a", (2, 3), 3), _array("bias_b", (2, 3), 4)],
        name="shared",
    )
    _meta(model.graph.input[0], range="[-1.0..1.0]")
    return model


def _folded_model() -> onnx.ModelProto:
    """Transpose and Unsqueeze, and an Identity, folded into the Add and the
    Relu that read them (docs/tensor-views.md)."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 2])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 3, 2])
    model = _model(
        [
            helper.make_node("Transpose", ["x"], ["t"], perm=[1, 0], name="tr"),
            helper.make_node("Unsqueeze", ["t", "axes"], ["u"], name="unsq"),
            helper.make_node("Add", ["u", "y"], ["a"], name="add"),
            helper.make_node("Identity", ["a"], ["i"], name="id"),
            helper.make_node("Relu", ["i"], ["z"], name="relu"),
        ],
        [x, y],
        [z],
        [numpy_helper.from_array(np.array([0], dtype=np.int64), "axes")],
        name="folded",
    )
    _meta(model.graph.input[0], range="[-2.0..2.0]")
    _meta(model.graph.input[1], range="[-1.0..1.0]")
    return model


def _dim_model() -> onnx.ModelProto:
    """A batch dimension that stays dynamic (--input-dim N<=4)."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 3])
    return _model(
        [helper.make_node("Mul", ["x", "scale"], ["y"], name="scale")],
        [x],
        [y],
        [numpy_helper.from_array(np.full((3,), 0.5, np.float32), "scale")],
        name="dims",
    )


def _if_model() -> onnx.ModelProto:
    """An If whose branches the import inlines into the main graph."""
    then_graph = helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["t"], name="double")],
        "then",
        [],
        [helper.make_tensor_value_info("t", TensorProto.FLOAT, [3])],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Neg", ["x"], ["e"])],
        "else",
        [],
        [helper.make_tensor_value_info("e", TensorProto.FLOAT, [3])],
    )
    return _model(
        [
            helper.make_node(
                "If",
                ["flag"],
                ["y"],
                name="choose",
                then_branch=then_graph,
                else_branch=else_graph,
            )
        ],
        [
            helper.make_tensor_value_info("flag", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])],
        name="branches",
    )


def _padded_conv_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])
    return _model(
        [helper.make_node("Conv", ["x", "w"], ["y"], name="conv", pads=[1, 1, 1, 1])],
        [x],
        [y],
        [_array("w", (1, 1, 3, 3), 5)],
        name="conv",
    )


def _cnn_model() -> onnx.ModelProto:
    """Conv, pooling and a reduction: requirement templates with windows,
    padding and reduced axes, and the derived ranges of the reduction's
    helpers."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 6, 6])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    _meta(x, range="[-1.0..1.0]")
    return _model(
        [
            helper.make_node(
                "Conv", ["x", "w", "b"], ["c"], name="conv", auto_pad="SAME_UPPER"
            ),
            helper.make_node(
                "AveragePool",
                ["c"],
                ["p"],
                name="pool",
                kernel_shape=[2, 2],
                strides=[2, 2],
            ),
            helper.make_node(
                "ReduceLogSumExp", ["p", "axes"], ["y"], name="lse", keepdims=0
            ),
        ],
        [x],
        [y],
        [
            _array("w", (2, 1, 3, 3), 7),
            _array("b", (2,), 8),
            numpy_helper.from_array(np.array([2, 3], np.int64), "axes"),
        ],
        name="cnn",
        opset=18,
    )


def _unit_spec(
    model: onnx.ModelProto, name: str, **options: object
) -> tuple[str, BindingManifest, UnitSpec]:
    compiler = Compiler(CompilerOptions(model_name=name, **options))
    c_code, _, binding = compiler.compile_with_weight_data_and_binding(model)
    spec = build_unit_spec(
        model, binding, SpecOptions(model_name=name, source_model=f"{name}.onnx")
    )
    return c_code, binding, spec


_CASES = {
    "mlp": (_mlp_model, {}),
    # single-write: with multi-write, the nodes that update their input in
    # place would be variants of their own and share no function.
    "shared": (_shared_model, {"tensor_views": "single-write"}),
    "dims": (_dim_model, {"dim_param_upper_bounds": {"N": 4}}),
    "branches": (_if_model, {}),
    "cnn": (_cnn_model, {}),
    "conv_explicit_padding": (_padded_conv_model, {"explicit_padding": "all"}),
    "folded": (_folded_model, {}),
    "weight_file": (
        _shared_model,
        {"large_weight_threshold": 1, "weight_storage": "malloc"},
    ),
}


def _normalized_json(spec: UnitSpec) -> str:
    document = json.loads(spec.to_json())
    for version in document["versions"].values():
        version["creator"]["version"] = "<version>"
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


@pytest.mark.parametrize("case", sorted(_CASES))
def test_unit_spec_golden(case: str) -> None:
    factory, options = _CASES[case]
    _, _, spec = _unit_spec(factory(), case, **options)
    assert_golden(_normalized_json(spec), GOLDEN_DIR / f"{case}.json")
    assert_golden(spec.to_rst(), GOLDEN_DIR / f"{case}.rst")


@pytest.mark.parametrize("case", sorted(_CASES))
def test_functions_and_elements_exist_in_the_c_code(case: str) -> None:
    factory, options = _CASES[case]
    c_code, binding, spec = _unit_spec(factory(), case, **options)
    signatures = parse_signatures(c_code)
    updated = {
        (function.name, param.name)
        for function in binding.functions
        for param in function.params
        if param.direction == "inout"
    }
    for need in spec.content.needs:
        function = need.fields["function"]
        assert function in signatures, need.id
        if need.kind != "spec":
            continue
        # Test tools read an element without a constraint as a parameter
        # they cannot fill.
        assert ("element" in need.fields) == ("constraint" in need.fields), need.id
        params = {param.name: param for param in signatures[function].params}
        element = params[need.param]
        # Constraints describe test data: only for parameters the function
        # reads, also one it updates in place.
        assert (
            element.is_const
            or not (element.dims or element.is_pointer)
            or (function, element.name) in updated
        ), need.id


def _rst_needs(text: str) -> dict[str, dict[str, str]]:
    needs: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in text.splitlines():
        directive = re.match(r"^\.\. (req|spec):: (.*)$", line)
        if directive:
            current = {"type": directive[1], "title": directive[2]}
            continue
        option = re.match(r"^   :(\w+): (.*)$", line)
        if current is not None and option:
            current[option[1]] = option[2]
            if option[1] == "id":
                needs[option[2]] = current
    return needs


@pytest.mark.parametrize("case", sorted(_CASES))
def test_json_and_rst_hold_the_same_needs(case: str) -> None:
    factory, options = _CASES[case]
    _, _, spec = _unit_spec(factory(), case, **options)
    exported = json.loads(spec.to_json())["versions"]["1.0"]["needs"]
    rst = _rst_needs(spec.to_rst())
    assert sorted(exported) == sorted(rst)
    for need_id, record in exported.items():
        options_of = rst[need_id]
        assert record["type"] == options_of["type"]
        assert record["title"] == options_of["title"]
        for key, value in record.items():
            if key in ("id", "type", "type_name", "title", "content", "status"):
                continue
            if isinstance(value, list):
                value = ", ".join(value) or None
            assert options_of.get(key) == value, (need_id, key)


def test_spec_is_deterministic() -> None:
    first = _unit_spec(_mlp_model(), "mlp")[2]
    second = _unit_spec(_mlp_model(), "mlp")[2]
    assert first.to_json() == second.to_json()
    assert first.to_rst() == second.to_rst()


def test_unit_spec_does_not_import_the_lowering() -> None:
    """The semantics must not come from the code the spec checks."""
    forbidden = ("lowering", "ir", "codegen")
    for path in sorted((SRC_DIR / "unit_spec").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                parts = module.split(".")
                if node.level >= 2 or module.startswith("emx_onnx_cgen"):
                    top = parts[1] if module.startswith("emx_onnx_cgen") else parts[0]
                    assert top not in forbidden, f"{path.name} imports {module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    assert not (
                        parts[0] == "emx_onnx_cgen"
                        and parts[1:2]
                        and parts[1] in forbidden
                    ), f"{path.name} imports {alias.name}"


def test_binding_names_onnx_origins() -> None:
    _, binding, _ = _unit_spec(_if_model(), "branches")
    origins = {
        call.origin for function in binding.by_kind("node") for call in function.calls
    }
    assert "choose/then_branch/double" in origins
    assert "choose/else_branch/Neg#0" in origins


def test_explicit_padding_drops_the_conv_origin() -> None:
    _, binding, spec = _unit_spec(_padded_conv_model(), "conv", explicit_padding="all")
    calls = [call for function in binding.by_kind("node") for call in function.calls]
    assert {call.op_type: call.origin for call in calls} == {"Pad": None, "Conv": None}
    sources = {
        need.fields.get("semantics_source")
        for need in spec.content.needs
        if need.id.startswith("REQ-CONV-NODE")
    }
    assert sources == {"lowering"}


def test_shared_function_lists_all_callers() -> None:
    # single-write: with multi-write, the Add and Relu that update their
    # input in place are a variant of their own.
    _, binding, spec = _unit_spec(
        _shared_model(), "shared", tensor_views="single-write"
    )
    shared = [
        function for function in binding.by_kind("node") if len(function.calls) > 1
    ]
    assert {function.calls[0].op_type for function in shared} == {"Add", "Relu"}
    add_bias = next(
        need
        for need in spec.content.needs
        if need.kind == "spec" and need.fields.get("onnx_tensor") == "bias_a"
    )
    # Union over the biases of both calls.
    assert add_bias.fields["range_source"] == "initializer"
    assert "bias_b" in add_bias.content


def test_mismatching_binding_is_an_error() -> None:
    _, binding, _ = _unit_spec(_mlp_model(), "mlp")
    functions = list(binding.functions)
    for index, function in enumerate(functions):
        if function.kind == "node" and function.calls[0].op_type == "Relu":
            call = function.calls[0]
            wrong = NodeCall(
                index=call.index,
                op_type=call.op_type,
                name=call.name,
                origin="/softmax",
                params=call.params,
            )
            functions[index] = type(function)(
                kind=function.kind,
                name=function.name,
                return_type=function.return_type,
                params=function.params,
                calls=(wrong,),
            )
    tampered = BindingManifest(
        model_function=binding.model_function,
        functions=tuple(functions),
        call_order=binding.call_order,
    )
    with pytest.raises(UnitSpecError, match="which is a Softmax"):
        build_unit_spec(_mlp_model(), tampered, SpecOptions(model_name="mlp"))


def _node_req(spec: UnitSpec, onnx_node: str):
    return next(
        need
        for need in spec.content.needs
        if need.kind == "req" and need.fields.get("onnx_node") == onnx_node
    )


def test_folded_consumer_keeps_its_onnx_node() -> None:
    _, binding, spec = _unit_spec(_folded_model(), "folded")
    calls = {
        call.origin: call
        for function in binding.by_kind("node")
        for call in function.calls
    }
    assert set(calls) == {"add", "relu"}
    (viewed,) = [param for param in calls["add"].params if param.folded]
    assert (viewed.role, viewed.index, viewed.tensor) == ("input", 0, "x")
    assert [step.origin for step in viewed.folded] == ["tr", "unsq"]
    add = _node_req(spec, "add")
    assert add.fields["semantics_source"] == "onnx"
    assert add.fields["onnx_folded_inputs"] == '{"0": ["tr", "unsq"]}'
    # The formula names the ONNX input, not the parameter that holds x.
    assert '"u"[i0, i1, i2] + input1[i0, i1, i2]' in add.content
    assert "Transpose tr, Unsqueeze unsq" in add.content
    domain = next(
        need
        for need in spec.content.needs
        if need.kind == "spec" and need.id.endswith("-NODE0-INPUT0")
    )
    assert domain.fields["onnx_tensor"] == "x"
    assert domain.fields["constraint"].startswith("Range: [-2.0..2.0]")


def test_identity_folded_consumer_binds_its_input() -> None:
    _, _, spec = _unit_spec(_folded_model(), "folded")
    relu = _node_req(spec, "relu")
    assert relu.fields["onnx_inputs"] == "input0"
    assert relu.fields["onnx_folded_inputs"] == '{"0": ["id"]}'
    assert "No parameter for" not in relu.content


def test_folded_nodes_that_do_not_reach_the_input_are_an_error() -> None:
    _, binding, _ = _unit_spec(_folded_model(), "folded")
    functions = []
    for function in binding.functions:
        calls = tuple(
            dataclasses.replace(
                call,
                params=tuple(
                    dataclasses.replace(param, folded=param.folded[:1])
                    for param in call.params
                ),
            )
            for call in function.calls
        )
        functions.append(dataclasses.replace(function, calls=calls))
    tampered = dataclasses.replace(binding, functions=tuple(functions))
    with pytest.raises(UnitSpecError, match="that compute 't', not 'u'"):
        build_unit_spec(_folded_model(), tampered, SpecOptions(model_name="folded"))


def test_spec_id_prefix_option_wins() -> None:
    _, binding, _ = _unit_spec(_mlp_model(), "mlp")
    spec = build_unit_spec(
        _mlp_model(), binding, SpecOptions(model_name="mlp", id_prefix="mc-1")
    )
    assert spec.content.needs[0].id == "REQ-MC_1-API-001"


def test_ir_below_10_warns_about_missing_input_ranges() -> None:
    model = _shared_model()
    model.ir_version = 9
    del model.graph.input[0].metadata_props[:]
    _, binding, _ = _unit_spec(model, "shared")
    spec = build_unit_spec(model, binding, SpecOptions(model_name="shared"))
    assert any("IR version 9" in warning for warning in spec.warnings)


@pytest.mark.parametrize(
    ("props", "message"),
    [
        ({"range": "-1..1"}, "is no interval"),
        ({"range": "[2.0..1.0]"}, "is empty"),
        (
            {"range": "[-1.0..1.0]", "classes": "[-2.0..0.0], [0.1..1.0]"},
            "leave the range",
        ),
        (
            {"range": "[-1.0..1.0]", "classes": "[0.0..1.0], [-1.0..0.0]"},
            "ordered and disjoint",
        ),
        ({"classes": "[0.0..1.0]"}, "needs"),
    ],
)
def test_malformed_value_metadata(props: dict[str, str], message: str) -> None:
    with pytest.raises(UnitSpecError, match=message):
        ValueMetadata.from_props(props, "graph input 'x'")


def test_unknown_spec_key_is_an_error() -> None:
    model = _shared_model()
    _meta(model.graph.input[0], rnage="[-1.0..1.0]")
    _, binding, _ = _unit_spec(_shared_model(), "shared")
    with pytest.raises(UnitSpecError, match="Unknown spec metadata key"):
        build_unit_spec(model, binding, SpecOptions(model_name="shared"))


def test_classes_parse() -> None:
    classes = parse_classes("[-1.0..-0.1], [0.0..1.0]", None, owner="x")
    assert [(item.low, item.high) for item in classes] == [(-1.0, -0.1), (0.0, 1.0)]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([-0.774, 0.771], np.float32), "[-0.78..0.78]"),
        # Fewer than 10 steps at two decimals: more decimals.
        (np.array([0.0012, 0.0041], np.float32), "[0.0012..0.0041]"),
        (np.array([0.001, 0.004]), "[0.0010..0.0040]"),
        (np.array([0.0, 0.4], np.float32), "[0.00..0.40]"),
        (np.array([-128, 127], np.int8), "[-128..127]"),
        (np.array([True, False]), "[0..1]"),
        (np.array([0.0078125, 0.0078125], np.float32), "[0.0078125..0.0078125]"),
        (np.array([-0.001, 0.5], np.float32), "[-0.01..0.50]"),
    ],
)
def test_exact_range_rounds_outward(values: np.ndarray, expected: str) -> None:
    value_range = exact_range(values, source="initializer")
    assert value_range is not None and value_range.text == expected


def test_outward_range_keeps_zero_unsigned() -> None:
    assert outward_range(-0.0, 1.0, 1, "derived").text == "[0.0..1.0]"


def test_rst_escape() -> None:
    assert rst_escape("a|b *c* `d` ref_ x_y") == "a\\|b \\*c\\* \\`d\\` ref\\_ x_y"


def test_node_paths_of_unnamed_and_duplicate_nodes() -> None:
    nodes = [
        helper.make_node("Relu", ["a"], ["b"]),
        helper.make_node("Relu", ["b"], ["c"], name="dup"),
        helper.make_node("Relu", ["c"], ["d"], name="dup"),
        helper.make_node("Relu", ["d"], ["e"], name="unique"),
    ]
    assert [path for path, _ in iter_node_paths(nodes)] == [
        "Relu#0",
        "dup#1",
        "dup#2",
        "unique",
    ]


def test_node_paths_of_local_functions_per_call_site() -> None:
    body = [helper.make_node("Relu", ["a"], ["b"], name="inner")]
    function = helper.make_function(
        "local", "MyRelu", ["a"], ["b"], body, [helper.make_operatorsetid("", 17)]
    )
    calls = [
        helper.make_node("MyRelu", ["x"], ["y"], domain="local", name="first"),
        helper.make_node("MyRelu", ["y"], ["z"], domain="local", name="second"),
    ]
    assert [path for path, _ in iter_node_paths(calls, [function])] == [
        "first",
        "first/inner",
        "second",
        "second/inner",
    ]


@pytest.mark.parametrize(
    ("text", "name", "c_type", "dims"),
    [
        ("const float input0[restrict 2][3]", "input0", "const float", ("2", "3")),
        ("idx_t N", "N", "idx_t", ()),
        ("idx_t *out__count", "out__count", "idx_t *", ()),
        ("const char *path", "path", "const char *", ()),
        ("float (*rows)[4]", "rows", "float (*)", ("4",)),
    ],
)
def test_parse_param(text: str, name: str, c_type: str, dims: tuple[str, ...]) -> None:
    param = parse_param(text)
    assert (param.name, param.c_type, param.dims) == (name, c_type, dims)


def test_header_checksum_does_not_see_the_node_paths() -> None:
    model = _shared_model()
    plain = Compiler(CompilerOptions(model_name="shared")).compile(model)
    with_binding = _unit_spec(model, "shared")[0]
    assert plain == with_binding


def test_cli_writes_spec_files(tmp_path: Path) -> None:
    model_path = tmp_path / "mlp.onnx"
    onnx.save_model(_mlp_model(), model_path)
    base = tmp_path / "spec" / "mlp_unit"
    exit_code = cli.main(
        [
            "compile",
            str(model_path),
            str(tmp_path / "mlp.c"),
            "--spec-out",
            str(base),
        ]
    )
    assert exit_code == 0
    needs = json.loads((tmp_path / "spec" / "mlp_unit.json").read_text("utf-8"))
    assert "REQ-MLP-API-001" in needs["versions"]["1.0"]["needs"]
    assert (tmp_path / "spec" / "mlp_unit.rst").is_file()


def test_reference_vectors_name_the_file_on_the_equivalence_requirement() -> None:
    _, binding, _ = _unit_spec(_mlp_model(), "mlp")
    spec = build_unit_spec(
        _mlp_model(),
        binding,
        SpecOptions(model_name="mlp", reference_vectors="vectors/mlp_vectors.json"),
    )
    needs = json.loads(spec.to_json())["versions"]["1.0"]
    assert "reference_vectors" in needs["needs_schema"]["properties"]
    equivalence = needs["needs"]["REQ-MLP-API-002"]
    assert equivalence["reference_vectors"] == "vectors/mlp_vectors.json"
    assert "vectors/mlp_vectors.json" in equivalence["content"]
    assert needs["needs"]["REQ-MLP-API-001"]["reference_vectors"] is None
    assert ":reference_vectors: vectors/mlp_vectors.json" in spec.to_rst()


def test_reference_vectors_need_a_tolerance() -> None:
    model = _shared_model()
    _, binding, _ = _unit_spec(model, "shared", tensor_views="single-write")
    with pytest.raises(UnitSpecError, match="reference_tolerance_abs"):
        build_unit_spec(
            model,
            binding,
            SpecOptions(model_name="shared", reference_vectors="v.json"),
        )


def test_cli_reference_vectors_require_spec_out(tmp_path: Path) -> None:
    model_path = tmp_path / "mlp.onnx"
    onnx.save_model(_mlp_model(), model_path)
    with pytest.raises(SystemExit):
        cli.main(
            [
                "compile",
                str(model_path),
                str(tmp_path / "mlp.c"),
                "--reference-vectors",
                "v.json",
            ]
        )


def test_cli_writes_reference_vectors_into_the_spec(tmp_path: Path) -> None:
    model_path = tmp_path / "mlp.onnx"
    onnx.save_model(_mlp_model(), model_path)
    base = tmp_path / "mlp_unit"
    exit_code = cli.main(
        [
            "compile",
            str(model_path),
            str(tmp_path / "mlp.c"),
            "--spec-out",
            str(base),
            "--reference-vectors",
            "mlp_vectors.json",
        ]
    )
    assert exit_code == 0
    needs = json.loads((tmp_path / "mlp_unit.json").read_text("utf-8"))
    equivalence = needs["versions"]["1.0"]["needs"]["REQ-MLP-API-002"]
    assert equivalence["reference_vectors"] == "mlp_vectors.json"


def test_source_model_names_the_external_data_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The import reads external data relative to the working directory.
    monkeypatch.chdir(tmp_path)
    onnx.save_model(
        _mlp_model(),
        "mlp.onnx",
        save_as_external_data=True,
        location="mlp.weights",
        size_threshold=0,
    )
    exit_code = cli.main(
        ["compile", "mlp.onnx", "mlp.c", "--emit-data-file", "--spec-out", "spec"]
    )
    assert exit_code == 0
    model_hash = hashlib.sha256(Path("mlp.onnx").read_bytes()).hexdigest()
    data_hash = hashlib.sha256(Path("mlp.weights").read_bytes()).hexdigest()
    rst = Path("spec.rst").read_text("utf-8")
    assert (
        f"Source model: mlp.onnx sha256:{model_hash}, mlp.weights sha256:{data_hash}"
        in rst
    )


def test_parameter_names_that_differ_in_case_get_unique_ids() -> None:
    model = _model(
        [helper.make_node("Add", ["x", "X"], ["y"], name="add")],
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("X", TensorProto.FLOAT, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    _, _, spec = _unit_spec(model, "case")
    ids = [need.id for need in spec.content.needs]
    assert len(ids) == len(set(ids))
    api_specs = [
        need for need in spec.content.needs if need.id.startswith("IF-CASE-API-")
    ]
    assert {need.param for need in api_specs} >= {"x", "X"}


def test_a_constant_node_the_reference_cannot_run_keeps_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from emx_onnx_cgen.unit_spec import onnx_spec

    model = _model(
        [
            helper.make_node("Neg", ["a"], ["neg_a"], name="neg"),
            helper.make_node("Abs", ["neg_a"], ["abs_a"], name="abs"),
            helper.make_node("Transpose", ["b"], ["b_t"], name="transpose"),
            helper.make_node("Add", ["neg_a", "b_t"], ["s"], name="add"),
            helper.make_node("Add", ["x", "s"], ["y"], name="add_x"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        [_array("a", (2, 2), 1), _array("b", (2, 2), 2)],
    )
    evaluate = onnx_spec._evaluate_node

    def failing_neg(model, node, values):
        if node.op_type == "Neg":
            raise RuntimeError("not implemented")
        return evaluate(model, node, values)

    monkeypatch.setattr(onnx_spec, "_evaluate_node", failing_neg)
    values = onnx_spec._constant_values(model, set())
    assert "b_t" in values
    assert not {"neg_a", "abs_a", "s"} & set(values)


def test_verify_rejects_spec_with_node_outputs(tmp_path: Path) -> None:
    model_path = tmp_path / "mlp.onnx"
    onnx.save_model(_mlp_model(), model_path)
    result = cli.run_cli_command(
        [
            "verify",
            str(model_path),
            "--per-node-accuracy",
            "--spec-out",
            str(tmp_path / "mlp_unit"),
        ]
    )
    assert result.exit_code != 0
    assert "--per-node-accuracy" in (result.result or "")
    assert not (tmp_path / "mlp_unit.json").exists()
