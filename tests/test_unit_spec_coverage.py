"""What the rules of the unit specification cover (``unit_spec/coverage.py``)."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen.unit_spec import classes, coverage, sound, templates, zonotope
from emx_onnx_cgen.unit_spec.attributes import attribute_json
from emx_onnx_cgen.unit_spec.coverage import (
    REVIEWED_VERSIONS,
    RUNTIME_SCHEMAS,
    RuntimeSchema,
    uncovered,
)
from emx_onnx_cgen.unit_spec.onnx_spec import OnnxNode
from emx_onnx_cgen.unit_spec.sound import sound_bounds

from test_unit_spec import _meta, _model, _unit_spec

_REGISTRIES = {
    "sound.py": sound._RULES,
    "zonotope.py": zonotope._RULES,
    "op_templates.py": templates._TEMPLATES,
    "classes.py": classes._OP_RULES,
}


def _default_domain_ops() -> dict[str, list[str]]:
    """Per op of onnx with a rule: the modules of its rules."""
    ops: dict[str, list[str]] = defaultdict(list)
    for module, registry in _REGISTRIES.items():
        for domain, op_type in registry.keys():
            if (domain, op_type) not in RUNTIME_SCHEMAS:
                assert not domain, f"{domain}.{op_type} needs RUNTIME_SCHEMAS"
                ops[op_type].append(module)
    return ops


def _attributes_of_all_versions(op_type: str) -> set[str]:
    names: set[str] = set()
    for version in range(1, onnx.defs.get_schema(op_type).since_version + 1):
        schema = coverage.schema_of(op_type, "", version)
        if schema is not None:
            names |= set(schema.attributes)
    return names


def test_every_op_with_a_rule_has_a_reviewed_version() -> None:
    assert set(_default_domain_ops()) == set(REVIEWED_VERSIONS)


@pytest.mark.parametrize("op_type", sorted(REVIEWED_VERSIONS))
def test_rules_follow_the_installed_onnx(op_type: str) -> None:
    """A newer schema version may add attributes or inputs, or change the
    semantics: review the rules of the op, then raise its version in
    ``REVIEWED_VERSIONS``."""
    latest = onnx.defs.get_schema(op_type)
    reviewed = coverage.schema_of(op_type, "", REVIEWED_VERSIONS[op_type])
    assert reviewed is not None
    if latest.since_version == reviewed.since_version:
        return
    modules = ", ".join(_default_domain_ops()[op_type])
    new_attributes = sorted(set(latest.attributes) - set(reviewed.attributes))
    pytest.fail(
        f"onnx defines {op_type}-{latest.since_version}, the rules in {modules} "
        f"follow {op_type}-{reviewed.since_version}; new attributes: "
        f"{new_attributes}, inputs: {len(reviewed.inputs)} -> {len(latest.inputs)}"
    )


def test_declared_attributes_exist() -> None:
    """A misspelled attribute would leave the real one undeclared."""
    for module, registry in _REGISTRIES.items():
        by_rule: dict[int, tuple[list[str], frozenset[str]]] = {}
        for domain, op_type in registry.keys():
            registration = registry.registration(domain, op_type)
            assert registration is not None
            if registration.attributes is None:
                continue
            runtime = RUNTIME_SCHEMAS.get((domain, op_type))
            if runtime is not None:
                unknown = registration.attributes - set(runtime.attributes)
                assert not unknown, (module, domain, op_type, unknown)
                continue
            ops, _ = by_rule.setdefault(
                id(registration.rule), ([], registration.attributes)
            )
            ops.append(op_type)
        for ops, attributes in by_rule.values():
            known = set().union(*(_attributes_of_all_versions(op) for op in ops))
            assert attributes <= known, (module, ops, attributes - known)


def _runtime_schemas() -> dict:
    ort = pytest.importorskip("onnxruntime")
    from onnxruntime.capi import onnxruntime_pybind11_state as state

    if ort.__version__ != "1.27.0":
        pytest.skip(f"RUNTIME_SCHEMAS follow onnxruntime 1.27.0, not {ort.__version__}")
    latest: dict = {}
    for schema in state.get_all_operator_schema():
        key = (schema.domain, schema.name)
        if key not in latest or schema.since_version > latest[key].since_version:
            latest[key] = schema
    return latest


def _runtime_defaults(schema) -> dict[str, object]:
    defaults: dict[str, object] = {}
    for name, attribute in schema.attributes.items():
        if attribute._default_value:
            proto = onnx.AttributeProto()
            proto.ParseFromString(attribute._default_value)
            defaults[name] = attribute_json(proto)
    return defaults


@pytest.mark.parametrize("key", sorted(RUNTIME_SCHEMAS), ids="/".join)
def test_rules_follow_the_installed_onnxruntime(key: tuple[str, str]) -> None:
    """ONNX Runtime adds inputs and attributes to its ops without a new
    version: review the rules of the op, then update ``RUNTIME_SCHEMAS``."""
    schema = _runtime_schemas().get(key)
    assert schema is not None, f"onnxruntime has no op {key}"
    assert coverage.schema_of(key[1], key[0], None) is None
    reviewed = RUNTIME_SCHEMAS[key]
    assert schema.since_version == reviewed.since_version
    assert len(schema.inputs) == reviewed.inputs
    variadic = str(schema.inputs[-1].option).endswith("Variadic")
    assert variadic == reviewed.variadic
    assert set(schema.attributes) == set(reviewed.attributes)
    for name, default in _runtime_defaults(schema).items():
        assert reviewed.attributes[name] == default, name


def test_every_registration_declares_its_attributes() -> None:
    with pytest.raises(TypeError):
        sound._rule("Tan")  # type: ignore[call-arg]


# -- nodes outside of a rule ---------------------------------------------------


def test_an_attribute_at_its_default_is_covered() -> None:
    assert uncovered("Gemm", "", 13, {"alpha": 1.0}, frozenset()) is None
    assert uncovered("Gemm", "", 13, {"alpha": 2.0}, frozenset()) == (
        "the rule does not handle the attribute alpha = 2.0"
    )
    assert uncovered("Gemm", "", 13, {"alpha": 2.0}, frozenset({"alpha"})) is None
    assert uncovered("Gemm", "", 13, {"alpha": 2.0}, None) is None


def test_legacy_hints_are_ignored() -> None:
    assert uncovered("Relu", "", 1, {"consumed_inputs": [0]}, frozenset()) is None


def test_a_newer_version_than_reviewed_is_not_covered(monkeypatch) -> None:
    monkeypatch.setitem(REVIEWED_VERSIONS, "Relu", 6)
    assert uncovered("Relu", "", 14, {}, None) == (
        "the node is Relu-14, the rule follows Relu-6"
    )
    assert uncovered("Relu", "", 12, {}, None) is None


def test_runtime_ops_are_covered_by_their_reviewed_schema() -> None:
    schema = RuntimeSchema(2, {"alpha": 0.5, "mode": None})
    key = ("com.example", "Op")
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(RUNTIME_SCHEMAS, key, schema)
        assert uncovered("Op", "com.example", 1, {"alpha": 0.5}, frozenset()) is None
        assert uncovered("Op", "com.example", 1, {"alpha": 0.25}, frozenset()) == (
            "the rule does not handle the attribute alpha = 0.25"
        )
        # An attribute without a default is covered only if it is handled.
        assert uncovered("Op", "com.example", 1, {"mode": 1}, frozenset()) == (
            "the rule does not handle the attribute mode = 1"
        )
        assert (
            uncovered("Op", "com.example", 1, {"mode": 1}, frozenset({"mode"})) is None
        )
        assert uncovered("Op", "com.example", 1, {}, None, ("a", "", "")) is None
        assert uncovered("Op", "com.example", 1, {}, None, ("a", "", "c")) == (
            "the rule follows 2 inputs of Op, the node has input 2"
        )
    assert uncovered("Op", "com.example", 1, {}, None) == (
        "no schema of com.example.Op was reviewed for the rule"
    )


def _batch_normalization(**attributes) -> onnx.ModelProto:
    parameters = [
        numpy_helper.from_array(np.array(value, np.float32), name)
        for name, value in (("s", [2.0]), ("b", [1.0]), ("m", [0.5]), ("v", [4.0]))
    ]
    return _model(
        [
            helper.make_node(
                "BatchNormalization",
                ["x", "s", "b", "m", "v"],
                ["t"],
                name="bn",
                **attributes,
            ),
            helper.make_node("Relu", ["t"], ["y"], name="relu"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1, 3])],
        parameters,
        opset=15,
    )


def _bounds(model: onnx.ModelProto) -> dict:
    constants = {
        init.name: numpy_helper.to_array(init) for init in model.graph.initializer
    }
    shapes = {"x": (2, 1, 3), "t": (2, 1, 3), "y": (2, 1, 3)} | {
        name: value.shape for name, value in constants.items()
    }
    types = dict.fromkeys(shapes, "float")
    return sound_bounds(model.graph, {"x": (-1.0, 1.0)}, constants, shapes, types, 15)


def test_training_mode_gets_no_bound() -> None:
    """In training BatchNormalization normalizes with the batch statistics,
    which the inference rules do not cover (the compiler also rejects it
    with only one output)."""
    assert "t" in _bounds(_batch_normalization())
    assert "t" in _bounds(_batch_normalization(training_mode=0))
    assert "t" not in _bounds(_batch_normalization(training_mode=1))


def test_spec_names_why_a_rule_does_not_cover_a_node(monkeypatch) -> None:
    monkeypatch.setitem(REVIEWED_VERSIONS, "Relu", 6)
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["r"], name="relu"),
            helper.make_node("Exp", ["r"], ["y"], name="exp"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    _meta(model.graph.input[0], range="[-1.0..1.0]")
    _, _, spec = _unit_spec(model, "relu")
    needs = json.loads(spec.to_json())["versions"]["1.0"]["needs"]
    exp_input = needs["IF-RELU-NODE1-INPUT0"]
    assert exp_input["constraint"] is None
    assert (
        "the interval rule does not cover Relu relu: the node is Relu-14, the "
        "rule follows Relu-6"
    ) in exp_input["content"]


def _node(op_type: str, opset: int, **attributes) -> OnnxNode:
    return OnnxNode(
        path="n",
        name="n",
        op_type=op_type,
        domain="",
        opset=opset,
        attributes=attributes,
        inputs=("a", "b"),
        outputs=("y",),
    )


def test_template_and_class_rule_need_coverage() -> None:
    assert templates.requirement_template(_node("Add", 14)) is not None
    # Add-6 with broadcast = 1, axis = 0 aligns b at axis 0, not as numpy.
    assert templates.requirement_template(_node("Add", 6, broadcast=1)) is None
    data = classes.ClassInput(
        node=_node("LeakyRelu", 16, alpha=0.1), index=0, constant=lambda _: None
    )
    assert classes.op_boundaries(data)
