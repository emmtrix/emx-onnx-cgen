"""Builds the needs from stage 1 (the ONNX model) and the binding.

What a function computes comes from the ONNX model only. The binding
contributes which function and parameter carries which node and tensor; a
wrong binding makes the test tool expect the ONNX result for the wrong
tensor, so it cannot make a wrong kernel pass.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Mapping, Sequence

from ..binding_manifest import (
    BindingManifest,
    FoldedNode,
    FunctionBinding,
    NodeCall,
    ParamBinding,
)
from ..errors import UnitSpecError
from .classes import (
    Boundary,
    ClassInput,
    helper_boundaries,
    op_boundaries,
    split_classes,
)
from .helper_templates import helper_requirement
from .metadata import SPEC_PREFIX
from .needs import TAGS, Need, Section, rst_escape
from .onnx_spec import OnnxNode, OnnxSpec, OnnxTensor
from .ranges import (
    SOUND_DECIMALS,
    ValueRange,
    decimal_places,
    derived_range,
    sound_range,
    union_range,
)
from .sound import FLOAT_TYPES, Bound, has_rule, rule_gap
from .templates import (
    RequirementText,
    TemplateInput,
    TensorArg,
    requirement_template,
)

GENERIC_TAG = "generic-template"
_LOGIT_READERS = frozenset({"Softmax", "LogSoftmax"})
# Ops whose interval rule bounds every output, not only the first.
_MULTI_OUTPUT_RULES = frozenset({"Split"})
_HELPER_PREFIX = "ref_scalar_"
_BUG_HINT = (
    " Hint: this is a bug in emx-onnx-cgen; please report it with the "
    "model, and compile without --spec-out meanwhile"
)


@dataclass(frozen=True)
class _Derivation:
    """The argument bounds of a helper in one call, and how the caller
    computes the arguments."""

    bounds: tuple[Bound, ...]
    reason: str


@dataclass(frozen=True)
class SpecOptions:
    # C name of the model; the ID prefix falls back to it.
    model_name: str
    # ``<file> sha256:<hash>`` of the ONNX file, or None if unknown.
    source_model: str | None = None
    # --spec-id-prefix; before the model metadata key and the model name.
    id_prefix: str | None = None
    # --reference-vectors: the vector file of REQ-<P>-API-002, as given.
    reference_vectors: str | None = None


@dataclass(frozen=True)
class UnitSpecContent:
    project: str
    title: str
    intro: str
    sections: tuple[Section, ...]
    warnings: tuple[str, ...]

    @property
    def needs(self) -> tuple[Need, ...]:
        return tuple(need for section in self.sections for need in section.needs)


class SpecBuilder:
    def __init__(
        self, spec: OnnxSpec, binding: BindingManifest, options: SpecOptions
    ) -> None:
        self._spec = spec
        self._binding = binding
        self._options = options
        self._prefix = id_prefix(
            options.id_prefix, spec.model_metadata, options.model_name
        )
        self._warnings: list[str] = []
        self._spec_ids: dict[tuple[str, str], str] = {}
        self._used_spec_ids: set[str] = set()

    def build(self) -> UnitSpecContent:
        self._check_binding()
        if not self._spec.has_value_metadata and self._spec.graph_inputs:
            self._warnings.append(
                f"IR version {self._spec.ir_version} < 10: graph inputs cannot "
                f"carry {SPEC_PREFIX}* metadata, so the spec has no specified "
                "input ranges. Hint: raise the model's IR version to 10 or "
                "later and add the keys to its graph inputs"
            )
        nodes = self._binding.by_kind("node")
        by_name = {function.name: function for function in nodes}
        ordered = list(dict.fromkeys(self._binding.call_order))
        sections = [
            self._api_section(),
            *(self._node_section(by_name[name]) for name in ordered),
            *(
                self._helper_section(function)
                for function in self._binding.by_kind("helper")
            ),
            self._load_section(),
            self._unload_section(),
        ]
        _check_unique_ids(sections)
        meta = self._spec.model_metadata
        title = meta.get("title") or f"{self._options.model_name} unit specification"
        intro_lines = []
        if self._spec.doc:
            intro_lines.append(rst_escape(self._spec.doc))
        if self._options.source_model:
            intro_lines.append(f"Source model: {self._options.source_model}")
        return UnitSpecContent(
            project=self._options.model_name,
            title=title,
            intro="\n\n".join(intro_lines),
            sections=tuple(sections),
            warnings=tuple(self._warnings),
        )

    # -- consistency ---------------------------------------------------------

    def _check_binding(self) -> None:
        """A binding that does not fit the model is a bug in emx."""
        for function in self._binding.by_kind("node"):
            for call in function.calls:
                if call.origin is None:
                    continue
                node = self._spec.nodes.get(call.origin)
                where = f"function {function.name} (node {call.index}, {call.op_type})"
                if node is None:
                    raise UnitSpecError(
                        f"Unit spec: {where} implements ONNX node {call.origin!r}, "
                        "which the model does not have." + _BUG_HINT
                    )
                if node.op_type != call.op_type:
                    raise UnitSpecError(
                        f"Unit spec: {where} implements ONNX node {call.origin!r}, "
                        f"which is a {node.op_type}." + _BUG_HINT
                    )
                for param in call.params:
                    if param.carries != "tensor":
                        continue
                    names = node.inputs if param.role == "input" else node.outputs
                    assert param.index is not None
                    if param.index >= len(names) or not names[param.index]:
                        raise UnitSpecError(
                            f"Unit spec: {where} binds parameter {param.name} to "
                            f"{param.role} {param.index} of ONNX node "
                            f"{call.origin!r}, which has no such {param.role}."
                            + _BUG_HINT
                        )
                    if param.folded:
                        self._check_folded(where, param, names[param.index])
                    if param.in_place_output is not None and not (
                        param.in_place_output < len(node.outputs)
                        and node.outputs[param.in_place_output]
                    ):
                        raise UnitSpecError(
                            f"Unit spec: {where} writes output "
                            f"{param.in_place_output} of ONNX node {call.origin!r} "
                            f"into parameter {param.name}, but the node has no "
                            "such output." + _BUG_HINT
                        )
                if not any(
                    param.role == "output" or param.in_place_output is not None
                    for param in call.params
                ):
                    raise UnitSpecError(
                        f"Unit spec: {where} has no parameter for an output of "
                        f"ONNX node {call.origin!r}." + _BUG_HINT
                    )

    def _check_folded(self, where: str, param: ParamBinding, target: str) -> None:
        """The folded nodes of ``param`` must chain from a tensor of the model
        to ``target``, the node input it stands for."""
        expected: str | None = None
        for step in param.folded:
            node = self._spec.nodes.get(step.origin)
            if (
                node is None
                or step.input_index >= len(node.inputs)
                or step.output_index >= len(node.outputs)
                or (expected is not None and node.inputs[step.input_index] != expected)
            ):
                raise UnitSpecError(
                    f"Unit spec: {where} reads parameter {param.name} through "
                    f"ONNX node {step.origin!r}, which does not compute "
                    f"{target!r} from the tensor before it." + _BUG_HINT
                )
            expected = node.outputs[step.output_index]
        if expected != target:
            raise UnitSpecError(
                f"Unit spec: {where} reads parameter {param.name} through ONNX "
                f"nodes that compute {expected!r}, not {target!r}." + _BUG_HINT
            )

    # -- model function ------------------------------------------------------

    def _api_section(self) -> Section:
        function = self._binding.function(self._binding.model_function)
        meta = self._spec.model_metadata
        name = function.name
        inputs = [p for p in function.params if p.role == "input"]
        outputs = [p for p in function.params if p.role == "output"]
        calls = ", ".join(dict.fromkeys(self._binding.call_order)) or "none"
        opsets = ", ".join(
            f"{domain or 'ai.onnx'} {version}" for domain, version in self._spec.opsets
        )
        text = [
            f"{name} shall compute the outputs {_names(outputs)} of the ONNX "
            f"graph {rst_escape(self._spec.graph_name)} (opsets {opsets}) from the "
            f"inputs {_names(inputs)}, as the ONNX operator definitions specify. "
            f"It calls the node functions {calls} in this order."
        ]
        if self._binding.file_weights or self._binding.load_allocates:
            text.append(
                f"Precondition: {self._load_name()} returned 1 (true) before the "
                "first call."
            )
        text.append(
            f"Generated code: {name} "
            + (
                "allocates heap memory."
                if function.guarantees.allocates
                else "does not allocate memory."
            )
        )
        if self._spec.doc:
            text.append(rst_escape(self._spec.doc))
        if meta.get("class_labels"):
            text.append(f"Class labels: {rst_escape(meta['class_labels'])}.")
        postconditions = []
        for param in outputs:
            tensor = self._spec.tensor(param.tensor or "")
            if tensor is None:
                continue
            labels = tensor.metadata.class_labels
            if labels and labels != meta.get("class_labels"):
                text.append(
                    f"Class labels of {rst_escape(param.name)}: {rst_escape(labels)}."
                )
            if tensor.metadata.invariant:
                postconditions.append(f"{param.name}: {tensor.metadata.invariant}")
        needs = [
            Need(
                kind="req",
                id=self._req_id("API", 1),
                title="Model inference",
                content="\n\n".join(text),
                fields=self._fields(
                    name,
                    semantics_source="onnx",
                    postcondition="; ".join(postconditions),
                ),
                satisfies=_split(meta.get("satisfies")),
            )
        ]
        tolerance = meta.get("reference_tolerance_abs")
        vectors = self._options.reference_vectors
        if vectors and not tolerance:
            raise UnitSpecError(
                f"--reference-vectors {vectors}: the model has no "
                f"{SPEC_PREFIX}reference_tolerance_abs, so the spec has no "
                f"requirement {self._req_id('API', 2)} for the vectors. Hint: "
                "add the key to the model metadata"
            )
        if tolerance:
            content = (
                f"For all inputs within their constraints, each element of "
                f"{_names(outputs)} shall match the ONNX reference "
                "evaluation of the model within an absolute tolerance of "
                f"{rst_escape(tolerance)}."
            )
            if vectors:
                content += (
                    f" The file {rst_escape(vectors)} lists inputs with their "
                    "expected outputs to test it with."
                )
            needs.append(
                Need(
                    kind="req",
                    id=self._req_id("API", 2),
                    title="Numerical equivalence with the ONNX reference",
                    content=content,
                    fields=self._fields(
                        name, semantics_source="onnx", reference_vectors=vectors
                    ),
                )
            )
        for param in function.params:
            if param.direction == "out":
                continue
            if param.carries == "tensor":
                tensor = self._spec.tensor(param.tensor or "")
                needs.append(
                    self._tensor_spec(
                        "API", function, param, [(param.tensor or "", tensor, None)]
                    )
                )
            else:
                needs.append(self._plain_spec("API", function, param))
        return Section(name, tuple(needs))

    # -- node functions ------------------------------------------------------

    def _node_section(self, function: FunctionBinding) -> Section:
        named = function.calls[0]
        subject = f"NODE{named.index}"
        needs = [self._node_req(function, subject)]
        for position, param in enumerate(function.params):
            if param.direction == "out":
                continue
            if param.carries == "tensor":
                tensors = [
                    self._call_tensor(call, call.params[position])
                    for call in function.calls
                ]
                boundaries = [
                    boundary
                    for call in function.calls
                    for boundary in self._boundaries(call, call.params[position])
                ]
                needs.append(
                    self._tensor_spec(subject, function, param, tensors, boundaries)
                )
            else:
                needs.append(self._plain_spec(subject, function, param))
        return Section(function.name, tuple(needs))

    def _node_req(self, function: FunctionBinding, subject: str) -> Need:
        named = function.calls[0]
        node = self._origin_node(named)
        if node is None:
            return self._lowering_req(function, subject)
        bound = {
            (param.role, param.index): param.name
            for param in named.params
            if param.carries == "tensor"
        }
        bound.update(
            (("output", param.in_place_output), param.name)
            for param in named.params
            if param.in_place_output is not None
        )
        onnx_inputs = [
            bound.get(("input", index), "-") for index in range(len(node.inputs))
        ]
        onnx_outputs = [
            bound.get(("output", index), "-") for index in range(len(node.outputs))
        ]
        text = [
            f"{function.name} shall compute the ONNX operator {node.qualified_op} "
            f"as node {rst_escape(node.path)} of the model does, with the "
            "attributes in onnx_attributes."
        ]
        template = self._template_text(function.name, named, node)
        if template is not None:
            text.extend(template.paragraphs)
        carried = [
            f"{param.name} = {rst_escape(self._call_tensor(named, param)[0])} "
            f"({param.role} {param.index}"
            + (" through folded nodes" if param.folded else "")
            + (
                f"; on return output {param.in_place_output}"
                if param.in_place_output is not None
                else ""
            )
            + (f"; written into {rst_escape(param.part_of)}" if param.part_of else "")
            + (f"; read from {rst_escape(param.read_part)}" if param.read_part else "")
            + ")"
            for param in named.params
            if param.carries == "tensor"
        ]
        if carried:
            text.append("Parameters: " + ", ".join(carried) + ".")
        text.extend(
            self._folded_text(function.name, node, param)
            for param in named.params
            if param.folded or param.read_part
        )
        text.extend(
            self._in_place_text(function.name, node, param)
            for param in named.params
            if param.in_place_output is not None
        )
        text.extend(
            self._part_text(function.name, node, param)
            for param in named.params
            if param.part_of
        )
        if named.inputs_in_place:
            text.append(self._inputs_in_place_text(function.name, node, named))
        unbound = [
            f"input {index} ({rst_escape(name)})"
            for index, name in enumerate(node.inputs)
            if name
            and ("input", index) not in bound
            and index not in named.inputs_in_place
        ]
        if unbound:
            text.append(
                "No parameter for "
                + ", ".join(unbound)
                + ": the generated code uses its constant value."
            )
        others = function.calls[1:]
        if others:
            text.append(self._sharing_text(node, others))
        text.append(_code_text(function))
        return Need(
            kind="req",
            id=self._req_id(subject, 1),
            title=f"{node.op_type} {node.path}",
            content="\n\n".join(text),
            fields=self._fields(
                function.name,
                onnx_node=node.path,
                onnx_op=_op_name(node.domain, node.op_type),
                onnx_attributes=node.attributes_json(),
                onnx_inputs=", ".join(onnx_inputs),
                onnx_outputs=", ".join(onnx_outputs),
                onnx_folded_inputs=_folded_json(named.params),
                semantics_source="onnx",
                precondition=template.precondition if template else None,
                postcondition=template.postcondition if template else None,
            ),
            tags=TAGS if template is not None else (*TAGS, GENERIC_TAG),
        )

    def _folded_text(self, function: str, node: OnnxNode, param: ParamBinding) -> str:
        """How ``function`` gets an input that it computes through folded
        nodes or reads from a part of a larger tensor (the output of a
        Concat or Pad)."""
        assert param.index is not None
        name = rst_escape(node.inputs[param.index])
        if not param.folded:
            return (
                f"Input {param.index} ({name}) is a part of "
                f"{rst_escape(param.tensor or '')}: {param.name} holds it, and "
                f"{function} reads the input from its elements "
                f"{rst_escape(param.read_part or '')} only "
                "(--tensor-views multi-write)."
            )
        source = rst_escape(self._folded_source(param))
        nodes = ", ".join(self._folded_node_text(step) for step in param.folded)
        if len(param.folded) == 1:
            how = f"as the ONNX node {nodes} does"
        else:
            how = f"as the ONNX nodes {nodes} do in this order"
        carries = f"{param.name} carries {source}"
        if param.read_part:
            carries = (
                f"{param.name} holds {rst_escape(param.tensor or '')}, whose "
                f"elements {rst_escape(param.read_part)} hold {source} "
                "(--tensor-views multi-write)"
            )
        return (
            f"Input {param.index} ({name}) is no parameter: {carries}, and "
            f"{function} computes the input from it {how}, with the attributes "
            "and other inputs of the model."
        )

    def _in_place_text(self, function: str, node: OnnxNode, param: ParamBinding) -> str:
        assert param.index is not None and param.in_place_output is not None
        source = rst_escape(node.inputs[param.index])
        output = rst_escape(node.outputs[param.in_place_output])
        return (
            f"{param.name} holds input {param.index} ({source}) on entry, and "
            f"{function} overwrites it with output {param.in_place_output} "
            f"({output}): the output has no parameter of its own "
            "(--tensor-views multi-write)."
        )

    def _part_text(self, function: str, node: OnnxNode, param: ParamBinding) -> str:
        assert param.index is not None and param.part_of is not None
        output = rst_escape(node.outputs[param.index])
        return (
            f"{param.name} holds {rst_escape(param.tensor or '')}, and "
            f"{function} writes output {param.index} ({output}) into "
            f"its elements {rst_escape(param.part_of)} only "
            "(--tensor-views multi-write)."
        )

    def _inputs_in_place_text(
        self, function: str, node: OnnxNode, call: NodeCall
    ) -> str:
        parts = ", ".join(
            f"input {index} ({rst_escape(node.inputs[index])})"
            for index in call.inputs_in_place
        )
        writers = (
            "the function that computes it writes it"
            if len(call.inputs_in_place) == 1
            else "the functions that compute them write them"
        )
        return (
            f"No parameter for {parts}: {writers} into output 0 before the "
            f"call, and {function} writes only the other elements of output 0 "
            "(--tensor-views multi-write)."
        )

    def _folded_node_text(self, step: FoldedNode) -> str:
        node = self._spec.nodes[step.origin]
        return f"{node.op_type} {rst_escape(node.path)}"

    def _folded_source(self, param: ParamBinding) -> str:
        """The ONNX tensor that a parameter read through folded nodes carries."""
        first = param.folded[0]
        return self._spec.nodes[first.origin].inputs[first.input_index]

    def _template_text(
        self, function: str, call: NodeCall, node: OnnxNode
    ) -> RequirementText | None:
        template = requirement_template(node)
        if template is None:
            return None
        return template(
            TemplateInput(
                node=node,
                function=function,
                inputs=tuple(
                    self._tensor_arg(call, "input", index, name)
                    for index, name in enumerate(node.inputs)
                ),
                outputs=tuple(
                    self._tensor_arg(call, "output", index, name)
                    for index, name in enumerate(node.outputs)
                ),
            )
        )

    def _tensor_arg(
        self, call: NodeCall, role: str, index: int, name: str
    ) -> TensorArg:
        """An input or output of a node; the shape from ONNX shape inference,
        else from the dims of the C parameter."""
        param = next(
            (
                param
                for param in call.params
                if param.carries == "tensor"
                and (
                    (param.role == role and param.index == index)
                    or (role == "output" and param.in_place_output == index)
                )
            ),
            None,
        )
        if param is not None and (
            param.folded
            or (role == "input" and param.in_place_output is not None)
            or param.part_of
            or param.read_part
        ):
            # The parameter holds the tensor the input is computed from, it
            # holds the input only on entry, or it holds a whole Concat
            # output of which the input or output is a part: the formulas
            # name the tensor.
            param = None
        tensor = self._spec.tensor(name) if name else None
        shape: tuple[int | str, ...] | None = None
        if tensor is not None and tensor.shape is not None:
            if all(dim is not None for dim in tensor.shape):
                shape = tuple(dim for dim in tensor.shape if dim is not None)
        if shape is None and param is not None and "*" not in param.c_type:
            shape = tuple(int(dim) if dim.isdigit() else dim for dim in param.dims)
        return TensorArg(
            name=name,
            param=param.name if param is not None else None,
            shape=shape,
            elem_type=tensor.elem_type if tensor is not None else None,
            int_values=tensor.int_values if tensor is not None else None,
        )

    def _sharing_text(self, node: OnnxNode, others: Sequence[NodeCall]) -> str:
        lines = []
        for call in others:
            other = self._origin_node(call)
            if other is None:
                lines.append(f"node {call.index} ({call.op_type}, created by emx)")
                continue
            entry = f"{rst_escape(other.path)}"
            if other.attributes != node.attributes:
                entry += f" (attributes {other.attributes_json()})"
            lines.append(entry)
        text = (
            "The same function also computes " + ", ".join(lines) + " "
            "(--share-node-functions)."
        )
        if any("(attributes" in line for line in lines):
            text += " Their attributes differ only where that does not change the code."
        return text

    def _lowering_req(self, function: FunctionBinding, subject: str) -> Need:
        named = function.calls[0]
        carried = [
            f"{param.name} = {rst_escape(param.tensor or '')} ({param.role} {param.index})"
            for param in named.params
            if param.carries == "tensor"
        ]
        text = [
            f"{function.name} computes {named.op_type} for a node that "
            "emx-onnx-cgen created while importing or lowering the model (for "
            "example a Pad of --explicit-padding or a step of an unrolled loop). "
            "The model has no such node, so this requirement comes from the "
            "lowering and is not independent of the generated code."
        ]
        if carried:
            text.append("Parameters: " + ", ".join(carried) + ".")
        text.append(_code_text(function))
        return Need(
            kind="req",
            id=self._req_id(subject, 1),
            title=f"{named.op_type} (no ONNX node)",
            content="\n\n".join(text),
            fields=self._fields(
                function.name,
                onnx_op=named.op_type,
                semantics_source="lowering",
            ),
            tags=(*TAGS, GENERIC_TAG),
        )

    # -- scalar helpers ------------------------------------------------------

    def _helper_section(self, function: FunctionBinding) -> Section:
        subject = "REF_" + _id_part(function.name.removeprefix(_HELPER_PREFIX))
        params = tuple(param.name for param in function.params)
        helper = helper_requirement(function.name, params)
        text = [rst_escape(helper.text)]
        callers = self._binding.callers(function.name)
        if callers:
            text.append("Called by " + ", ".join(callers) + ".")
        needs = [
            Need(
                kind="req",
                id=self._req_id(subject, 1),
                title=f"Scalar helper {function.name}",
                content="\n\n".join(text),
                fields=self._fields(function.name, semantics_source="helper"),
                tags=TAGS if helper.defined else (*TAGS, GENERIC_TAG),
            )
        ]
        derivations, missing = self._helper_derivations(function)
        for position, param in enumerate(function.params):
            value_range = None
            if derivations:
                value_range = union_range(
                    [
                        self._derived_param_range(derivation, inputs, position)
                        for _, derivation, inputs in derivations
                    ]
                )
            if value_range is not None:
                reasons = dict.fromkeys(
                    f"{caller} passes {derivation.reason}"
                    for caller, derivation, _ in derivations
                )
                content = (
                    "Range: derived from what the callers pass ("
                    + "; ".join(rst_escape(reason) for reason in reasons)
                    + ")"
                    + (", the union over all calls." if len(derivations) > 1 else ".")
                )
                value_range, splits = split_classes(
                    value_range, helper_boundaries(function.name, position)
                )
                if splits:
                    content += " " + _classes_text(splits)
            else:
                content = f"No range: {missing}."
            needs.append(
                Need(
                    kind="spec",
                    id=self._spec_id(subject, param.name),
                    title=f"{function.name}: {param.name} value domain",
                    content=content,
                    param=param.name,
                    fields=self._fields(
                        function.name,
                        element=param.name,
                        constraint=value_range.constraint(None)
                        if value_range
                        else None,
                        range_source=value_range.source if value_range else None,
                    ),
                    links=(self._req_id(subject, 1),),
                )
            )
        return Section(function.name, tuple(needs))

    def _helper_derivations(
        self, helper: FunctionBinding
    ) -> tuple[list[tuple[str, _Derivation, Sequence[ValueRange | None]]], str]:
        """Per call of every caller: the argument bounds from what its kernel
        declares it passes (``OpBase.helper_calls``), and the input ranges
        they come from; empty, with the reason, if one call has no
        declaration or an input without a bound."""
        results = []
        count = len(helper.params)
        for caller_name in self._binding.callers(helper.name):
            caller = self._binding.function(caller_name)
            if caller.kind != "node":
                return [], (
                    f"{caller_name} calls it, and the spec derives ranges only "
                    "from node functions"
                )
            declared = [
                item
                for item in caller.helper_arguments
                if item.helper == helper.name and len(item.arguments) == count
            ]
            for call in caller.calls:
                node = self._origin_node(call)
                if node is None:
                    return [], (
                        f"{caller_name} calls it for a node that emx-onnx-cgen "
                        "created, which has no ONNX semantics to derive it from"
                    )
                where = f"{node.op_type} {rst_escape(node.path)}"
                if not declared:
                    return [], f"the spec has no rule for the arguments {where} passes"
                inputs = [self._range(name) for name in node.inputs]
                input_bounds = [self._bound(name) for name in node.inputs]
                for item in declared:
                    bounds = [
                        argument.bound(input_bounds) for argument in item.arguments
                    ]
                    if any(bound is None for bound in bounds):
                        return [], (
                            f"an input of {where} has no range (or its shape is "
                            "unknown)"
                        )
                    if not all(
                        math.isfinite(value)
                        for bound in bounds
                        if bound is not None
                        for value in bound
                    ):
                        return [], (
                            f"{where} passes an infinite value (such as the "
                            "limit of Clip without min or max)"
                        )
                    derivation = _Derivation(
                        tuple(bound for bound in bounds if bound is not None),
                        item.reason.format(op_type=node.op_type),
                    )
                    results.append((caller_name, derivation, inputs))
        if not results:
            return [], "no generated function calls it"
        return results, ""

    def _derived_param_range(
        self,
        derivation: _Derivation,
        inputs: Sequence[ValueRange | None],
        position: int,
    ) -> ValueRange:
        """An argument that is an input value keeps the input's range text."""
        low, high = derivation.bounds[position]
        known = [item for item in inputs if item is not None]
        for item in known:
            if (item.low, item.high) == (low, high):
                # Equal bounds, maybe of another input: not its classes.
                return replace(item, source="derived", classes=())
        decimals = max([SOUND_DECIMALS, *(decimal_places(item.text) for item in known)])
        return derived_range(low, high, decimals)

    # -- load / unload -------------------------------------------------------

    def _load_name(self) -> str:
        return self._binding.by_kind("load")[0].name

    def _load_section(self) -> Section:
        function = self._binding.by_kind("load")[0]
        name = function.name
        weights = self._binding.file_weights
        text = []
        postcondition = None
        if self._binding.load_allocates:
            text.append(
                f"{name} shall allocate the heap buffers of the model (temporaries, "
                "state or weights) and return 0 (false) if an allocation fails; a "
                "repeated call keeps the buffers it has."
            )
        if weights:
            text.append(
                f"{name} shall read the weight arrays {', '.join(weights)} in this "
                "order from the binary file at path, each in row-major order, and "
                "return 1 (true) if it read all of them, 0 (false) if the file "
                "cannot be opened or is too short."
            )
        if not text:
            text.append(
                f"{name} shall return 1 (true) for every path, including NULL, "
                "and have no other effect: all weights are compiled into the "
                "translation unit."
            )
            postcondition = "return value == 1"
        elif not weights:
            text.append(f"{name} does not read path.")
        needs = [
            Need(
                kind="req",
                id=self._req_id("LOAD", 1),
                title="Load the model",
                content="\n\n".join(text),
                fields=self._fields(
                    name, semantics_source="emx", postcondition=postcondition
                ),
            )
        ]
        for param in function.params:
            if param.direction != "out":
                needs.append(self._plain_spec("LOAD", function, param))
        return Section(name, tuple(needs))

    def _unload_section(self) -> Section:
        function = self._binding.by_kind("unload")[0]
        load = self._load_name()
        if self._binding.load_allocates:
            text = (
                f"{function.name} shall free the heap buffers that {load} "
                f"allocated; a later {load} allocates them again."
            )
        else:
            text = f"{function.name} shall have no effect: {load} allocates nothing."
        need = Need(
            kind="req",
            id=self._req_id("UNLOAD", 1),
            title="Unload the model",
            content=text,
            fields=self._fields(function.name, semantics_source="emx"),
        )
        return Section(function.name, (need,))

    # -- interface constraints -----------------------------------------------

    def _tensor_spec(
        self,
        subject: str,
        function: FunctionBinding,
        param: ParamBinding,
        tensors: Sequence[tuple[str, OnnxTensor | None, OnnxNode | None]],
        boundaries: Sequence[Boundary] = (),
    ) -> Need:
        """The value domain of an input parameter; one tensor per caller,
        split into classes where the reading node changes its behavior."""
        name, tensor, reader = tensors[0]
        ranges = [self._range(item[0]) for item in tensors]
        value_range: ValueRange | None = None
        splits: tuple[str, ...] = ()
        if all(item is not None for item in ranges):
            value_range = union_range([item for item in ranges if item is not None])
            value_range, splits = split_classes(value_range, boundaries)
        units = _units(tensor, reader)
        text = [self._tensor_text(function.name, name, tensor)]
        others = sorted({item[0] for item in tensors[1:]} - {name})
        if others:
            text.append(
                "Other calls pass "
                + ", ".join(rst_escape(other) for other in others)
                + "."
            )
        text.append(self._range_text(name, tensor, value_range, bool(others)))
        class_names = None
        if splits:
            text.append(_classes_text(splits))
        elif value_range is not None and len(value_range.classes) > 1:
            class_names = tensor.metadata.class_names if tensor is not None else None
            if class_names:
                text.append(f"Classes: {rst_escape(class_names)}.")
        return Need(
            kind="spec",
            id=self._spec_id(subject, param.name),
            title=f"{function.name}: {param.name} value domain",
            content="\n".join(text),
            param=param.name,
            fields=self._fields(
                function.name,
                element=param.name,
                constraint=value_range.constraint(units) if value_range else None,
                onnx_tensor=name,
                range_source=value_range.source if value_range else None,
                class_names=class_names,
            ),
            links=(self._req_id(subject, 1),),
        )

    def _tensor_text(self, function: str, name: str, tensor: OnnxTensor | None) -> str:
        escaped = rst_escape(name)
        if tensor is None or tensor.kind == "intermediate":
            producer = tensor.producer if tensor is not None else None
            source = f", computed by node {rst_escape(producer)}" if producer else ""
            return f"Intermediate tensor {escaped}{source}."
        if tensor.kind == "initializer":
            return (
                f"Constant initializer {escaped} of the model; in the integrated "
                f"model {function} always receives these values."
            )
        if tensor.kind == "constant":
            producer = rst_escape(tensor.producer or "")
            return (
                f"Constant tensor {escaped}, computed from constants by node "
                f"{producer}; in the integrated model {function} always receives "
                "these values."
            )
        meta = tensor.metadata
        parts = [
            rst_escape(tensor.doc) if tensor.doc else f"Graph {tensor.kind} {escaped}."
        ]
        if meta.layout:
            parts.append(f"Layout: {rst_escape(meta.layout)}.")
        if meta.precondition:
            parts.append(f"Precondition: {rst_escape(meta.precondition)}.")
        if meta.range_rationale:
            parts.append(f"Rationale: {rst_escape(meta.range_rationale)}.")
        return " ".join(parts)

    def _range_text(
        self,
        name: str,
        tensor: OnnxTensor | None,
        value_range: ValueRange | None,
        shared: bool,
    ) -> str:
        if value_range is not None:
            if shared:
                return "Range: the union of the ranges of the tensors of all calls."
            if value_range.source == "specified":
                return "Range: specified by the model owner (ONNX metadata)."
            if value_range.source == "sound":
                return (
                    "Range: bound for all graph inputs within their specified "
                    "ranges, by interval and zonotope propagation through the "
                    "model, rounded outward."
                )
            count = tensor.value_count if tensor is not None else None
            amount = f"the {count} values" if count else "the values"
            return f"Range: min/max of {amount} of {rst_escape(name)}."
        if shared:
            return "No range: not every call passes a tensor with a range."
        if tensor is not None and tensor.kind in ("initializer", "constant"):
            return "No range: the constant has no finite numeric values."
        if tensor is not None and tensor.kind == "input":
            return (
                f"No range: the model specifies none ({SPEC_PREFIX}range of the "
                "graph input)."
            )
        return f"No range: {self._unbounded_reason(tensor)}."

    def _unbounded_reason(self, tensor: OnnxTensor | None) -> str:
        """Why interval propagation does not reach a computed tensor."""
        node = (
            self._spec.nodes.get(tensor.producer)
            if tensor is not None and tensor.producer
            else None
        )
        if node is None:
            return (
                "no ONNX node computes it (emx-onnx-cgen created or renamed "
                "it), so interval propagation does not reach it"
            )
        where = f"{node.op_type} {rst_escape(node.path)}"
        if not has_rule(node.op_type, node.domain):
            return f"interval propagation has no rule for {where}"
        gap = rule_gap(
            node.op_type, node.domain, node.opset, node.attributes, node.inputs
        )
        if gap is not None:
            return f"the interval rule does not cover {where}: {rst_escape(gap)}"
        if tensor is not None and node.outputs and tensor.name != node.outputs[0]:
            if node.op_type not in _MULTI_OUTPUT_RULES:
                return f"interval propagation bounds only the first output of {where}"
        if any(name and self._range(name) is None for name in node.inputs):
            return f"an input of {where} has no range"
        return (
            f"interval propagation through {where} gives no finite bound (e.g. "
            "a divisor interval that contains 0, or an unknown shape)"
        )

    # -- value ranges --------------------------------------------------------

    def _range(self, name: str) -> ValueRange | None:
        """The range of a tensor: specified or exact, else its bound by
        interval and zonotope propagation."""
        tensor = self._spec.tensor(name) if name else None
        if tensor is None:
            return None
        if tensor.value_range is not None:
            return tensor.value_range
        if tensor.kind in ("initializer", "constant") or tensor.sound_range is None:
            return None
        low, high = tensor.sound_range
        return sound_range(
            low,
            high,
            integer=tensor.elem_type not in (None, *FLOAT_TYPES),
        )

    def _boundaries(self, call: NodeCall, param: ParamBinding) -> tuple[Boundary, ...]:
        """Where the node of ``call`` changes its behavior in the input
        ``param`` carries."""
        node = self._origin_node(call)
        if node is None or param.role != "input" or param.index is None:
            return ()
        name = node.inputs[param.index] if param.index < len(node.inputs) else ""
        tensor = self._spec.tensor(name) if name else None
        return op_boundaries(
            ClassInput(
                node=node,
                index=param.index,
                constant=lambda index: self._single_value(node, index),
                elem_type=tensor.elem_type if tensor is not None else None,
            )
        )

    def _single_value(self, node: OnnxNode, index: int) -> Decimal | None:
        """The value of a constant input of ``node`` with one value."""
        name = node.inputs[index] if index < len(node.inputs) else ""
        tensor = self._spec.tensor(name) if name else None
        if tensor is None or tensor.kind not in ("initializer", "constant"):
            return None
        value_range = tensor.value_range
        if value_range is None or value_range.low != value_range.high:
            return None
        return Decimal(value_range.text.strip("[]").split("..")[0])

    def _bound(self, name: str) -> Bound | None:
        value_range = self._range(name)
        return None if value_range is None else (value_range.low, value_range.high)

    def _plain_spec(
        self, subject: str, function: FunctionBinding, param: ParamBinding
    ) -> Need:
        constraint = None
        if param.carries == "dim":
            text, constraint = self._dim_text(param)
        elif function.kind == "load":
            text = (
                "Path of the weight file."
                if self._binding.file_weights
                else "Path of the weight file; unused, the model has no weight file."
            )
        elif param.dims or "*" in param.c_type:
            text = (
                "Array of the generated code that the binding does not match "
                "to an input or output of the node (e.g. a tensor of an "
                "enclosing graph or a sequence element); no constraint."
            )
        else:
            text = (
                "Scalar parameter of the generated code without an ONNX tensor "
                "(e.g. a flag or a count); no constraint."
            )
        return Need(
            kind="spec",
            id=self._spec_id(subject, param.name),
            title=f"{function.name}: {param.name} value domain",
            content=text,
            param=param.name,
            fields=self._fields(
                function.name,
                element=param.name,
                constraint=constraint,
                range_source="specified" if constraint else None,
            ),
            links=(self._req_id(subject, 1),),
        )

    def _dim_text(self, param: ParamBinding) -> tuple[str, str | None]:
        dim = next(
            (item for item in self._binding.dims if item.name == param.dim), None
        )
        text = f"Runtime extent of the dynamic dimension {param.dim}."
        if dim is None or dim.upper_bound is None:
            return (
                text + " No range: give an upper bound with --input-dim NAME<=N.",
                None,
            )
        low = dim.lower_bound if dim.lower_bound is not None else 1
        return (
            text + " Range: the bounds of --input-dim.",
            f"Range: [{low}..{dim.upper_bound}]",
        )

    # -- helpers -------------------------------------------------------------

    def _origin_node(self, call: NodeCall) -> OnnxNode | None:
        return self._spec.nodes.get(call.origin) if call.origin else None

    def _call_tensor(
        self, call: NodeCall, param: ParamBinding
    ) -> tuple[str, OnnxTensor | None, OnnxNode | None]:
        """The ONNX tensor a call passes for ``param``, and the reading node."""
        node = self._origin_node(call)
        if node is not None and param.folded:
            name = self._folded_source(param)
        elif node is not None and param.index is not None:
            names = node.inputs if param.role == "input" else node.outputs
            name = names[param.index]
        else:
            name = param.tensor or ""
        return name, self._spec.tensor(name), node

    def _fields(self, function: str, **values: str | None) -> dict[str, str]:
        fields = {"function": function}
        fields.update({key: value for key, value in values.items() if value})
        # An element without a constraint is a parameter that a test tool
        # cannot fill (`Need.param` keeps it for the header).
        if "constraint" not in fields:
            fields.pop("element", None)
        if self._options.source_model:
            fields["source_model"] = self._options.source_model
        return fields

    def _req_id(self, subject: str, number: int) -> str:
        return f"REQ-{self._prefix}-{subject}-{number:03d}"

    def _spec_id(self, subject: str, param: str) -> str:
        """Unique per (subject, parameter); C names that differ only in
        case map to the same ID part and get a suffix."""
        key = (subject, param)
        spec_id = self._spec_ids.get(key)
        if spec_id is None:
            base = f"IF-{self._prefix}-{subject}-{_id_part(param)}"
            spec_id = base
            suffix = 2
            while spec_id in self._used_spec_ids:
                spec_id = f"{base}_{suffix}"
                suffix += 1
            self._spec_ids[key] = spec_id
            self._used_spec_ids.add(spec_id)
        return spec_id


def _code_text(function: FunctionBinding) -> str:
    """What emx guarantees about the generated function beyond ONNX."""
    guarantees = function.guarantees
    parts = []
    if guarantees.accumulation_types:
        # The types the kernel took from the accumulation strategy for its
        # accumulators; not a claim about every sum it computes.
        parts.append(
            "declares its accumulators as "
            + " and ".join(guarantees.accumulation_types)
            + " (--fp32-accumulation-strategy, --fp16-accumulation-strategy)"
        )
    if guarantees.accumulation_order:
        parts.append("adds up its sums " + guarantees.accumulation_order)
    in_place = [
        param.name for param in function.params if param.in_place_output is not None
    ]
    if guarantees.writes_outputs_once and in_place:
        # The output goes into the parameter of an input (multi-write).
        parts.append(
            "writes every output element once; it reads an element of "
            + " and ".join(in_place)
            + " only before it writes the output element at the same index"
        )
    elif guarantees.writes_outputs_once and any(
        param.part_of for param in function.params
    ):
        parts.append(
            "writes every element of its part of the larger tensor once and "
            "does not read it"
        )
    elif guarantees.writes_outputs_once and any(
        call.inputs_in_place for call in function.calls
    ):
        parts.append(
            "writes every element of its output that no input written in place "
            "covers once and does not read it"
        )
    elif guarantees.writes_outputs_once:
        parts.append("writes every output element once and does not read it")
    elif guarantees.writes_outputs_once is False:
        parts.append("may write an output element more than once and read it back")
    parts.append(
        "allocates heap memory" if guarantees.allocates else "does not allocate memory"
    )
    return f"Generated code: {function.name} " + "; ".join(parts) + "."


def _classes_text(reasons: Sequence[str]) -> str:
    return (
        "Classes: split where the behavior changes: "
        + "; ".join(rst_escape(reason) for reason in reasons)
        + "."
    )


def _check_unique_ids(sections: Sequence[Section]) -> None:
    seen: set[str] = set()
    for section in sections:
        for need in section.needs:
            if need.id in seen:
                raise UnitSpecError(
                    f"Unit spec: need ID {need.id} occurs twice." + _BUG_HINT
                )
            seen.add(need.id)


def _units(tensor: OnnxTensor | None, reader: OnnxNode | None) -> str | None:
    if tensor is not None:
        if tensor.metadata.units:
            return tensor.metadata.units
        if tensor.kind in ("initializer", "constant"):
            return "weight"
        if tensor.kind == "input":
            return None
    if reader is not None and reader.op_type in _LOGIT_READERS:
        return "logit"
    return "activation"


def _op_name(domain: str, op_type: str) -> str:
    return op_type if domain in ("", "ai.onnx") else f"{domain}.{op_type}"


def _folded_json(params: Sequence[ParamBinding]) -> str | None:
    """``{"<input index>": [<node paths>]}`` of the inputs read through
    folded nodes."""
    folded = {
        str(param.index): [step.origin for step in param.folded]
        for param in params
        if param.folded
    }
    return json.dumps(folded, sort_keys=True) if folded else None


def _names(params: Sequence[ParamBinding]) -> str:
    return ", ".join(param.name for param in params) or "none"


def _split(value: str | None) -> tuple[str, ...]:
    return tuple(item.strip() for item in (value or "").split(",") if item.strip())


def id_prefix(
    option: str | None, model_metadata: Mapping[str, str], model_name: str
) -> str:
    """``<P>`` of the need IDs: --spec-id-prefix, else the model metadata
    ``id_prefix``, else the model name."""
    return _id_part(option or model_metadata.get("id_prefix") or model_name)


def _id_part(text: str) -> str:
    return re.sub(r"[^A-Z0-9_]", "_", text.upper())
