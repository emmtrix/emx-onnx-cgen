"""Stage 1 of the unit specification: what the ONNX model says.

Built from the ``ModelProto`` alone, before and independent of the lowering:
the nodes with their attributes (schema defaults filled in), the tensors
with type and shape from ONNX shape inference, the values of constant
tensors from the ONNX reference implementation, and the spec metadata.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import Literal, Mapping

import numpy as np
import onnx
from onnx import helper, numpy_helper

from ..node_paths import iter_node_paths
from .attributes import attribute_json, elem_type_name
from .metadata import MODEL_KEYS, VALUE_KEYS, ValueMetadata, spec_props
from .ranges import ValueRange, exact_range, specified_range
from .sound import Bound, sound_bounds

_LOGGER = logging.getLogger(__name__)
# Integer constants up to this size keep their values (``OnnxTensor.int_values``).
_MAX_INT_VALUES = 64

TensorKind = Literal["input", "output", "initializer", "constant", "intermediate"]

# Ops whose output differs between runs: never constant.
_NONDETERMINISTIC_OPS = frozenset(
    {
        "Bernoulli",
        "Multinomial",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
    }
)
_SUBGRAPH_ATTRS = (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)


@dataclass(frozen=True)
class OnnxNode:
    path: str
    name: str
    op_type: str
    domain: str
    opset: int | None
    # Every attribute ONNX defines for the node, the schema defaults filled
    # in, as JSON-compatible values.
    attributes: Mapping[str, object]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]

    @property
    def qualified_op(self) -> str:
        domain = self.domain or "ai.onnx"
        name = self.op_type if domain == "ai.onnx" else f"{domain}.{self.op_type}"
        return name if self.opset is None else f"{name}-{self.opset}"

    def attributes_json(self) -> str:
        return json.dumps(self.attributes, sort_keys=True)


@dataclass(frozen=True)
class OnnxTensor:
    name: str
    kind: TensorKind
    elem_type: str | None
    shape: tuple[int | str | None, ...] | None
    doc: str
    metadata: ValueMetadata
    # Exact min/max of a constant, or the specified range of a graph input.
    value_range: ValueRange | None
    value_count: int | None = None
    # The node that computes a constant or intermediate tensor.
    producer: str | None = None
    # Bound of every value for graph inputs within their specified ranges,
    # by interval arithmetic (``sound``); None where an op on the way has no
    # rule or an input has no specified range.
    sound_range: Bound | None = None
    # The values of a small integer constant (e.g. the axes of a reduction),
    # for the requirement templates.
    int_values: tuple[int, ...] | None = None


@dataclass(frozen=True)
class OnnxSpec:
    graph_name: str
    doc: str
    ir_version: int
    opsets: tuple[tuple[str, int], ...]
    model_metadata: Mapping[str, str]
    nodes: Mapping[str, OnnxNode]
    tensors: Mapping[str, OnnxTensor]
    graph_inputs: tuple[str, ...]
    graph_outputs: tuple[str, ...]

    def tensor(self, name: str) -> OnnxTensor | None:
        return self.tensors.get(name)

    @property
    def has_value_metadata(self) -> bool:
        """Whether graph inputs and outputs can carry metadata (IR >= 10)."""
        return self.ir_version >= 10


def build_onnx_spec(model: onnx.ModelProto, *, zonotopes: bool = True) -> OnnxSpec:
    """``zonotopes=False`` bounds the computed tensors by interval propagation
    alone (for comparisons, see ``tools/compare_range_bounds.py``)."""
    inferred = _infer_shapes(model)
    graph = inferred.graph
    opsets = {opset.domain or "": opset.version for opset in model.opset_import}
    nodes = {
        path: _onnx_node(path, node, opsets)
        for path, node in iter_node_paths(model.graph.node, model.functions)
    }
    value_infos = _value_infos(graph)
    initializer_names = {init.name for init in graph.initializer}
    input_names = tuple(
        value.name for value in graph.input if value.name not in initializer_names
    )
    # An initializer that is also a graph input is a default the caller can
    # override: an input, not a constant.
    overridable = {value.name for value in graph.input} & initializer_names
    output_names = tuple(value.name for value in graph.output)
    constants = _constant_values(model, overridable)
    producers = {
        output: path
        for path, node in iter_node_paths(model.graph.node)
        for output in node.output
        if output
    }
    tensors: dict[str, OnnxTensor] = {}
    for value in graph.input:
        if value.name in initializer_names and value.name not in overridable:
            continue
        tensors[value.name] = _graph_value(value, "input")
    for value in graph.output:
        tensors.setdefault(value.name, _graph_value(value, "output"))
    for name, (values, kind) in constants.items():
        if name in tensors:
            continue
        info = value_infos.get(name)
        tensors[name] = OnnxTensor(
            name=name,
            kind=kind,
            elem_type=elem_type_name(onnx.helper.np_dtype_to_tensor_dtype(values.dtype))
            if values.dtype != object
            else "string",
            shape=tuple(values.shape),
            doc=info.doc_string if info is not None else "",
            metadata=ValueMetadata(),
            value_range=exact_range(values, source="initializer"),
            value_count=int(values.size),
            producer=producers.get(name),
            int_values=_int_values(values),
        )
    for name, info in value_infos.items():
        if name not in tensors:
            tensors[name] = _value_tensor(info, "intermediate", producers.get(name))
    # The tensors of subgraphs, which the lowering inlines or unrolls.
    for name, info in _subgraph_value_infos(graph).items():
        if name not in tensors:
            tensors[name] = _value_tensor(info, "intermediate", producers.get(name))
    # The inferred model: its subgraphs have the value infos of their tensors.
    _add_sound_ranges(inferred, tensors, constants, opsets, zonotopes)
    return OnnxSpec(
        graph_name=model.graph.name,
        doc=model.doc_string or model.graph.doc_string,
        ir_version=model.ir_version,
        opsets=tuple(sorted(opsets.items())),
        model_metadata=spec_props(model.metadata_props, MODEL_KEYS, "the model"),
        nodes=nodes,
        tensors=tensors,
        graph_inputs=input_names,
        graph_outputs=output_names,
    )


def _add_sound_ranges(
    model: onnx.ModelProto,
    tensors: dict[str, OnnxTensor],
    constants: Mapping[str, tuple[np.ndarray, TensorKind]],
    opsets: Mapping[str, int],
    zonotopes: bool,
) -> None:
    """Computed here, while the constant arrays are at hand; only the bounds
    are kept."""
    inputs = {
        name: (tensor.value_range.low, tensor.value_range.high)
        for name, tensor in tensors.items()
        if tensor.kind == "input" and tensor.value_range is not None
    }
    if not inputs:
        return
    bounds = sound_bounds(
        model.graph,
        inputs,
        {name: values for name, (values, _) in constants.items()},
        {
            name: tensor.shape
            for name, tensor in tensors.items()
            if tensor.shape is not None
        },
        {name: tensor.elem_type for name, tensor in tensors.items()},
        opsets.get("", opsets.get("ai.onnx", 1)),
        zonotopes=zonotopes,
    )
    for name, bound in bounds.items():
        tensor = tensors.get(name)
        if tensor is not None:
            tensors[name] = replace(tensor, sound_range=bound)


def _infer_shapes(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        return onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except Exception as exc:  # noqa: BLE001 - best effort, as in the import
        _LOGGER.debug("unit spec: ONNX shape inference failed: %s", exc)
        return model


def _value_infos(graph: onnx.GraphProto) -> dict[str, onnx.ValueInfoProto]:
    infos = {info.name: info for info in graph.value_info}
    for info in (*graph.input, *graph.output):
        infos[info.name] = info
    return infos


def _subgraph_value_infos(graph: onnx.GraphProto) -> dict[str, onnx.ValueInfoProto]:
    """The inputs, outputs and value infos of the subgraphs of the nodes of
    ``graph``, nested ones included; the first of two sibling subgraphs
    that use one name."""
    infos: dict[str, onnx.ValueInfoProto] = {}
    for node in graph.node:
        for attr in node.attribute:
            if attr.type not in _SUBGRAPH_ATTRS:
                continue
            graphs = [attr.g] if attr.type == onnx.AttributeProto.GRAPH else attr.graphs
            for subgraph in graphs:
                for name, info in {
                    **_value_infos(subgraph),
                    **_subgraph_value_infos(subgraph),
                }.items():
                    infos.setdefault(name, info)
    return infos


def _int_values(values: np.ndarray) -> tuple[int, ...] | None:
    if values.size > _MAX_INT_VALUES or not np.issubdtype(values.dtype, np.integer):
        return None
    return tuple(int(value) for value in values.reshape(-1))


def _graph_value(info: onnx.ValueInfoProto, kind: TensorKind) -> OnnxTensor:
    owner = f"graph {kind} {info.name!r}"
    metadata = ValueMetadata.from_props(
        spec_props(info.metadata_props, VALUE_KEYS, owner), owner
    )
    tensor = _value_tensor(info, kind, None)
    value_range = (
        specified_range(metadata.value_range, metadata.classes)
        if metadata.value_range is not None
        else None
    )
    return OnnxTensor(
        name=tensor.name,
        kind=kind,
        elem_type=tensor.elem_type,
        shape=tensor.shape,
        doc=tensor.doc,
        metadata=metadata,
        value_range=value_range,
    )


def _value_tensor(
    info: onnx.ValueInfoProto, kind: TensorKind, producer: str | None
) -> OnnxTensor:
    elem_type: str | None = None
    shape: tuple[int | str | None, ...] | None = None
    if info.type.HasField("tensor_type"):
        tensor_type = info.type.tensor_type
        if tensor_type.elem_type:
            elem_type = elem_type_name(tensor_type.elem_type)
        if tensor_type.HasField("shape"):
            shape = tuple(
                dim.dim_value if dim.HasField("dim_value") else (dim.dim_param or None)
                for dim in tensor_type.shape.dim
            )
    return OnnxTensor(
        name=info.name,
        kind=kind,
        elem_type=elem_type,
        shape=shape,
        doc=info.doc_string,
        metadata=ValueMetadata(),
        value_range=None,
        producer=producer,
    )


def _onnx_node(
    path: str,
    node: onnx.NodeProto,
    model_opsets: Mapping[str, int],
) -> OnnxNode:
    domain = "" if node.domain in ("", "ai.onnx") else node.domain
    opset = model_opsets.get(domain)
    if opset is None and domain == "":
        opset = model_opsets.get("ai.onnx")
    return OnnxNode(
        path=path,
        name=node.name,
        op_type=node.op_type,
        domain=domain,
        opset=opset,
        attributes=_attributes(node, domain, opset),
        inputs=tuple(node.input),
        outputs=tuple(node.output),
    )


def _attributes(
    node: onnx.NodeProto, domain: str, opset: int | None
) -> dict[str, object]:
    """The node's attributes, completed with the defaults of its schema.

    Attributes without a schema default (e.g. Conv pads) appear only when
    the node sets them.
    """
    values: dict[str, object] = {}
    try:
        schema = (
            onnx.defs.get_schema(node.op_type, opset, domain)
            if opset is not None
            else onnx.defs.get_schema(node.op_type, domain)
        )
    except onnx.defs.SchemaError:
        schema = None
    if schema is not None:
        for name, attr in schema.attributes.items():
            default = attr.default_value
            if default.type != onnx.AttributeProto.UNDEFINED:
                values[name] = attribute_json(default)
    for attr in node.attribute:
        values[attr.name] = attribute_json(attr)
    return dict(sorted(values.items()))


def _constant_values(
    model: onnx.ModelProto, overridable: set[str]
) -> dict[str, tuple[np.ndarray, TensorKind]]:
    """Initializers and the tensors computed from constants only, in the
    main graph and in its subgraphs.

    The computed ones (e.g. a Transpose or DequantizeLinear of a weight) are
    evaluated with ``onnx.reference``, not with emx's constant folding, one
    node at a time: a node the reference cannot run leaves only its own
    outputs and the tensors computed from them without a range.
    """
    values: dict[str, tuple[np.ndarray, TensorKind]] = {}
    failures: list[str] = []
    _graph_constants(model, model.graph, overridable, values, failures)
    if failures:
        _LOGGER.warning(
            "unit spec: onnx.reference cannot evaluate %d constant node(s), "
            "their outputs get no range (first: %s)",
            len(failures),
            failures[0],
        )
    return values


def _graph_constants(
    model: onnx.ModelProto,
    graph: onnx.GraphProto,
    overridable: set[str],
    values: dict[str, tuple[np.ndarray, TensorKind]],
    failures: list[str],
) -> None:
    """Adds the constants of ``graph`` and its subgraphs to ``values``.

    A subgraph sees the constants of its enclosing graphs. Sibling
    subgraphs (the branches of an If) may use one name; the first keeps it,
    as in ``_subgraph_value_infos``.
    """
    for init in graph.initializer:
        if init.name in overridable:
            continue
        values.setdefault(init.name, (numpy_helper.to_array(init), "initializer"))
    for node in graph.node:
        subgraphs = [
            subgraph
            for attr in node.attribute
            if attr.type in _SUBGRAPH_ATTRS
            for subgraph in (
                [attr.g] if attr.type == onnx.AttributeProto.GRAPH else attr.graphs
            )
        ]
        outer = dict(values) if subgraphs else values
        for subgraph in subgraphs:
            scope = dict(outer)
            _graph_constants(model, subgraph, set(), scope, failures)
            for name, value in scope.items():
                values.setdefault(name, value)
        if not node.output or node.op_type in _NONDETERMINISTIC_OPS or subgraphs:
            continue
        if not all(not name or name in values for name in node.input):
            continue
        try:
            results = _evaluate_node(model, node, values)
        except Exception as exc:  # noqa: BLE001 - ranges of constants are optional
            failures.append(f"{node.op_type} {node.name or node.output[0]!r}: {exc}")
            continue
        for name, result in zip(node.output, results):
            if name and isinstance(result, np.ndarray):
                values[name] = (result, "constant")


def _evaluate_node(
    model: onnx.ModelProto,
    node: onnx.NodeProto,
    values: Mapping[str, tuple[np.ndarray, TensorKind]],
) -> list[object]:
    from onnx.reference import ReferenceEvaluator

    inputs = [name for name in dict.fromkeys(node.input) if name]
    outputs = [name for name in node.output if name]
    sub_model = helper.make_model(
        helper.make_graph(
            [node],
            "constant",
            [],
            [helper.make_empty_tensor_value_info(name) for name in outputs],
            [numpy_helper.from_array(values[name][0], name) for name in inputs],
        ),
        opset_imports=list(model.opset_import),
        functions=list(model.functions),
        ir_version=model.ir_version,
    )
    results = ReferenceEvaluator(sub_model).run(None, {})
    by_name = dict(zip(outputs, results))
    return [by_name.get(name) for name in node.output]
