"""Shape inference for ONNX Runtime contrib ops.

ONNX shape inference has no schema for ``com.microsoft`` ops (or for ORT's
default-domain contrib ops such as ``SimplifiedLayerNormalization``), so their
outputs stay untyped and everything behind them loses its shape: a model
without ``value_info`` (or with partial ``value_info``) then fails with
"requires static shapes" far behind the contrib op.

Each rule here maps the types of a node's inputs to the types of its outputs,
keeping symbolic dimensions (``dim_param``). :func:`infer_contrib_shapes`
records the results as ``value_info`` so that ONNX shape inference continues
behind the node; ``prepare_onnx_model`` alternates both until nothing changes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import onnx
from onnx import TensorProto, helper

MICROSOFT = "com.microsoft"


@dataclass(frozen=True)
class TensorInfo:
    """Element type and shape (ints or dim_param names; None is unknown)."""

    elem_type: int
    dims: tuple[int | str | None, ...]


OutputTypes = Sequence[TensorInfo | None]
Rule = Callable[[onnx.NodeProto, Sequence[TensorInfo | None]], OutputTypes]

_RULES: dict[tuple[str, str], Rule] = {}


def contrib_shape_rule(*keys: tuple[str, str]) -> Callable[[Rule], Rule]:
    """Register a rule for ``(domain, op_type)`` keys (``""`` is ai.onnx)."""

    def decorator(rule: Rule) -> Rule:
        for key in keys:
            _RULES[key] = rule
        return rule

    return decorator


def _attr(node: onnx.NodeProto, name: str, default: object) -> object:
    for attribute in node.attribute:
        if attribute.name == name:
            return helper.get_attribute_value(attribute)
    return default


@contrib_shape_rule(
    ("", "SimplifiedLayerNormalization"),
    (MICROSOFT, "SimplifiedLayerNormalization"),
    (MICROSOFT, "RotaryEmbedding"),
    (MICROSOFT, "FastGelu"),
    (MICROSOFT, "BiasGelu"),
    (MICROSOFT, "QuickGelu"),
    (MICROSOFT, "Gelu"),
    (MICROSOFT, "BiasAdd"),
)
def _like_first_input(node, inputs):
    """Output 0 has the type of input 0 (normalizations, activations, RoPE)."""

    return [inputs[0]]


@contrib_shape_rule(
    (MICROSOFT, "SkipLayerNormalization"),
    (MICROSOFT, "SkipSimplifiedLayerNormalization"),
)
def _skip_layer_norm(node, inputs):
    data = inputs[0]
    if data is None:
        return []
    # output, mean, inv_std_var (float statistics), input + skip (+ bias)
    stats = TensorInfo(TensorProto.FLOAT, data.dims[:-1] + (1,))
    return [data, stats, stats, data]


@contrib_shape_rule((MICROSOFT, "GroupQueryAttention"))
def _group_query_attention(node, inputs):
    query, value = inputs[0], inputs[2] if len(inputs) > 2 else None
    if query is None or value is None or len(query.dims) != 3:
        return []
    num_heads = int(_attr(node, "num_heads", 0))
    kv_heads = int(_attr(node, "kv_num_heads", 0))
    v_hidden = value.dims[2]
    if num_heads <= 0 or kv_heads <= 0 or not isinstance(v_hidden, int):
        return []
    output = TensorInfo(
        query.elem_type,
        (query.dims[0], query.dims[1], num_heads * v_hidden // kv_heads),
    )
    # present keeps the past's length only for a shared buffer, which the
    # node alone does not tell; leave it to the graph's own declaration.
    return [output]


@contrib_shape_rule((MICROSOFT, "MatMulNBits"))
def _matmul_nbits(node, inputs):
    a = inputs[0]
    n = int(_attr(node, "N", 0))
    if a is None or n <= 0:
        return []
    return [TensorInfo(a.elem_type, a.dims[:-1] + (n,))]


@contrib_shape_rule((MICROSOFT, "GatherBlockQuantized"))
def _gather_block_quantized(node, inputs):
    """Gather on the dequantized data: indices replace the gather axis.

    Packed uint8 data (bits < 8, two 4-bit values per byte) is twice as long
    on the quantize axis once unpacked, and ORT then gathers on axis 0. The
    output has the type of the scales. Defaults as in the ORT schema.
    """

    data, indices = inputs[0], inputs[1] if len(inputs) > 1 else None
    scales = inputs[2] if len(inputs) > 2 else None
    if data is None or indices is None or scales is None or not data.dims:
        return []
    rank = len(data.dims)
    bits = int(_attr(node, "bits", 4))
    gather_axis = int(_attr(node, "gather_axis", 0))
    gather_axis = gather_axis + rank if gather_axis < 0 else gather_axis
    quantize_axis = int(_attr(node, "quantize_axis", 1))
    quantize_axis = quantize_axis + rank if quantize_axis < 0 else quantize_axis
    if not 0 <= gather_axis < rank or not 0 <= quantize_axis < rank:
        return []
    dims = list(data.dims)
    if data.elem_type == TensorProto.UINT8 and 0 < bits < 8:
        packed = dims[quantize_axis]
        if not isinstance(packed, int):
            return []
        dims[quantize_axis] = packed * (8 // bits)
        gather_axis = 0
    output = (*dims[:gather_axis], *indices.dims, *dims[gather_axis + 1 :])
    return [TensorInfo(scales.elem_type, tuple(output))]


@contrib_shape_rule(
    (MICROSOFT, "DynamicQuantizeMatMul"), (MICROSOFT, "MatMulIntegerToFloat")
)
def _quantized_matmul(node, inputs):
    a, b = inputs[0], inputs[1] if len(inputs) > 1 else None
    scale = inputs[2] if len(inputs) > 2 else None
    if a is None or b is None or len(a.dims) < 1 or len(b.dims) < 1:
        return []
    elem_type = scale.elem_type if scale is not None else TensorProto.FLOAT
    return [TensorInfo(elem_type, a.dims[:-1] + b.dims[-1:])]


def _tensor_info(value_info: onnx.ValueInfoProto) -> TensorInfo | None:
    if value_info.type.WhichOneof("value") != "tensor_type":
        return None
    tensor_type = value_info.type.tensor_type
    if not tensor_type.elem_type or not tensor_type.HasField("shape"):
        return None
    dims: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(dim.dim_value)
        elif dim.dim_param and not dim.dim_param.startswith("unk__"):
            dims.append(dim.dim_param)
        else:
            # ONNX names dims it cannot infer unk__N; they carry no information.
            dims.append(None)
    return TensorInfo(tensor_type.elem_type, tuple(dims))


def _complete(info: TensorInfo | None) -> bool:
    return info is not None and None not in info.dims


def _better(info: TensorInfo, current: TensorInfo | None) -> bool:
    """Whether ``info`` knows more dims than the recorded ``current``."""

    if current is None:
        return True
    return len(info.dims) == len(current.dims) and sum(
        dim is None for dim in info.dims
    ) < sum(dim is None for dim in current.dims)


def _value_info(name: str, info: TensorInfo) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, info.elem_type, list(info.dims))


def _known_types(graph: onnx.GraphProto) -> dict[str, TensorInfo]:
    known: dict[str, TensorInfo] = {}
    for value_info in (*graph.input, *graph.value_info, *graph.output):
        info = _tensor_info(value_info)
        if info is not None:
            known.setdefault(value_info.name, info)
    # Note: an entry with unknown dims (None) can be improved by a rule.
    for initializer in graph.initializer:
        known.setdefault(
            initializer.name,
            TensorInfo(initializer.data_type, tuple(initializer.dims)),
        )
    return known


def infer_contrib_shapes(
    model: onnx.ModelProto,
    rules: Mapping[tuple[str, str], Rule] | None = None,
) -> tuple[onnx.ModelProto, bool]:
    """Record the output types of contrib ops whose inputs are typed.

    Returns the model and whether a ``value_info`` was added or improved.
    Outputs whose type is complete (e.g. declared graph outputs) are left
    alone; a type with unknown dims is replaced by one that knows more.
    """

    rules = _RULES if rules is None else rules
    graph = model.graph
    known = _known_types(graph)
    # Entries without a (complete) type are completed in place, so a name
    # never gets a second value_info.
    declared = {value.name: value for value in (*graph.value_info, *graph.output)}
    added = False
    for node in graph.node:
        domain = "" if node.domain in ("", "ai.onnx") else node.domain
        rule = rules.get((domain, node.op_type))
        if rule is None:
            continue
        if all(_complete(known.get(name)) for name in node.output if name):
            continue
        inputs = [known.get(name) if name else None for name in node.input]
        for name, info in zip(node.output, rule(node, inputs)):
            if not name or info is None or not _better(info, known.get(name)):
                continue
            entry = declared.get(name)
            if entry is not None:
                entry.type.CopyFrom(_value_info(name, info).type)
            else:
                graph.value_info.append(_value_info(name, info))
            known[name] = info
            added = True
    return model, added


def drop_unknown_value_info(model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove value_info of ONNX ops whose shape has ``unk__N`` dims.

    ONNX shape inference keeps an existing ``unk__N`` dim instead of what it
    could infer now, so after a contrib output got a better type the values
    behind it must be re-inferred. Outputs of ops without an ONNX schema are
    kept: only the rules here can type them. So are dims the model leaves
    empty: re-inference might not recover the rest of such a shape.
    """

    graph = model.graph
    producers = {output: node for node in graph.node for output in node.output}
    stale = []
    for value_info in graph.value_info:
        producer = producers.get(value_info.name)
        if producer is None or not value_info.type.HasField("tensor_type"):
            continue
        if not any(
            dim.dim_param.startswith("unk__")
            for dim in value_info.type.tensor_type.shape.dim
        ):
            continue
        domain = "" if producer.domain in ("", "ai.onnx") else producer.domain
        if onnx.defs.has(producer.op_type, domain):
            stale.append(value_info)
    for value_info in stale:
        graph.value_info.remove(value_info)
    return model
