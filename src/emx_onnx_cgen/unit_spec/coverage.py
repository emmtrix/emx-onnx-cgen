"""Which nodes a rule of the unit specification covers.

The rules (interval and zonotope propagation, requirement templates,
equivalence classes) are written from the ONNX operator specification and
kept apart from the kernels, so that a kernel and its specification do not
share a misreading of an attribute. So that a new attribute or input of an
op does not go unnoticed either, a rule declares what it was written for:

* the attributes it handles, for any value (``EVERY_ATTRIBUTE``: all of
  them, for a rule that evaluates the node with ``onnx.reference``);
  every other attribute only with its schema default;
* for an op of onnx, the schema version it follows (``REVIEWED_VERSIONS``,
  shared by all rules of the op): a newer version may add attributes,
  inputs or change the semantics;
* for an op of ONNX Runtime that onnx has no schema of (the contrib ops), the
  schema it follows (``RUNTIME_SCHEMAS``): its attributes with their defaults
  and its number of inputs, since these ops gain inputs and attributes
  without a new version.

A node outside of this gets nothing from the rule (no bound, the generic
requirement, no classes), as if the op had no rule.
``tests/test_unit_spec_coverage.py`` fails when the installed onnx or
onnxruntime has another schema of an op with a rule: raising their pins shows
the rules to review.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, Iterable, Iterator, Mapping, Sequence, TypeVar

import onnx

from .attributes import attribute_json

R = TypeVar("R")

EVERY_ATTRIBUTE = None
# Attributes without effect on the values (an optimization hint of opset 1).
_WITHOUT_EFFECT = frozenset({"consumed_inputs"})


@dataclass(frozen=True)
class Registration(Generic[R]):
    rule: R
    # None: every attribute (EVERY_ATTRIBUTE).
    attributes: frozenset[str] | None


@dataclass(frozen=True)
class RuntimeSchema:
    """The schema of an ONNX Runtime op as its rules were written for it."""

    inputs: int
    # Per attribute: its default as a JSON-compatible value; None without
    # one (ONNX Runtime gives some defaults only in their description).
    attributes: Mapping[str, object]
    # The last input repeats (QLinearConcat): any number of them.
    variadic: bool = False
    # The latest version ONNX Runtime registers (10 for the experimental
    # ops of onnx it still runs, such as Affine).
    since_version: int = 1


class RuleRegistry(Generic[R]):
    """The rules of one kind, by domain and op type, with what they cover."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[tuple[str, str], Registration[R]] = {}

    def add(
        self,
        op_types: Sequence[str],
        rule: R,
        *,
        attributes: Iterable[str] | None,
        domain: str = "",
    ) -> None:
        handled = None if attributes is None else frozenset(attributes)
        for op_type in op_types:
            key = (_domain(domain), op_type)
            if key in self._entries:
                raise ValueError(f"{self.kind} for {op_type} exists")
            self._entries[key] = Registration(rule, handled)

    def registration(self, domain: str, op_type: str) -> Registration[R] | None:
        return self._entries.get((_domain(domain), op_type))

    def keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._entries))

    def lookup(
        self,
        op_type: str,
        domain: str,
        opset: int | None,
        attributes: Mapping[str, object],
        inputs: Sequence[str] = (),
    ) -> R | None:
        """The rule for a node, if it covers the node."""
        registration = self.registration(domain, op_type)
        if registration is None or uncovered(
            op_type, domain, opset, attributes, registration.attributes, inputs
        ):
            return None
        return registration.rule

    def gap(
        self,
        op_type: str,
        domain: str,
        opset: int | None,
        attributes: Mapping[str, object],
        inputs: Sequence[str] = (),
    ) -> str | None:
        """Why the rule for a node does not cover it; None if it does or
        there is no rule."""
        registration = self.registration(domain, op_type)
        if registration is None:
            return None
        return uncovered(
            op_type, domain, opset, attributes, registration.attributes, inputs
        )


class NodeAttributes(Mapping[str, object]):
    """The attributes a node sets, as JSON-compatible values, converted
    when read (a tensor attribute may be large)."""

    def __init__(self, node: onnx.NodeProto) -> None:
        self._attributes = {attr.name: attr for attr in node.attribute}

    def __getitem__(self, name: str) -> object:
        return attribute_json(self._attributes[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._attributes)

    def __len__(self) -> int:
        return len(self._attributes)


def uncovered(
    op_type: str,
    domain: str,
    opset: int | None,
    attributes: Mapping[str, object],
    handled: frozenset[str] | None,
    inputs: Sequence[str] = (),
) -> str | None:
    """Why a rule that handles ``handled`` does not cover the node with
    ``attributes`` and ``inputs`` (the names, "" for an omitted one); None if
    it does. ``attributes`` may include the schema defaults."""
    domain = _domain(domain)
    schema = schema_of(op_type, domain, opset)
    if schema is None:
        return _runtime_uncovered(op_type, domain, opset, attributes, handled, inputs)
    if domain == "":
        reviewed = REVIEWED_VERSIONS.get(op_type)
        if reviewed is None:
            return f"no schema version of {op_type} was reviewed for the rule"
        if schema.since_version > reviewed:
            return (
                f"the node is {op_type}-{schema.since_version}, the rule "
                f"follows {op_type}-{reviewed}"
            )
    if handled is None:
        return None
    for name in sorted(attributes):
        if name in handled or name in _WITHOUT_EFFECT:
            continue
        if schema is not None and name in schema.attributes:
            default = schema.attributes[name].default_value
            if (
                default.type != onnx.AttributeProto.UNDEFINED
                and attribute_json(default) == attributes[name]
            ):
                continue
        return _unhandled(name, attributes[name])
    return None


def _runtime_uncovered(
    op_type: str,
    domain: str,
    opset: int | None,
    attributes: Mapping[str, object],
    handled: frozenset[str] | None,
    inputs: Sequence[str],
) -> str | None:
    runtime = RUNTIME_SCHEMAS.get((domain, op_type))
    if runtime is None:
        if domain == "":
            return f"onnx has no schema of {op_type} for opset {opset}"
        return f"no schema of {domain}.{op_type} was reviewed for the rule"
    for index, name in enumerate(inputs):
        if name and index >= runtime.inputs and not runtime.variadic:
            return (
                f"the rule follows {runtime.inputs} inputs of {op_type}, the "
                f"node has input {index}"
            )
    if handled is None:
        return None
    for name in sorted(attributes):
        if name in handled:
            continue
        default = runtime.attributes.get(name)
        if default is None or default != attributes[name]:
            return _unhandled(name, attributes[name])
    return None


def _unhandled(name: str, value: object) -> str:
    return f"the rule does not handle the attribute {name} = {value}"


@lru_cache(maxsize=None)
def schema_of(
    op_type: str, domain: str, opset: int | None
) -> onnx.defs.OpSchema | None:
    try:
        if opset is None:
            return onnx.defs.get_schema(op_type, _domain(domain))
        return onnx.defs.get_schema(op_type, opset, _domain(domain))
    except onnx.defs.SchemaError:
        return None


def _domain(domain: str) -> str:
    return "" if domain == "ai.onnx" else domain


# Per default-domain op with a rule: the latest schema version its rules
# were checked against.
REVIEWED_VERSIONS: dict[str, int] = {
    "Abs": 13,
    "Acos": 22,
    "Acosh": 22,
    "Add": 14,
    "AffineGrid": 20,
    "And": 7,
    "ArgMax": 13,
    "ArgMin": 13,
    "Asin": 22,
    "Asinh": 22,
    "Atan": 22,
    "Atanh": 22,
    "Attention": 25,
    "AveragePool": 22,
    "BatchNormalization": 15,
    "BitShift": 28,
    "BitwiseAnd": 18,
    "BitwiseNot": 18,
    "BitwiseOr": 18,
    "BitwiseXor": 18,
    "Cast": 28,
    "CastLike": 25,
    "Ceil": 13,
    "Celu": 28,
    "CenterCropPad": 18,
    "Clip": 13,
    "Col2Im": 18,
    "Compress": 28,
    "Concat": 13,
    "ConstantOfShape": 25,
    "Conv": 22,
    "ConvInteger": 10,
    "ConvTranspose": 22,
    "Cos": 22,
    "Cosh": 22,
    "CumProd": 26,
    "CumSum": 14,
    "DeformConv": 22,
    "DepthToSpace": 28,
    "DequantizeLinear": 28,
    "Div": 14,
    "Dropout": 22,
    "DynamicQuantizeLinear": 11,
    "Elu": 22,
    "Equal": 19,
    "Erf": 13,
    "Exp": 13,
    "Expand": 13,
    "EyeLike": 22,
    "Flatten": 25,
    "Floor": 13,
    "GRU": 22,
    "Gather": 13,
    "GatherElements": 13,
    "GatherND": 13,
    "Gelu": 20,
    "Gemm": 13,
    "GlobalAveragePool": 22,
    "GlobalMaxPool": 22,
    "Greater": 13,
    "GreaterOrEqual": 16,
    "GridSample": 22,
    "GroupNormalization": 21,
    "HardSigmoid": 22,
    "HardSwish": 22,
    "Hardmax": 13,
    "Identity": 25,
    "If": 25,
    "InstanceNormalization": 22,
    "IsInf": 20,
    "IsNaN": 20,
    "LRN": 13,
    "LSTM": 22,
    "LayerNormalization": 17,
    "LeakyRelu": 16,
    "Less": 13,
    "LessOrEqual": 16,
    "Log": 13,
    "LogSoftmax": 13,
    "Loop": 25,
    "LpNormalization": 22,
    "LpPool": 22,
    "MatMul": 13,
    "MatMulInteger": 10,
    "Max": 13,
    "MaxPool": 22,
    "Mean": 13,
    "MeanVarianceNormalization": 13,
    "Min": 13,
    "Mish": 22,
    "Mod": 28,
    "Mul": 14,
    "Neg": 13,
    "Not": 1,
    "OneHot": 28,
    "Or": 7,
    "PRelu": 16,
    "Pad": 25,
    "Pow": 15,
    "QLinearConv": 10,
    "QLinearMatMul": 21,
    "QuantizeLinear": 28,
    "RMSNormalization": 23,
    "RNN": 22,
    "Range": 27,
    "Reciprocal": 13,
    "ReduceL1": 18,
    "ReduceL2": 18,
    "ReduceLogSum": 28,
    "ReduceLogSumExp": 28,
    "ReduceMax": 20,
    "ReduceMean": 18,
    "ReduceMin": 20,
    "ReduceProd": 18,
    "ReduceSum": 13,
    "ReduceSumSquare": 18,
    "Relu": 14,
    "Reshape": 25,
    "Resize": 19,
    "ReverseSequence": 28,
    "RoiAlign": 22,
    "RotaryEmbedding": 23,
    "Round": 22,
    "Scan": 25,
    "Scatter": 11,
    "ScatterElements": 18,
    "ScatterND": 18,
    "Selu": 22,
    "Shape": 25,
    "Shrink": 9,
    "Sigmoid": 13,
    "Sign": 13,
    "Sin": 22,
    "Sinh": 22,
    "Size": 25,
    "Slice": 13,
    "Softmax": 13,
    "Softplus": 22,
    "Softsign": 22,
    "SpaceToDepth": 28,
    "Split": 18,
    "Sqrt": 13,
    "Squeeze": 25,
    "Sub": 14,
    "Sum": 13,
    "SwiGLU": 28,
    "Swish": 24,
    "Tan": 22,
    "Tanh": 13,
    "TensorScatter": 24,
    "ThresholdedRelu": 22,
    "Tile": 13,
    "TopK": 24,
    "Transpose": 25,
    "Trilu": 14,
    "Unsqueeze": 25,
    "Upsample": 10,
    "Where": 16,
    "Xor": 7,
}


_MICROSOFT = "com.microsoft"

# Per op of ONNX Runtime with a rule that onnx has no schema of: its schema
# in onnxruntime 1.27 (the pin of requirements-ci.txt), all of version 1.
RUNTIME_SCHEMAS: dict[tuple[str, str], RuntimeSchema] = {
    # Experimental ops of onnx that onnx no longer defines.
    ("", "Affine"): RuntimeSchema(1, {"alpha": 1.0, "beta": 0.0}, since_version=10),
    ("", "Crop"): RuntimeSchema(1, {"border": None, "scale": None}, since_version=10),
    ("", "ImageScaler"): RuntimeSchema(
        1, {"bias": None, "scale": 1.0}, since_version=10
    ),
    ("", "Scale"): RuntimeSchema(1, {"scale": 1.0}, since_version=10),
    ("", "SimplifiedLayerNormalization"): RuntimeSchema(
        2, {"axis": -1, "epsilon": 1e-05, "stash_type": 1}
    ),
    (_MICROSOFT, "Attention"): RuntimeSchema(
        7,
        {
            "do_rotary": None,
            "mask_filter_value": None,
            "num_heads": None,
            "past_present_share_buffer": None,
            "qkv_hidden_sizes": None,
            "rotary_embedding_dim": None,
            "scale": None,
            "unidirectional": 0,
        },
    ),
    (_MICROSOFT, "BiasGelu"): RuntimeSchema(2, {}),
    (_MICROSOFT, "CropAndResize"): RuntimeSchema(
        4, {"extrapolation_value": 0.0, "mode": "bilinear"}
    ),
    (_MICROSOFT, "EmbedLayerNormalization"): RuntimeSchema(
        9, {"epsilon": 1e-12, "mask_index_type": None}
    ),
    (_MICROSOFT, "ExpandDims"): RuntimeSchema(2, {}),
    (_MICROSOFT, "FastGelu"): RuntimeSchema(2, {}),
    (_MICROSOFT, "FusedConv"): RuntimeSchema(
        4,
        {
            "activation": None,
            "activation_params": None,
            "auto_pad": "NOTSET",
            "dilations": None,
            "group": 1,
            "kernel_shape": None,
            "pads": None,
            "strides": None,
        },
    ),
    (_MICROSOFT, "FusedMatMul"): RuntimeSchema(
        2,
        {"alpha": 1.0, "transA": 0, "transB": 0, "transBatchA": 0, "transBatchB": 0},
    ),
    (_MICROSOFT, "GridSample"): RuntimeSchema(
        2, {"align_corners": 0, "mode": "bilinear", "padding_mode": "zeros"}
    ),
    (_MICROSOFT, "GroupQueryAttention"): RuntimeSchema(
        14,
        {
            "do_rotary": 0,
            "k_quant_type": "NONE",
            "kv_cache_bit_width": None,
            "kv_num_heads": None,
            "local_window_size": -1,
            "num_heads": None,
            "qk_output": 0,
            "rotary_interleaved": 0,
            "scale": None,
            "smooth_softmax": -1,
            "softcap": 0.0,
            "v_quant_type": "NONE",
        },
    ),
    (_MICROSOFT, "MatMulNBits"): RuntimeSchema(
        6,
        {"K": None, "N": None, "accuracy_level": 0, "bits": 4, "block_size": None},
    ),
    (_MICROSOFT, "MatMulInteger16"): RuntimeSchema(2, {}),
    (_MICROSOFT, "MaxpoolWithMask"): RuntimeSchema(
        2,
        {
            "auto_pad": "NOTSET",
            "kernel_shape": None,
            "pads": None,
            "storage_order": 0,
            "strides": None,
        },
    ),
    (_MICROSOFT, "NhwcMaxPool"): RuntimeSchema(
        1,
        {
            "auto_pad": "NOTSET",
            "ceil_mode": 0,
            "dilations": None,
            "kernel_shape": None,
            "pads": None,
            "strides": None,
        },
    ),
    (_MICROSOFT, "RotaryEmbedding"): RuntimeSchema(
        4,
        {
            "interleaved": 0,
            "is_packed_batching": 0,
            "num_heads": 0,
            "rotary_embedding_dim": 0,
            "scale": 1.0,
        },
    ),
    (_MICROSOFT, "SkipLayerNormalization"): RuntimeSchema(5, {"epsilon": 1e-12}),
    (_MICROSOFT, "SkipSimplifiedLayerNormalization"): RuntimeSchema(
        4, {"epsilon": 1e-12}
    ),
    (_MICROSOFT, "Trilu"): RuntimeSchema(2, {"upper": 1}),
    (_MICROSOFT, "MultiHeadAttention"): RuntimeSchema(
        10,
        {
            "mask_filter_value": None,
            "num_heads": None,
            "scale": None,
            "unidirectional": 0,
        },
    ),
    # The quantized ops (sound_quantized.py).
    (_MICROSOFT, "DequantizeLinear"): RuntimeSchema(3, {"axis": None}),
    (_MICROSOFT, "DynamicQuantizeMatMul"): RuntimeSchema(5, {}),
    (_MICROSOFT, "GatherBlockQuantized"): RuntimeSchema(
        4, {"bits": 4, "block_size": 128, "gather_axis": 0, "quantize_axis": 1}
    ),
    (_MICROSOFT, "MatMulIntegerToFloat"): RuntimeSchema(7, {}),
    (_MICROSOFT, "QAttention"): RuntimeSchema(
        9,
        {
            "do_rotary": None,
            "mask_filter_value": None,
            "num_heads": None,
            "past_present_share_buffer": None,
            "scale": None,
            "unidirectional": 0,
        },
    ),
    (_MICROSOFT, "QEmbedLayerNormalization"): RuntimeSchema(18, {"epsilon": 1e-12}),
    (_MICROSOFT, "QGemm"): RuntimeSchema(9, {"alpha": 1.0, "transA": 0, "transB": 0}),
    (_MICROSOFT, "QLinearAdd"): RuntimeSchema(8, {}),
    (_MICROSOFT, "QLinearAveragePool"): RuntimeSchema(
        5,
        {
            "auto_pad": "NOTSET",
            "ceil_mode": 0,
            "channels_last": 0,
            "count_include_pad": 0,
            "kernel_shape": None,
            "pads": None,
            "strides": None,
        },
    ),
    (_MICROSOFT, "QLinearConcat"): RuntimeSchema(3, {"axis": None}, variadic=True),
    (_MICROSOFT, "QLinearGlobalAveragePool"): RuntimeSchema(5, {"channels_last": 0}),
    (_MICROSOFT, "QLinearLeakyRelu"): RuntimeSchema(5, {"alpha": 0.01}),
    (_MICROSOFT, "QLinearMul"): RuntimeSchema(8, {}),
    (_MICROSOFT, "QLinearSigmoid"): RuntimeSchema(5, {}),
    (_MICROSOFT, "QLinearSoftmax"): RuntimeSchema(5, {"axis": -1, "opset": None}),
    (_MICROSOFT, "QLinearWhere"): RuntimeSchema(9, {}),
    (_MICROSOFT, "QuantizeLinear"): RuntimeSchema(3, {"axis": None}),
}
