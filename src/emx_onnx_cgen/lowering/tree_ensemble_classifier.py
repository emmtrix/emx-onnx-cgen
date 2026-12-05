from __future__ import annotations

from typing import Iterable

from shared.scalar_types import ScalarType

from ..errors import UnsupportedOpError
from ..ir.model import Graph, Node
from ..ir.ops import TreeEnsembleClassifierOp
from ..lowering.common import value_dtype, value_shape
from .registry import ONNX_ML_DOMAIN, register_lowering

_MODE_IDS = {
    "BRANCH_LEQ": 0,
    "BRANCH_LT": 1,
    "BRANCH_GTE": 2,
    "BRANCH_GT": 3,
    "BRANCH_EQ": 4,
    "BRANCH_NEQ": 5,
    "LEAF": 7,
}


def _node_mode_ids(node: Node) -> tuple[int, ...]:
    mode_ids: list[int] = []
    for mode in node.attr_strs("nodes_modes"):
        mode_id = _MODE_IDS.get(mode)
        if mode_id is None:
            raise UnsupportedOpError(f"{node.op_type} mode '{mode}' is not supported")
        mode_ids.append(mode_id)
    return tuple(mode_ids)


def _require_attrs(node: Node, names: Iterable[str]) -> None:
    for name in names:
        if node.attrs.get(name) is None:
            raise UnsupportedOpError(f"{node.op_type} requires {name} attribute")


@register_lowering("TreeEnsembleClassifier", domains=(ONNX_ML_DOMAIN,))
def lower_tree_ensemble_classifier(
    graph: Graph, node: Node
) -> TreeEnsembleClassifierOp:
    if len(node.inputs) != 1 or len(node.outputs) != 2:
        raise UnsupportedOpError(f"{node.op_type} expects 1 input and 2 outputs")
    input0, label, probabilities = node.inputs[0], node.outputs[0], node.outputs[1]
    input_shape = value_shape(graph, input0, node)
    label_shape = value_shape(graph, label, node)
    probabilities_shape = value_shape(graph, probabilities, node)
    input_dtype = value_dtype(graph, input0, node)
    label_dtype = value_dtype(graph, label, node)
    prob_dtype = value_dtype(graph, probabilities, node)

    if len(input_shape) != 2:
        raise UnsupportedOpError(f"{node.op_type} input rank must be 2")
    if len(label_shape) != 1 or label_shape[0] != input_shape[0]:
        raise UnsupportedOpError(
            f"{node.op_type} label output shape must be ({input_shape[0]},)"
        )
    if len(probabilities_shape) != 2 or probabilities_shape[0] != input_shape[0]:
        raise UnsupportedOpError(
            f"{node.op_type} probabilities output shape must be ({input_shape[0]}, C)"
        )
    if input_dtype not in {ScalarType.F32, ScalarType.F64}:
        raise UnsupportedOpError(
            f"{node.op_type} input dtype must be float32 or float64"
        )
    if label_dtype != ScalarType.I64:
        raise UnsupportedOpError(f"{node.op_type} label output dtype must be int64")
    if prob_dtype != ScalarType.F32:
        raise UnsupportedOpError(f"{node.op_type} probabilities dtype must be float32")

    _require_attrs(
        node,
        (
            "classlabels_int64s",
            "nodes_treeids",
            "nodes_nodeids",
            "nodes_featureids",
            "nodes_modes",
            "nodes_values",
            "nodes_truenodeids",
            "nodes_falsenodeids",
            "class_treeids",
            "class_nodeids",
            "class_ids",
            "class_weights",
        ),
    )
    class_labels = node.attr_ints("classlabels_int64s")
    if probabilities_shape[1] != len(class_labels):
        raise UnsupportedOpError(
            f"{node.op_type} class count mismatch between classlabels and probabilities output"
        )

    post_transform = node.attr_str("post_transform", "NONE")
    if post_transform not in {"NONE", "LOGISTIC"}:
        raise UnsupportedOpError(
            f"{node.op_type} post_transform must be NONE or LOGISTIC, got {post_transform}"
        )

    return TreeEnsembleClassifierOp(
        input0=input0,
        label=label,
        probabilities=probabilities,
        output=probabilities,
        post_transform=post_transform,
        class_labels=class_labels,
        node_tree_ids=node.attr_ints("nodes_treeids"),
        node_node_ids=node.attr_ints("nodes_nodeids"),
        node_feature_ids=node.attr_ints("nodes_featureids"),
        node_modes=_node_mode_ids(node),
        node_values=node.attr_floats("nodes_values"),
        node_true_ids=node.attr_ints("nodes_truenodeids"),
        node_false_ids=node.attr_ints("nodes_falsenodeids"),
        class_tree_ids=node.attr_ints("class_treeids"),
        class_node_ids=node.attr_ints("class_nodeids"),
        class_ids=node.attr_ints("class_ids"),
        class_weights=node.attr_floats("class_weights"),
        output_shape=probabilities_shape,
    )
