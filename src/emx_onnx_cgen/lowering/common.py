from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import onnx

from shared.scalar_types import ScalarType

from ..errors import ShapeInferenceError, UnsupportedOpError
from ..ir.context import GraphContext
from ..ir.model import Graph, Initializer, Node, TensorType

LiteralValue = float | int | bool


class _LiteralResolver(Protocol):
    def __call__(
        self,
        graph: Graph | GraphContext,
        name: str,
        node: Node | None,
        *,
        _visited: set[str] | None = None,
    ) -> Sequence[LiteralValue] | None: ...


def optional_tensor_attr(node: Node, name: str) -> onnx.TensorProto | None:
    """Tensor attribute ``name`` of ``node``, or None if the node does not set it."""
    value = node.attrs.get(name)
    if value is None or isinstance(value, onnx.TensorProto):
        return value
    raise UnsupportedOpError(
        f"{node.op_type} node {node.name or '<unnamed>'}: attribute '{name}' "
        f"must be a tensor, got {type(value).__name__}. "
        "Hint: check the model with onnx.checker.check_model."
    )


def ensure_supported_dtype(dtype: ScalarType) -> ScalarType:
    if not isinstance(dtype, ScalarType):
        raise UnsupportedOpError(f"Unsupported dtype {dtype}")
    return dtype


def onnx_opset_version(graph: Graph | GraphContext, domain: str = "") -> int | None:
    if isinstance(graph, GraphContext):
        return graph.opset_version(domain)
    if domain in {"", "ai.onnx"}:
        domains = {"", "ai.onnx"}
    else:
        domains = {domain}
    for opset_domain, version in graph.opset_imports:
        if opset_domain in domains:
            return int(version)
    return None


def value_dtype(
    graph: Graph | GraphContext, name: str, node: Node | None = None
) -> ScalarType:
    if isinstance(graph, GraphContext):
        return graph.dtype(name, node)
    try:
        value = graph.find_value(name)
    except KeyError as exc:
        op_type = node.op_type if node is not None else "unknown"
        raise ShapeInferenceError(
            f"Missing dtype for value '{name}' in op {op_type}. "
            "Hint: run ONNX shape inference or export with static shapes."
        ) from exc
    if not isinstance(value.type, TensorType):
        op_type = node.op_type if node is not None else "unknown"
        raise UnsupportedOpError(
            f"Unsupported non-tensor value '{name}' in op {op_type}."
        )
    return ensure_supported_dtype(value.type.dtype)


def value_shape(
    graph: Graph | GraphContext, name: str, node: Node | None = None
) -> tuple[int, ...]:
    if isinstance(graph, GraphContext):
        if graph.has_shape(name):
            return graph.shape(name, node)
        shape = graph.shape(name, node)
        value = graph.find_value(name)
    else:
        try:
            value = graph.find_value(name)
        except KeyError as exc:
            op_type = node.op_type if node is not None else "unknown"
            raise ShapeInferenceError(
                f"Missing shape for value '{name}' in op {op_type}. "
                "Hint: run ONNX shape inference or export with static shapes."
            ) from exc
        if not isinstance(value.type, TensorType):
            op_type = node.op_type if node is not None else "unknown"
            raise UnsupportedOpError(
                f"Unsupported non-tensor value '{name}' in op {op_type}."
            )
        shape = value.type.shape
    if isinstance(value.type, TensorType) and any(value.type.dim_params):
        resolved = _resolve_value_shape(graph, name, node)
        if resolved is not None:
            if isinstance(graph, GraphContext):
                graph.set_shape(name, resolved)
            return resolved
        return value.type.shape
    return shape


def _find_initializer(graph: Graph | GraphContext, name: str) -> Initializer | None:
    if isinstance(graph, GraphContext):
        return graph.initializer(name)
    for initializer in graph.initializers:
        if initializer.name == name:
            return initializer
    return None


def _find_node_by_output(graph: Graph | GraphContext, name: str) -> Node | None:
    if isinstance(graph, GraphContext):
        return graph.producer(name)
    for node in graph.nodes:
        if name in node.outputs:
            return node
    return None


def _find_consumers(graph: Graph | GraphContext, name: str) -> tuple[Node, ...]:
    return tuple(node for node in graph.nodes if name in node.inputs)


def _shape_values_from_shape_node(
    graph: Graph | GraphContext, shape_node: Node, node: Node | None
) -> list[int] | None:
    selected = _shape_node_dims(graph, shape_node, node)
    # A dynamic dim is stored as -1; as a shape *value* it would read as a
    # literal -1 (e.g. Range(0, -1, 1) of length 0, or "infer" in Reshape).
    if any(dim < 0 for dim in selected):
        return None
    return selected


def _shape_node_dims(
    graph: Graph | GraphContext, shape_node: Node, node: Node | None
) -> list[int]:
    """The dims a Shape node selects, with -1 for dynamic dims."""

    if len(shape_node.inputs) != 1 or len(shape_node.outputs) != 1:
        raise UnsupportedOpError("Shape must have 1 input and 1 output")
    source_shape = value_shape(graph, shape_node.inputs[0], node)
    start = shape_node.attr_int("start", 0)
    end = shape_node.attr_int("end", len(source_shape))
    if start < 0:
        start += len(source_shape)
    if end < 0:
        end += len(source_shape)
    start = max(start, 0)
    end = min(end, len(source_shape))
    if start > end:
        return []
    return list(source_shape[start:end])


def _shape_values_from_initializer(
    graph: Graph | GraphContext,
    name: str,
) -> list[int] | None:
    initializer = _find_initializer(graph, name)
    if initializer is None:
        return None
    if initializer.type.dtype not in {ScalarType.I64, ScalarType.I32}:
        raise UnsupportedOpError(
            "Reshape expects int64 or int32 shape input, "
            f"got {initializer.type.dtype.onnx_name}"
        )
    return [int(value) for value in initializer.data.reshape(-1)]


def _numeric_values_from_initializer(
    graph: Graph | GraphContext,
    name: str,
) -> list[LiteralValue] | None:
    initializer = _find_initializer(graph, name)
    if initializer is None:
        return None
    if initializer.type.dtype == ScalarType.STRING:
        return None
    return [value.item() for value in initializer.data.reshape(-1)]


def _broadcast_values(
    left: list[LiteralValue],
    right: list[LiteralValue],
) -> tuple[list[LiteralValue], list[LiteralValue]] | None:
    if len(left) == 1 and len(right) != 1:
        left = left * len(right)
    if len(right) == 1 and len(left) != 1:
        right = right * len(left)
    if len(left) != len(right):
        return None
    return left, right


def _gather_literal_values(
    graph: Graph | GraphContext,
    source_node: Node,
    node: Node | None,
    *,
    value_resolver: _LiteralResolver,
    _visited: set[str],
) -> list[LiteralValue] | None:
    if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
        raise UnsupportedOpError("Gather must have 2 inputs and 1 output")
    axis = source_node.attr_int("axis", 0)
    data_shape = value_shape(graph, source_node.inputs[0], node)
    if len(data_shape) != 1:
        return None
    if axis < 0:
        axis += len(data_shape)
    if axis != 0:
        return None
    data = value_resolver(
        graph,
        source_node.inputs[0],
        node,
        _visited=_visited,
    )
    indices = value_resolver(
        graph,
        source_node.inputs[1],
        node,
        _visited=_visited,
    )
    from_dynamic_shape = False
    data_producer = _find_node_by_output(graph, source_node.inputs[0])
    if data is None and data_producer is not None and data_producer.op_type == "Shape":
        # Gathering static elements of a partly dynamic shape (Shape(x)[1] of
        # x[N, 1960]) stays resolvable; a gathered dynamic dim (-1) does not.
        data = _shape_node_dims(graph, data_producer, node)
        from_dynamic_shape = True
    if data is None or indices is None:
        return None
    axis_size = data_shape[0]
    if axis_size < 0 or len(data) != axis_size:
        return None
    gathered: list[LiteralValue] = []
    for index_value in indices:
        if isinstance(index_value, bool) or not isinstance(index_value, int):
            return None
        index = index_value
        if index < 0:
            index += axis_size
        if index < 0 or index >= axis_size:
            return None
        if from_dynamic_shape and data[index] < 0:
            return None
        gathered.append(data[index])
    return gathered


def _shape_values_from_input(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None,
    *,
    _visited: set[str] | None = None,
) -> list[int] | None:
    if _visited is None:
        _visited = set()
    if name in _visited:
        return None
    _visited.add(name)
    try:
        shape_values = _shape_values_from_initializer(graph, name)
        if shape_values is not None:
            return shape_values
        source_node = _find_node_by_output(graph, name)
        if source_node is None:
            return None
        if source_node.op_type == "Shape":
            return _shape_values_from_shape_node(graph, source_node, node)
        if source_node.op_type == "Size":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Size must have 1 input and 1 output")
            input_shape = value_shape(graph, source_node.inputs[0], node)
            if any(dim < 0 for dim in input_shape):
                return None
            return [shape_product(input_shape)]
        if source_node.op_type == "Concat":
            axis = source_node.attr_int("axis", 0)
            if axis not in {0, -1}:
                raise UnsupportedOpError("Reshape shape concat must use axis 0")
            values: list[int] = []
            for input_name in source_node.inputs:
                input_values = _shape_values_from_input(
                    graph,
                    input_name,
                    node,
                    _visited=_visited,
                )
                if input_values is None:
                    return None
                values.extend(input_values)
            return values
        if source_node.op_type == "Cast":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Cast must have 1 input and 1 output")
            return _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
        if source_node.op_type == "Unsqueeze":
            if len(source_node.outputs) != 1:
                raise UnsupportedOpError("Unsqueeze must have 1 output")
            return _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
        if source_node.op_type == "Squeeze":
            if len(source_node.outputs) != 1:
                raise UnsupportedOpError("Squeeze must have 1 output")
            return _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
        if source_node.op_type == "Identity":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Identity must have 1 input and 1 output")
            return _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
        if source_node.op_type == "Neg":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Neg must have 1 input and 1 output")
            values = _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if values is None:
                return None
            return [-value for value in values]
        if source_node.op_type == "Gather":
            gathered = _gather_literal_values(
                graph,
                source_node,
                node,
                value_resolver=_shape_values_from_input,
                _visited=_visited,
            )
            if gathered is None:
                return None
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in gathered
            ):
                return None
            return [int(value) for value in gathered]
        if source_node.op_type == "Slice":
            if len(source_node.inputs) < 3 or len(source_node.outputs) != 1:
                raise UnsupportedOpError(
                    "Slice must have at least 3 inputs and 1 output"
                )
            starts = _shape_values_from_input(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            ends = _shape_values_from_input(
                graph,
                source_node.inputs[2],
                node,
                _visited=_visited,
            )
            if starts is None or ends is None or len(starts) != len(ends):
                return None
            if len(source_node.inputs) > 3 and source_node.inputs[3]:
                axes_values = _shape_values_from_input(
                    graph,
                    source_node.inputs[3],
                    node,
                    _visited=_visited,
                )
            else:
                axes_values = list(range(len(starts)))
            if len(source_node.inputs) > 4 and source_node.inputs[4]:
                steps = _shape_values_from_input(
                    graph,
                    source_node.inputs[4],
                    node,
                    _visited=_visited,
                )
            else:
                steps = [1] * len(starts)
            if (
                axes_values is None
                or steps is None
                or not (len(starts) == len(axes_values) == len(steps))
            ):
                return None
            normalized_axes = [int(axis) for axis in axes_values]
            if normalized_axes == [0]:
                data_values = _shape_values_from_input(
                    graph,
                    source_node.inputs[0],
                    node,
                    _visited=_visited,
                )
                if data_values is not None:
                    step = steps[0]
                    if step == 0:
                        return None
                    return list(data_values[slice(starts[0], ends[0], step)])
        if source_node.op_type in {"Equal", "And", "Or", "Div", "Mod"}:
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError(
                    f"{source_node.op_type} must have 2 inputs and 1 output"
                )
            left = _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            right = _shape_values_from_input(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            if left is None or right is None:
                return None
            if len(left) == 1 and len(right) != 1:
                left = left * len(right)
            if len(right) == 1 and len(left) != 1:
                right = right * len(left)
            if len(left) != len(right):
                return None
            if source_node.op_type == "Equal":
                return [
                    1 if left_value == right_value else 0
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "And":
                return [
                    1 if (left_value and right_value) else 0
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Or":
                return [
                    1 if (left_value or right_value) else 0
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Div":
                return [
                    int(left_value / right_value) if right_value != 0 else 0
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Mod":
                return [
                    left_value % right_value if right_value != 0 else 0
                    for left_value, right_value in zip(left, right)
                ]
        if source_node.op_type in {"Add", "Sub", "Mul", "Max", "Min"}:
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError(
                    f"{source_node.op_type} must have 2 inputs and 1 output"
                )
            left = _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            right = _shape_values_from_input(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            if left is None or right is None:
                return None
            if len(left) == 1 and len(right) != 1:
                left = left * len(right)
            if len(right) == 1 and len(left) != 1:
                right = right * len(left)
            if len(left) != len(right):
                return None
            if source_node.op_type == "Add":
                return [
                    left_value + right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Sub":
                return [
                    left_value - right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Mul":
                return [
                    left_value * right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Max":
                return [
                    max(left_value, right_value)
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Min":
                return [
                    min(left_value, right_value)
                    for left_value, right_value in zip(left, right)
                ]
        if source_node.op_type == "Not":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Not must have 1 input and 1 output")
            values = _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if values is None:
                return None
            return [0 if value else 1 for value in values]
        if source_node.op_type == "Where":
            if len(source_node.inputs) != 3 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Where must have 3 inputs and 1 output")
            condition = _shape_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if condition is None:
                return None
            on_true = _shape_values_from_input(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            on_false = _shape_values_from_input(
                graph,
                source_node.inputs[2],
                node,
                _visited=_visited,
            )
            if on_true is None or on_false is None:
                return None
            if len(condition) == 1:
                condition = condition * max(len(on_true), len(on_false))
            if len(on_true) == 1 and len(condition) != 1:
                on_true = on_true * len(condition)
            if len(on_false) == 1 and len(condition) != 1:
                on_false = on_false * len(condition)
            if not (len(condition) == len(on_true) == len(on_false)):
                return None
            return [
                t if cond else f for cond, t, f in zip(condition, on_true, on_false)
            ]
        return None
    finally:
        _visited.remove(name)


def _numeric_values_from_input(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None,
    *,
    _visited: set[str] | None = None,
) -> list[LiteralValue] | None:
    if _visited is None:
        _visited = set()
    if name in _visited:
        return None
    _visited.add(name)
    try:
        numeric_values = _numeric_values_from_initializer(graph, name)
        if numeric_values is not None:
            return numeric_values
        source_node = _find_node_by_output(graph, name)
        if source_node is None:
            return None
        if source_node.op_type == "Shape":
            shape_values = _shape_values_from_shape_node(graph, source_node, node)
            return None if shape_values is None else [*shape_values]
        if source_node.op_type == "Size":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Size must have 1 input and 1 output")
            input_shape = value_shape(graph, source_node.inputs[0], node)
            if any(dim < 0 for dim in input_shape):
                return None
            return [shape_product(input_shape)]
        if source_node.op_type == "Concat":
            axis = source_node.attr_int("axis", 0)
            rank = len(value_shape(graph, source_node.outputs[0], node))
            if axis < 0:
                axis += rank
            if axis != 0:
                return None
            values: list[LiteralValue] = []
            for input_name in source_node.inputs:
                input_values = _numeric_values_from_input(
                    graph,
                    input_name,
                    node,
                    _visited=_visited,
                )
                if input_values is None:
                    return None
                values.extend(input_values)
            return values
        if source_node.op_type in {"Cast", "Identity"}:
            if len(source_node.outputs) != 1 or len(source_node.inputs) != 1:
                raise UnsupportedOpError(
                    f"{source_node.op_type} must have 1 input and 1 output"
                )
            return _numeric_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
        if source_node.op_type in {"Unsqueeze", "Squeeze"}:
            if len(source_node.outputs) != 1 or not source_node.inputs:
                raise UnsupportedOpError(
                    f"{source_node.op_type} must have at least 1 input and 1 output"
                )
            return _numeric_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
        if source_node.op_type == "Neg":
            if len(source_node.inputs) != 1 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Neg must have 1 input and 1 output")
            values = _numeric_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if values is None:
                return None
            return [-value for value in values]
        if source_node.op_type == "Gather":
            return _gather_literal_values(
                graph,
                source_node,
                node,
                value_resolver=_numeric_values_from_input,
                _visited=_visited,
            )
        if source_node.op_type in {"Add", "Sub", "Mul", "Div", "Mod", "Max", "Min"}:
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError(
                    f"{source_node.op_type} must have 2 inputs and 1 output"
                )
            left = _numeric_values_from_input(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            right = _numeric_values_from_input(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            if left is None or right is None:
                return None
            broadcast = _broadcast_values(left, right)
            if broadcast is None:
                return None
            left, right = broadcast
            if source_node.op_type == "Add":
                return [
                    left_value + right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Sub":
                return [
                    left_value - right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Mul":
                return [
                    left_value * right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Div":
                if any(right_value == 0 for right_value in right):
                    return None
                return [
                    left_value / right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Mod":
                if any(right_value == 0 for right_value in right):
                    return None
                return [
                    left_value % right_value
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Max":
                return [
                    max(left_value, right_value)
                    for left_value, right_value in zip(left, right)
                ]
            if source_node.op_type == "Min":
                return [
                    min(left_value, right_value)
                    for left_value, right_value in zip(left, right)
                ]
        return None
    finally:
        _visited.remove(name)


def _broadcast_shapes(
    left: tuple[int, ...],
    right: tuple[int, ...],
) -> tuple[int, ...] | None:
    result = []
    left_rev = list(reversed(left))
    right_rev = list(reversed(right))
    for index in range(max(len(left_rev), len(right_rev))):
        left_dim = left_rev[index] if index < len(left_rev) else 1
        right_dim = right_rev[index] if index < len(right_rev) else 1
        if left_dim == right_dim:
            result.append(left_dim)
        elif left_dim < 0 and right_dim == 1:
            result.append(left_dim)
        elif right_dim < 0 and left_dim == 1:
            result.append(right_dim)
        elif left_dim == 1:
            result.append(right_dim)
        elif right_dim == 1:
            result.append(left_dim)
        else:
            return None
    return tuple(reversed(result))


_SHAPE_PRESERVING_CONSUMER_UNARY_OPS = frozenset(
    {
        "Identity",
        "Cast",
        "CastLike",
        "Abs",
        "Acos",
        "Acosh",
        "Asin",
        "Asinh",
        "Atan",
        "Atanh",
        "Ceil",
        "Cos",
        "Cosh",
        "Elu",
        "Erf",
        "Exp",
        "Floor",
        "HardSigmoid",
        "HardSwish",
        "LeakyRelu",
        "Log",
        "Neg",
        "Reciprocal",
        "Relu",
        "Round",
        "Sigmoid",
        "Sign",
        "Sin",
        "Sinh",
        "Softplus",
        "Softsign",
        "Sqrt",
        "Tan",
        "Tanh",
    }
)

_SHAPE_PRESERVING_CONSUMER_BINARY_OPS = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Pow",
        "Max",
        "Min",
    }
)


def _shape_is_scalar_like(shape: tuple[int, ...]) -> bool:
    if shape == () or shape == (1,):
        return True
    if not shape:
        return True
    return all(dim == 1 for dim in shape)


def _static_shape_if_known(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None,
    *,
    _visited: set[str],
) -> tuple[int, ...] | None:
    try:
        value = graph.find_value(name)
    except KeyError:
        # An untyped value (e.g. the output of a contrib op that ONNX shape
        # inference does not know) gives no shape hint.
        return None
    if not isinstance(value.type, TensorType):
        return None
    resolved = _resolve_value_shape(graph, name, node, _visited=_visited)
    if resolved is not None:
        return resolved
    if any(value.type.dim_params):
        return None
    return value.type.shape


def _resolve_value_shape_from_consumers(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None,
    *,
    _visited: set[str],
) -> tuple[int, ...] | None:
    for consumer in _find_consumers(graph, name):
        if len(consumer.outputs) != 1 or not consumer.outputs[0]:
            continue
        output_name = consumer.outputs[0]
        output_shape = _static_shape_if_known(
            graph,
            output_name,
            node,
            _visited=_visited,
        )
        if output_shape is None or any(dim < 0 for dim in output_shape):
            continue
        if consumer.op_type == "GatherElements":
            if len(consumer.inputs) == 2 and consumer.inputs[1] == name:
                return output_shape
        if consumer.op_type in _SHAPE_PRESERVING_CONSUMER_UNARY_OPS:
            if len(consumer.inputs) != 1:
                continue
            if consumer.op_type == "CastLike" and consumer.inputs[0] != name:
                continue
            return output_shape
        if consumer.op_type in _SHAPE_PRESERVING_CONSUMER_BINARY_OPS:
            if len(consumer.inputs) != 2:
                continue
            input_index = consumer.inputs.index(name)
            other_input = consumer.inputs[1 - input_index]
            other_shape = _static_shape_if_known(
                graph,
                other_input,
                node,
                _visited=_visited,
            )
            if other_shape is None:
                return output_shape
            if _shape_is_scalar_like(other_shape) or other_shape == output_shape:
                return output_shape
    return None


def _expand_shape(
    input_shape: tuple[int, ...], target_shape: tuple[int, ...]
) -> tuple[int, ...] | None:
    rank = max(len(input_shape), len(target_shape))
    padded_input = (1,) * (rank - len(input_shape)) + tuple(input_shape)
    padded_target = (1,) * (rank - len(target_shape)) + tuple(target_shape)
    result: list[int] = []
    for input_dim, target_dim in zip(padded_input, padded_target):
        if target_dim == 1 or input_dim == target_dim:
            result.append(input_dim)
        elif input_dim == 1:
            result.append(target_dim)
        else:
            return None
    return tuple(result)


class _ShapeSearch(set):
    """The values on the current search path, plus the shapes found so far.

    The search walks producers and consumers; the residual stream of a decoder
    reaches a value over exponentially many paths, so each value is resolved
    once per query. A value blocked by the path (a cycle) is cached as
    unknown although another path might know it; the query then misses that
    hint. Not caching such results brings the exponential search back
    (Gemma 3 prefill: over 5 minutes instead of 13 s).
    """

    def __init__(self) -> None:
        super().__init__()
        self.memo: dict[str, tuple[int, ...] | None] = {}


def _resolve_value_shape(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None,
    *,
    _visited: set[str] | None = None,
) -> tuple[int, ...] | None:
    if _visited is None:
        _visited = _ShapeSearch()
    if not isinstance(_visited, _ShapeSearch):
        if name in _visited:
            return None
        return _resolve_value_shape_uncached(graph, name, node, _visited=_visited)
    if name in _visited.memo:
        return _visited.memo[name]
    if name in _visited:
        return None
    result = _resolve_value_shape_uncached(graph, name, node, _visited=_visited)
    _visited.memo[name] = result
    return result


def _resolve_value_shape_uncached(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None,
    *,
    _visited: set[str],
) -> tuple[int, ...] | None:
    _visited.add(name)
    try:
        value = graph.find_value(name)
        if not isinstance(value.type, TensorType):
            op_type = node.op_type if node is not None else "unknown"
            raise UnsupportedOpError(
                f"Unsupported non-tensor value '{name}' in op {op_type}."
            )
        shape = value.type.shape
        if not any(value.type.dim_params):
            return shape
        source_node = _find_node_by_output(graph, name)
        if source_node is None:
            return None
        if source_node.op_type in {"Identity", "Cast", "CastLike"}:
            if not source_node.inputs or len(source_node.outputs) != 1:
                consumer_shape = _resolve_value_shape_from_consumers(
                    graph,
                    name,
                    node,
                    _visited=_visited,
                )
                if consumer_shape is not None:
                    return consumer_shape
                return None
            passthrough_shape = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if passthrough_shape is not None:
                return passthrough_shape
        if source_node.op_type == "Unsqueeze":
            if len(source_node.outputs) != 1:
                return None
            input_shape = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if input_shape is None:
                return None
            axes_values: list[int] | None = None
            if len(source_node.inputs) > 1 and source_node.inputs[1]:
                axes_values = _shape_values_from_input(
                    graph, source_node.inputs[1], node
                )
            elif "axes" in source_node.attrs:
                axes_values = list(source_node.attr_ints("axes"))
            if axes_values is None:
                return None
            out_rank = len(input_shape) + len(axes_values)
            normalized_axes = sorted(a if a >= 0 else a + out_rank for a in axes_values)
            result = list(input_shape)
            for ax in normalized_axes:
                result.insert(ax, 1)
            return tuple(result)
        if source_node.op_type == "Squeeze":
            if len(source_node.outputs) != 1:
                return None
            input_shape = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if input_shape is None:
                return None
            squeeze_axes: list[int] | None = None
            if len(source_node.inputs) > 1 and source_node.inputs[1]:
                squeeze_axes = _shape_values_from_input(
                    graph, source_node.inputs[1], node
                )
            elif "axes" in source_node.attrs:
                squeeze_axes = list(source_node.attr_ints("axes"))
            if squeeze_axes is not None:
                normalized_sq = sorted(
                    (a if a >= 0 else a + len(input_shape) for a in squeeze_axes),
                    reverse=True,
                )
                result = list(input_shape)
                for ax in normalized_sq:
                    if 0 <= ax < len(result) and result[ax] == 1:
                        result.pop(ax)
                return tuple(result)
            return tuple(d for d in input_shape if d != 1)
        if source_node.op_type == "Range":
            if len(source_node.inputs) != 3 or len(source_node.outputs) != 1:
                consumer_shape = _resolve_value_shape_from_consumers(
                    graph,
                    name,
                    node,
                    _visited=_visited,
                )
                if consumer_shape is not None:
                    return consumer_shape
                return None
            start_vals = _numeric_values_from_input(graph, source_node.inputs[0], node)
            limit_vals = _numeric_values_from_input(graph, source_node.inputs[1], node)
            step_vals = _numeric_values_from_input(graph, source_node.inputs[2], node)
            if (
                start_vals is not None
                and limit_vals is not None
                and step_vals is not None
                and len(start_vals) == 1
                and len(limit_vals) == 1
                and len(step_vals) == 1
                and step_vals[0] != 0
            ):
                length = max(
                    0, math.ceil((limit_vals[0] - start_vals[0]) / step_vals[0])
                )
                return (length,)
        if source_node.op_type == "Expand":
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Expand must have 2 inputs and 1 output")
            shape_values = _shape_values_from_input(graph, source_node.inputs[1], node)
            if shape_values is not None and all(dim >= 0 for dim in shape_values):
                # Expand broadcasts the input against the target, so a target
                # dim of 1 keeps the input dim (which may be dynamic).
                input_shape = _resolve_value_shape(
                    graph, source_node.inputs[0], node, _visited=_visited
                )
                if input_shape is None:
                    input_shape = graph.find_value(
                        source_node.inputs[0]
                    ).tensor_type.shape
                expanded = _expand_shape(input_shape, tuple(shape_values))
                if expanded is not None and all(dim >= 0 for dim in expanded):
                    return expanded
                return None
            consumer_shape = _resolve_value_shape_from_consumers(
                graph,
                name,
                node,
                _visited=_visited,
            )
            if consumer_shape is not None:
                return consumer_shape
            return None
        if source_node.op_type == "Reshape":
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Reshape must have 2 inputs and 1 output")
            shape_values = _shape_values_from_input(graph, source_node.inputs[1], node)
            if shape_values is None:
                return None
            allowzero = source_node.attr_int("allowzero", 0)
            input_shape = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if input_shape is None:
                return None
            output_dims: list[int] = []
            unknown_index: int | None = None
            known_product = 1
            contains_zero = False
            for index, dim in enumerate(shape_values):
                if dim == -1:
                    if unknown_index is not None:
                        return None
                    unknown_index = len(output_dims)
                    output_dims.append(-1)
                else:
                    if dim == 0:
                        contains_zero = True
                        if allowzero == 0:
                            if index >= len(input_shape):
                                return None
                            dim = input_shape[index]
                    if dim < 0:
                        return None
                    output_dims.append(dim)
                    known_product *= dim
            if allowzero == 1 and contains_zero and unknown_index is not None:
                return None
            input_product = shape_product(input_shape)
            if unknown_index is not None:
                if known_product == 0:
                    if input_product != 0:
                        return None
                    output_dims[unknown_index] = 0
                else:
                    if input_product % known_product != 0:
                        return None
                    output_dims[unknown_index] = input_product // known_product
            return tuple(output_dims)
        if source_node.op_type == "GatherElements":
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError(
                    "GatherElements must have 2 inputs and 1 output"
                )
            indices_shape = _resolve_value_shape(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            if indices_shape is not None and all(dim >= 0 for dim in indices_shape):
                return indices_shape
            data_shape = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if data_shape is None or len(data_shape) != len(shape):
                return None
            result: list[int] = []
            for output_dim, data_dim in zip(shape, data_shape):
                if output_dim >= 0:
                    if data_dim >= 0 and output_dim != data_dim:
                        return None
                    result.append(output_dim)
                    continue
                if data_dim < 0:
                    return None
                result.append(data_dim)
            return tuple(result)
        if source_node.op_type in {
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Pow",
            "Mod",
            "And",
            "Or",
            "Xor",
            "Equal",
            "Greater",
            "Less",
            "GreaterOrEqual",
            "LessOrEqual",
        }:
            if len(source_node.inputs) != 2 or len(source_node.outputs) != 1:
                raise UnsupportedOpError(
                    f"{source_node.op_type} must have 2 inputs and 1 output"
                )
            left = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            right = _resolve_value_shape(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            if left is not None and right is not None:
                broadcast_shape = _broadcast_shapes(left, right)
                if broadcast_shape is not None:
                    return broadcast_shape
        if source_node.op_type == "Where":
            if len(source_node.inputs) != 3 or len(source_node.outputs) != 1:
                raise UnsupportedOpError("Where must have 3 inputs and 1 output")
            condition = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            on_true = _resolve_value_shape(
                graph,
                source_node.inputs[1],
                node,
                _visited=_visited,
            )
            on_false = _resolve_value_shape(
                graph,
                source_node.inputs[2],
                node,
                _visited=_visited,
            )
            if condition is not None and on_true is not None and on_false is not None:
                cond_xy = _broadcast_shapes(condition, on_true)
                if cond_xy is not None:
                    where_shape = _broadcast_shapes(cond_xy, on_false)
                    if where_shape is not None:
                        return where_shape
        if source_node.op_type == "Pad":
            if not source_node.inputs or len(source_node.outputs) != 1:
                consumer_shape = _resolve_value_shape_from_consumers(
                    graph,
                    name,
                    node,
                    _visited=_visited,
                )
                if consumer_shape is not None:
                    return consumer_shape
                return None
            input_shape = _resolve_value_shape(
                graph,
                source_node.inputs[0],
                node,
                _visited=_visited,
            )
            if input_shape is not None:
                rank = len(input_shape)
                pads_name = (
                    source_node.inputs[1]
                    if len(source_node.inputs) > 1 and source_node.inputs[1]
                    else None
                )
                if pads_name:
                    pads = _shape_values_from_input(graph, pads_name, node)
                else:
                    pads_attr = source_node.optional_attr_ints("pads")
                    if pads_attr is not None:
                        pads = list(pads_attr)
                    else:
                        pads = [0] * (2 * rank)
                if pads is not None:
                    axes_name = (
                        source_node.inputs[3]
                        if len(source_node.inputs) > 3 and source_node.inputs[3]
                        else None
                    )
                    if axes_name:
                        axes_values = _shape_values_from_input(graph, axes_name, node)
                        if axes_values is not None:
                            axes = [a if a >= 0 else a + rank for a in axes_values]
                            if len(pads) == 2 * len(axes):
                                output = list(input_shape)
                                for i, axis in enumerate(axes):
                                    if axis < 0 or axis >= rank:
                                        break
                                    output[axis] += pads[i] + pads[i + len(axes)]
                                else:
                                    return tuple(output)
                    else:
                        if len(pads) == 2 * rank:
                            output = list(input_shape)
                            for i in range(rank):
                                output[i] += pads[i] + pads[i + rank]
                            return tuple(output)
        consumer_shape = _resolve_value_shape_from_consumers(
            graph,
            name,
            node,
            _visited=_visited,
        )
        if consumer_shape is not None:
            return consumer_shape
        return None
    finally:
        _visited.remove(name)


def node_dtype(graph: Graph | GraphContext, node: Node, *names: str) -> ScalarType:
    filtered = [name for name in names if name]
    if not filtered:
        raise UnsupportedOpError(
            f"{node.op_type} expects at least one typed input or output"
        )
    dtypes = {value_dtype(graph, name, node) for name in filtered}
    if len(dtypes) != 1:
        dtype_names = ", ".join(dtype.onnx_name for dtype in sorted(dtypes, key=str))
        raise UnsupportedOpError(
            f"{node.op_type} expects matching dtypes, got {dtype_names}"
        )
    return next(iter(dtypes))


def shape_product(shape: tuple[int, ...]) -> int:
    if not shape:
        return 1
    product = 1
    for dim in shape:
        if dim < 0:
            raise ShapeInferenceError(
                f"Cannot compute static shape product for dynamic shape {shape}"
            )
        if dim == 0:
            return 0
        product *= dim
    return product


def ensure_output_like_input(
    graph: Graph | GraphContext,
    node: Node,
    output: str,
    dtype: ScalarType,
    shape: tuple[int, ...],
) -> None:
    """Check that ``output`` has ``dtype`` and ``shape``.

    ONNX shape inference does not know ONNX Runtime contrib ops, so their
    outputs may be untyped; those get ``dtype`` and ``shape`` recorded.
    """

    try:
        output_dtype = value_dtype(graph, output, node)
    except ShapeInferenceError:
        if not isinstance(graph, GraphContext):
            raise
        graph.set_dtype(output, dtype)
        graph.set_shape(output, shape)
        return
    if output_dtype != dtype:
        raise UnsupportedOpError(
            f"{node.op_type} output {output} must be {dtype.onnx_name}, "
            f"got {output_dtype.onnx_name}"
        )
    output_shape = value_shape(graph, output, node)
    if output_shape != shape:
        raise ShapeInferenceError(
            f"{node.op_type} output {output} shape must be {shape}, got {output_shape}"
        )


def optional_name(names: Sequence[str], index: int) -> str | None:
    if index >= len(names):
        return None
    name = names[index]
    return name or None


def resolve_int_list_from_value(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None = None,
) -> list[int] | None:
    return _shape_values_from_input(graph, name, node)


def resolve_numeric_list_from_value(
    graph: Graph | GraphContext,
    name: str,
    node: Node | None = None,
) -> list[LiteralValue] | None:
    return _numeric_values_from_input(graph, name, node)


def value_has_dim_params(
    graph: Graph | GraphContext,
    name: str,
) -> bool:
    return any(graph.find_value(name).tensor_type.dim_params)


def value_dim_params(
    graph: Graph | GraphContext,
    name: str,
) -> tuple[str | None, ...]:
    value = graph.find_value(name)
    if not isinstance(value.type, TensorType):
        raise UnsupportedOpError(f"Unsupported non-tensor value '{name}'.")
    return value.type.dim_params


def reconcile_shape_with_dim_params(
    expected_shape: tuple[int, ...],
    actual_shape: tuple[int, ...],
    dim_params: tuple[str | None, ...],
) -> tuple[int, ...] | None:
    if not expected_shape or not actual_shape:
        return None
    if len(expected_shape) != len(actual_shape):
        return None
    for axis, (expected_dim, actual_dim) in enumerate(
        zip(expected_shape, actual_shape)
    ):
        dim_param = dim_params[axis] if axis < len(dim_params) else None
        if expected_dim != actual_dim and not dim_param:
            return None
    return actual_shape
