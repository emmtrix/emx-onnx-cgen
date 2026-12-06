"""Reads a transposed constant MatMul operand in place instead of copying it.

Exports with tied embeddings feed the LM head with ``Transpose(W)`` of the
embedding matrix (often quantized: ``DequantizeLinear(Transpose(W_q))``). The
transpose of a constant runs on every call and copies the whole matrix, and
folding it doubles the weights when ``W`` has other users (the embedding
lookup). The pass drops the Transpose and lets the MatMul index ``W`` with
swapped axes (``com.microsoft.FusedMatMul`` with ``transA``/``transB``), the
same rewrite as ONNX Runtime's MatMul-Transpose fusion.

Only constant operands are rewritten: for them the copy is pure overhead on
data that never changes. And only when the other operand has few rows (a
decode step, a single vector): the transposed read ``W[j][k]`` turns the
MatMul into dot products that compilers do not vectorize without reordering
the sum, a cost per row, whereas the copy costs the same for any number of
rows. For Qwen2.5-0.5B (151936 x 896) the copy took ~390 ms, the slower
kernel ~26 ms per row. A DequantizeLinear between Transpose and MatMul is
kept but moved before the transpose; per-tensor and per-axis quantization
commute with it (the axis is mapped through ``perm``), blocked quantization
would need transposed scales and is left alone.
"""

from __future__ import annotations

from collections import Counter

import onnx
from onnx import helper

_DEFAULT_DOMAINS = ("", "ai.onnx")
_MICROSOFT_DOMAIN = "com.microsoft"
_FLOAT_TYPES = (
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.DOUBLE,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.BFLOAT16,
)
_TRANSPOSE_ATTRIBUTES = ("transA", "transB")
# Rows (all dims but K) of the other operand up to which reading in place beats
# the copy; see the module docstring.
_MAX_OTHER_ROWS = 8


def _attribute(node: onnx.NodeProto, name: str) -> object | None:
    for attr in node.attribute:
        if attr.name == name:
            return helper.get_attribute_value(attr)
    return None


def _use_counts(graph: onnx.GraphProto) -> Counter[str]:
    counts: Counter[str] = Counter(output.name for output in graph.output)

    def count(nodes) -> None:
        for node in nodes:
            counts.update(name for name in node.input if name)
            # Subgraphs may read outer-scope values without listing them.
            for attr in node.attribute:
                if attr.HasField("g"):
                    count(attr.g.node)
                for sub_graph in attr.graphs:
                    count(sub_graph.node)

    count(graph.node)
    return counts


class _Rewriter:
    def __init__(self, graph: onnx.GraphProto) -> None:
        self._graph = graph
        self._initializers = {init.name: init for init in graph.initializer}
        self._producers = {
            output: node for node in graph.node for output in node.output if output
        }
        self._uses = _use_counts(graph)
        self._value_infos = {
            value.name: value
            for value in (*graph.input, *graph.value_info, *graph.output)
        }
        self._names = set(self._producers) | set(self._initializers)
        self._graph_inputs = {value.name for value in graph.input}
        self._names.update(self._graph_inputs)
        self.removed_nodes: list[onnx.NodeProto] = []
        self.dropped_values: set[str] = set()
        self.new_value_infos: list[onnx.ValueInfoProto] = []

    def _single_use_producer(self, name: str, op_type: str) -> onnx.NodeProto | None:
        node = self._producers.get(name)
        if (
            node is None
            or node.op_type != op_type
            or node.domain not in _DEFAULT_DOMAINS
        ):
            return None
        return node if self._uses[name] == 1 else None

    def _swapped_constant(self, transpose: onnx.NodeProto) -> onnx.TensorProto | None:
        """The constant input of a Transpose that swaps exactly its last two axes."""
        source = self._initializers.get(transpose.input[0])
        # An initializer that is also a graph input can be overridden by the caller.
        if source is None or source.name in self._graph_inputs or len(source.dims) < 2:
            return None
        rank = len(source.dims)
        perm = _attribute(transpose, "perm")
        perm = list(perm) if perm is not None else list(reversed(range(rank)))
        if perm != [*range(rank - 2), rank - 1, rank - 2]:
            return None
        return source

    def _dequantize_axis(
        self, dequantize: onnx.NodeProto, rank: int
    ) -> int | None | bool:
        """The axis after moving the DequantizeLinear before the transpose.

        ``None`` for per-tensor quantization (no axis to map), ``False`` if
        the quantization does not commute with the transpose.
        """
        block_size = _attribute(dequantize, "block_size")
        if block_size:
            return False
        scale = self._initializers.get(dequantize.input[1])
        if scale is None:
            return False
        if len(scale.dims) == 0 or (len(scale.dims) == 1 and scale.dims[0] == 1):
            return None
        if len(scale.dims) != 1:
            return False
        axis = _attribute(dequantize, "axis")
        axis = 1 if axis is None else int(axis)
        if axis < 0:
            axis += rank
        perm = [*range(rank - 2), rank - 1, rank - 2]
        return perm[axis]

    def _unique_name(self, base: str) -> str:
        name = base
        suffix = 1
        while name in self._names:
            name = f"{base}_{suffix}"
            suffix += 1
        self._names.add(name)
        return name

    def _few_rows(self, name: str, k_axis: int) -> bool:
        """Whether the static non-K extent of ``name`` is at most _MAX_OTHER_ROWS."""
        value = self._value_infos.get(name)
        initializer = self._initializers.get(name)
        if initializer is not None:
            dims = list(initializer.dims)
        elif value is not None and value.type.tensor_type.HasField("shape"):
            shape_dims = value.type.tensor_type.shape.dim
            if not all(dim.HasField("dim_value") for dim in shape_dims):
                return False
            dims = [dim.dim_value for dim in shape_dims]
        else:
            return False
        if len(dims) > 1:
            del dims[k_axis]
        else:
            dims = []
        rows = 1
        for dim in dims:
            rows *= dim
        return rows <= _MAX_OTHER_ROWS

    def _fuse_operand(self, matmul: onnx.NodeProto, index: int) -> bool:
        operand = matmul.input[index]
        # K is the last axis of A and the second to last of B (the only axis of
        # a vector).
        other = matmul.input[1 - index]
        if not self._few_rows(other, -1 if index == 1 else -2):
            return False
        dequantize = self._single_use_producer(operand, "DequantizeLinear")
        transposed = dequantize.input[0] if dequantize is not None else operand
        transpose = self._single_use_producer(transposed, "Transpose")
        if transpose is None:
            return False
        source = self._swapped_constant(transpose)
        if source is None:
            return False
        if dequantize is None:
            matmul.input[index] = source.name
        else:
            axis = self._dequantize_axis(dequantize, len(source.dims))
            elem_type = self._elem_type(dequantize.output[0])
            if axis is False or elem_type is None:
                return False
            if axis is not None:
                for attr in dequantize.attribute:
                    if attr.name == "axis":
                        attr.i = axis
                        break
                else:
                    dequantize.attribute.append(helper.make_attribute("axis", axis))
            dequantized = self._unique_name(f"{source.name}_dequantized")
            self.dropped_values.add(dequantize.output[0])
            dequantize.input[0] = source.name
            dequantize.output[0] = dequantized
            matmul.input[index] = dequantized
            self.new_value_infos.append(
                helper.make_tensor_value_info(dequantized, elem_type, list(source.dims))
            )
        self.removed_nodes.append(transpose)
        self.dropped_values.add(transpose.output[0])
        matmul.attribute.append(helper.make_attribute(_TRANSPOSE_ATTRIBUTES[index], 1))
        return True

    def _elem_type(self, name: str) -> int | None:
        value = self._value_infos.get(name)
        if value is None or not value.type.HasField("tensor_type"):
            return None
        elem_type = value.type.tensor_type.elem_type
        return elem_type or None

    def rewrite(self, matmul: onnx.NodeProto) -> bool:
        if matmul.op_type != "MatMul" or matmul.domain not in _DEFAULT_DOMAINS:
            return False
        if self._elem_type(matmul.output[0]) not in _FLOAT_TYPES:
            return False
        fused = [self._fuse_operand(matmul, index) for index in range(2)]
        if not any(fused):
            return False
        matmul.op_type = "FusedMatMul"
        matmul.domain = _MICROSOFT_DOMAIN
        return True


def _ensure_microsoft_opset(model: onnx.ModelProto) -> None:
    if any(opset.domain == _MICROSOFT_DOMAIN for opset in model.opset_import):
        return
    model.opset_import.append(helper.make_opsetid(_MICROSOFT_DOMAIN, 1))


def fuse_constant_transposes_into_matmul(
    model: onnx.ModelProto,
) -> tuple[onnx.ModelProto, bool]:
    """Rewrites ``MatMul`` with a transposed constant operand in place.

    Expects a shape-inferred model (the MatMul output type decides whether
    FusedMatMul, which is float-only, can take over).
    """
    graph = model.graph
    rewriter = _Rewriter(graph)
    changed = False
    for node in graph.node:
        changed |= rewriter.rewrite(node)
    if not changed:
        return model, False
    removed = {id(node) for node in rewriter.removed_nodes}
    kept_nodes = [node for node in graph.node if id(node) not in removed]
    del graph.node[:]
    graph.node.extend(kept_nodes)
    kept_infos = [
        info for info in graph.value_info if info.name not in rewriter.dropped_values
    ]
    del graph.value_info[:]
    graph.value_info.extend(kept_infos)
    graph.value_info.extend(rewriter.new_value_infos)
    _ensure_microsoft_opset(model)
    return model, True
