"""Legacy layouts of contrib op inputs, rewritten to the documented ones at import.

Older ONNX Runtime schemas and exporters give the per-block ``scales`` and
``zero_points`` of ``MatMulNBits`` as 1-D tensors (``[N * k_blocks]``); the
current schema documents them as ``(N, k_blocks)`` and the kernels index them
with one subscript per axis. Both describe the same row-major data, so a 1-D
initializer only gets the 2-D dims. Tensors that the caller passes (graph
inputs) or that other nodes read keep their shape; the lowering rejects them if
they span more than one block.
"""

from __future__ import annotations

import math
from collections import Counter

import onnx
from onnx import helper

_MICROSOFT_DOMAIN = "com.microsoft"
_SCALES_INPUT = 2
_ZERO_POINTS_INPUT = 3
_PACKED_ZERO_POINT_TYPES = (onnx.TensorProto.UINT8, onnx.TensorProto.INT8)


def reshape_flat_matmul_nbits_params(model: onnx.ModelProto) -> None:
    """Give 1-D ``scales``/``zero_points`` initializers of ``MatMulNBits`` nodes
    the documented 2-D shape, in place (also in subgraphs)."""
    _reshape_graph(model.graph)


def _reshape_graph(graph: onnx.GraphProto) -> None:
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    interface = {value.name for value in (*graph.input, *graph.output)}
    uses = _uses(graph)
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("g"):
                _reshape_graph(attr.g)
            for sub_graph in attr.graphs:
                _reshape_graph(sub_graph)
        if node.op_type != "MatMulNBits" or node.domain != _MICROSOFT_DOMAIN:
            continue
        for index in (_SCALES_INPUT, _ZERO_POINTS_INPUT):
            name = node.input[index] if index < len(node.input) else ""
            tensor = initializers.get(name)
            if tensor is None or name in interface or uses[name] != 1:
                continue
            n = _attribute(node, "N", 0)
            columns = _block_columns(
                node,
                packed=index == _ZERO_POINTS_INPUT
                and tensor.data_type in _PACKED_ZERO_POINT_TYPES,
            )
            if len(tensor.dims) == 1 and tensor.dims[0] == n * columns:
                tensor.dims[:] = [n, columns]
                _drop_value_info(graph, name)


def _uses(graph: onnx.GraphProto) -> Counter[str]:
    """How often each name is read in `graph`, its subgraphs included (they may
    read an initializer of the outer graph)."""
    uses: Counter[str] = Counter()
    for node in graph.node:
        uses.update(name for name in node.input if name)
        for attr in node.attribute:
            for sub_graph in (*([attr.g] if attr.HasField("g") else []), *attr.graphs):
                uses.update(_uses(sub_graph))
    return uses


def _block_columns(node: onnx.NodeProto, *, packed: bool) -> int:
    """The second dim of the documented shape: one value per block, or `bits`
    per block packed into bytes (uint8 zero points)."""
    k_blocks = math.ceil(_attribute(node, "K", 0) / _attribute(node, "block_size", 1))
    if not packed:
        return k_blocks
    return math.ceil(k_blocks * _attribute(node, "bits", 4) / 8)


def _attribute(node: onnx.NodeProto, name: str, default: int) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(helper.get_attribute_value(attr))
    return default


def _drop_value_info(graph: onnx.GraphProto, name: str) -> None:
    """Remove the stale 1-D value info, so that shape inference takes the dims
    of the initializer."""
    kept = [value for value in graph.value_info if value.name != name]
    if len(kept) != len(graph.value_info):
        del graph.value_info[:]
        graph.value_info.extend(kept)
