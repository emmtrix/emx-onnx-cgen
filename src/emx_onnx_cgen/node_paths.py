"""Stable paths of the nodes of an ONNX model.

A path names a node of the model as the user wrote it, also after the import
has inlined subgraphs or unrolled loops: ``<node>`` for a node of the main
graph, ``<parent>/<attribute>/<node>`` for a node of a subgraph (e.g.
``/If_0/then_branch/Add``) and ``<call>/<node>`` for a node of the body of a
model-local function at one call site. ``<node>`` is the node name if it is
set and unique among its siblings, otherwise ``<name or op type>#<index>``.

The import stamps every node with its path (``NODE_PATH_KEY`` in the node's
``metadata_props``) before it rewrites the model, so that the nodes it copies
keep it; nodes it creates have none. The unit specification
(``emx_onnx_cgen.unit_spec``) enumerates the same paths from the original
model.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterator, Sequence

import onnx

NODE_PATH_KEY = "emx_onnx_cgen.node_path"


def node_segments(nodes: Sequence[onnx.NodeProto]) -> list[str]:
    """The path segment of every node of one graph or function body."""
    counts = Counter(node.name for node in nodes if node.name)
    return [
        node.name
        if node.name and counts[node.name] == 1
        else f"{node.name or node.op_type}#{index}"
        for index, node in enumerate(nodes)
    ]


def iter_node_paths(
    nodes: Sequence[onnx.NodeProto],
    functions: Sequence[onnx.FunctionProto] = (),
    prefix: str = "",
) -> Iterator[tuple[str, onnx.NodeProto]]:
    """Every node with its path, depth first, subgraphs after their node.

    ``functions`` are the model-local functions; the body of a function is
    listed for every node that calls it.
    """
    by_key = {(function.domain, function.name): function for function in functions}
    yield from _iter_paths(nodes, by_key, prefix, frozenset())


def _iter_paths(
    nodes: Sequence[onnx.NodeProto],
    functions: dict[tuple[str, str], onnx.FunctionProto],
    prefix: str,
    active: frozenset[tuple[str, str]],
) -> Iterator[tuple[str, onnx.NodeProto]]:
    for segment, node in zip(node_segments(nodes), nodes):
        path = f"{prefix}{segment}"
        yield path, node
        for attr in node.attribute:
            graphs: list[onnx.GraphProto] = []
            if attr.type == onnx.AttributeProto.GRAPH:
                graphs = [attr.g]
            elif attr.type == onnx.AttributeProto.GRAPHS:
                graphs = list(attr.graphs)
            for graph_index, graph in enumerate(graphs):
                name = attr.name if len(graphs) == 1 else f"{attr.name}#{graph_index}"
                yield from _iter_paths(graph.node, functions, f"{path}/{name}/", active)
        key = (node.domain, node.op_type)
        function = functions.get(key)
        # A recursive function call has no finite expansion; ONNX forbids it.
        if function is not None and key not in active:
            yield from _iter_paths(function.node, functions, f"{path}/", active | {key})


def stamp_node_paths(model: onnx.ModelProto) -> None:
    """Record the path of every node of the main graph and its subgraphs.

    The bodies of model-local functions are not stamped: a body is shared by
    all its call sites, so its nodes have no path of their own.
    """
    for path, node in iter_node_paths(model.graph.node):
        clear_node_path(node)
        entry = node.metadata_props.add()
        entry.key = NODE_PATH_KEY
        entry.value = path


def node_path(node: onnx.NodeProto) -> str | None:
    """The path stamped on ``node``, or None for a node the import created."""
    for entry in node.metadata_props:
        if entry.key == NODE_PATH_KEY:
            return entry.value
    return None


def clear_node_path(node: onnx.NodeProto) -> None:
    """Drop the path of a node that no longer computes what the model says.

    For rewrites that change a node's semantics in place (e.g. Conv padding
    moved into a Pad node): the node then has no counterpart in the model.
    """
    kept = [entry for entry in node.metadata_props if entry.key != NODE_PATH_KEY]
    if len(kept) == len(node.metadata_props):
        return
    copies = []
    for entry in kept:
        copy = onnx.StringStringEntryProto()
        copy.CopyFrom(entry)
        copies.append(copy)
    del node.metadata_props[:]
    node.metadata_props.extend(copies)


def strip_node_paths(model: onnx.ModelProto) -> None:
    """Remove the paths that ``stamp_node_paths`` recorded."""
    for _, node in iter_node_paths(model.graph.node):
        clear_node_path(node)
