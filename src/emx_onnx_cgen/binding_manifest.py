"""Which C function and parameter carries which ONNX node and tensor.

The emitter fills this in for the functions it emitted (see
``CEmitter.emit_model_with_binding``); the unit specification
(``emx_onnx_cgen.unit_spec``) reads it. It only states the binding, never
what a function computes: that comes from the ONNX model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FunctionKind = Literal["model", "load", "unload", "node"]
Direction = Literal["in", "out", "inout"]
# tensor: an ONNX tensor (of the node, or a graph input/output of the model
# function); dim: a dim parameter; other: anything else (flags, counts, path).
Carries = Literal["tensor", "dim", "other"]
TensorRole = Literal["input", "output"]


@dataclass(frozen=True)
class ParamBinding:
    name: str
    # The declaration without name and array dims, e.g. ``const float``.
    c_type: str
    dims: tuple[str, ...]
    direction: Direction
    carries: Carries
    # carries == "tensor": input or output ``index`` of the node (node
    # function) or of the graph (model function); ``tensor`` is the name
    # of the tensor in the lowered model.
    role: TensorRole | None = None
    index: int | None = None
    tensor: str | None = None
    # carries == "dim": the dim parameter.
    dim: str | None = None


@dataclass(frozen=True)
class NodeCall:
    """One node whose call runs a node function, with its arguments."""

    index: int
    op_type: str
    name: str | None
    # Path of the ONNX node (see node_paths); None for a node emx created.
    origin: str | None
    params: tuple[ParamBinding, ...]


@dataclass(frozen=True)
class FunctionBinding:
    kind: FunctionKind
    name: str
    return_type: str
    params: tuple[ParamBinding, ...]
    # kind == "node": the node the function is named after first, then the
    # other nodes that call it (--share-node-functions).
    calls: tuple[NodeCall, ...] = ()


@dataclass(frozen=True)
class DimBinding:
    name: str
    lower_bound: int | None
    upper_bound: int | None


@dataclass(frozen=True)
class BindingManifest:
    model_function: str
    functions: tuple[FunctionBinding, ...]
    # Node functions in the order the model function calls them.
    call_order: tuple[str, ...]
    dims: tuple[DimBinding, ...] = ()
    # Constant arrays that <model>_load reads from the weight file.
    file_weights: tuple[str, ...] = ()
    # Whether <model>_load allocates heap buffers (temporaries, state,
    # weights) that <model>_unload frees.
    load_allocates: bool = False

    def function(self, name: str) -> FunctionBinding:
        for function in self.functions:
            if function.name == name:
                return function
        raise KeyError(name)

    def by_kind(self, kind: FunctionKind) -> tuple[FunctionBinding, ...]:
        return tuple(function for function in self.functions if function.kind == kind)
