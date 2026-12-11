"""Which C function and parameter carries which ONNX node and tensor.

The emitter fills this in for the functions it emitted (see
``CEmitter.emit_model_with_binding``); the unit specification
(``emx_onnx_cgen.unit_spec``) reads it. It only states the binding, never
what a function computes: that comes from the ONNX model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .ir.helper_calls import HelperArgument

# helper: a scalar function (``ref_scalar_*``) that other functions call.
FunctionKind = Literal["model", "load", "unload", "node", "helper"]
Direction = Literal["in", "out", "inout"]
# tensor: an ONNX tensor (of the node, or a graph input/output of the model
# function); dim: a dim parameter; other: anything else (flags, counts, path).
Carries = Literal["tensor", "dim", "other"]
TensorRole = Literal["input", "output"]


@dataclass(frozen=True)
class FoldedNode:
    """An ONNX node that a kernel computes while it reads an input
    (docs/tensor-views.md): it reads input ``input_index`` of the node and
    passes on output ``output_index``."""

    origin: str
    input_index: int
    output_index: int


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
    # role == "input" of a node function: the ONNX nodes, first to last,
    # that compute the input from ``tensor``. The function reads ``tensor``
    # in place of the input and computes them as it reads it.
    folded: tuple[FoldedNode, ...] = ()
    # role == "input" of a node function that writes an output in place of
    # the input (--tensor-views multi-write): the index of that output. The
    # parameter holds the input on entry and the output on return.
    in_place_output: int | None = None
    # role == "output" of a node function that writes the output into a part
    # of a larger tensor, a Concat or Pad output (--tensor-views multi-write): the
    # elements it writes (``c[i0][6 + i1]``). The parameter holds ``tensor``.
    part_of: str | None = None
    # role == "input" of a node function that reads the input from a part of
    # a larger tensor, a Concat or Pad output that the op computing the input wrote
    # it into (--tensor-views multi-write): the elements that hold it
    # (``c[i0][6 + i1]``), or the tensor that ``folded`` starts from. The
    # parameter holds ``tensor``.
    read_part: str | None = None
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
    # A Concat's inputs that the functions computing them write into its
    # output before the call (--tensor-views multi-write): they have no
    # parameter, and the function copies only the other inputs.
    inputs_in_place: tuple[int, ...] = ()


@dataclass(frozen=True)
class CodeGuarantees:
    """What emx guarantees about a function beyond the ONNX semantics."""

    # C types the kernel accumulates sums in (--fp32-accumulation-strategy,
    # --fp16-accumulation-strategy), and in which order, if it declares one.
    accumulation_types: tuple[str, ...] = ()
    accumulation_order: str | None = None
    # Whether the function or a function it calls allocates heap memory.
    allocates: bool = False
    # Whether it writes every output element once and never reads it;
    # None where emx states nothing (model, load and unload functions).
    writes_outputs_once: bool | None = None


@dataclass(frozen=True)
class HelperArguments:
    """What a node function passes to one helper (``OpBase.helper_calls``)."""

    helper: str
    arguments: tuple[HelperArgument, ...]
    # How the kernel computes them; ``{op_type}`` stands for the node's op type.
    reason: str


@dataclass(frozen=True)
class FunctionBinding:
    kind: FunctionKind
    name: str
    return_type: str
    params: tuple[ParamBinding, ...]
    # kind == "node": the node the function is named after first, then the
    # other nodes that call it (--share-node-functions).
    calls: tuple[NodeCall, ...] = ()
    # The helper functions its body calls, by name.
    helpers: tuple[str, ...] = ()
    # kind == "node": the arguments it passes to the helpers, where the op
    # declares them.
    helper_arguments: tuple[HelperArguments, ...] = ()
    guarantees: CodeGuarantees = CodeGuarantees()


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

    def callers(self, helper: str) -> tuple[str, ...]:
        """The functions whose body calls ``helper``, in binding order."""
        return tuple(
            function.name for function in self.functions if helper in function.helpers
        )
