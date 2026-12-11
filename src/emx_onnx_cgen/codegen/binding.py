"""Builds the binding manifest of an emitted model.

The function signatures are read back from the emitted C text, so that the
manifest names exactly the parameters the C code declares. Which tensor a
parameter carries follows from the arguments of the call in the model
function, which the emitter passes in positional order. Which helpers a
function calls and whether it allocates are read from the function bodies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

from ..binding_manifest import (
    BindingManifest,
    CodeGuarantees,
    DimBinding,
    FoldedNode,
    FunctionBinding,
    HelperArguments,
    NodeCall,
    ParamBinding,
)
from ..errors import CodegenError

_SIGNATURE_RE = re.compile(
    r"^(?:EMX_NODE_FN\s+|static\s+|inline\s+)*"
    r"(?P<ret>[A-Za-z_][\w ]*?[\s*]+)(?P<name>[A-Za-z_]\w*)\((?P<params>[^\n]*)\) \{$",
    re.MULTILINE,
)
_DIMS_RE = re.compile(r"^(?P<head>.*?)(?P<dims>(?:\[[^\]]*\])*)$", re.DOTALL)
_NAME_RE = re.compile(r"^(?P<type>.*?)(?P<name>[A-Za-z_]\w*)\s*$", re.DOTALL)
_ARRAY_POINTER_RE = re.compile(r"^(?P<type>.*)\(\s*\*\s*(?P<name>[A-Za-z_]\w*)\s*\)$")
_DIM_QUALIFIERS = ("restrict", "static", "const")
_HELPER_PREFIX = "ref_scalar_"
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_ALLOCATORS = frozenset({"malloc", "calloc", "realloc"})


@dataclass(frozen=True)
class CParam:
    name: str
    c_type: str
    dims: tuple[str, ...]

    @property
    def is_const(self) -> bool:
        return self.c_type.split()[0] == "const"

    @property
    def is_pointer(self) -> bool:
        return "*" in self.c_type


@dataclass(frozen=True)
class CSignature:
    name: str
    return_type: str
    params: tuple[CParam, ...]


@dataclass(frozen=True)
class NodeCallFacts:
    """What the emitter knows about the call of one node."""

    index: int
    function: str
    op_type: str
    name: str | None
    origin: str | None
    # Tensor names of the lowered node, in input/output order; for an input
    # that the kernel reads through folded ops, the tensor it reads.
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    # Per argument of the call (dims first): the lowered tensor it passes,
    # or None for a dim or anything else.
    arg_tensors: tuple[str | None, ...]
    # The C types the kernel asked for to accumulate in, and what the op
    # declares (OpBase.accumulation_order, OpBase.writes_outputs_once).
    accumulation_types: tuple[str, ...] = ()
    accumulation_order: str | None = None
    writes_outputs_once: bool = True
    helper_arguments: tuple[HelperArguments, ...] = ()
    # Per input index: the ONNX nodes that compute the input from the tensor
    # in ``inputs`` (``ParamBinding.folded``); absent if there are none.
    folded: Mapping[int, tuple[FoldedNode, ...]] = field(default_factory=dict)
    # Per input index: the output that the kernel writes into the parameter
    # of that input (``ParamBinding.in_place_output``).
    in_place: Mapping[int, int] = field(default_factory=dict)
    # Per output index: the elements of the tensor in ``outputs`` that the
    # kernel writes the output into (``ParamBinding.part_of``).
    output_parts: Mapping[int, str] = field(default_factory=dict)
    # Per input index: the elements of the tensor in ``inputs`` that hold the
    # input, or the tensor its folded nodes start from
    # (``ParamBinding.read_part``).
    input_parts: Mapping[int, str] = field(default_factory=dict)
    # ``NodeCall.inputs_in_place``.
    inputs_in_place: tuple[int, ...] = ()


@dataclass(frozen=True)
class BindingFacts:
    model_function: str
    load_function: str
    unload_function: str
    # Graph inputs and outputs of the lowered model, keyed by C name.
    input_params: Mapping[str, tuple[int, str]]
    output_params: Mapping[str, tuple[int, str]]
    dim_order: tuple[str, ...]
    dim_bounds: Mapping[str, tuple[int | None, int | None]]
    node_calls: tuple[NodeCallFacts, ...]
    file_weights: tuple[str, ...]
    load_allocates: bool


def parse_signatures(text: str) -> dict[str, CSignature]:
    """The function definitions of a C file, by name."""
    signatures: dict[str, CSignature] = {}
    for match in _SIGNATURE_RE.finditer(text):
        params_text = match["params"].strip()
        params = (
            ()
            if params_text in ("", "void")
            else tuple(parse_param(part) for part in split_params(params_text))
        )
        signatures[match["name"]] = CSignature(
            name=match["name"],
            return_type=match["ret"].strip(),
            params=params,
        )
    return signatures


def split_params(params: str) -> list[str]:
    """Split a C parameter list at its top-level commas."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in params:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if current:
        parts.append("".join(current).strip())
    return parts


def parse_param(text: str) -> CParam:
    """``const float x[restrict 2][3]`` -> name x, type const float, dims 2, 3."""
    match = _DIMS_RE.match(text.strip())
    if match is None:
        raise CodegenError(f"Cannot parse C parameter {text!r}")
    head = match["head"].strip()
    dims = tuple(
        " ".join(word for word in dim.split() if word not in _DIM_QUALIFIERS).strip()
        for dim in re.findall(r"\[([^\]]*)\]", match["dims"])
    )
    array_pointer = _ARRAY_POINTER_RE.match(head)
    if array_pointer is not None:
        return CParam(
            name=array_pointer["name"],
            c_type=f"{array_pointer['type'].strip()} (*)",
            dims=dims,
        )
    named = _NAME_RE.match(head)
    if named is None or not named["type"].strip():
        raise CodegenError(f"Cannot parse C parameter {text!r}")
    return CParam(name=named["name"], c_type=named["type"].strip(), dims=dims)


def build_binding_manifest(text: str, facts: BindingFacts) -> BindingManifest:
    signatures = parse_signatures(text)
    bodies = CallGraph(function_bodies(text))
    functions = [
        bodies.annotate(
            _model_function(_signature(signatures, facts.model_function), facts)
        ),
        bodies.annotate(
            _plain_function(_signature(signatures, facts.load_function), "load")
        ),
        bodies.annotate(
            _plain_function(_signature(signatures, facts.unload_function), "unload")
        ),
    ]
    calls_by_function: dict[str, list[NodeCallFacts]] = {}
    for call in facts.node_calls:
        calls_by_function.setdefault(call.function, []).append(call)
    for name, calls in calls_by_function.items():
        signature = _signature(signatures, name)
        node_calls = tuple(_node_call(signature, call, facts) for call in calls)
        # Shared functions have the same code, so the first call stands for all.
        first = calls[0]
        functions.append(
            bodies.annotate(
                FunctionBinding(
                    kind="node",
                    name=name,
                    return_type=signature.return_type,
                    params=node_calls[0].params,
                    calls=node_calls,
                    helper_arguments=first.helper_arguments,
                    guarantees=CodeGuarantees(
                        accumulation_types=first.accumulation_types,
                        accumulation_order=first.accumulation_order,
                        writes_outputs_once=first.writes_outputs_once,
                    ),
                )
            )
        )
    # Only the helpers the generated functions use (not e.g. the testbench).
    used = bodies.reachable([function.name for function in functions])
    for name in sorted(used):
        if name.startswith(_HELPER_PREFIX) and name in signatures:
            functions.append(bodies.annotate(_helper_function(signatures[name])))
    return BindingManifest(
        model_function=facts.model_function,
        functions=tuple(functions),
        call_order=tuple(call.function for call in facts.node_calls),
        dims=tuple(
            DimBinding(name, *facts.dim_bounds.get(name, (None, None)))
            for name in facts.dim_order
        ),
        file_weights=facts.file_weights,
        load_allocates=facts.load_allocates,
    )


def _signature(signatures: Mapping[str, CSignature], name: str) -> CSignature:
    signature = signatures.get(name)
    if signature is None:
        raise CodegenError(
            f"Binding manifest: no definition of function {name!r} in the emitted code"
        )
    return signature


def _plain_direction(param: CParam) -> str:
    if param.is_const:
        return "in"
    if param.is_pointer or param.dims:
        return "out"
    return "in"


def _plain_function(signature: CSignature, kind: str) -> FunctionBinding:
    return FunctionBinding(
        kind=kind,  # type: ignore[arg-type]
        name=signature.name,
        return_type=signature.return_type,
        params=tuple(
            ParamBinding(
                name=param.name,
                c_type=param.c_type,
                dims=param.dims,
                direction=_plain_direction(param),  # type: ignore[arg-type]
                carries="other",
            )
            for param in signature.params
        ),
    )


def _helper_function(signature: CSignature) -> FunctionBinding:
    return FunctionBinding(
        kind="helper",
        name=signature.name,
        return_type=signature.return_type,
        params=tuple(
            ParamBinding(
                name=param.name,
                c_type=param.c_type,
                dims=param.dims,
                direction="in",
                carries="other",
            )
            for param in signature.params
        ),
    )


def _model_function(signature: CSignature, facts: BindingFacts) -> FunctionBinding:
    params: list[ParamBinding] = []
    dims = set(facts.dim_order)
    for param in signature.params:
        if param.name in dims:
            params.append(
                ParamBinding(
                    name=param.name,
                    c_type=param.c_type,
                    dims=param.dims,
                    direction="in",
                    carries="dim",
                    dim=param.name,
                )
            )
            continue
        for role, table in (
            ("input", facts.input_params),
            ("output", facts.output_params),
        ):
            entry = table.get(param.name)
            if entry is not None:
                index, tensor = entry
                params.append(
                    ParamBinding(
                        name=param.name,
                        c_type=param.c_type,
                        dims=param.dims,
                        direction="in" if role == "input" else "out",
                        carries="tensor",
                        role=role,  # type: ignore[arg-type]
                        index=index,
                        tensor=tensor,
                    )
                )
                break
        else:
            params.append(
                ParamBinding(
                    name=param.name,
                    c_type=param.c_type,
                    dims=param.dims,
                    direction=_plain_direction(param),  # type: ignore[arg-type]
                    carries="other",
                )
            )
    return FunctionBinding(
        kind="model",
        name=signature.name,
        return_type=signature.return_type,
        params=tuple(params),
    )


def _node_call(
    signature: CSignature, call: NodeCallFacts, facts: BindingFacts
) -> NodeCall:
    if len(signature.params) != len(call.arg_tensors):
        raise CodegenError(
            f"Binding manifest: function {signature.name} declares "
            f"{len(signature.params)} parameters, but the call of node "
            f"{call.index} ({call.op_type}) passes {len(call.arg_tensors)}"
        )
    used: set[tuple[str, int]] = set()
    params: list[ParamBinding] = []
    dim_count = len(facts.dim_order)
    for position, (param, tensor) in enumerate(zip(signature.params, call.arg_tensors)):
        if position < dim_count:
            params.append(
                ParamBinding(
                    name=param.name,
                    c_type=param.c_type,
                    dims=param.dims,
                    direction="in",
                    carries="dim",
                    dim=facts.dim_order[position],
                )
            )
            continue
        slot = _tensor_slot(tensor, call, used)
        if slot is None:
            params.append(
                ParamBinding(
                    name=param.name,
                    c_type=param.c_type,
                    dims=param.dims,
                    direction=_plain_direction(param),  # type: ignore[arg-type]
                    carries="other",
                )
            )
            continue
        used.add(slot)
        role, index = slot
        if role == "output":
            direction = "out"
        elif index in call.in_place:
            direction = "inout"
        else:
            # A kernel that updates its input in place declares it writable.
            direction = "in" if param.is_const or not param.dims else "inout"
        params.append(
            ParamBinding(
                name=param.name,
                c_type=param.c_type,
                dims=param.dims,
                direction=direction,  # type: ignore[arg-type]
                carries="tensor",
                role=role,  # type: ignore[arg-type]
                index=index,
                tensor=tensor,
                folded=call.folded.get(index, ()) if role == "input" else (),
                in_place_output=call.in_place.get(index) if role == "input" else None,
                part_of=call.output_parts.get(index) if role == "output" else None,
                read_part=call.input_parts.get(index) if role == "input" else None,
            )
        )
    return NodeCall(
        index=call.index,
        op_type=call.op_type,
        name=call.name,
        origin=call.origin,
        params=tuple(params),
        inputs_in_place=call.inputs_in_place,
    )


def _tensor_slot(
    tensor: str | None, call: NodeCallFacts, used: set[tuple[str, int]]
) -> tuple[str, int] | None:
    """The first input, else output, of the node that passes ``tensor``."""
    if tensor is None:
        return None
    for role, names in (("input", call.inputs), ("output", call.outputs)):
        for index, name in enumerate(names):
            if name == tensor and (role, index) not in used:
                return role, index
    return None


def arg_tensor_names(
    args: Sequence[str], reverse_name_map: Mapping[str, str]
) -> tuple[str | None, ...]:
    """The lowered tensor name behind each C argument, or None."""
    names: list[str | None] = []
    for arg in args:
        plain = arg.lstrip("&")
        names.append(reverse_name_map.get(plain))
    return tuple(names)


def function_bodies(text: str) -> dict[str, str]:
    """The body of every function definition, by name, without the braces.

    Comments and string or character literals in the body are blanked out,
    so that neither their braces nor names in them count.
    """
    code = _blank_comments_and_literals(text)
    bodies: dict[str, str] = {}
    for match in _SIGNATURE_RE.finditer(text):
        end = _closing_brace(code, match.end())
        bodies[match["name"]] = code[match.end() : end]
    return bodies


def _blank_comments_and_literals(text: str) -> str:
    """``text`` with comments and literals replaced by spaces (same length,
    newlines kept)."""
    chars = list(text)
    index = 0
    while index < len(text):
        if text.startswith("/*", index):
            stop = text.find("*/", index + 2)
            stop = len(text) if stop < 0 else stop + 2
        elif text.startswith("//", index):
            stop = text.find("\n", index)
            stop = len(text) if stop < 0 else stop
        elif text[index] in "\"'":
            quote = text[index]
            stop = index + 1
            while stop < len(text) and text[stop] != quote:
                stop += 2 if text[stop] == "\\" else 1
            stop = min(stop + 1, len(text))
        else:
            index += 1
            continue
        for position in range(index, stop):
            if chars[position] != "\n":
                chars[position] = " "
        index = stop
    return "".join(chars)


def _closing_brace(code: str, start: int) -> int:
    """The index of the brace that closes the block opened before ``start``."""
    depth = 1
    for index in range(start, len(code)):
        if code[index] == "{":
            depth += 1
        elif code[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    raise CodegenError(
        "Binding manifest: unbalanced braces in the emitted code. Hint: this "
        "is a bug in emx-onnx-cgen; compile without --spec-out meanwhile"
    )


class CallGraph:
    """Which defined functions a function calls, and whether it allocates."""

    def __init__(self, bodies: Mapping[str, str]) -> None:
        self._calls = {
            name: tuple(dict.fromkeys(_CALL_RE.findall(body)))
            for name, body in bodies.items()
        }
        self._allocates: dict[str, bool] = {}

    def helpers(self, name: str) -> tuple[str, ...]:
        return tuple(
            callee
            for callee in self._calls.get(name, ())
            if callee.startswith(_HELPER_PREFIX) and callee in self._calls
        )

    def reachable(self, roots: Sequence[str]) -> set[str]:
        """The defined functions that ``roots`` call, directly or not,
        including the roots."""
        seen: set[str] = set()
        stack = [root for root in roots if root in self._calls]
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            stack.extend(
                callee for callee in self._calls[name] if callee in self._calls
            )
        return seen

    def allocates(self, name: str) -> bool:
        """Whether the function or a defined function it calls calls an
        allocator."""
        if name not in self._allocates:
            self._allocates[name] = any(
                callee in _ALLOCATORS
                for reached in self.reachable((name,))
                for callee in self._calls[reached]
            )
        return self._allocates[name]

    def annotate(self, function: FunctionBinding) -> FunctionBinding:
        return replace(
            function,
            helpers=self.helpers(function.name),
            guarantees=replace(
                function.guarantees, allocates=self.allocates(function.name)
            ),
        )
