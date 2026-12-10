from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import math
from math import prod
from pathlib import Path
import functools
import re
import struct
from types import CodeType
from typing import (
    AbstractSet,
    Any,
    Callable,
    Iterable,
    Mapping,
    Sequence,
    TypeVar,
    cast,
    overload,
)

from jinja2 import (
    BytecodeCache,
    Environment,
    FileSystemLoader,
    PackageLoader,
    Template,
    select_autoescape,
)
from jinja2.bccache import Bucket
import numpy as np
import sympy
from onnx import GraphProto

from ..dim_params import expression_symbols, parse_dim_param
from ..binding_manifest import BindingManifest, FoldedNode, HelperArguments
from ..errors import CodegenError, CompilerError
from .binding import (
    BindingFacts,
    NodeCallFacts,
    arg_tensor_names,
    build_binding_manifest,
    split_params,
)
from .memory_report import MEMORY_TITLE, MemoryReport, TemporaryMemory
from .temp_pool import PoolPlan, PoolRequest, live_ranges, plan_temp_pool
from .image_decoder_libs import (
    DEFAULT_IMAGE_DECODER_LIBS,
    IMAGE_DECODER_LIBRARIES,
    STB_FORMAT_DEFINES,
    image_decoder_function_name,
    resolve_image_decoder_plan,
)
from ..testbench_output_format import parse_testbench_output_format
from ..sequence_shape_hints import SequenceElementShapeHint
from .dim_spelling import (
    DimSpelling,
    derived_dim_size,
    is_derived_dim_text,
    spell_dim_params,
)
from ..ir.op_base import (
    OpBase,
    CodegenDim,
    EmitContext,
    runtime_dim_name,
)
from ..ir.axis_loops import ElementLoopNest
from ..ir.tensor_param import TensorParam
from ..ir.tensor_view import (
    TensorView,
    input_views,
    seen_dim_names,
    seen_shape,
    view_keys,
)
from ..ir.op_context import OpContext
from ..ir.model import SequenceType, TensorType, ValueType
from ..ir.state import StateBinding, index_input_bounds
from ..testbench import FileTestbenchInput, StateTestbenchData
from ..ir.ops import (
    ImageDecoderOp,
    IfOptionalSequenceConstOp,
    LoopSequenceInsertOp,
    LoopSequenceMapOp,
    SequenceConstructOp,
    SequenceEmptyOp,
    SequenceEraseOp,
    SequenceIdentityOp,
    SequenceInsertOp,
    ReduceOp,
    SplitToSequenceOp,
    TreeEnsembleClassifierOp,
    TransposeOp,
)
from shared.scalar_functions import (
    ScalarFunction,
    ScalarFunctionKey,
    ScalarFunctionRegistry,
)
from shared.fft_kernel_registry import FFTKernelRegistry
from shared.scalar_types import ScalarFunctionError, ScalarType


def _strip_c_string_literals(line: str) -> str:
    sanitized: list[str] = []
    in_string = False
    in_char = False
    escape = False
    for char in line:
        if escape:
            escape = False
            if not (in_string or in_char):
                sanitized.append(char)
            continue
        if in_string:
            if char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if in_char:
            if char == "\\":
                escape = True
            elif char == "'":
                in_char = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "'":
            in_char = True
            continue
        sanitized.append(char)
    return "".join(sanitized)


_C_CONTROL_HEADER_RE = re.compile(r"^(?:\}\s*)?(?:else\s+)?(?:if|for|while)\b")
_C_ELSE_RE = re.compile(r"^(?:\}\s*)?else$")


class _CIndentFormatter:
    """Re-indents C source by its block structure.

    The level of a line is the depth of the enclosing ``{}`` blocks, plus one
    for each pending body of an ``if`` / ``for`` / ``while`` / ``else`` written
    without braces, plus one for a line continuing an open parenthesis.
    Continuation lines of a block comment keep the leading space before ``*``.
    """

    def __init__(self, indent: str) -> None:
        self._indent = indent
        self._brace_level = 0
        self._paren_depth = 0
        self._in_comment = False
        self._in_control_header = False
        # Brace level of each control statement whose body (one statement,
        # no braces) has not ended yet.
        self._braceless_bodies: list[int] = []

    def format(self, source: str) -> str:
        return "\n".join(self._format_line(line) for line in source.splitlines())

    def _format_line(self, line: str) -> str:
        stripped = line.lstrip()
        if not stripped:
            return ""
        if self._in_comment:
            return self._format_comment_line(stripped)
        if stripped.startswith("#"):
            return stripped
        if stripped.startswith("}"):
            self._brace_level = max(self._brace_level - 1, 0)
        if stripped.startswith("{") and self._body_pending_at_level():
            # A brace on its own line opens the pending body itself.
            self._braceless_bodies.pop()
        continuation = self._paren_depth > 0 and not stripped.startswith(")")
        level = (
            self._brace_level + len(self._braceless_bodies) + (1 if continuation else 0)
        )
        self._track(stripped)
        return f"{self._indent * level}{stripped}"

    def _format_comment_line(self, stripped: str) -> str:
        if "*/" in stripped:
            self._in_comment = False
        level = self._brace_level + len(self._braceless_bodies)
        prefix = " " if stripped.startswith("*") else ""
        return f"{self._indent * level}{prefix}{stripped}"

    def _body_pending_at_level(self) -> bool:
        return (
            bool(self._braceless_bodies)
            and self._braceless_bodies[-1] == self._brace_level
        )

    def _track(self, stripped: str) -> None:
        code = _strip_c_string_literals(stripped)
        comment_start = code.find("/*")
        if comment_start >= 0 and "*/" not in code[comment_start + 2 :]:
            self._in_comment = True
            code = code[:comment_start]
        code = code.split("//", 1)[0].rstrip()
        if _C_CONTROL_HEADER_RE.match(code):
            self._in_control_header = True
        self._paren_depth = max(
            self._paren_depth + code.count("(") - code.count(")"), 0
        )
        open_count = code.count("{")
        close_count = code.count("}")
        if stripped.startswith("}"):
            close_count = max(close_count - 1, 0)
        self._brace_level = max(self._brace_level + open_count - close_count, 0)
        if self._paren_depth > 0:
            return
        if (self._in_control_header and code.endswith(")")) or _C_ELSE_RE.match(code):
            self._braceless_bodies.append(self._brace_level)
        elif code.endswith((";", "}")):
            self._end_braceless_bodies()
        self._in_control_header = False

    def _end_braceless_bodies(self) -> None:
        while (
            self._braceless_bodies and self._braceless_bodies[-1] >= self._brace_level
        ):
            self._braceless_bodies.pop()


def _format_c_indentation(source: str, *, indent: str = "    ") -> str:
    return _CIndentFormatter(indent).format(source)


_SCALAR_TYPE_BY_DTYPE: dict[str, ScalarType] = {
    "float": ScalarType.F32,
    "double": ScalarType.F64,
    "int8": ScalarType.I8,
    "int16": ScalarType.I16,
    "int32": ScalarType.I32,
    "int64": ScalarType.I64,
    "uint8": ScalarType.U8,
    "uint16": ScalarType.U16,
    "uint32": ScalarType.U32,
    "uint64": ScalarType.U64,
    "bool": ScalarType.BOOL,
}

_LSTM_ACTIVATION_SPECS: dict[int, tuple[ScalarFunction, int]] = {
    0: (ScalarFunction.RELU, 0),
    1: (ScalarFunction.TANH, 0),
    2: (ScalarFunction.SIGMOID, 0),
    3: (ScalarFunction.AFFINE, 2),
    4: (ScalarFunction.LEAKY_RELU, 1),
    5: (ScalarFunction.THRESHOLDED_RELU, 1),
    6: (ScalarFunction.SCALED_TANH, 2),
    7: (ScalarFunction.HARDSIGMOID, 2),
    8: (ScalarFunction.ELU, 1),
    9: (ScalarFunction.SOFTSIGN, 0),
    10: (ScalarFunction.SOFTPLUS, 0),
}

# Defining this macro when compiling the generated code puts every buffer that
# --large-temp-threshold moves to the heap or to static storage back on the stack.
LARGE_TEMPS_ON_STACK_MACRO = "EMX_LARGE_TEMPS_ON_STACK"

# Alignment specifier of the static-pool array. Users may define it themselves
# for compilers the generated fallback chain does not know.
POOL_ALIGN_MACRO = "EMX_POOL_ALIGN"
POOL_ALIGNMENT_BYTES = 64

# Where fixed-size tensor temporaries above --large-temp-threshold live.
# Runtime-sized ones are always heap-allocated. "malloc-scoped" also places
# every heap allocation right before the buffer's first use and its free right
# after the last one, instead of holding all of them for the whole call.
# "malloc-pool" places the fixed-size ones at planned offsets in one heap pool
# per call (see temp_pool.py); runtime-sized ones are scoped as above.
# "static-pool" uses the same layout in a static array inside the model
# function, so fixed-size temporaries need no allocator.
_T = TypeVar("_T")

LARGE_TEMP_STORAGE_CHOICES = (
    "auto-pool",
    "static",
    "static-pool",
    "malloc",
    "malloc-scoped",
    "malloc-pool",
)
# --share-node-functions: off, or identical (nodes whose kernel code is the
# same, apart from the node comment and the name, call one function).
SHARE_NODE_FUNCTIONS_CHOICES = ("off", "identical")
DEFAULT_SHARE_NODE_FUNCTIONS = "identical"
# --inline-node-functions: always (static inline), none (static, the
# compiler decides), noinline (static, inlining forbidden), or auto: always
# below AUTO_INLINE_MAX_NODES nodes, noinline from there on. Inlined into the
# model function, the kernels of a large model make one huge function that gcc
# optimizes for minutes; with plain static gcc -O2 still inlines most of them
# (Granite 4.0 H prefill, 4398 nodes: gcc -O2 255 s static, 18.5 s noinline).
INLINE_NODE_FUNCTIONS_CHOICES = ("auto", "always", "none", "noinline")
DEFAULT_INLINE_NODE_FUNCTIONS = "auto"
AUTO_INLINE_MAX_NODES = 1000
DEFAULT_LARGE_TEMP_STORAGE = "auto-pool"
# auto-pool: the static-pool pool, moved to the heap (malloc-pool) from this
# size on, so that large models do not need gigabytes of static data.
AUTO_POOL_HEAP_BYTES = 1024**3
# Storage of the state arrays (--state-pair): "static" globals, or "malloc":
# global pointers that <model>_load() points at zeroed heap buffers and
# <model>_unload() frees, e.g. for a KV cache above the 2 GB of static data a
# Windows executable can hold. "auto" is static, or malloc once the static data
# (weights, static temporaries and state) reaches AUTO_HEAP_BYTES.
STATE_STORAGE_CHOICES = ("auto", "static", "malloc")
DEFAULT_STATE_STORAGE = "auto"
# Storage of the weights in the weight file (--large-weight-threshold): "static"
# global arrays, or "malloc": global pointers to heap buffers that
# <model>_load() allocates and fills from the file and <model>_unload() frees.
# "auto" is static, or malloc once the static data reaches AUTO_HEAP_BYTES.
# Weights written into the C source stay initialized const arrays.
WEIGHT_STORAGE_CHOICES = ("auto", "static", "malloc")
DEFAULT_WEIGHT_STORAGE = "auto"
AUTO_HEAP_BYTES = 1024**3
_FIRST_EXTENT_RE = re.compile(r"^\[([^\[\]]*)\](.*)$")

_C_IDENTIFIER_RE = re.compile(r"[^a-zA-Z0-9_]")
_C_KEYWORDS = {
    "_Bool",
    "_Complex",
    "_Imaginary",
    "auto",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
}


@dataclass(frozen=True)
class NodeInfo:
    op_type: str
    name: str | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, object]
    # Path of the ONNX node (see node_paths), None for a node emx created.
    origin: str | None = None
    # Lines for the kernel comment on how the node differs from its ONNX node.
    notes: tuple[str, ...] = ()
    # The inputs that the kernel reads from another tensor, through ops that
    # were folded into it (view_folding.py).
    folded_inputs: tuple[FoldedInput, ...] = ()

    def read_inputs(self) -> tuple[str, ...]:
        """The tensor the kernel reads for each input."""
        sources = {item.index: item.source for item in self.folded_inputs}
        return tuple(sources.get(index, name) for index, name in enumerate(self.inputs))

    def folded_nodes(self, index: int) -> tuple[FoldedNode, ...]:
        """The ONNX nodes that compute input ``index`` from the tensor the
        kernel reads for it."""
        for item in self.folded_inputs:
            if item.index == index:
                return item.nodes
        return ()


@dataclass(frozen=True)
class FoldedInput:
    """Input ``index`` of a node, which its kernel computes from ``source``
    with the ONNX nodes ``nodes`` (first to last) as it reads it."""

    index: int
    source: str
    nodes: tuple[FoldedNode, ...]


@dataclass(frozen=True)
class ConstTensor:
    name: str
    shape: tuple[int, ...]
    data: tuple[float | int | bool, ...]
    dtype: ScalarType


@dataclass(frozen=True)
class TempBuffer:
    name: str
    shape: tuple[int, ...]
    dtype: ScalarType
    is_sequence: bool = False


@dataclass(frozen=True)
class ModelHeader:
    generator: str
    model_checksum: str | None
    model_name: str | None
    graph_name: str | None
    description: str | None
    graph_description: str | None
    producer_name: str | None
    producer_version: str | None
    domain: str | None
    model_version: int | None
    ir_version: int | None
    opset_imports: tuple[tuple[str, int], ...]
    metadata_props: tuple[tuple[str, str], ...]
    input_count: int
    output_count: int
    node_count: int
    initializer_count: int
    codegen_settings: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LoweredModel:
    name: str
    input_names: tuple[str, ...]
    input_optional_names: tuple[str | None, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    input_dtypes: tuple[ScalarType, ...]
    input_types: tuple[ValueType, ...]
    output_names: tuple[str, ...]
    output_optional_names: tuple[str | None, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    output_dtypes: tuple[ScalarType, ...]
    output_types: tuple[ValueType, ...]
    constants: tuple[ConstTensor, ...]
    ops: tuple[OpBase, ...]
    node_infos: tuple[NodeInfo, ...]
    header: ModelHeader
    op_context: OpContext
    # Input/output pairs sharing one persistent buffer (see state_aliasing).
    state_bindings: tuple[StateBinding, ...] = ()
    # Temporaries `(output, input)` where an op writes `output` into the
    # variable of `input` (--tensor-views multi-write, see in_place).
    in_place: tuple[tuple[str, str], ...] = ()


@dataclass
class _EmitState:
    model: LoweredModel
    templates: dict[str, Template]
    scalar_registry: ScalarFunctionRegistry
    fft_kernel_registry: FFTKernelRegistry
    dim_args: str
    # Names of the dim parameters every kernel takes first.
    dim_names: frozenset[str]
    tensor_dim_names: Mapping[str, Mapping[int, CodegenDim]]
    sequence_shape_hints: Mapping[str, SequenceElementShapeHint]
    sequence_dim_max_sizes: Mapping[str, int]
    op_context: OpContext
    value_name_map: Mapping[str, str]


_TEMPLATE_LOCAL_DECLARATION = re.compile(
    r"\b(?:idx_t|int|float|double|size_t|unsigned|_Bool|bool|char|\w+_t)\s+\**\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\[|,)"
)
_TEMPLATE_TAG = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", re.S)
# A type rendered from a template variable ({{ c_type }}, {{ acc_type }}, ...);
# it stands in for a C type so that the declaration after it is found too.
_TEMPLATE_TYPE_TAG = re.compile(r"\{\{\s*\w*type\s*\}\}")


@functools.lru_cache(maxsize=1)
def kernel_local_names() -> frozenset[str]:
    """C identifiers that the kernel templates declare as locals.

    Dim parameters must not use these names (see ``_build_variable_dim_names``).
    """

    names: set[str] = set()
    for template in (Path(__file__).resolve().parent.parent / "templates").glob("*.j2"):
        text = _TEMPLATE_TYPE_TAG.sub(" float ", template.read_text(encoding="utf-8"))
        text = _TEMPLATE_TAG.sub(" ", text)
        names.update(_TEMPLATE_LOCAL_DECLARATION.findall(text))
    return frozenset(names)


_LEADING_COMMENT = re.compile(r"\A/\*.*?\*/\n", re.DOTALL)


def _share_node_functions(
    rendered: Sequence[str], names: Sequence[str]
) -> tuple[list[list[int]], tuple[str, ...]]:
    """Group the nodes whose node functions are the same.

    Two functions are the same when their code is, apart from the node comment
    and their own name (also the prefix of their helpers and tables): the 28
    Mamba layers of Granite 4.0 H need 338 functions instead of 4398. Returns
    the groups in the order of their first node, which keeps its function,
    and per node the name of the function it calls.
    """

    position_of: dict[str, int] = {}
    groups: list[list[int]] = []
    call_names: list[str] = []
    for index, (text, name) in enumerate(zip(rendered, names)):
        body = _LEADING_COMMENT.sub("", text, count=1)
        canonical = re.sub(rf"\b{re.escape(name)}", "\0", body)
        position = position_of.setdefault(canonical, len(groups))
        if position == len(groups):
            groups.append([])
        groups[position].append(index)
        call_names.append(names[groups[position][0]])
    return groups, tuple(call_names)


class _CompiledTemplateCache(BytecodeCache):
    """The compiled code of the templates, shared by the emitters of a process.

    Each emitter has an environment of its own because it sets model-specific
    template globals, but all of them are configured alike, so the code a
    template compiles to depends only on its source. Parsing and compiling the
    templates took most of the time of compiling a small model. Entries are
    keyed by the template's name, file and source checksum.
    """

    def __init__(self) -> None:
        self._code: dict[tuple[str, str], CodeType] = {}

    def load_bytecode(self, bucket: Bucket) -> None:
        code = self._code.get((bucket.key, bucket.checksum))
        if code is not None:
            bucket.code = code

    def dump_bytecode(self, bucket: Bucket) -> None:
        if bucket.code is not None:
            self._code[(bucket.key, bucket.checksum)] = bucket.code


_COMPILED_TEMPLATES = _CompiledTemplateCache()


class CEmitter:
    def __init__(
        self,
        template_dir: Path | None,
        *,
        restrict_arrays: bool = True,
        share_node_functions: str = DEFAULT_SHARE_NODE_FUNCTIONS,
        inline_node_functions: str = DEFAULT_INLINE_NODE_FUNCTIONS,
        fp32_accumulation_strategy: str = "simple",
        fp16_accumulation_strategy: str = "fp32",
        truncate_weights_after: int | None = None,
        large_temp_threshold_bytes: int = 1024,
        large_temp_storage: str = DEFAULT_LARGE_TEMP_STORAGE,
        state_storage: str = DEFAULT_STATE_STORAGE,
        weight_storage: str = DEFAULT_WEIGHT_STORAGE,
        large_weight_threshold: int = 1024,
        replicate_ort_bugs: bool = False,
        sequence_element_shapes: Mapping[str, SequenceElementShapeHint] | None = None,
        image_decoder_libs: tuple[str, ...] = DEFAULT_IMAGE_DECODER_LIBS,
        dim_param_upper_bounds: Mapping[str, int] | None = None,
        dim_param_lower_bounds: Mapping[str, int] | None = None,
        api_header: str | None = None,
    ) -> None:
        self._api_header = api_header
        loader = (
            FileSystemLoader(str(template_dir))
            if template_dir is not None
            else PackageLoader("emx_onnx_cgen", "templates")
        )
        self._env = Environment(
            loader=loader,
            autoescape=select_autoescape(enabled_extensions=()),
            trim_blocks=True,
            lstrip_blocks=True,
            bytecode_cache=_COMPILED_TEMPLATES,
        )
        self._restrict_arrays = restrict_arrays
        if inline_node_functions not in INLINE_NODE_FUNCTIONS_CHOICES:
            raise CodegenError(
                "inline_node_functions must be one of "
                f"{', '.join(INLINE_NODE_FUNCTIONS_CHOICES)}"
            )
        self._inline_node_functions = inline_node_functions
        if share_node_functions not in SHARE_NODE_FUNCTIONS_CHOICES:
            raise CodegenError(
                "share_node_functions must be one of "
                f"{', '.join(SHARE_NODE_FUNCTIONS_CHOICES)}"
            )
        self._share_node_functions = share_node_functions
        if fp32_accumulation_strategy not in {"simple", "fp64"}:
            raise CodegenError("fp32_accumulation_strategy must be 'simple' or 'fp64'")
        self._fp32_accumulation_strategy = fp32_accumulation_strategy
        if fp16_accumulation_strategy not in {"simple", "fp32"}:
            raise CodegenError("fp16_accumulation_strategy must be 'simple' or 'fp32'")
        self._fp16_accumulation_strategy = fp16_accumulation_strategy
        # Set while a kernel is emitted: the accumulation types it asks for.
        self._accumulation_log: set[str] | None = None
        # Per op: the outputs it writes into the parameter of an input
        # (LoweredModel.in_place), and while one op emits, their variables.
        self._op_in_place_outputs: list[frozenset[int]] = []
        self._in_place_variables: frozenset[str] = frozenset()
        self._op_accumulation_types: list[tuple[str, ...]] = []
        self._op_helper_arguments: list[tuple[HelperArguments, ...]] = []
        if truncate_weights_after is not None and truncate_weights_after < 1:
            raise CodegenError("truncate_weights_after must be >= 1")
        self._truncate_weights_after = truncate_weights_after
        if large_temp_threshold_bytes < 0:
            raise CodegenError("large_temp_threshold_bytes must be >= 0")
        self._large_temp_threshold_bytes = large_temp_threshold_bytes
        if large_temp_storage not in LARGE_TEMP_STORAGE_CHOICES:
            raise CodegenError(
                "large_temp_storage must be one of "
                f"{', '.join(LARGE_TEMP_STORAGE_CHOICES)}, got {large_temp_storage!r}"
            )
        self._configured_large_temp_storage = large_temp_storage
        # The storage the code is emitted for: auto-pool emits as static-pool,
        # or as malloc-pool when its pool is too large (_resolve_auto_pool).
        self._large_temp_storage = (
            "static-pool" if large_temp_storage == "auto-pool" else large_temp_storage
        )
        self._last_pool_size = 0
        if state_storage not in STATE_STORAGE_CHOICES:
            raise CodegenError(
                "state_storage must be one of "
                f"{', '.join(STATE_STORAGE_CHOICES)}, got {state_storage!r}"
            )
        self._configured_state_storage = state_storage
        # The storage the code is emitted for: auto emits as static, or as
        # malloc when the static data is too large (_resolve_auto_storage).
        self._state_storage = "static" if state_storage == "auto" else state_storage
        if weight_storage not in WEIGHT_STORAGE_CHOICES:
            raise CodegenError(
                "weight_storage must be one of "
                f"{', '.join(WEIGHT_STORAGE_CHOICES)}, got {weight_storage!r}"
            )
        self._configured_weight_storage = weight_storage
        # Like the state storage: auto emits as static, or as malloc when the
        # static data is too large (_resolve_auto_storage).
        self._weight_storage = "static" if weight_storage == "auto" else weight_storage
        self._last_memory: MemoryReport | None = None
        self._resolved_pool_storage: str | None = None
        if large_weight_threshold < 0:
            raise CodegenError("large_weight_threshold must be >= 0")
        self._large_weight_threshold = large_weight_threshold
        self._replicate_ort_bugs = replicate_ort_bugs
        self._sequence_element_shapes = dict(sequence_element_shapes or {})
        self._image_decoder_libs = tuple(image_decoder_libs)
        self._dim_param_upper_bounds = dict(dim_param_upper_bounds or {})
        self._dim_param_lower_bounds = dict(dim_param_lower_bounds or {})
        self._dim_lower_bounds_by_c_name: dict[str, int] = {}
        # C parameter name -> upper bound, set by _build_variable_dim_names.
        self._dim_upper_bounds_by_c_name: dict[str, int] = {}
        self._emit_state: _EmitState | None = None

    def _setup_template_resolvers(
        self,
        scalar_registry: ScalarFunctionRegistry,
        fft_kernel_registry: FFTKernelRegistry,
    ) -> None:
        def scalar_fn(
            function: ScalarFunction,
            dtype: ScalarType,
            params: tuple[float, ...] = (),
        ) -> str | None:
            return CEmitter._scalar_function_name(
                function, dtype, scalar_registry, params=params
            )

        def fft_kernel(dtype: ScalarType, fft_length: int) -> str:
            return fft_kernel_registry.request(dtype=dtype, fft_length=fft_length)

        def mentions(code: str, name: str) -> bool:
            # Whether the C expression `code` refers to the variable `name`: a
            # view can drop the subscript of an axis (Unsqueeze), and a kernel
            # must not declare a variable it does not use.
            return re.search(rf"\b{re.escape(name)}\b", code) is not None

        self._template_globals.update(
            scalar_fn=scalar_fn,
            fft_kernel=fft_kernel,
            mentions=mentions,
            SF=ScalarFunction,
            ST=ScalarType,
        )

    @staticmethod
    def _sanitize_identifier(name: str) -> str:
        sanitized = _C_IDENTIFIER_RE.sub("_", name)
        if not sanitized:
            sanitized = "v"
        if sanitized[0].isdigit():
            sanitized = f"v_{sanitized}"
        return sanitized

    def _op_function_name(self, model: LoweredModel, index: int) -> str:
        node_info = model.node_infos[index]
        suffix = node_info.name or node_info.op_type
        base_name = f"node{index}_{suffix}".lower()
        return self._sanitize_identifier(base_name)

    @staticmethod
    def _ensure_unique_identifier(base: str, used: set[str]) -> str:
        if base not in used and base not in _C_KEYWORDS:
            return base
        index = 1
        while True:
            candidate = f"{base}_{index}"
            if candidate not in used and candidate not in _C_KEYWORDS:
                return candidate
            index += 1

    def _unique_param_map(
        self, params: Sequence[tuple[str, str | None]]
    ) -> dict[str, str | None]:
        used: set[str] = set()
        mapped: dict[str, str | None] = {}
        for key, name in params:
            if name is None:
                mapped[key] = None
                continue
            sanitized = self._sanitize_identifier(key)
            unique = self._ensure_unique_identifier(sanitized, used)
            used.add(unique)
            mapped[key] = unique
        return mapped

    def _shared_param_map(
        self, params: Sequence[tuple[str, str | None]]
    ) -> dict[str, str | None]:
        # Kernels take the dim parameters first; a tensor parameter must not
        # shadow one (GQA's total_sequence_length input vs. the dim of that name).
        used: set[str] = (
            set(self._emit_state.dim_names) if self._emit_state is not None else set()
        )
        mapped: dict[str, str | None] = {}
        name_map: dict[str, str] = {}
        # An op that writes an output in place of an input has one parameter
        # for both, named after the input.
        in_place: dict[str, str] = {}
        for key, name in params:
            if name is None:
                mapped[key] = None
                continue
            if key in name_map:
                mapped[key] = name_map[key]
                continue
            if name in in_place:
                mapped[key] = in_place[name]
                continue
            sanitized = self._sanitize_identifier(key)
            unique = self._ensure_unique_identifier(sanitized, used)
            used.add(unique)
            name_map[key] = unique
            mapped[key] = unique
            if name in self._in_place_variables:
                in_place[name] = unique
        return mapped

    def _accumulation_dtype(self, dtype: ScalarType) -> ScalarType:
        result = self._resolve_accumulation_dtype(dtype)
        if self._accumulation_log is not None:
            self._accumulation_log.add(result.c_type)
        return result

    def _resolve_accumulation_dtype(self, dtype: ScalarType) -> ScalarType:
        if dtype == ScalarType.F32:
            return (
                ScalarType.F32
                if self._fp32_accumulation_strategy == "simple"
                else ScalarType.F64
            )
        if dtype in {ScalarType.F16, ScalarType.BF16}:
            return (
                dtype
                if self._fp16_accumulation_strategy == "simple"
                else ScalarType.F32
            )
        return dtype

    def _ctx_name(self, name: str) -> str:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        return self._emit_state.value_name_map.get(name, name)

    def _ctx_shape(self, name: str) -> tuple[int, ...]:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        return self._emit_state.op_context.shape(self._ctx_name(name))

    def _ctx_dtype(self, name: str) -> ScalarType:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        return self._emit_state.op_context.dtype(self._ctx_name(name))

    def _ctx_sequence_elem_type(self, name: str) -> TensorType:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        value = self._emit_state.op_context.find_value(self._ctx_name(name))
        if not isinstance(value.type, SequenceType):
            raise CodegenError(f"Expected sequence value for '{name}'")
        return value.type.elem

    @staticmethod
    def _merge_sequence_storage_shape(
        left: tuple[int, ...], right: tuple[int, ...]
    ) -> tuple[int, ...]:
        if left == (1,) and right != (1,):
            return right
        if right == (1,) and left != (1,):
            return left
        if len(left) != len(right):
            return right
        return tuple(max(a, b) for a, b in zip(left, right))

    def _sequence_shape_source_name(
        self,
        sequence_name: str,
        *,
        _visited: set[str] | None = None,
    ) -> str | None:
        if self._emit_state is None:
            return None
        if _visited is None:
            _visited = set()
        if sequence_name in _visited:
            return None
        _visited.add(sequence_name)
        producer = self._emit_state.op_context.producer(self._ctx_name(sequence_name))
        if producer is None or not producer.inputs:
            return None
        if producer.op_type in {"Identity", "SequenceErase", "SequenceInsert"}:
            src_name = producer.inputs[0]
            src_value = self._emit_state.op_context.find_value(self._ctx_name(src_name))
            return src_name if isinstance(src_value.type, SequenceType) else None
        if producer.op_type == "Loop" and producer.inputs:
            if self._loop_sequence_map_output_kind(sequence_name) == "shape":
                return None
            trip_count_producer = self._emit_state.op_context.producer(
                self._ctx_name(producer.inputs[0])
            )
            if (
                trip_count_producer is not None
                and trip_count_producer.op_type == "SequenceLength"
                and trip_count_producer.inputs
            ):
                src_name = trip_count_producer.inputs[0]
                src_value = self._emit_state.op_context.find_value(
                    self._ctx_name(src_name)
                )
                if isinstance(src_value.type, SequenceType):
                    return src_name
        if producer.op_type != "SequenceMap":
            return None
        output_rank = len(self._ctx_sequence_elem_type(sequence_name).shape)
        for src_name in producer.inputs:
            src_value = self._emit_state.op_context.find_value(self._ctx_name(src_name))
            if not isinstance(src_value.type, SequenceType):
                continue
            if len(src_value.type.elem.shape) == output_rank:
                return src_name
        return None

    @staticmethod
    def _loop_sequence_insert_capacity(body: object) -> int | None:
        if not isinstance(body, GraphProto):
            return None
        seq_insert_nodes = [
            node
            for node in body.node
            if node.op_type == "SequenceInsert" and len(node.input) >= 2
        ]
        if len(seq_insert_nodes) != 1:
            return None
        slice_name = seq_insert_nodes[0].input[1]
        slice_node = next(
            (
                node
                for node in body.node
                if node.op_type == "Slice"
                and len(node.output) == 1
                and node.output[0] == slice_name
                and node.input
            ),
            None,
        )
        if slice_node is None:
            return None
        const_name = slice_node.input[0]
        const_node = next(
            (
                node
                for node in body.node
                if node.op_type == "Constant"
                and len(node.output) == 1
                and node.output[0] == const_name
            ),
            None,
        )
        if const_node is None:
            return None
        value_attr = next(
            (attr for attr in const_node.attribute if attr.name == "value"), None
        )
        if value_attr is None or len(value_attr.t.dims) != 1:
            return None
        return int(value_attr.t.dims[0])

    def _loop_sequence_map_output_kind(self, sequence_name: str) -> str | None:
        if self._emit_state is None:
            return None
        for op in self._emit_state.model.ops:
            if not isinstance(op, LoopSequenceMapOp):
                continue
            for out_name, kind in zip(op.output_sequences, op.output_kinds):
                if out_name == sequence_name:
                    return kind
        return None

    def _sequence_storage_shape(
        self,
        sequence_name: str,
        *,
        _visited: set[str] | None = None,
    ) -> tuple[int, ...]:
        elem = self._ctx_sequence_elem_type(sequence_name)
        explicit_hint = (
            self._emit_state.sequence_shape_hints.get(sequence_name)
            if self._emit_state is not None
            else self._sequence_element_shapes.get(sequence_name)
        )
        if explicit_hint is not None:
            return explicit_hint.max_shape
        if elem.shape != ():
            resolved_shape: list[int] = []
            if self._emit_state is not None:
                symbol_sizes = self._emit_state.sequence_dim_max_sizes
            else:
                symbol_sizes = {}
            for axis, dim in enumerate(elem.shape):
                if dim >= 0:
                    resolved_shape.append(dim)
                    continue
                dim_param = (
                    elem.dim_params[axis] if axis < len(elem.dim_params) else None
                )
                if dim_param and dim_param in symbol_sizes:
                    resolved_shape.append(symbol_sizes[dim_param])
                    continue
                if dim_param:
                    resolved_shape.append(CodegenDim(dim_param).expected_size)
                    continue
                resolved_shape.append(
                    CodegenDim(f"{sequence_name}_dim_{axis}").expected_size
                )
            return tuple(resolved_shape)
        if _visited is None:
            _visited = set()
        if sequence_name in _visited:
            return (1,)
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        mapped_name = self._ctx_name(sequence_name)
        producer = self._emit_state.op_context.producer(mapped_name)
        if producer is None or producer.op_type != "SequenceInsert":
            shape_source = self._sequence_shape_source_name(
                sequence_name, _visited=_visited
            )
            if shape_source is not None:
                return self._sequence_storage_shape(shape_source, _visited=_visited)
        _visited.add(sequence_name)
        if producer is not None and producer.op_type == "Loop":
            loop_capacity = self._loop_sequence_insert_capacity(
                producer.attrs.get("body")
            )
            if loop_capacity is not None:
                return (loop_capacity,)
        inferred = (1,)
        if producer is not None and producer.op_type == "SequenceInsert":
            in_sequence = producer.inputs[0]
            tensor = producer.inputs[1]
            prev_shape = self._sequence_storage_shape(in_sequence, _visited=_visited)
            tensor_shape = self._ctx_shape(tensor)
            inferred = self._merge_sequence_storage_shape(prev_shape, tensor_shape)
        elif producer is not None and producer.op_type == "SequenceErase":
            inferred = self._sequence_storage_shape(
                producer.inputs[0], _visited=_visited
            )
        for node in self._emit_state.op_context.nodes:
            if node.op_type == "Loop" and sequence_name in node.inputs[2:]:
                loop_capacity = self._loop_sequence_insert_capacity(
                    node.attrs.get("body")
                )
                if loop_capacity is not None:
                    inferred = self._merge_sequence_storage_shape(
                        inferred, (loop_capacity,)
                    )
                continue
            if not node.inputs or node.inputs[0] != mapped_name:
                continue
            if node.op_type != "SequenceInsert" or len(node.inputs) < 2:
                continue
            tensor_shape = self._ctx_shape(node.inputs[1])
            inferred = self._merge_sequence_storage_shape(inferred, tensor_shape)
            if node.outputs and node.outputs[0]:
                downstream = self._sequence_storage_shape(
                    node.outputs[0], _visited=_visited
                )
                inferred = self._merge_sequence_storage_shape(inferred, downstream)
        return inferred

    def _build_sequence_dim_max_sizes(
        self,
        model: LoweredModel,
        sequence_shape_hints: Mapping[str, SequenceElementShapeHint],
    ) -> dict[str, int]:
        symbol_sizes: dict[str, int] = {}
        for name, value_type in zip(model.input_names, model.input_types):
            if not isinstance(value_type, SequenceType):
                continue
            hint = sequence_shape_hints.get(name)
            if hint is None:
                continue
            for axis, dim_hint in enumerate(hint.dims):
                if axis >= len(value_type.elem.dim_params):
                    continue
                dim_param = value_type.elem.dim_params[axis]
                if not dim_param:
                    continue
                current = symbol_sizes.get(dim_param)
                if current is None or dim_hint.max_size > current:
                    symbol_sizes[dim_param] = dim_hint.max_size
        return symbol_sizes

    def _sequence_dynamic_axes(
        self, sequence_name: str, *, _visited: set[str] | None = None
    ) -> tuple[int, ...]:
        hint = (
            self._emit_state.sequence_shape_hints.get(sequence_name)
            if self._emit_state is not None
            else self._sequence_element_shapes.get(sequence_name)
        )
        if hint is not None:
            return hint.dynamic_axes
        if self._emit_state is None:
            return ()
        value = self._emit_state.op_context.find_value(self._ctx_name(sequence_name))
        if not isinstance(value.type, SequenceType):
            return ()
        if _visited is None:
            _visited = set()
        if sequence_name in _visited:
            return ()
        shape_source = self._sequence_shape_source_name(
            sequence_name, _visited=_visited
        )
        if shape_source is not None:
            return self._sequence_dynamic_axes(shape_source, _visited=_visited)
        direct_axes = tuple(
            axis
            for axis, (dim, dim_param) in enumerate(
                zip(value.type.elem.shape, value.type.elem.dim_params)
            )
            if dim < 0 or dim_param is not None
        )
        if direct_axes:
            return direct_axes
        producer = self._emit_state.op_context.producer(self._ctx_name(sequence_name))
        if producer is not None and producer.op_type == "Loop":
            loop_capacity = self._loop_sequence_insert_capacity(
                producer.attrs.get("body")
            )
            if loop_capacity is not None:
                return (0,)
        _visited.add(sequence_name)
        if producer is None:
            return ()
        if (
            producer.op_type in {"SequenceInsert", "SequenceErase", "Identity"}
            and producer.inputs
        ):
            src_name = producer.inputs[0]
            return self._sequence_dynamic_axes(src_name, _visited=_visited)
        return ()

    @staticmethod
    def _sequence_dim_array_name(name: str, axis: int) -> str:
        return f"{name}__dim_{axis}"

    def _sequence_dim_arg_names(self, name: str) -> list[str]:
        return [
            self._sequence_dim_array_name(name, axis)
            for axis in self._sequence_dynamic_axes(name)
        ]

    @staticmethod
    def _runtime_index_expr(bounds: Sequence[str], loop_vars: Sequence[str]) -> str:
        """Row-major linear index of ``loop_vars`` within ``bounds`` (C exprs)."""
        expr = loop_vars[0]
        for bound, var in zip(bounds[1:], loop_vars[1:]):
            expr = f"({expr}) * {bound} + {var}"
        return expr

    @staticmethod
    def _runtime_output_dims(ops: Sequence[OpBase]) -> dict[str, tuple[int, ...]]:
        """Axes per tensor whose valid extent a kernel reports at runtime."""
        runtime_dims: dict[str, list[int]] = {}
        for op in ops:
            for name, axis in op.runtime_output_dims():
                runtime_dims.setdefault(name, []).append(axis)
        for op in ops:
            for name in op.input_names:
                if name in runtime_dims:
                    raise CodegenError(
                        f"{op.kind} consumes '{name}', whose length is only known "
                        "at runtime. Data-dependent output lengths are supported "
                        "for graph outputs only. Hint: export the model with a "
                        "static shape for this tensor."
                    )
        return {name: tuple(axes) for name, axes in runtime_dims.items()}

    def _derived(self, op: OpBase, key: str) -> object:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        return self._emit_state.op_context.require_derived(op, key)

    def _maybe_derived(self, op: OpBase, key: str) -> object | None:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        value = self._emit_state.op_context.get_derived(op, key, None)
        return value

    @staticmethod
    def _build_param_decls(
        specs: Sequence[tuple[str | None, str, str, bool]],
    ) -> list[str]:
        ordered: list[str] = []
        grouped: dict[str, dict[str, object]] = {}
        for name, c_type, suffix, is_const in specs:
            if name is None:
                continue
            if name not in grouped:
                grouped[name] = {
                    "c_type": c_type,
                    "suffix": suffix,
                    "is_const": is_const,
                }
                ordered.append(name)
            else:
                if not is_const:
                    grouped[name]["is_const"] = False
        decls: list[str] = []
        for name in ordered:
            info = grouped[name]
            const_prefix = "const " if info["is_const"] else ""
            decls.append(f"{const_prefix}{info['c_type']} {name}{info['suffix']}")
        return decls

    @staticmethod
    def _dft_stockham_stage_plan(
        fft_length: int,
    ) -> tuple[tuple[str, int, int], ...]:
        stages: list[tuple[str, int, int]] = []
        m = 1
        while m < fft_length:
            remainder = fft_length // m
            if remainder % 4 == 0:
                stage_span = fft_length // (4 * m)
                stages.append(("radix4", m, stage_span))
                m *= 4
                continue
            if remainder % 2 == 0:
                stage_span = fft_length // (2 * m)
                stages.append(("radix2", m, stage_span))
                m *= 2
                continue
            return ()
        return tuple(stages)

    @staticmethod
    def _dft_twiddle_table(
        fft_length: int,
        *,
        inverse: bool,
        dtype: ScalarType,
    ) -> tuple[tuple[str, str], ...]:
        sign = 1.0 if inverse else -1.0
        twiddles: list[tuple[str, str]] = []
        for index in range(fft_length):
            angle = sign * 2.0 * math.pi * (index / fft_length)
            real = math.cos(angle)
            imag = math.sin(angle)
            if abs(real) < 1e-15:
                real = 0.0
            if abs(imag) < 1e-15:
                imag = 0.0
            twiddles.append(
                (
                    CEmitter._format_literal(dtype, real),
                    CEmitter._format_literal(dtype, imag),
                )
            )
        return tuple(twiddles)

    @staticmethod
    def _op_names(op: OpBase) -> tuple[str, ...]:
        names = (*op.input_names, *op.output_names)
        if any(not isinstance(name, str) for name in names):
            raise CodegenError(f"{op.kind} inputs/outputs must be tuple[str, ...]")
        return names

    def _build_name_map(self, model: LoweredModel) -> dict[str, str]:
        used: set[str] = set()
        name_map: dict[str, str] = {}
        state_inputs = {binding.input_name for binding in model.state_bindings}
        if model.name in state_inputs:
            raise CodegenError(
                f"State input {model.name!r} has the name of the model; its "
                "global state buffer would clash with the model function. "
                "Hint: pick another name with --model-name"
            )
        model_c_name = model.name
        constant_names = {const.name for const in model.constants}
        names = [model.name]
        names.extend(model.input_names)
        names.extend(model.output_names)
        names.extend(name for name in model.input_optional_names if name is not None)
        names.extend(name for name in model.output_optional_names if name is not None)
        for op in model.ops:
            names.extend(
                name for name in self._op_names(op) if name not in constant_names
            )
        for name in names:
            if name in name_map:
                continue
            sanitized = self._sanitize_identifier(name)
            if name in state_inputs:
                # State buffers are globals named like the state API
                # (<model>_state_reset); the model prefix keeps the buffers
                # of several models in one program apart.
                sanitized = f"{model_c_name}_state_{sanitized}"
            unique = self._ensure_unique_identifier(sanitized, used)
            name_map[name] = unique
            used.add(unique)
            if name == model.name:
                # The model name comes first; the state API derives from it.
                model_c_name = unique
                if model.state_bindings:
                    used.add(self._state_reset_name_for(unique))
                used.update(self._model_global_names(unique))
        for index, const in enumerate(model.constants, start=1):
            if const.name in name_map:
                continue
            base_name = self._sanitize_identifier(const.name.lower())
            weight_name = f"weight{index}_{base_name}"
            unique = self._ensure_unique_identifier(weight_name, used)
            name_map[const.name] = unique
            used.add(unique)
        return name_map

    @staticmethod
    def _map_optional_name(name_map: dict[str, str], name: str | None) -> str | None:
        if name is None:
            return None
        return name_map.get(name, name)

    @staticmethod
    def _map_op_names(op: OpBase, name_map: dict[str, str]) -> OpBase:
        return op.remap_names(name_map)

    def _sanitize_model_names_with_map(
        self, model: LoweredModel
    ) -> tuple[LoweredModel, dict[str, str]]:
        name_map = self._build_name_map(model)
        constants = tuple(
            ConstTensor(
                name=name_map.get(const.name, const.name),
                shape=const.shape,
                data=const.data,
                dtype=const.dtype,
            )
            for const in model.constants
        )
        ops = tuple(self._map_op_names(op, name_map) for op in model.ops)
        sanitized = LoweredModel(
            name=name_map.get(model.name, model.name),
            input_names=tuple(name_map.get(name, name) for name in model.input_names),
            input_optional_names=tuple(
                name_map.get(name, name) if name is not None else None
                for name in model.input_optional_names
            ),
            input_shapes=model.input_shapes,
            input_dtypes=model.input_dtypes,
            input_types=model.input_types,
            output_names=tuple(name_map.get(name, name) for name in model.output_names),
            output_optional_names=tuple(
                name_map.get(name, name) if name is not None else None
                for name in model.output_optional_names
            ),
            output_shapes=model.output_shapes,
            output_dtypes=model.output_dtypes,
            output_types=model.output_types,
            constants=constants,
            ops=ops,
            node_infos=model.node_infos,
            header=model.header,
            op_context=model.op_context,
            state_bindings=tuple(
                dataclasses.replace(
                    binding,
                    input_name=name_map.get(binding.input_name, binding.input_name),
                    output_name=name_map.get(binding.output_name, binding.output_name),
                )
                for binding in model.state_bindings
            ),
            in_place=tuple(
                (name_map.get(output, output), name_map.get(source, source))
                for output, source in model.in_place
            ),
        )
        return sanitized, name_map

    def _sanitize_model_names(self, model: LoweredModel) -> LoweredModel:
        return self._sanitize_model_names_with_map(model)[0]

    @staticmethod
    def _copy_derived(
        op_context: OpContext,
        source_ops: Sequence[OpBase],
        target_ops: Sequence[OpBase],
    ) -> None:
        for source_op, target_op in zip(source_ops, target_ops):
            op_context.copy_derived(source_op, target_op)

    @staticmethod
    def _build_value_name_map(
        name_map: Mapping[str, str],
        temp_name_map: Mapping[str, str],
    ) -> dict[str, str]:
        reverse_name_map = {
            sanitized: original for original, sanitized in name_map.items()
        }
        value_name_map = dict(reverse_name_map)
        for sanitized_name, temp_name in temp_name_map.items():
            original_name = reverse_name_map.get(sanitized_name, sanitized_name)
            value_name_map[temp_name] = original_name
        return value_name_map

    @staticmethod
    def _sanitize_testbench_inputs(
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None,
        name_map: Mapping[str, str],
    ) -> Mapping[str, tuple[float | int | bool, ...]] | None:
        if not testbench_inputs:
            return None
        return {
            name_map.get(name, name): values
            for name, values in testbench_inputs.items()
        }

    @staticmethod
    def _sanitize_testbench_optional_inputs(
        testbench_optional_inputs: Mapping[str, bool] | None,
        name_map: Mapping[str, str],
    ) -> Mapping[str, bool] | None:
        if not testbench_optional_inputs:
            return None
        return {
            name_map.get(name, name): value
            for name, value in testbench_optional_inputs.items()
        }

    def _sanitized_index_input_bounds(self, model: LoweredModel) -> dict[str, int]:
        """:func:`index_input_bounds` of a model with sanitized names.

        The op context knows the original names only, so the ops are mapped
        back for the analysis and the result forward to the C names.
        """
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        to_original = dict(self._emit_state.value_name_map)
        original_inputs = {
            to_original.get(name, name): name for name in model.input_names
        }
        bounds = index_input_bounds(
            [op.remap_names(to_original) for op in model.ops],
            model.op_context,
            tuple(original_inputs),
        )
        return {
            original_inputs[name]: bound
            for name, bound in bounds.items()
            if name in original_inputs
        }

    @staticmethod
    def _sanitize_state_testbench(
        state_testbench: StateTestbenchData | None,
        name_map: Mapping[str, str],
    ) -> StateTestbenchData | None:
        if state_testbench is None:
            return None
        return dataclasses.replace(
            state_testbench,
            initial_state={
                name_map.get(name, name): values
                for name, values in state_testbench.initial_state.items()
            },
            step_inputs={
                name_map.get(name, name): values
                for name, values in state_testbench.step_inputs.items()
            },
        )

    @staticmethod
    def _sanitize_testbench_outputs(
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None,
        name_map: Mapping[str, str],
    ) -> Mapping[str, np.ndarray | list[np.ndarray]] | None:
        if not testbench_outputs:
            return None
        return {
            name_map.get(name, name): value for name, value in testbench_outputs.items()
        }

    def _load_templates(self, emit_testbench: bool) -> dict[str, Template]:
        try:
            templates = {
                "binary": self._env.get_template("binary_op.c.j2"),
                "multi_input": self._env.get_template("multi_input_op.c.j2"),
                "where": self._env.get_template("where_op.c.j2"),
                "unary": self._env.get_template("unary_op.c.j2"),
                "clip": self._env.get_template("clip_op.c.j2"),
                "cast": self._env.get_template("cast_op.c.j2"),
                "bitcast": self._env.get_template("bitcast_op.c.j2"),
                "quantize_linear": self._env.get_template("quantize_linear_op.c.j2"),
                "dequantize_linear": self._env.get_template(
                    "dequantize_linear_op.c.j2"
                ),
                "dynamic_quantize_linear": self._env.get_template(
                    "dynamic_quantize_linear_op.c.j2"
                ),
                "dynamic_quantize_matmul": self._env.get_template(
                    "dynamic_quantize_matmul_op.c.j2"
                ),
                "qlinear_add": self._env.get_template("qlinear_add_op.c.j2"),
                "qlinear_concat": self._env.get_template("qlinear_concat_op.c.j2"),
                "qlinear_mul": self._env.get_template("qlinear_mul_op.c.j2"),
                "qlinear_where": self._env.get_template("qlinear_where_op.c.j2"),
                "qlinear_matmul": self._env.get_template("qlinear_matmul_op.c.j2"),
                "qlinear_avg_pool": self._env.get_template(
                    "qlinear_average_pool_op.c.j2"
                ),
                "qlinear_global_avg_pool": self._env.get_template(
                    "qlinear_global_average_pool_op.c.j2"
                ),
                "qlinear_softmax": self._env.get_template("qlinear_softmax_op.c.j2"),
                "qlinear_conv": self._env.get_template("qlinear_conv_op.c.j2"),
                "matmul_integer": self._env.get_template("matmul_integer_op.c.j2"),
                "matmul_integer16": self._env.get_template("matmul_integer16_op.c.j2"),
                "matmul_integer_to_float": self._env.get_template(
                    "matmul_integer_to_float_op.c.j2"
                ),
                "matmul_nbits": self._env.get_template("matmul_nbits_op.c.j2"),
                "matmul_nbits_int8": self._env.get_template(
                    "matmul_nbits_int8_op.c.j2"
                ),
                "matmul_bnb4": self._env.get_template("matmul_bnb4_op.c.j2"),
                "matmul": self._env.get_template("matmul_op.c.j2"),
                "fused_matmul": self._env.get_template("fused_matmul_op.c.j2"),
                "einsum": self._env.get_template("einsum_op.c.j2"),
                "gemm": self._env.get_template("gemm_op.c.j2"),
                "qgemm": self._env.get_template("qgemm_op.c.j2"),
                "attention": self._env.get_template("attention_op.c.j2"),
                "group_query_attention": self._env.get_template(
                    "group_query_attention_op.c.j2"
                ),
                "linear_attention": self._env.get_template("linear_attention_op.c.j2"),
                "ms_attention": self._env.get_template("ms_attention_op.c.j2"),
                "multihead_attention": self._env.get_template(
                    "multihead_attention_op.c.j2"
                ),
                "qattention": self._env.get_template("qattention_op.c.j2"),
                "rotary_embedding": self._env.get_template("rotary_embedding_op.c.j2"),
                "conv": self._env.get_template("conv_op.c.j2"),
                "causal_conv_with_state": self._env.get_template(
                    "causal_conv_with_state_op.c.j2"
                ),
                "fused_conv": self._env.get_template("fused_conv_op.c.j2"),
                "conv_integer": self._env.get_template("conv_integer_op.c.j2"),
                "col2im": self._env.get_template("col2im_op.c.j2"),
                "conv_transpose": self._env.get_template("conv_transpose_op.c.j2"),
                "deform_conv": self._env.get_template("deform_conv_op.c.j2"),
                "avg_pool": self._env.get_template("average_pool_op.c.j2"),
                "lp_pool": self._env.get_template("lp_pool_op.c.j2"),
                "batch_norm": self._env.get_template("batch_norm_op.c.j2"),
                "lp_norm": self._env.get_template("lp_normalization_op.c.j2"),
                "instance_norm": self._env.get_template(
                    "instance_normalization_op.c.j2"
                ),
                "group_norm": self._env.get_template("group_normalization_op.c.j2"),
                "layer_norm": self._env.get_template("layer_normalization_op.c.j2"),
                "skip_layer_norm": self._env.get_template(
                    "skip_layer_normalization_op.c.j2"
                ),
                "embed_layer_norm": self._env.get_template("embed_layer_norm_op.c.j2"),
                "mean_variance_norm": self._env.get_template(
                    "mean_variance_normalization_op.c.j2"
                ),
                "rms_norm": self._env.get_template("rms_normalization_op.c.j2"),
                "lrn": self._env.get_template("lrn_op.c.j2"),
                "gru": self._env.get_template("gru_op.c.j2"),
                "rnn": self._env.get_template("rnn_op.c.j2"),
                "lstm": self._env.get_template("lstm_op.c.j2"),
                "dynamic_quantize_lstm": self._env.get_template(
                    "dynamic_quantize_lstm_op.c.j2"
                ),
                "attn_lstm": self._env.get_template("attn_lstm_op.c.j2"),
                "decoder_masked_mha": self._env.get_template(
                    "decoder_masked_mha_op.c.j2"
                ),
                "moe": self._env.get_template("moe_op.c.j2"),
                "qmoe": self._env.get_template("qmoe_op.c.j2"),
                "sparse_to_dense_matmul": self._env.get_template(
                    "sparse_to_dense_matmul_op.c.j2"
                ),
                "adam": self._env.get_template("adam_op.c.j2"),
                "adagrad": self._env.get_template("adagrad_op.c.j2"),
                "momentum": self._env.get_template("momentum_op.c.j2"),
                "softmax": self._env.get_template("softmax_op.c.j2"),
                "logsoftmax": self._env.get_template("logsoftmax_op.c.j2"),
                "hardmax": self._env.get_template("hardmax_op.c.j2"),
                "nllloss": self._env.get_template(
                    "negative_log_likelihood_loss_op.c.j2"
                ),
                "softmax_cross_entropy_loss": self._env.get_template(
                    "softmax_cross_entropy_loss_op.c.j2"
                ),
                "maxpool": self._env.get_template("maxpool_op.c.j2"),
                "nhwc_maxpool": self._env.get_template("nhwc_maxpool_op.c.j2"),
                "maxunpool": self._env.get_template("maxunpool_op.c.j2"),
                "roi_align": self._env.get_template("roi_align_op.c.j2"),
                "crop_and_resize": self._env.get_template("crop_and_resize_op.c.j2"),
                "qembed_layer_norm": self._env.get_template(
                    "qembed_layer_norm_op.c.j2"
                ),
                "part_copy": self._env.get_template("part_copy_op.c.j2"),
                "concat_from_sequence": self._env.get_template(
                    "concat_from_sequence_op.c.j2"
                ),
                "compress": self._env.get_template("compress_op.c.j2"),
                "gather_elements": self._env.get_template("gather_elements_op.c.j2"),
                "gather": self._env.get_template("gather_op.c.j2"),
                "gather_block_quantized": self._env.get_template(
                    "gather_block_quantized_op.c.j2"
                ),
                "gather_nd": self._env.get_template("gather_nd_op.c.j2"),
                "scatter": self._env.get_template("scatter_op.c.j2"),
                "scatter_elements": self._env.get_template("scatter_elements_op.c.j2"),
                "scatter_nd": self._env.get_template("scatter_nd_op.c.j2"),
                "tensor_scatter": self._env.get_template("tensor_scatter_op.c.j2"),
                "transpose": self._env.get_template("transpose_op.c.j2"),
                "reshape": self._env.get_template("reshape_op.c.j2"),
                "reshape_unit_axes": self._env.get_template(
                    "reshape_unit_axes_op.c.j2"
                ),
                "identity": self._env.get_template("identity_op.c.j2"),
                "bernoulli": self._env.get_template("bernoulli_op.c.j2"),
                "random_uniform": self._env.get_template("random_uniform_op.c.j2"),
                "dropout": self._env.get_template("dropout_op.c.j2"),
                "eye_like": self._env.get_template("eye_like_op.c.j2"),
                "trilu": self._env.get_template("trilu_op.c.j2"),
                "broadcast_copy": self._env.get_template("broadcast_copy_op.c.j2"),
                "center_crop_pad": self._env.get_template("center_crop_pad_op.c.j2"),
                "pad": self._env.get_template("pad_op.c.j2"),
                "depth_to_space": self._env.get_template("depth_to_space_op.c.j2"),
                "space_to_depth": self._env.get_template("space_to_depth_op.c.j2"),
                "slice": self._env.get_template("slice_op.c.j2"),
                "slice_dynamic": self._env.get_template("slice_op_dynamic.c.j2"),
                "resize": self._env.get_template("resize_op.c.j2"),
                "grid_sample": self._env.get_template("grid_sample_op.c.j2"),
                "affine_grid": self._env.get_template("affine_grid_op.c.j2"),
                "reduce": self._env.get_template("reduce_op.c.j2"),
                "reduce_dynamic": self._env.get_template("reduce_op_dynamic.c.j2"),
                "arg_reduce": self._env.get_template("arg_reduce_op.c.j2"),
                "cdist": self._env.get_template("cdist_op.c.j2"),
                "det": self._env.get_template("det_op.c.j2"),
                "dynamic_time_warping": self._env.get_template(
                    "dynamic_time_warping_op.c.j2"
                ),
                "inverse": self._env.get_template("inverse_op.c.j2"),
                "ngram_repeat_block": self._env.get_template(
                    "ngram_repeat_block_op.c.j2"
                ),
                "sample_op": self._env.get_template("sample_op.c.j2"),
                "unfold_tensor_op": self._env.get_template("unfold_tensor_op.c.j2"),
                "maxpool_with_mask_op": self._env.get_template(
                    "maxpool_with_mask_op.c.j2"
                ),
                "conv_transpose_with_dynamic_pads_op": self._env.get_template(
                    "conv_transpose_with_dynamic_pads_op.c.j2"
                ),
                "array_feature_extractor": self._env.get_template(
                    "array_feature_extractor_op.c.j2"
                ),
                "topk": self._env.get_template("topk_op.c.j2"),
                "constant_of_shape": self._env.get_template(
                    "constant_of_shape_op.c.j2"
                ),
                "shape": self._env.get_template("shape_op.c.j2"),
                "size": self._env.get_template("size_op.c.j2"),
                "optional_has_element": self._env.get_template(
                    "optional_has_element_op.c.j2"
                ),
                "optional_get_element": self._env.get_template(
                    "optional_get_element_op.c.j2"
                ),
                "nonzero": self._env.get_template("nonzero_op.c.j2"),
                "unique": self._env.get_template("unique_op.c.j2"),
                "nonmax_suppression": self._env.get_template(
                    "nonmax_suppression_op.c.j2"
                ),
                "cumulative": self._env.get_template("cumulative_op.c.j2"),
                "stft": self._env.get_template("stft_op.c.j2"),
                "dft": self._env.get_template("dft_op.c.j2"),
                "range": self._env.get_template("range_op.c.j2"),
                "loop_range": self._env.get_template("loop_range_op.c.j2"),
                "loop_sequence_insert": self._env.get_template(
                    "loop_sequence_insert_op.c.j2"
                ),
                "blackman_window": self._env.get_template("blackman_window_op.c.j2"),
                "hamming_window": self._env.get_template("hamming_window_op.c.j2"),
                "hann_window": self._env.get_template("hann_window_op.c.j2"),
                "image_scaler": self._env.get_template("image_scaler_op.c.j2"),
                "image_decoder": self._env.get_template("image_decoder_op.c.j2"),
                "fast_gelu": self._env.get_template("fast_gelu_op.c.j2"),
                "bias_gelu": self._env.get_template("bias_gelu_op.c.j2"),
                "qlinear_unary": self._env.get_template("qlinear_unary_op.c.j2"),
                "mel_weight_matrix": self._env.get_template(
                    "mel_weight_matrix_op.c.j2"
                ),
                "one_hot": self._env.get_template("one_hot_op.c.j2"),
                "tfidf_vectorizer": self._env.get_template("tfidf_vectorizer_op.c.j2"),
                "string_concat": self._env.get_template("string_concat_op.c.j2"),
                "string_normalizer": self._env.get_template(
                    "string_normalizer_op.c.j2"
                ),
                "murmur_hash3": self._env.get_template("murmur_hash3_op.c.j2"),
                "bifurcation_detector": self._env.get_template(
                    "bifurcation_detector_op.c.j2"
                ),
                "word_conv_embedding": self._env.get_template(
                    "word_conv_embedding_op.c.j2"
                ),
                "label_encoder": self._env.get_template("label_encoder_op.c.j2"),
                "string_split": self._env.get_template("string_split_op.c.j2"),
                "tokenizer": self._env.get_template("tokenizer_op.c.j2"),
                "tree_ensemble": self._env.get_template("tree_ensemble_op.c.j2"),
                "tree_ensemble_classifier": self._env.get_template(
                    "tree_ensemble_classifier_op.c.j2"
                ),
                "split_to_sequence": self._env.get_template(
                    "split_to_sequence_op.c.j2"
                ),
                "reverse_sequence": self._env.get_template("reverse_sequence_op.c.j2"),
                "sequence_at": self._env.get_template("sequence_at_op.c.j2"),
                "sequence_construct": self._env.get_template(
                    "sequence_construct_op.c.j2"
                ),
                "sequence_empty": self._env.get_template("sequence_empty_op.c.j2"),
                "sequence_erase": self._env.get_template("sequence_erase_op.c.j2"),
                "sequence_insert": self._env.get_template("sequence_insert_op.c.j2"),
                "sequence_identity": self._env.get_template(
                    "sequence_identity_op.c.j2"
                ),
                "sequence_length": self._env.get_template("sequence_length_op.c.j2"),
            }
            if emit_testbench:
                templates["testbench"] = self._env.get_template("testbench.c.j2")
        except Exception as exc:  # pragma: no cover - template load failure
            raise CodegenError("Failed to load C template") from exc
        return templates

    def _resolve_auto_storage(self, emit: Callable[[], _T]) -> _T:
        """Run ``emit`` for the storages the auto options stand for.

        auto state and auto weights emit as static; if the static data
        (weights, static temporaries and state) is then at least
        ``AUTO_HEAP_BYTES``, it emits again with the state and the weight-file
        weights of the auto options on the heap. That pass keeps the pool
        storage auto-pool chose, since the pool does not depend on them: at
        most three emits.
        """
        auto_state = self._configured_state_storage == "auto"
        auto_weights = self._configured_weight_storage == "auto"
        if not (auto_state or auto_weights):
            return self._resolve_auto_pool(emit)
        self._last_memory = None
        try:
            result = self._resolve_auto_pool(emit)
            memory = self._last_memory
            if memory is None or memory.static_data < AUTO_HEAP_BYTES:
                return result
            move_state = auto_state and memory.state_arrays > 0
            move_weights = auto_weights and memory.weights_file > 0
            if move_state:
                self._state_storage = "malloc"
            if move_weights:
                self._weight_storage = "malloc"
            if move_state or move_weights:
                result = self._resolve_auto_pool(
                    emit, storage=self._resolved_pool_storage
                )
            return result
        finally:
            if auto_state:
                self._state_storage = "static"
            if auto_weights:
                self._weight_storage = "static"

    def _resolve_auto_pool(
        self, emit: Callable[[], _T], *, storage: str | None = None
    ) -> _T:
        """Run ``emit`` for the storage auto-pool stands for.

        auto-pool emits as static-pool; if that pool is at least
        ``AUTO_POOL_HEAP_BYTES``, it emits again as malloc-pool (same layout,
        the pool on the heap from ``<model>_load()``). A given `storage`
        (an earlier decision) is used without deciding again.
        """
        if self._configured_large_temp_storage != "auto-pool":
            return emit()
        try:
            if storage is not None:
                self._large_temp_storage = storage
                return emit()
            self._large_temp_storage = "static-pool"
            self._last_pool_size = 0
            result = emit()
            if self._last_pool_size >= AUTO_POOL_HEAP_BYTES:
                self._large_temp_storage = "malloc-pool"
                result = emit()
            self._resolved_pool_storage = self._large_temp_storage
            return result
        finally:
            self._large_temp_storage = "static-pool"

    def emit_model(
        self,
        model: LoweredModel,
        *,
        emit_testbench: bool = False,
        testbench_output_format: str = "json",
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None = None,
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None,
        testbench_optional_inputs: Mapping[str, bool] | None = None,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None = None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None = None,
        state_testbench: StateTestbenchData | None = None,
    ) -> str:
        return self._resolve_auto_storage(
            lambda: self._emit_model(
                model,
                emit_testbench=emit_testbench,
                testbench_output_format=testbench_output_format,
                testbench_inputs=testbench_inputs,
                testbench_outputs=testbench_outputs,
                testbench_optional_inputs=testbench_optional_inputs,
                variable_dim_inputs=variable_dim_inputs,
                variable_dim_outputs=variable_dim_outputs,
                state_testbench=state_testbench,
            )
        )[0]

    def emit_model_with_binding(
        self, model: LoweredModel, **emit_options: Any
    ) -> tuple[str, BindingManifest]:
        """Like ``emit_model``, plus which function and parameter carries
        which node and tensor (see ``binding_manifest``)."""
        rendered, facts = self._resolve_auto_storage(
            lambda: self._emit_model(model, with_binding=True, **emit_options)
        )
        assert facts is not None
        # Only the emit pass that auto storage keeps is parsed.
        return rendered, build_binding_manifest(rendered, facts)

    def _emit_model(
        self,
        model: LoweredModel,
        *,
        emit_testbench: bool = False,
        testbench_output_format: str = "json",
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None = None,
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None,
        testbench_optional_inputs: Mapping[str, bool] | None = None,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None = None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None = None,
        state_testbench: StateTestbenchData | None = None,
        with_binding: bool = False,
    ) -> tuple[str, BindingFacts | None]:
        original_model = model
        model, name_map = self._sanitize_model_names_with_map(model)
        self._copy_derived(model.op_context, original_model.ops, model.ops)
        testbench_inputs = self._sanitize_testbench_inputs(testbench_inputs, name_map)
        testbench_outputs = self._sanitize_testbench_outputs(
            testbench_outputs, name_map
        )
        testbench_optional_inputs = self._sanitize_testbench_optional_inputs(
            testbench_optional_inputs, name_map
        )
        state_testbench = self._sanitize_state_testbench(state_testbench, name_map)
        inline_constants, large_constants = self._partition_constants(model.constants)
        (
            dim_order,
            input_dim_names,
            output_dim_names,
            dim_values,
        ) = self._build_variable_dim_names(
            model,
            variable_dim_inputs,
            variable_dim_outputs,
        )
        tensor_dim_names = self._build_tensor_dim_names(
            model,
            input_dim_names,
            output_dim_names,
            name_map,
        )
        dim_args = self._format_dim_args_prefix(dim_order)
        self._template_globals["dim_args"] = dim_args
        templates = self._load_templates(emit_testbench)
        scalar_registry = ScalarFunctionRegistry()
        fft_kernel_registry = FFTKernelRegistry(
            literal_formatter=CEmitter._format_literal
        )
        self._setup_template_resolvers(scalar_registry, fft_kernel_registry)
        testbench_template = templates.get("testbench")
        initial_name_map = self._build_value_name_map(name_map, {})
        sequence_shape_hints = {
            name_map.get(name, name): hint
            for name, hint in self._sequence_element_shapes.items()
        }
        sequence_dim_max_sizes = self._build_sequence_dim_max_sizes(
            model, sequence_shape_hints
        )
        self._emit_state = _EmitState(
            model=model,
            templates=templates,
            scalar_registry=scalar_registry,
            fft_kernel_registry=fft_kernel_registry,
            dim_args=dim_args,
            dim_names=frozenset(dim_order),
            tensor_dim_names=tensor_dim_names,
            sequence_shape_hints=sequence_shape_hints,
            sequence_dim_max_sizes=sequence_dim_max_sizes,
            op_context=model.op_context,
            value_name_map=initial_name_map,
        )
        reserved_names = {
            model.name,
            *model.input_names,
            *model.output_names,
            *(name for name in model.input_optional_names if name is not None),
            *(name for name in model.output_optional_names if name is not None),
            *(const.name for const in model.constants),
            *self._model_global_names(model.name),
        }
        temp_buffers = self._temp_buffers(model, reserved_names=reserved_names)
        temp_name_map = {
            original: buffer.name for original, buffer in temp_buffers.items()
        }
        self._copy_temp_buffer_dim_names(tensor_dim_names, temp_name_map)
        resolved_ops = [self._resolve_op(op, temp_name_map) for op in model.ops]
        self._copy_derived(model.op_context, model.ops, resolved_ops)
        value_name_map = self._build_value_name_map(name_map, temp_name_map)
        self._emit_state.value_name_map = value_name_map
        self._propagate_tensor_dim_names(resolved_ops, tensor_dim_names)
        # After propagation: the wrapper decides heap vs static from these names.
        heap_temp_include = {
            "#include <stdlib.h>"
            for temp in dict.fromkeys(temp_buffers.values())
            if self._temp_buffer_uses_heap(
                temp,
                tensor_dim_names.get(temp.name),
            )
        }
        if self._state_on_heap(model) or self._heap_weights(model):
            heap_temp_include.add("#include <stdlib.h>")
        # A temporary written in place shares the buffer of another one.
        unique_temps = tuple(dict.fromkeys(temp_buffers.values()))
        self._op_in_place_outputs = self._in_place_outputs(model)
        pool_align_define = self._pool_align_defines(unique_temps, tensor_dim_names)
        call_args = self._call_arg_lists(model, resolved_ops, unique_temps, dim_order)
        operator_fns, call_names, call_comments = self._emit_operator_functions(
            model, resolved_ops, call_args
        )
        wrapper_fn, pool_plan, temp_memory = self._emit_model_wrapper(
            model,
            resolved_ops,
            unique_temps,
            call_args=call_args,
            call_names=call_names,
            call_comments=call_comments,
            dim_order=dim_order,
            input_dim_names=input_dim_names,
            output_dim_names=output_dim_names,
        )
        self._last_pool_size = pool_plan.size if pool_plan.offsets else 0
        emitted_testbench = None
        if emit_testbench and testbench_template is not None:
            emitted_testbench = self._emit_testbench(
                model,
                testbench_template,
                testbench_output_format=testbench_output_format,
                testbench_inputs=testbench_inputs,
                testbench_outputs=testbench_outputs,
                testbench_optional_inputs=testbench_optional_inputs,
                input_dim_names=input_dim_names,
                output_dim_names=output_dim_names,
                dim_order=dim_order,
                dim_values=dim_values,
                weight_data_filename=self._weight_data_filename(model),
                state_testbench=state_testbench,
            )
        scalar_functions = scalar_registry.render()
        scalar_include_lines = (
            scalar_registry.include_lines() if scalar_functions else []
        )
        scalar_includes = {
            line for line in scalar_include_lines if line.startswith("#include ")
        }
        scalar_preamble = [
            line for line in scalar_include_lines if not line.startswith("#include ")
        ]
        image_decoder_support = self._emit_image_decoder_support(resolved_ops)
        fft_kernel_functions = fft_kernel_registry.render()
        fft_kernel_include_lines = (
            fft_kernel_registry.include_lines() if fft_kernel_functions else []
        )
        fft_kernel_includes = {
            line for line in fft_kernel_include_lines if line.startswith("#include ")
        }
        fft_kernel_preamble = [
            line
            for line in fft_kernel_include_lines
            if not line.startswith("#include ")
        ]
        testbench_math_include = set()
        if emit_testbench and self._testbench_requires_math(
            model, self._testbench_value_arrays(testbench_inputs, state_testbench)
        ):
            testbench_math_include.add("#include <math.h>")
        includes = self._collect_includes(
            original_model,
            list(original_model.ops),
            emit_testbench=emit_testbench,
            extra_includes=(
                scalar_includes
                | fft_kernel_includes
                | testbench_math_include
                | heap_temp_include
            ),
            needs_weight_loader=bool(large_constants),
        )
        memory = self._memory_report(
            model, inline_constants, large_constants, temp_memory
        )
        sections = [
            self._emit_header_comment(model.header, memory=memory),
            "",
            *includes,
            "",
            # One blank line between the #ifndef blocks of the macros.
            "\n\n".join(
                (
                    self._emit_index_type_define(),
                    self._emit_unused_define(),
                    self._emit_node_function_define(model),
                    self._emit_string_max_len_define(),
                    self._emit_sequence_max_len_define(),
                    *pool_align_define,
                )
            ),
            *self._api_header_include(),
        ]
        float8_typedefs = CEmitter._emit_float8_typedefs(
            {
                *original_model.input_dtypes,
                *original_model.output_dtypes,
                *(c.dtype for c in original_model.constants),
            }
        )
        if float8_typedefs:
            sections.extend(("", float8_typedefs))
        if scalar_preamble:
            sections.extend(("", *scalar_preamble))
        if fft_kernel_preamble:
            sections.extend(("", *fft_kernel_preamble))
        sections.append("")
        constants_section = self._emit_constant_declarations(inline_constants)
        if constants_section:
            sections.extend((constants_section.rstrip(), ""))
        storage_declarations = self._emit_constant_storage_declarations(
            large_constants, heap=self._weight_storage == "malloc"
        )
        if storage_declarations:
            sections.extend((storage_declarations.rstrip(), ""))
        constants_section = self._emit_constant_definitions(
            inline_constants, storage_prefix="const"
        )
        if constants_section:
            sections.extend((constants_section.rstrip(), ""))
        large_constants_section = self._emit_constant_storage_definitions(
            large_constants, storage_prefix="", heap=self._weight_storage == "malloc"
        )
        if large_constants_section:
            sections.extend((large_constants_section.rstrip(), ""))
        if scalar_functions:
            sections.extend(("\n".join(scalar_functions), ""))
        if fft_kernel_functions:
            sections.extend(("\n".join(fft_kernel_functions), ""))
        if image_decoder_support:
            sections.extend((image_decoder_support.rstrip(), ""))
        weight_loader = self._emit_weight_loader(model, large_constants, pool_plan)
        if model.state_bindings:
            sections.extend((self._emit_state_buffers(model, name_map), ""))
        sections.extend(
            (
                operator_fns.rstrip(),
                "",
                weight_loader.rstrip(),
                "",
            )
        )
        if model.state_bindings:
            sections.extend((self._emit_state_reset(model), ""))
        sections.append(wrapper_fn)
        if emitted_testbench is not None:
            sections.extend(
                (
                    "",
                    emitted_testbench,
                )
            )
        sections.append("")
        rendered = "\n".join(sections)
        if not rendered.endswith("\n"):
            rendered += "\n"
        if not with_binding:
            return rendered, None
        load_allocates = bool(
            self._temp_pool_allocation_lines(model, pool_plan)
            or self._state_allocation_lines(model)
            or (self._weight_storage == "malloc" and large_constants)
        )
        return rendered, self._binding_facts(
            original_model,
            model,
            name_map,
            call_names=call_names,
            dim_order=tuple(dim_order),
            file_weights=tuple(const.name for const in large_constants),
            load_allocates=load_allocates,
        )

    def _helper_arguments(self, op: OpBase) -> tuple[HelperArguments, ...]:
        """The helper calls the op declares, named as in the generated code.

        A call of a helper that no kernel requested is left out; the unit
        spec reads a declaration only for a helper the function body calls.
        """
        registry = self.require_emit_state().scalar_registry
        if registry is None:
            return ()
        result = []
        for call in op.helper_calls(self):
            name = registry.requested_name(
                ScalarFunctionKey(
                    function=call.function, return_type=call.dtype, params=call.params
                )
            )
            if name is not None:
                result.append(HelperArguments(name, call.arguments, call.reason))
        return tuple(result)

    def _binding_facts(
        self,
        original_model: LoweredModel,
        model: LoweredModel,
        name_map: Mapping[str, str],
        *,
        call_names: Sequence[str],
        dim_order: tuple[str, ...],
        file_weights: tuple[str, ...],
        load_allocates: bool,
    ) -> BindingFacts:
        """What the binding manifest needs from one emission.

        ``model`` is the sanitized model; its ops pass the same arguments as
        the calls in the model function, under the names they have before
        temporaries take over their buffers.
        """
        reverse_name_map = {c_name: name for name, c_name in name_map.items()}
        in_place_sources = dict(original_model.in_place)
        node_calls = []
        for index, op in enumerate(model.ops):
            info = model.node_infos[index]
            in_place_outputs = self._op_in_place_outputs[index]
            args = (
                *dim_order,
                *self._op_call_args(
                    op,
                    sequence_temp_count_names=set(),
                    temp_runtime_dim_names=set(),
                    growing_state_args={},
                    in_place_outputs=in_place_outputs,
                ),
            )
            read_inputs = info.read_inputs()
            in_place = {
                read_inputs.index(in_place_sources[info.outputs[output]]): output
                for output in in_place_outputs
            }
            node_calls.append(
                NodeCallFacts(
                    index=index,
                    function=call_names[index],
                    op_type=info.op_type,
                    name=info.name,
                    origin=info.origin,
                    inputs=info.read_inputs(),
                    outputs=info.outputs,
                    arg_tensors=arg_tensor_names(args, reverse_name_map),
                    accumulation_types=self._op_accumulation_types[index],
                    accumulation_order=op.accumulation_order(),
                    writes_outputs_once=op.writes_outputs_once(),
                    helper_arguments=self._op_helper_arguments[index],
                    folded={
                        item.index: item.nodes
                        for item in info.folded_inputs
                        if item.nodes
                    },
                    in_place=in_place,
                )
            )
        return BindingFacts(
            model_function=model.name,
            load_function=f"{model.name}_load",
            unload_function=self._unload_name(model),
            input_params={
                c_name: (index, name)
                for index, (name, c_name) in enumerate(
                    zip(original_model.input_names, model.input_names)
                )
            },
            output_params={
                c_name: (index, name)
                for index, (name, c_name) in enumerate(
                    zip(original_model.output_names, model.output_names)
                )
            },
            dim_order=dim_order,
            dim_bounds={
                name: (
                    self._dim_param_lower_bounds.get(name),
                    self._dim_param_upper_bounds.get(name),
                )
                for name in dim_order
            },
            node_calls=tuple(node_calls),
            file_weights=file_weights,
            load_allocates=load_allocates,
        )

    def emit_model_with_data_file(
        self,
        model: LoweredModel,
        *,
        emit_testbench: bool = False,
        testbench_output_format: str = "json",
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None = None,
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None,
        testbench_optional_inputs: Mapping[str, bool] | None = None,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None = None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None = None,
        state_testbench: StateTestbenchData | None = None,
    ) -> tuple[str, str]:
        return self._resolve_auto_storage(
            lambda: self._emit_model_with_data_file(
                model,
                emit_testbench=emit_testbench,
                testbench_output_format=testbench_output_format,
                testbench_inputs=testbench_inputs,
                testbench_outputs=testbench_outputs,
                testbench_optional_inputs=testbench_optional_inputs,
                variable_dim_inputs=variable_dim_inputs,
                variable_dim_outputs=variable_dim_outputs,
                state_testbench=state_testbench,
            )
        )

    def _emit_model_with_data_file(
        self,
        model: LoweredModel,
        *,
        emit_testbench: bool = False,
        testbench_output_format: str = "json",
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None = None,
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None,
        testbench_optional_inputs: Mapping[str, bool] | None = None,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None = None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None = None,
        state_testbench: StateTestbenchData | None = None,
    ) -> tuple[str, str]:
        original_model = model
        model, name_map = self._sanitize_model_names_with_map(model)
        self._copy_derived(model.op_context, original_model.ops, model.ops)
        testbench_inputs = self._sanitize_testbench_inputs(testbench_inputs, name_map)
        testbench_outputs = self._sanitize_testbench_outputs(
            testbench_outputs, name_map
        )
        testbench_optional_inputs = self._sanitize_testbench_optional_inputs(
            testbench_optional_inputs, name_map
        )
        state_testbench = self._sanitize_state_testbench(state_testbench, name_map)
        inline_constants, large_constants = self._partition_constants(model.constants)
        (
            dim_order,
            input_dim_names,
            output_dim_names,
            dim_values,
        ) = self._build_variable_dim_names(
            model,
            variable_dim_inputs,
            variable_dim_outputs,
        )
        tensor_dim_names = self._build_tensor_dim_names(
            model,
            input_dim_names,
            output_dim_names,
            name_map,
        )
        dim_args = self._format_dim_args_prefix(dim_order)
        self._template_globals["dim_args"] = dim_args
        templates = self._load_templates(emit_testbench)
        scalar_registry = ScalarFunctionRegistry()
        fft_kernel_registry = FFTKernelRegistry(
            literal_formatter=CEmitter._format_literal
        )
        self._setup_template_resolvers(scalar_registry, fft_kernel_registry)
        testbench_template = templates.get("testbench")
        initial_name_map = self._build_value_name_map(name_map, {})
        sequence_shape_hints = {
            name_map.get(name, name): hint
            for name, hint in self._sequence_element_shapes.items()
        }
        sequence_dim_max_sizes = self._build_sequence_dim_max_sizes(
            model, sequence_shape_hints
        )
        self._emit_state = _EmitState(
            model=model,
            templates=templates,
            scalar_registry=scalar_registry,
            fft_kernel_registry=fft_kernel_registry,
            dim_args=dim_args,
            dim_names=frozenset(dim_order),
            tensor_dim_names=tensor_dim_names,
            sequence_shape_hints=sequence_shape_hints,
            sequence_dim_max_sizes=sequence_dim_max_sizes,
            op_context=model.op_context,
            value_name_map=initial_name_map,
        )
        reserved_names = {
            model.name,
            *model.input_names,
            *model.output_names,
            *(name for name in model.input_optional_names if name is not None),
            *(name for name in model.output_optional_names if name is not None),
            *(const.name for const in model.constants),
            *self._model_global_names(model.name),
        }
        temp_buffers = self._temp_buffers(model, reserved_names=reserved_names)
        temp_name_map = {
            original: buffer.name for original, buffer in temp_buffers.items()
        }
        self._copy_temp_buffer_dim_names(tensor_dim_names, temp_name_map)
        resolved_ops = [self._resolve_op(op, temp_name_map) for op in model.ops]
        self._copy_derived(model.op_context, model.ops, resolved_ops)
        value_name_map = self._build_value_name_map(name_map, temp_name_map)
        self._emit_state.value_name_map = value_name_map
        self._propagate_tensor_dim_names(resolved_ops, tensor_dim_names)
        # After propagation: the wrapper decides heap vs static from these names.
        heap_temp_include = {
            "#include <stdlib.h>"
            for temp in dict.fromkeys(temp_buffers.values())
            if self._temp_buffer_uses_heap(
                temp,
                tensor_dim_names.get(temp.name),
            )
        }
        if self._state_on_heap(model) or self._heap_weights(model):
            heap_temp_include.add("#include <stdlib.h>")
        # A temporary written in place shares the buffer of another one.
        unique_temps = tuple(dict.fromkeys(temp_buffers.values()))
        self._op_in_place_outputs = self._in_place_outputs(model)
        pool_align_define = self._pool_align_defines(unique_temps, tensor_dim_names)
        call_args = self._call_arg_lists(model, resolved_ops, unique_temps, dim_order)
        operator_fns, call_names, call_comments = self._emit_operator_functions(
            model, resolved_ops, call_args
        )
        wrapper_fn, pool_plan, temp_memory = self._emit_model_wrapper(
            model,
            resolved_ops,
            unique_temps,
            call_args=call_args,
            call_names=call_names,
            call_comments=call_comments,
            dim_order=dim_order,
            input_dim_names=input_dim_names,
            output_dim_names=output_dim_names,
        )
        self._last_pool_size = pool_plan.size if pool_plan.offsets else 0
        emitted_testbench = None
        if emit_testbench and testbench_template is not None:
            emitted_testbench = self._emit_testbench(
                model,
                testbench_template,
                testbench_output_format=testbench_output_format,
                testbench_inputs=testbench_inputs,
                testbench_outputs=testbench_outputs,
                testbench_optional_inputs=testbench_optional_inputs,
                input_dim_names=input_dim_names,
                output_dim_names=output_dim_names,
                dim_order=dim_order,
                dim_values=dim_values,
                weight_data_filename=self._weight_data_filename(model),
                state_testbench=state_testbench,
            )
        scalar_functions = scalar_registry.render()
        scalar_include_lines = (
            scalar_registry.include_lines() if scalar_functions else []
        )
        scalar_includes = {
            line for line in scalar_include_lines if line.startswith("#include ")
        }
        scalar_preamble = [
            line for line in scalar_include_lines if not line.startswith("#include ")
        ]
        image_decoder_support = self._emit_image_decoder_support(resolved_ops)
        fft_kernel_functions = fft_kernel_registry.render()
        fft_kernel_include_lines = (
            fft_kernel_registry.include_lines() if fft_kernel_functions else []
        )
        fft_kernel_includes = {
            line for line in fft_kernel_include_lines if line.startswith("#include ")
        }
        fft_kernel_preamble = [
            line
            for line in fft_kernel_include_lines
            if not line.startswith("#include ")
        ]
        testbench_math_include = set()
        if emit_testbench and self._testbench_requires_math(
            model, self._testbench_value_arrays(testbench_inputs, state_testbench)
        ):
            testbench_math_include.add("#include <math.h>")
        includes = self._collect_includes(
            original_model,
            list(original_model.ops),
            emit_testbench=emit_testbench,
            extra_includes=(
                scalar_includes
                | fft_kernel_includes
                | testbench_math_include
                | heap_temp_include
            ),
            needs_weight_loader=bool(large_constants),
        )
        memory = self._memory_report(
            model, inline_constants, large_constants, temp_memory
        )
        sections = [
            self._emit_header_comment(model.header, memory=memory),
            "",
            *includes,
            "",
            # One blank line between the #ifndef blocks of the macros.
            "\n\n".join(
                (
                    self._emit_index_type_define(),
                    self._emit_unused_define(),
                    self._emit_node_function_define(model),
                    self._emit_string_max_len_define(),
                    self._emit_sequence_max_len_define(),
                    *pool_align_define,
                )
            ),
            *self._api_header_include(),
        ]
        float8_typedefs = CEmitter._emit_float8_typedefs(
            {
                *original_model.input_dtypes,
                *original_model.output_dtypes,
                *(c.dtype for c in original_model.constants),
            }
        )
        if float8_typedefs:
            sections.extend(("", float8_typedefs))
        if scalar_preamble:
            sections.extend(("", *scalar_preamble))
        if fft_kernel_preamble:
            sections.extend(("", *fft_kernel_preamble))
        sections.append("")
        constants_section = self._emit_constant_declarations(inline_constants)
        if constants_section:
            sections.extend((constants_section.rstrip(), ""))
        storage_declarations = self._emit_constant_storage_declarations(
            large_constants, heap=self._weight_storage == "malloc"
        )
        if storage_declarations:
            sections.extend((storage_declarations.rstrip(), ""))
        large_constants_section = self._emit_constant_storage_definitions(
            large_constants, storage_prefix="", heap=self._weight_storage == "malloc"
        )
        if large_constants_section:
            sections.extend((large_constants_section.rstrip(), ""))
        if scalar_functions:
            sections.extend(("\n".join(scalar_functions), ""))
        if fft_kernel_functions:
            sections.extend(("\n".join(fft_kernel_functions), ""))
        if image_decoder_support:
            sections.extend((image_decoder_support.rstrip(), ""))
        weight_loader = self._emit_weight_loader(model, large_constants, pool_plan)
        if model.state_bindings:
            sections.extend((self._emit_state_buffers(model, name_map), ""))
        sections.extend(
            (
                operator_fns.rstrip(),
                "",
                weight_loader.rstrip(),
                "",
            )
        )
        if model.state_bindings:
            sections.extend((self._emit_state_reset(model), ""))
        sections.append(wrapper_fn)
        if emitted_testbench is not None:
            sections.extend(
                (
                    "",
                    emitted_testbench,
                )
            )
        sections.append("")
        main_rendered = "\n".join(sections)
        if not main_rendered.endswith("\n"):
            main_rendered += "\n"
        data_includes = self._collect_constant_includes(inline_constants)
        data_sections = [self._emit_header_comment(model.header), ""]
        if data_includes:
            data_sections.extend((*data_includes, ""))
        else:
            data_sections.append("")
        data_sections.extend((self._emit_unused_define(), ""))
        data_constants = self._emit_constant_definitions(
            inline_constants, storage_prefix="const"
        )
        if data_constants:
            data_sections.append(data_constants.rstrip())
        data_sections.append("")
        data_rendered = "\n".join(data_sections)
        if not data_rendered.endswith("\n"):
            data_rendered += "\n"
        return main_rendered, data_rendered

    def emit_testbench(
        self,
        model: LoweredModel,
        *,
        testbench_output_format: str = "json",
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None = None,
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None,
        testbench_optional_inputs: Mapping[str, bool] | None = None,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None = None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None = None,
        state_testbench: StateTestbenchData | None = None,
    ) -> str:
        original_model = model
        model, name_map = self._sanitize_model_names_with_map(model)
        self._copy_derived(model.op_context, original_model.ops, model.ops)
        testbench_inputs = self._sanitize_testbench_inputs(testbench_inputs, name_map)
        testbench_outputs = self._sanitize_testbench_outputs(
            testbench_outputs, name_map
        )
        testbench_optional_inputs = self._sanitize_testbench_optional_inputs(
            testbench_optional_inputs, name_map
        )
        state_testbench = self._sanitize_state_testbench(state_testbench, name_map)
        dim_order, _in_dims, _out_dims, dim_values = self._build_variable_dim_names(
            model,
            variable_dim_inputs,
            variable_dim_outputs,
        )
        dim_args = self._format_dim_args_prefix(dim_order)
        self._template_globals["dim_args"] = dim_args
        templates = self._load_templates(True)
        testbench_template = templates.get("testbench")
        if testbench_template is None:
            raise CodegenError("Failed to load testbench template")
        scalar_registry = ScalarFunctionRegistry()
        fft_kernel_registry = FFTKernelRegistry(
            literal_formatter=CEmitter._format_literal
        )
        self._setup_template_resolvers(scalar_registry, fft_kernel_registry)
        tensor_dim_names = self._build_tensor_dim_names(model, {}, {}, name_map)
        initial_name_map = self._build_value_name_map(name_map, {})
        sequence_shape_hints = {
            name_map.get(name, name): hint
            for name, hint in self._sequence_element_shapes.items()
        }
        sequence_dim_max_sizes = self._build_sequence_dim_max_sizes(
            model, sequence_shape_hints
        )
        self._emit_state = _EmitState(
            model=model,
            templates=templates,
            scalar_registry=scalar_registry,
            fft_kernel_registry=fft_kernel_registry,
            dim_args=dim_args,
            dim_names=frozenset(dim_order),
            tensor_dim_names=tensor_dim_names,
            sequence_shape_hints=sequence_shape_hints,
            sequence_dim_max_sizes=sequence_dim_max_sizes,
            op_context=model.op_context,
            value_name_map=initial_name_map,
        )
        rendered = self._emit_testbench(
            model,
            testbench_template,
            testbench_output_format=testbench_output_format,
            testbench_inputs=testbench_inputs,
            testbench_outputs=testbench_outputs,
            testbench_optional_inputs=testbench_optional_inputs,
            input_dim_names=_in_dims,
            output_dim_names=_out_dims,
            dim_order=dim_order,
            dim_values=dim_values,
            weight_data_filename=self._weight_data_filename(model),
            state_testbench=state_testbench,
        )
        if not rendered.endswith("\n"):
            rendered += "\n"
        return rendered

    @staticmethod
    def _emit_header_comment(
        header: ModelHeader, *, memory: MemoryReport | None = None
    ) -> str:
        lines: list[str] = [header.generator, ""]
        lines.append("Codegen settings:")
        if header.codegen_settings:
            for key, value in header.codegen_settings:
                lines.append(f"  {key}: {value}")
        else:
            lines.append("  n/a")
        if memory is not None:
            lines.append(MEMORY_TITLE)
            lines.extend(f"  {line}" for line in memory.lines())
        lines.append(f"Model checksum (sha256): {header.model_checksum or 'n/a'}")
        lines.append(f"Model name: {header.model_name or 'n/a'}")
        lines.append(f"Graph name: {header.graph_name or 'n/a'}")
        lines.append(
            "Inputs: "
            f"{header.input_count} Outputs: {header.output_count} "
            f"Nodes: {header.node_count} Initializers: {header.initializer_count}"
        )
        lines.append(f"IR version: {header.ir_version or 'n/a'}")
        lines.append(f"Model version: {header.model_version or 'n/a'}")
        lines.append(f"Domain: {header.domain or 'n/a'}")
        producer = header.producer_name or "n/a"
        producer_version = header.producer_version or "n/a"
        lines.append(f"Producer: {producer} (version: {producer_version})")
        if header.opset_imports:
            opset_items = []
            for domain, version in header.opset_imports:
                opset_domain = domain or "ai.onnx"
                opset_items.append(f"{opset_domain}={version}")
            lines.append(f"Opset imports: {', '.join(opset_items)}")
        else:
            lines.append("Opset imports: n/a")
        lines.append("Description:")
        lines.extend(_format_multiline_value(header.description))
        lines.append("Graph description:")
        lines.extend(_format_multiline_value(header.graph_description))
        lines.append("Metadata:")
        if header.metadata_props:
            for key, value in header.metadata_props:
                lines.append(f"  {key}: {value}")
        else:
            lines.append("  n/a")
        comment_lines = ["/*"]
        comment_lines.extend(f" * {line}" if line else " *" for line in lines)
        comment_lines.append(" */")
        return "\n".join(comment_lines)

    @staticmethod
    def _format_node_attr_value(value: object) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            rendered = ", ".join(
                CEmitter._format_node_attr_value(item) for item in value
            )
            return f"[{rendered}]"
        if hasattr(value, "tolist"):
            try:
                return CEmitter._format_node_attr_value(value.tolist())
            except Exception:
                return repr(value)
        return repr(value)

    @staticmethod
    def _emit_node_comment(node_info: NodeInfo, index: int) -> str:
        lines = [
            f"Node {index}:",
            f"OpType: {node_info.op_type}",
            f"Name: {node_info.name}" if node_info.name else "Name: n/a",
            "Inputs: " + (", ".join(node_info.inputs) if node_info.inputs else "n/a"),
            "Outputs: "
            + (", ".join(node_info.outputs) if node_info.outputs else "n/a"),
        ]
        if node_info.attrs:
            lines.append("Attrs:")
            for key, value in sorted(node_info.attrs.items()):
                rendered = CEmitter._format_node_attr_value(value)
                lines.append(f"  {key}: {rendered}")
        else:
            lines.append("Attrs: n/a")
        lines.extend(node_info.notes)
        comment_lines = ["/*"]
        comment_lines.extend(f" * {line}" if line else " *" for line in lines)
        comment_lines.append(" */")
        return "\n".join(comment_lines)

    @staticmethod
    def _emit_constant_comment(constant: ConstTensor, index: int) -> str:
        shape = constant.shape
        lines = [
            f"Weight {index}:",
            f"Name: {constant.name}",
            f"Shape: {shape if shape else '[]'}",
            f"Elements: {CEmitter._element_count(shape)}",
            f"Dtype: {constant.dtype.onnx_name}",
        ]
        comment_lines = ["/*"]
        comment_lines.extend(f" * {line}" if line else " *" for line in lines)
        comment_lines.append(" */")
        return "\n".join(comment_lines)

    @staticmethod
    def _collect_constant_includes(constants: tuple[ConstTensor, ...]) -> list[str]:
        if not constants:
            return []
        includes: list[str] = []
        dtypes = {const.dtype for const in constants}
        if any(
            dtype
            in {
                ScalarType.I64,
                ScalarType.I32,
                ScalarType.I16,
                ScalarType.I8,
                ScalarType.U64,
                ScalarType.U32,
                ScalarType.U16,
                ScalarType.U8,
            }
            for dtype in dtypes
        ):
            includes.append("#include <stdint.h>")
        if ScalarType.BOOL in dtypes:
            includes.append("#include <stdbool.h>")
        if CEmitter._constants_need_math(constants):
            includes.append("#include <math.h>")
        return includes

    @staticmethod
    def _constants_need_math(constants: tuple[ConstTensor, ...]) -> bool:
        float_dtypes = {
            ScalarType.F16,
            ScalarType.BF16,
            ScalarType.F32,
            ScalarType.F64,
        }
        for const in constants:
            if const.dtype not in float_dtypes:
                continue
            for value in const.data:
                if not math.isfinite(float(value)):
                    return True
        return False

    @staticmethod
    def _scalar_function_name(
        function: ScalarFunction,
        dtype: ScalarType,
        registry: ScalarFunctionRegistry,
        *,
        params: tuple[float, ...] = (),
    ) -> str | None:
        registry_functions = {
            ScalarFunction.ABS,
            ScalarFunction.ADD,
            ScalarFunction.ACOS,
            ScalarFunction.ACOSH,
            ScalarFunction.AFFINE,
            ScalarFunction.LOGICAL_AND,
            ScalarFunction.ASIN,
            ScalarFunction.ASINH,
            ScalarFunction.ATAN,
            ScalarFunction.ATANH,
            ScalarFunction.BITWISE_AND,
            ScalarFunction.BITWISE_LEFT_SHIFT,
            ScalarFunction.BITWISE_NOT,
            ScalarFunction.BITWISE_OR,
            ScalarFunction.BITWISE_RIGHT_SHIFT,
            ScalarFunction.BITWISE_XOR,
            ScalarFunction.BINARIZER,
            ScalarFunction.CEIL,
            ScalarFunction.CELU,
            ScalarFunction.COS,
            ScalarFunction.COSH,
            ScalarFunction.DIV,
            ScalarFunction.ELU,
            ScalarFunction.ERF,
            ScalarFunction.EXP,
            ScalarFunction.FLOOR,
            ScalarFunction.FMAX,
            ScalarFunction.FMIN,
            ScalarFunction.GELU,
            ScalarFunction.GELU_TANH,
            ScalarFunction.HARDSIGMOID,
            ScalarFunction.HARDSWISH,
            ScalarFunction.LLRINT,
            ScalarFunction.LOG,
            ScalarFunction.FMOD,
            ScalarFunction.REMAINDER,
            ScalarFunction.LEAKY_RELU,
            ScalarFunction.MISH,
            ScalarFunction.MUL,
            ScalarFunction.NEARBYINT,
            ScalarFunction.NEG,
            ScalarFunction.LOGICAL_NOT,
            ScalarFunction.LOGICAL_OR,
            ScalarFunction.POW,
            ScalarFunction.RECIPROCAL,
            ScalarFunction.RELU,
            ScalarFunction.ROUND,
            ScalarFunction.SELU,
            ScalarFunction.SHRINK,
            ScalarFunction.SIGMOID,
            ScalarFunction.SIGN,
            ScalarFunction.SIN,
            ScalarFunction.SINH,
            ScalarFunction.SOFTPLUS,
            ScalarFunction.SOFTSIGN,
            ScalarFunction.SQRT,
            ScalarFunction.SUB,
            ScalarFunction.SWISH,
            ScalarFunction.TAN,
            ScalarFunction.TANH,
            ScalarFunction.SCALED_TANH,
            ScalarFunction.THRESHOLDED_RELU,
            ScalarFunction.LOGICAL_XOR,
            ScalarFunction.ISNEGINF,
            ScalarFunction.ISPOSINF,
        }
        if function in {ScalarFunction.MAXIMUM, ScalarFunction.MINIMUM}:
            if dtype in {ScalarType.BF16, ScalarType.F32, ScalarType.F64}:
                scalar_function = (
                    ScalarFunction.MAXIMUM
                    if function == ScalarFunction.MAXIMUM
                    else ScalarFunction.MINIMUM
                )
            else:
                scalar_function = function
        elif function in registry_functions:
            scalar_function = function
        else:
            return None
        try:
            return registry.request(
                ScalarFunctionKey(
                    function=scalar_function, return_type=dtype, params=params
                )
            )
        except ScalarFunctionError:
            return None

    def _rnn_activation_function_name(
        self,
        kind: int,
        alpha: float,
        beta: float,
        dtype: ScalarType,
        registry: ScalarFunctionRegistry,
    ) -> str:
        spec = _LSTM_ACTIVATION_SPECS.get(kind)
        if spec is None:
            raise CodegenError(f"Unsupported RNN activation kind for codegen: {kind}")
        function, param_count = spec
        if param_count == 0:
            params = ()
        elif param_count == 1:
            params = (alpha,)
        else:
            params = (alpha, beta)
        name = self._scalar_function_name(function, dtype, registry, params=params)
        if name is None:
            raise CodegenError(
                f"Failed to resolve scalar function for RNN activation kind {kind}"
            )
        return name

    def _emit_image_decoder_support(self, resolved_ops: list[OpBase]) -> str | None:
        """Render the shared decode helpers once per model when needed.

        Decoder library headers are included inside this section (mid-file
        includes are valid C) so the include whitelist in
        ``_collect_includes`` stays limited to the C standard library.
        """
        if not any(isinstance(op, ImageDecoderOp) for op in resolved_ops):
            return None
        plan = resolve_image_decoder_plan(self._image_decoder_libs)
        format_libraries = dict(plan.format_to_library)
        format_functions = {
            image_format: image_decoder_function_name(library)
            for image_format, library in plan.format_to_library
        }
        used_names = {library.name for library in plan.used_libraries}
        stb_only_defines = sorted(
            STB_FORMAT_DEFINES[image_format]
            for image_format, library in plan.format_to_library
            if library == "stb"
        )
        context: dict[str, object] = {
            "format_functions": format_functions,
            "format_libraries": format_libraries,
            "stb_only_defines": stb_only_defines,
        }
        for name in IMAGE_DECODER_LIBRARIES:
            context[f"use_{name.replace('-', '_')}"] = name in used_names
        template = self._env.get_template("image_decoder_support.c.j2")
        return template.render(**context)

    @staticmethod
    def _collect_includes(
        model: LoweredModel,
        resolved_ops: list[OpBase],
        *,
        emit_testbench: bool,
        extra_includes: set[str] | None = None,
        needs_weight_loader: bool = False,
    ) -> list[str]:
        includes: set[str] = {"#include <stdint.h>"}
        if emit_testbench:
            includes.add("#include <stdio.h>")
            # testbench uses memcpy() to copy string tensor inputs
            if ScalarType.STRING in {*model.input_dtypes, *model.output_dtypes}:
                includes.add("#include <string.h>")
        if needs_weight_loader:
            includes.add("#include <stdio.h>")
        if extra_includes:
            includes.update(extra_includes)

        model_dtypes: set[ScalarType] = {
            *model.input_dtypes,
            *model.output_dtypes,
            *(const.dtype for const in model.constants),
        }

        ctx = model.op_context
        for op in resolved_ops:
            includes.update(op.required_includes(ctx))
            model_dtypes.update(op.extra_model_dtypes(ctx))

        model_dtypes.update(op.resolved_output_dtype(ctx) for op in resolved_ops)
        if CEmitter._needs_stdint(model_dtypes, (), has_resize=False):
            includes.add("#include <stdint.h>")
        if ScalarType.BOOL in model_dtypes:
            includes.add("#include <stdbool.h>")
        if CEmitter._constants_need_math(model.constants):
            includes.add("#include <math.h>")
        ordered_includes = (
            "#include <stdint.h>",
            "#include <stdio.h>",
            "#include <stddef.h>",
            "#include <stdbool.h>",
            "#include <stdlib.h>",
            "#include <math.h>",
            "#include <float.h>",
            "#include <limits.h>",
            "#include <ctype.h>",
            "#include <string.h>",
            "#include <strings.h>",
            "#include <regex.h>",
        )
        return [include for include in ordered_includes if include in includes]

    @staticmethod
    def _emit_index_type_define() -> str:
        return "\n".join(
            (
                "#ifndef idx_t",
                "#define idx_t int32_t",
                "#endif",
            )
        )

    @staticmethod
    def _emit_float8_typedefs(model_dtypes: set[ScalarType]) -> str | None:
        _FLOAT8_TYPEDEFS = {
            ScalarType.F4E2M1: "typedef uint8_t emx_float4e2m1_t;",
            ScalarType.F8E4M3FN: "typedef uint8_t emx_float8e4m3fn_t;",
            ScalarType.F8E4M3FNUZ: "typedef uint8_t emx_float8e4m3fnuz_t;",
            ScalarType.F8E5M2: "typedef uint8_t emx_float8e5m2_t;",
            ScalarType.F8E5M2FNUZ: "typedef uint8_t emx_float8e5m2fnuz_t;",
            ScalarType.F8E8M0FNU: "typedef uint8_t emx_float8e8m0fnu_t;",
        }
        lines = [
            _FLOAT8_TYPEDEFS[dt]
            for dt in sorted(_FLOAT8_TYPEDEFS, key=lambda d: d.value)
            if dt in model_dtypes
        ]
        return "\n".join(lines) if lines else None

    @staticmethod
    def _emit_unused_define() -> str:
        return "\n".join(
            (
                "#ifndef EMX_UNUSED",
                "#if defined(__GNUC__) || defined(__clang__)",
                "#define EMX_UNUSED __attribute__((unused))",
                "#else",
                "#define EMX_UNUSED",
                "#endif",
                "#endif",
            )
        )

    def _node_function_inlining(self, model: LoweredModel) -> str:
        """always, none or noinline: what auto stands for with this model."""
        if self._inline_node_functions != "auto":
            return self._inline_node_functions
        return "always" if len(model.ops) < AUTO_INLINE_MAX_NODES else "noinline"

    def _emit_node_function_define(self, model: LoweredModel) -> str:
        inlining = self._node_function_inlining(model)
        if inlining == "noinline":
            # noinline is no standard C: EMX_NOINLINE holds the compiler's
            # spelling; define it before the file for other compilers.
            noinline: tuple[str, ...] = (
                "#ifndef EMX_NOINLINE",
                "#if defined(__GNUC__) || defined(__clang__)",
                "#define EMX_NOINLINE __attribute__((noinline))",
                "#elif defined(_MSC_VER)",
                "#define EMX_NOINLINE __declspec(noinline)",
                "#else",
                "#define EMX_NOINLINE",
                "#endif",
                "#endif",
            )
            specifier = "static EMX_NOINLINE"
        else:
            noinline = ()
            specifier = "static inline" if inlining == "always" else "static"
        node_fn = "\n".join(
            ("#ifndef EMX_NODE_FN", f"#define EMX_NODE_FN {specifier}", "#endif")
        )
        # A blank line between the two #ifndef blocks, as between the others.
        return "\n\n".join(("\n".join(noinline), node_fn)) if noinline else node_fn

    @staticmethod
    def _emit_string_max_len_define() -> str:
        return "\n".join(
            (
                "#ifndef EMX_STRING_MAX_LEN",
                "#define EMX_STRING_MAX_LEN 256",
                "#endif",
            )
        )

    def _pool_align_defines(
        self,
        temp_buffers: Iterable[TempBuffer],
        tensor_dim_names: Mapping[str, Mapping[int, CodegenDim]],
    ) -> list[str]:
        """The ``EMX_POOL_ALIGN`` definition, if a static pool is emitted.

        Every temporary is the output of an op call, so each one that belongs
        in the static pool gets a place in it.
        """
        if any(
            self._temp_buffer_in_static_pool(temp, tensor_dim_names.get(temp.name))
            for temp in temp_buffers
        ):
            return [self._emit_pool_align_define()]
        return []

    @staticmethod
    def _emit_pool_align_define() -> str:
        # C99 has no alignment specifier; take C11's or a compiler extension.
        # Without one the pool could start at any address, so fail loudly.
        alignment = POOL_ALIGNMENT_BYTES
        return "\n".join(
            (
                f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}",
                f"#ifndef {POOL_ALIGN_MACRO}",
                "#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L",
                f"#define {POOL_ALIGN_MACRO} _Alignas({alignment})",
                "#elif defined(__GNUC__) || defined(__clang__)",
                f"#define {POOL_ALIGN_MACRO} __attribute__((aligned({alignment})))",
                "#elif defined(_MSC_VER)",
                f"#define {POOL_ALIGN_MACRO} __declspec(align({alignment}))",
                "#else",
                f'#error "define {POOL_ALIGN_MACRO} to align a static array'
                f' to {alignment} bytes"',
                "#endif",
                "#endif",
                "#endif",
            )
        )

    def _api_header_include(self) -> tuple[str, ...]:
        """After the macros, so that the header sees the same values."""
        if self._api_header is None:
            return ()
        return ("", f'#include "{self._api_header}"')

    @staticmethod
    def _emit_sequence_max_len_define() -> str:
        return "\n".join(
            (
                "#ifndef EMX_SEQUENCE_MAX_LEN",
                "#define EMX_SEQUENCE_MAX_LEN 32",
                "#endif",
            )
        )

    @staticmethod
    def _needs_stdint(
        model_dtypes: set[ScalarType],
        targets: tuple[set[ScalarType], ...],
        *,
        has_resize: bool,
    ) -> bool:
        integer_dtypes = {
            ScalarType.I64,
            ScalarType.I32,
            ScalarType.I16,
            ScalarType.I8,
            ScalarType.U64,
            ScalarType.U32,
            ScalarType.U16,
            ScalarType.U8,
        }
        if any(dtype in integer_dtypes for dtype in model_dtypes):
            return True
        if any(
            dtype in {ScalarType.I64, ScalarType.I32}
            for target_dtypes in targets
            for dtype in target_dtypes
        ):
            return True
        return has_resize

    def _emit_model_wrapper(
        self,
        model: LoweredModel,
        resolved_ops: Sequence[OpBase],
        temp_buffers: tuple[TempBuffer, ...],
        *,
        call_args: Sequence[Sequence[str]],
        call_names: Sequence[str],
        call_comments: Mapping[int, str],
        dim_order: Sequence[str],
        input_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        output_dim_names: Mapping[int, Mapping[int, CodegenDim]],
    ) -> tuple[str, PoolPlan, TemporaryMemory]:
        signature = self._entrypoint_signature(
            model,
            dim_order=dim_order,
            input_dim_names=input_dim_names,
            output_dim_names=output_dim_names,
        )
        lines = [f"void {model.name}({signature}) {{"]
        if dim_order:
            # Runtime dims are array extents. Rejecting negative values also
            # keeps compilers from diagnosing negative VLA bounds on paths
            # they cannot rule out (gcc -Wstringop-overflow). A declared upper
            # bound (--input-dim NAME<=N) was relied on by shape inference, so
            # a larger value would index past fixed-size tables; likewise a
            # value below a declared lower bound (--input-dim NAME>=N).
            checks = []
            for dim in dim_order:
                checks.append(f"{dim} < {self._dim_lower_bounds_by_c_name.get(dim, 0)}")
                bound = self._dim_upper_bounds_by_c_name.get(dim)
                if bound is not None:
                    checks.append(f"{dim} > {bound}")
            lines.extend(
                [f"    if ({' || '.join(checks)}) {{", "        return;", "    }"]
            )
        if self._state_on_heap(model):
            # Without a successful <model>_load() there is no state.
            first = model.state_bindings[0].input_name
            lines.extend([f"    if ({first} == NULL) {{", "        return;", "    }"])
        heap_weights = self._heap_weights(model)
        if heap_weights:
            # Nor weights: _load allocates them all, or none.
            first = heap_weights[0].name
            lines.extend([f"    if ({first} == NULL) {{", "        return;", "    }"])
        heap_temp_names: list[str] = []
        scoped_heap = self._large_temp_storage in (
            "malloc-scoped",
            "malloc-pool",
            "static-pool",
        )
        deferred_heap_temps: dict[str, tuple[TempBuffer, str]] = {}
        # Buffers declared as C scalars: rank-0 inline weights and stack temps.
        scalar_buffers = {
            const.name
            for const in self._partition_constants(model.constants)[0]
            if self._is_scalar_buffer(const)
        }
        calls: list[tuple[str, list[str]]] = []
        # Bytes by storage, for the memory report (None: unbounded).
        stack_sizes: list[int | None] = []
        static_bytes = 0
        whole_call_heap: list[int | None] = []
        for temp in temp_buffers:
            c_type = temp.dtype.c_type
            dim_names = self.dim_names_for(temp.name)
            if temp.is_sequence:
                suffix = self._param_array_suffix(
                    temp.shape,
                    dim_names,
                    dtype=temp.dtype,
                )
                declaration = f"{c_type} {temp.name}[EMX_SEQUENCE_MAX_LEN]{suffix};"
                sequence_bytes = self._buffer_size_bytes(
                    temp.shape,
                    temp.dtype,
                    dim_names=dim_names,
                    is_sequence=temp.is_sequence,
                )
                if not dim_names and self._exceeds_temp_threshold(sequence_bytes):
                    lines.extend(
                        self._large_temp_alternatives(
                            [declaration], [f"static {declaration}"]
                        )
                    )
                    static_bytes += self._report_bytes(temp.shape, temp.dtype) * 32
                else:
                    lines.append(f"    {declaration}")
                    stack_sizes.append(self._worst_case_bytes(temp))
                lines.append(f"    idx_t {temp.name}__count = 0;")
                for axis in self._sequence_dynamic_axes(temp.name):
                    lines.append(
                        "    "
                        f"idx_t {self._sequence_dim_array_name(temp.name, axis)}"
                        "[EMX_SEQUENCE_MAX_LEN] = {0};"
                    )
            else:
                declaration = f"{c_type} {temp.name}{self._param_array_suffix(temp.shape, dim_names, dtype=temp.dtype)};"
                if self._temp_buffer_uses_heap(
                    temp, dim_names
                ) or self._temp_buffer_in_static_pool(temp, dim_names):
                    if scoped_heap:
                        deferred_heap_temps[temp.name] = (temp, declaration)
                        continue
                    lines.extend(
                        self._large_temp_alternatives(
                            [declaration],
                            self._heap_temp_buffer_lines(
                                temp, dim_names, release=heap_temp_names
                            ),
                        )
                    )
                    heap_temp_names.append(temp.name)
                    whole_call_heap.append(self._worst_case_bytes(temp))
                elif self._temp_buffer_is_static(temp, dim_names):
                    lines.extend(
                        self._large_temp_alternatives(
                            [declaration], [f"static {declaration}"]
                        )
                    )
                    static_bytes += self._report_bytes(temp.shape, temp.dtype)
                elif self._is_scalar_buffer(temp):
                    lines.append(f"    {c_type} {temp.name};")
                    scalar_buffers.add(temp.name)
                    stack_sizes.append(self._worst_case_bytes(temp))
                else:
                    lines.append(f"    {declaration}")
                    # A VLA if runtime-sized (no heap below the threshold).
                    stack_sizes.append(self._worst_case_bytes(temp))
        lines.extend(
            f"    idx_t {dim_name} = 0;"
            for dim_name in sorted(self._temp_runtime_dim_names(model, resolved_ops))
        )
        for index, args in enumerate(call_args):
            op_args = list(args[len(dim_order) :])
            rendered_args = [
                *args[: len(dim_order)],
                *(
                    self._call_arg(resolved_ops[index], arg, scalar_buffers)
                    for arg in op_args
                ),
            ]
            call = f"    {call_names[index]}({', '.join(rendered_args)});"
            if index in call_comments:
                call = f"    {call_comments[index]}\n{call}"
            calls.append((call, op_args))
        if self._large_temp_storage == "static-pool":
            taken = {
                *model.input_names,
                *model.output_names,
                *dim_order,
                *(temp.name for temp in temp_buffers),
                *(const.name for const in model.constants),
            }
            pool_name = self._unique_local_name("tmp_pool", taken)
        else:
            pool_name = self._temp_pool_name(model)
        call_lines, pool_plan = self._scoped_heap_call_lines(
            calls, deferred_heap_temps, pool_name
        )
        if len(lines) > 1:
            # A blank line between the declarations (and checks) and the calls.
            lines.append("")
        lines.extend(call_lines)
        if heap_temp_names:
            lines.append(f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}")
            lines.extend(f"    free({name});" for name in reversed(heap_temp_names))
            lines.append("#endif")
        lines.append("}")
        temp_memory = self._temporary_memory(
            calls,
            deferred_heap_temps,
            pool_plan,
            stack_sizes=stack_sizes,
            static_bytes=static_bytes,
            whole_call_heap=whole_call_heap,
            runtime_sized=any(self.dim_names_for(temp.name) for temp in temp_buffers),
        )
        return "\n".join(lines), pool_plan, temp_memory

    def _temporary_memory(
        self,
        calls: Sequence[tuple[str, Sequence[str]]],
        scoped_temps: Mapping[str, tuple[TempBuffer, str]],
        pool_plan: PoolPlan,
        *,
        stack_sizes: Sequence[int | None],
        static_bytes: int,
        whole_call_heap: Sequence[int | None],
        runtime_sized: bool,
    ) -> TemporaryMemory:
        """The model function's temporaries by storage (memory report).

        Whole-call heap temporaries are all held at once; a scoped one only
        from its first to its last use, so the peak is the largest sum of the
        ones alive during one op call. Pool temporaries count as their pool.
        """

        heap_peak: int | None = None
        if all(size is not None for size in whole_call_heap):
            whole = sum(size for size in whole_call_heap if size is not None)
            ranges = live_ranges((args for _, args in calls), scoped_temps)
            alive: dict[int, int] = {}
            unbounded = False
            for name, live in ranges.items():
                if name in pool_plan.offsets:
                    continue
                size = self._worst_case_bytes(scoped_temps[name][0])
                if size is None:
                    unbounded = True
                    break
                for index in range(live.first, live.last + 1):
                    alive[index] = alive.get(index, 0) + size
            if not unbounded:
                heap_peak = whole + max(alive.values(), default=0)
        pool = pool_plan.size if pool_plan.offsets else 0
        stack = (
            None
            if any(size is None for size in stack_sizes)
            else sum(size for size in stack_sizes if size is not None)
        )
        return TemporaryMemory(
            stack=stack,
            static=static_bytes
            + (pool if self._large_temp_storage == "static-pool" else 0),
            heap_peak=heap_peak,
            heap_pool=pool if self._large_temp_storage == "malloc-pool" else 0,
            runtime_sized=runtime_sized,
        )

    def _worst_case_bytes(
        self,
        temp: TempBuffer,
        dim_names: Mapping[int, CodegenDim] | None = None,
    ) -> int | None:
        """Size of a temporary with its runtime dims at their upper bounds.

        ``None`` if a runtime dim has no bound (``--input-dim NAME<=N``).
        """

        if dim_names is None:
            dim_names = self.dim_names_for(temp.name)
        bounds = self._dim_upper_bounds_by_c_name
        count = 1
        for index, dim in enumerate(temp.shape):
            codegen_dim = dim_names.get(index) if dim_names else None
            if codegen_dim is None:
                if dim < 0:
                    return None
                count *= int(dim)
                continue
            expression = parse_dim_param(codegen_dim.name)
            if expression is None:
                return None
            size = expression.subs(
                {
                    symbol: bounds[symbol.name]
                    for symbol in expression_symbols(expression)
                    if symbol.name in bounds
                }
            )
            if not size.is_Integer:
                return None
            count *= max(int(size), 0)
        if temp.is_sequence:
            count *= 32
        return count * self._c_element_bytes(temp.dtype)

    @staticmethod
    def _c_element_bytes(dtype: ScalarType) -> int:
        """Bytes of one element in C (a string is char[EMX_STRING_MAX_LEN]).

        The report assumes the default EMX_STRING_MAX_LEN (256) and, for
        sequences, EMX_SEQUENCE_MAX_LEN (32).
        """

        if dtype == ScalarType.STRING:
            return 256
        return dtype.np_dtype.itemsize

    @classmethod
    def _report_bytes(cls, shape: tuple[int, ...], dtype: ScalarType) -> int:
        """Bytes of a fixed-size buffer in C, for the memory report."""

        return math.prod(max(int(dim), 0) for dim in shape) * cls._c_element_bytes(
            dtype
        )

    def _memory_report(
        self,
        model: LoweredModel,
        inline_constants: Sequence[ConstTensor],
        large_constants: Sequence[ConstTensor],
        temporaries: TemporaryMemory,
    ) -> MemoryReport:
        report = MemoryReport(
            weights_file=sum(
                self._report_bytes(const.shape, const.dtype)
                for const in large_constants
            ),
            weights_source=sum(
                self._report_bytes(const.shape, const.dtype)
                for const in inline_constants
            ),
            state=sum(
                self._report_bytes(binding.shape, binding.dtype)
                for binding in model.state_bindings
            ),
            state_arrays=len(model.state_bindings),
            state_on_heap=self._state_on_heap(model),
            weights_on_heap=self._weight_storage == "malloc" and bool(large_constants),
            temporaries=temporaries,
            weight_file_name=self._weight_data_filename(model),
        )
        self._last_memory = report
        return report

    def _entrypoint_signature(
        self,
        model: LoweredModel,
        *,
        dim_order: Sequence[str],
        input_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        output_dim_names: Mapping[int, Mapping[int, CodegenDim]],
    ) -> str:
        params: list[str] = []
        optional_flags = self._optional_input_flag_map(model)
        output_optional_flags = self._optional_output_flag_map(model)
        runtime_dims = self._runtime_output_dims(model.ops)
        if dim_order:
            params.extend(self._format_dim_args(dim_order))
        state_names = {
            name
            for binding in model.state_bindings
            for name in (binding.input_name, binding.output_name)
        }
        for index, (name, shape, dtype, value_type) in enumerate(
            zip(
                model.input_names,
                model.input_shapes,
                model.input_dtypes,
                model.input_types,
            )
        ):
            if name in state_names:
                continue
            if isinstance(value_type, SequenceType):
                sequence_shape = self._sequence_storage_shape(name)
                elem_suffix = self._param_array_suffix(
                    sequence_shape,
                    dtype=dtype,
                )
                params.append(
                    f"const {dtype.c_type} {name}[EMX_SEQUENCE_MAX_LEN]{elem_suffix}"
                )
                params.append(f"idx_t {name}__count")
                for axis in self._sequence_dynamic_axes(name):
                    params.append(
                        "const idx_t "
                        f"{self._sequence_dim_array_name(name, axis)}[EMX_SEQUENCE_MAX_LEN]"
                    )
                optional_flag = optional_flags.get(name)
                if optional_flag is not None:
                    params.append(f"_Bool {optional_flag}")
                continue
            params.append(
                f"const {dtype.c_type} {name}"
                f"{self._param_array_suffix(shape, input_dim_names.get(index), use_restrict=True, dtype=dtype)}"
            )
            optional_flag = optional_flags.get(name)
            if optional_flag is not None:
                params.append(f"_Bool {optional_flag}")
        for index, (name, shape, dtype, value_type) in enumerate(
            zip(
                model.output_names,
                model.output_shapes,
                model.output_dtypes,
                model.output_types,
            )
        ):
            if name in state_names:
                continue
            if isinstance(value_type, SequenceType):
                sequence_shape = self._sequence_storage_shape(name)
                elem_suffix = self._param_array_suffix(
                    sequence_shape,
                    dtype=dtype,
                )
                params.append(
                    f"{dtype.c_type} {name}[EMX_SEQUENCE_MAX_LEN]{elem_suffix}"
                )
                params.append(f"idx_t *{name}__count")
                for axis in self._sequence_dynamic_axes(name):
                    params.append(
                        f"idx_t {self._sequence_dim_array_name(name, axis)}[EMX_SEQUENCE_MAX_LEN]"
                    )
                optional_flag = output_optional_flags.get(name)
                if optional_flag is not None:
                    params.append(f"_Bool *{optional_flag}")
                continue
            params.append(
                f"{dtype.c_type} {name}"
                f"{self._param_array_suffix(shape, output_dim_names.get(index), use_restrict=True, dtype=dtype)}"
            )
            params.extend(
                f"idx_t *{runtime_dim_name(name, axis)}"
                for axis in runtime_dims.get(name, ())
            )
        return ", ".join(params)

    def emit_testbench_declarations(
        self,
        model: LoweredModel,
        *,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None = None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None = None,
    ) -> str:
        original_model = model
        model, name_map = self._sanitize_model_names_with_map(model)
        self._copy_derived(model.op_context, original_model.ops, model.ops)
        dim_order, input_dim_names, output_dim_names, _dim_values = (
            self._build_variable_dim_names(
                model, variable_dim_inputs, variable_dim_outputs
            )
        )
        signature = self._entrypoint_signature(
            model,
            dim_order=dim_order,
            input_dim_names=input_dim_names,
            output_dim_names=output_dim_names,
        )
        lines = []
        if model.state_bindings:
            lines.extend(
                (
                    self._emit_state_buffers(model, name_map, storage="extern "),
                    f"void {self._state_reset_name(model)}(void);",
                )
            )
        lines.append(f"_Bool {model.name}_load(const char *path);")
        lines.append(f"void {self._unload_name(model)}(void);")
        lines.append(f"void {model.name}({signature});")
        return "\n".join(lines)

    def _heap_weights(self, model: LoweredModel) -> tuple[ConstTensor, ...]:
        """The weight-file weights that are heap buffers (--weight-storage malloc)."""
        if self._weight_storage != "malloc":
            return ()
        return self._partition_constants(model.constants)[1]

    @staticmethod
    def _weights_free_name_for(model_name: str) -> str:
        return f"{model_name}_weights_free"

    def _state_on_heap(self, model: LoweredModel | None = None) -> bool:
        """State arrays are heap buffers (``--state-storage malloc``).

        Without a model this only tells the option, so that the API names
        (``_unload``) do not depend on whether a model has state.
        """
        if self._state_storage != "malloc":
            return False
        return model is None or bool(model.state_bindings)

    @staticmethod
    def _state_free_name_for(model_name: str) -> str:
        return f"{model_name}_state_free"

    @staticmethod
    def _unload_name(model: LoweredModel) -> str:
        return CEmitter._unload_name_for(model.name)

    @staticmethod
    def _unload_name_for(model_name: str) -> str:
        return f"{model_name}_unload"

    @staticmethod
    def _temp_pool_name(model: LoweredModel) -> str:
        return CEmitter._temp_pool_name_for(model.name)

    @staticmethod
    def _temp_pool_name_for(model_name: str) -> str:
        """Global holding the ``malloc-pool`` pool, allocated by ``_load``."""
        return f"{model_name}_tmp_pool"

    def _model_global_names(self, model_name: str) -> set[str]:
        """Globals derived from the model name that no model value may use.

        The model function uses the pool and the testbench calls the load and
        unload functions; a parameter or local of the same name would shadow
        them.
        """
        names = {f"{model_name}_load", self._unload_name_for(model_name)}
        # By the configured storage, not the resolved one: the names stay the
        # same in every variant auto may emit, also in a testbench emitted on
        # its own.
        heap_state = self._configured_state_storage in ("auto", "malloc")
        if (
            self._configured_large_temp_storage in ("malloc-pool", "auto-pool")
            or heap_state
        ):
            names.add(self._temp_pool_name_for(model_name))
        if heap_state:
            names.add(self._state_free_name_for(model_name))
        if self._configured_weight_storage in ("auto", "malloc"):
            names.add(self._weights_free_name_for(model_name))
        return names

    @staticmethod
    def _state_reset_name(model: LoweredModel) -> str:
        return CEmitter._state_reset_name_for(model.name)

    @staticmethod
    def _state_reset_name_for(model_name: str) -> str:
        """Identifier of the state reset function; no model value may use it."""
        return f"{model_name}_state_reset"

    def _render_state_template(
        self,
        template_name: str,
        model: LoweredModel,
        *,
        storage: str = "",
        name_map: Mapping[str, str] | None = None,
    ) -> str:
        # Comments name the pair as given to --state-pair (ONNX names).
        onnx_names = {c_name: name for name, c_name in (name_map or {}).items()}

        def label(c_name: str) -> str:
            return onnx_names.get(c_name, c_name).replace("*/", "* /")

        members = [
            {
                "name": binding.input_name,
                "input_label": label(binding.input_name),
                "output_label": label(binding.output_name),
                "c_type": binding.dtype.c_type,
                "suffix": self._array_suffix(binding.shape, binding.dtype),
                **self._heap_state_parts(binding),
                "loop_nest": ElementLoopNest.over(self._codegen_shape(binding.shape)),
                "zero": binding.dtype.zero_literal,
            }
            for binding in model.state_bindings
        ]
        rendered = (
            self._env.get_template(template_name)
            .render(
                model_name=model.name,
                reset_name=self._state_reset_name(model),
                storage=storage,
                members=members,
                heap=self._state_on_heap(model),
                restrict=self._restrict_arrays,
            )
            .rstrip()
        )
        return rendered

    def _heap_state_parts(self, binding: StateBinding) -> dict[str, str]:
        """The rows (first extent) and the row type of a heap state array.

        ``float x[1][8][N][128]`` becomes ``float (*x)[8][N][128]``, indexed
        the same way and passed to the kernels like the array.
        """
        return self._first_extent_parts(
            self._array_suffix(binding.shape, binding.dtype)
        )

    @staticmethod
    def _first_extent_parts(suffix: str) -> dict[str, str]:
        """``[R][A][B]`` split into the rows ``R`` and the row suffix ``[A][B]``."""
        match = _FIRST_EXTENT_RE.match(suffix)
        assert match is not None
        return {"rows": match.group(1), "row_suffix": match.group(2)}

    def _emit_state_buffers(
        self, model: LoweredModel, name_map: Mapping[str, str], *, storage: str = ""
    ) -> str:
        return self._render_state_template(
            "state_buffers.c.j2", model, storage=storage, name_map=name_map
        )

    def _emit_state_reset(self, model: LoweredModel) -> str:
        return _format_c_indentation(
            self._render_state_template("state_reset.c.j2", model)
        )

    @staticmethod
    def _buffer_size_bytes(
        shape: tuple[int, ...],
        dtype: ScalarType,
        *,
        dim_names: Mapping[int, CodegenDim] | None = None,
        is_sequence: bool = False,
    ) -> int:
        element_count = 1
        for dim in CEmitter._shape_with_expected_sizes(shape, dim_names):
            element_count *= dim
        if is_sequence:
            element_count *= 32
        return element_count * dtype.np_dtype.itemsize

    def _local_array_declaration(
        self,
        declaration: str,
        shape: tuple[int, ...],
        dtype: ScalarType,
        *,
        is_sequence: bool = False,
    ) -> str:
        if not self._exceeds_temp_threshold(
            self._buffer_size_bytes(shape, dtype, is_sequence=is_sequence)
        ):
            return f"    {declaration};"
        return "\n".join(
            self._large_temp_alternatives(
                [f"{declaration};"], [f"static {declaration};"]
            )
        )

    @staticmethod
    def _large_temp_alternatives(
        stack_lines: Sequence[str], large_lines: Sequence[str]
    ) -> list[str]:
        """Both storage variants of a buffer above ``--large-temp-threshold``.

        Defining ``EMX_LARGE_TEMPS_ON_STACK`` when compiling the generated code selects the
        stack variant, i.e. the code ``--large-temp-threshold 0`` would have generated.
        """
        return [
            f"#ifdef {LARGE_TEMPS_ON_STACK_MACRO}",
            *(f"    {line}" for line in stack_lines),
            "#else",
            *(f"    {line}" for line in large_lines),
            "#endif",
        ]

    def fits_on_stack(self, size_bytes: int | None) -> bool:
        """Whether a kernel-local array of ``size_bytes`` may live on the stack.

        ``None`` is a runtime-sized array of unknown size; it stays on the
        stack only with ``--large-temp-threshold 0``.
        """
        if size_bytes is None:
            return self._large_temp_threshold_bytes == 0
        return not self._exceeds_temp_threshold(size_bytes)

    def _exceeds_temp_threshold(self, size_bytes: int) -> bool:
        """Return whether a buffer of ``size_bytes`` counts as "large".

        A threshold of ``0`` means "unbounded": no buffer is ever considered
        large, so temporaries stay on the stack and are never heap-allocated.
        """
        if self._large_temp_threshold_bytes == 0:
            return False
        return size_bytes > self._large_temp_threshold_bytes

    def _temp_buffer_uses_heap(
        self,
        temp: TempBuffer,
        dim_names: Mapping[int, CodegenDim] | None = None,
    ) -> bool:
        """Large tensor temporaries allocated with ``malloc`` on every call.

        Runtime-sized ones above the threshold always are; fixed-size ones
        only with ``--large-temp-storage malloc[-scoped]``, otherwise they get
        static storage (:meth:`_temp_buffer_is_static`,
        :meth:`_temp_buffer_in_static_pool`) and need no allocator. A
        runtime-sized one is measured at its ``--input-dim`` bounds, so a
        prefill buffer that is small for one token but large for the longest
        chunk leaves the stack; without a bound its size is unknown and it
        goes to the heap (unless the threshold is 0: all on the stack).
        """
        if temp.is_sequence:
            return False
        if not dim_names and self._large_temp_storage in ("static", "static-pool"):
            return False
        if dim_names:
            worst = self._worst_case_bytes(temp, dim_names)
            if worst is None:
                return self._large_temp_threshold_bytes != 0
            return self._exceeds_temp_threshold(worst)
        return self._exceeds_temp_threshold(
            self._buffer_size_bytes(
                temp.shape,
                temp.dtype,
                dim_names=dim_names,
                is_sequence=temp.is_sequence,
            )
        )

    def _is_large_fixed_temp(
        self, temp: TempBuffer, dim_names: Mapping[int, CodegenDim] | None
    ) -> bool:
        if temp.is_sequence or dim_names:
            return False
        return self._exceeds_temp_threshold(
            self._buffer_size_bytes(temp.shape, temp.dtype)
        )

    def _temp_buffer_is_static(
        self,
        temp: TempBuffer,
        dim_names: Mapping[int, CodegenDim] | None = None,
    ) -> bool:
        """Large fixed-size tensor temporaries with their own ``static`` array.

        All of them with ``static``; with ``static-pool`` only strings, which
        stay out of the pool. They make the model non-reentrant.
        """
        storage = self._large_temp_storage
        if storage != "static" and not (
            storage == "static-pool" and temp.dtype == ScalarType.STRING
        ):
            return False
        return self._is_large_fixed_temp(temp, dim_names)

    def _temp_buffer_in_static_pool(
        self,
        temp: TempBuffer,
        dim_names: Mapping[int, CodegenDim] | None = None,
    ) -> bool:
        """Large fixed-size temporaries in the ``static-pool`` pool."""
        return (
            self._large_temp_storage == "static-pool"
            and temp.dtype != ScalarType.STRING
            and self._is_large_fixed_temp(temp, dim_names)
        )

    def _temp_buffer_in_pool(self, temp: TempBuffer) -> bool:
        """Temporaries placed in the ``malloc-pool`` or ``static-pool`` pool.

        Fixed-size ones, and runtime-sized ones whose dims all have an
        ``--input-dim`` bound: they get the room of their largest size, so the
        offsets are planned at generation time. Strings are left out because
        their element size is a C macro.
        """
        if self._large_temp_storage not in ("malloc-pool", "static-pool"):
            return False
        if temp.dtype == ScalarType.STRING:
            return False
        return (
            not self.dim_names_for(temp.name)
            or self._worst_case_bytes(temp) is not None
        )

    def _pool_bytes(self, temp: TempBuffer) -> int:
        """Room of a pool temporary: its size, at the bounds if runtime-sized."""
        if not self.dim_names_for(temp.name):
            return self._buffer_size_bytes(temp.shape, temp.dtype)
        worst = self._worst_case_bytes(temp)
        if worst is None:
            raise CodegenError(f"Pool temporary {temp.name} has an unbounded size")
        return worst

    @staticmethod
    def _unique_local_name(base: str, taken: set[str]) -> str:
        name = base
        index = 0
        while name in taken:
            index += 1
            name = f"{base}{index}"
        return name

    def _scoped_heap_call_lines(
        self,
        calls: Sequence[tuple[str, Sequence[str]]],
        heap_temps: Mapping[str, tuple[TempBuffer, str]],
        pool_name: str,
    ) -> tuple[list[str], PoolPlan]:
        """The op calls, with each heap temporary live only across its uses.

        A temporary is allocated right before the first call that passes it and
        freed right after the last one. The model function only hands buffers
        to op functions, which keep no pointer beyond the call, so the calls
        that name a buffer are all of its uses. Pool temporaries
        (:meth:`_temp_buffer_in_pool`) are pointers into one pool instead,
        declared at the same place: the global pool ``pool_name`` that
        ``<model>_load()`` allocates with ``malloc-pool`` (the returned plan
        sizes it), a ``static`` array with ``static-pool``.
        """
        ranges = live_ranges((args for _, args in calls), heap_temps)
        pool_sizes = {
            name: self._pool_bytes(temp)
            for name, (temp, _) in heap_temps.items()
            if name in ranges and self._temp_buffer_in_pool(temp)
        }
        plan = plan_temp_pool(
            [PoolRequest(name, size, ranges[name]) for name, size in pool_sizes.items()]
        )
        allocate_at: dict[int, list[str]] = {}
        free_at: dict[int, list[str]] = {}
        # Temporary order keeps the output deterministic within one call.
        for name in heap_temps:
            if name in ranges:
                allocate_at.setdefault(ranges[name].first, []).append(name)
                if name not in plan.offsets:
                    free_at.setdefault(ranges[name].last, []).append(name)
        lines: list[str] = []
        live: list[str] = []
        static_pool = self._large_temp_storage == "static-pool"
        if pool_sizes:
            # malloc-pool: without a successful <model>_load() there is no pool.
            lines.extend(
                [
                    f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}",
                    *(
                        [
                            f"    /* pool: {plan.size} bytes for {len(pool_sizes)}"
                            f" {'temporary' if len(pool_sizes) == 1 else 'temporaries'},"
                            f" {plan.unshared_size} without sharing */",
                            *self._static_pool_lines(pool_name, plan.size),
                        ]
                        if static_pool
                        else [
                            f"    if ({pool_name} == NULL) {{",
                            "        return;",
                            "    }",
                        ]
                    ),
                    "#endif",
                ]
            )
        for index, (call, _) in enumerate(calls):
            if allocate_at.get(index) and lines and lines[-1] != "":
                # Each group of allocations and the call that needs them.
                lines.append("")
            for name in allocate_at.get(index, ()):
                temp, declaration = heap_temps[name]
                if name in plan.offsets:
                    large_lines = self._pool_temp_buffer_lines(
                        temp, pool_name, plan.offsets[name]
                    )
                else:
                    large_lines = self._heap_temp_buffer_lines(
                        temp, self.dim_names_for(name), release=live
                    )
                    live.append(name)
                lines.extend(self._large_temp_alternatives([declaration], large_lines))
            lines.append(call)
            freed = free_at.get(index, ())
            if freed:
                lines.append(f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}")
                lines.extend(f"    free({name});" for name in reversed(freed))
                lines.append("#endif")
                live = [name for name in live if name not in freed]
        return lines, plan

    @staticmethod
    def _static_pool_lines(pool_name: str, size: int) -> list[str]:
        return [f"    static {POOL_ALIGN_MACRO} unsigned char {pool_name}[{size}];"]

    def _pool_temp_buffer_lines(
        self, temp: TempBuffer, pool_name: str, offset: int
    ) -> list[str]:
        # A runtime-sized one is a pointer to rows of its runtime shape; its
        # room holds the rows at the bounds, which the model entry checks.
        decl, _ = self._heap_pointer_parts(temp, self.dim_names_for(temp.name) or {})
        # Through void *: the offsets are aligned for every element type, and
        # a direct cast from unsigned char * trips -Wcast-align=strict.
        return [f"{decl} = (void *)({pool_name} + {offset});"]

    def _heap_pointer_parts(
        self, temp: TempBuffer, dim_names: Mapping[int, CodegenDim]
    ) -> tuple[str, str]:
        """Declarator and row count of a heap temporary.

        The pointer addresses rows of the first axis, so the buffer is indexed
        like the array it replaces.
        """
        shape = self._codegen_shape(temp.shape)
        shape_exprs = [
            self._dim_expr(dim_names.get(index, dim)) for index, dim in enumerate(shape)
        ]
        suffix = "".join(f"[{expr}]" for expr in shape_exprs[1:])
        if temp.dtype == ScalarType.STRING:
            suffix += "[EMX_STRING_MAX_LEN]"
        c_type = temp.dtype.c_type
        rows = shape_exprs[0] if shape_exprs else "1"
        if not suffix:
            return f"{c_type} *{temp.name}", rows
        return f"{c_type} (*{temp.name}){suffix}", rows

    def _heap_temp_buffer_lines(
        self,
        temp: TempBuffer,
        dim_names: Mapping[int, CodegenDim] | None = None,
        *,
        release: Sequence[str] = (),
    ) -> list[str]:
        """Allocate ``temp``; on failure free ``release`` (already allocated)."""
        dim_names = dim_names or {}
        decl, rows = self._heap_pointer_parts(temp, dim_names)
        size = f"sizeof(*{temp.name}) * {rows}"
        failed = f"{temp.name} == NULL"
        if dim_names:
            # A runtime dim of 0 gives malloc(0), which may return NULL; the
            # empty buffer is never accessed, so that is no failure.
            failed += f" && {size} != 0"
        return [
            f"{decl} = malloc({size});",
            f"if ({failed}) {{",
            *(f"    free({name});" for name in reversed(release)),
            "    return;",
            "}",
        ]

    def _temp_buffers(
        self, model: LoweredModel, *, reserved_names: set[str] | None = None
    ) -> dict[str, TempBuffer]:
        # A state buffer is written under its input name and lives in the
        # global state buffer, so it never needs a temporary.
        output_names = set(model.output_names) | {
            binding.input_name for binding in model.state_bindings
        }
        used_names = set(reserved_names or ())

        def allocate_temp_name(base: str) -> str:
            if base not in used_names:
                used_names.add(base)
                return base
            index = 0
            while True:
                candidate = f"{base}{index}"
                if candidate not in used_names:
                    used_names.add(candidate)
                    return candidate
                index += 1

        shared = dict(model.in_place)
        intermediates = [
            (name, shape, dtype)
            for op in model.ops
            for name, shape, dtype in self._op_outputs(op)
            if name not in output_names and name not in shared
        ]
        if not intermediates:
            return {}
        sequence_output_names = {
            output_name
            for op in model.ops
            if isinstance(
                op,
                (
                    SequenceConstructOp,
                    SequenceEmptyOp,
                    SequenceEraseOp,
                    SequenceInsertOp,
                    SplitToSequenceOp,
                    LoopSequenceInsertOp,
                ),
            )
            for output_name, _, _ in self._op_outputs(op)
        }
        if len(intermediates) == 1:
            name, shape, dtype = intermediates[0]
            buffers = {
                name: TempBuffer(
                    name=allocate_temp_name(f"tmp0_{name}"),
                    shape=shape,
                    dtype=dtype,
                    is_sequence=name in sequence_output_names,
                )
            }
        else:
            buffers = {
                name: TempBuffer(
                    name=allocate_temp_name(f"tmp{index}_{name}"),
                    shape=shape,
                    dtype=dtype,
                    is_sequence=name in sequence_output_names,
                )
                for index, (name, shape, dtype) in enumerate(intermediates)
            }
        # In op order, so the input of an in-place op already has its buffer.
        for output, source in model.in_place:
            buffers[output] = buffers[source]
        return buffers

    @staticmethod
    def _resolve_op(op: OpBase, temp_map: dict[str, str]) -> OpBase:
        return op.remap_names(temp_map)

    def render_op(self, op: OpBase, ctx: EmitContext) -> str:
        return op.emit(self, ctx)

    @staticmethod
    def _format_codegen_failure_summary(
        model: LoweredModel,
        op: OpBase,
        *,
        op_index: int,
    ) -> str:
        if op_index >= len(model.node_infos):
            return f"while emitting op_index={op_index}, op_class={type(op).__name__}"
        node_info = model.node_infos[op_index]
        return (
            f"while emitting node_index={op_index}, op_type={node_info.op_type}, "
            f"name={node_info.name or '<unnamed>'}, op_class={type(op).__name__}, "
            f"inputs={list(node_info.inputs)}, outputs={list(node_info.outputs)}"
        )

    def _op_call_args(
        self,
        op: OpBase,
        *,
        sequence_temp_count_names: set[str],
        temp_runtime_dim_names: set[str],
        growing_state_args: Mapping[str, str],
        in_place_outputs: AbstractSet[int] = frozenset(),
    ) -> list[str]:
        """The arguments of an op's call after the dims, as the wrapper passes them.

        An output written in place of an input (`in_place_outputs`) has no
        argument of its own: the kernel writes it into the input's parameter.
        """
        op_args = list(op.call_args())
        if in_place_outputs:
            first_output = len(op.input_names)
            dropped = {first_output + index for index in in_place_outputs}
            op_args = [arg for index, arg in enumerate(op_args) if index not in dropped]
        if isinstance(op, SequenceIdentityOp):
            op_args = [
                op.input_sequence,
                f"{op.input_sequence}__count",
                op.output_sequence,
                f"{op.output_sequence}__count",
                *self._sequence_dim_arg_names(op.input_sequence),
                *self._sequence_dim_arg_names(op.output_sequence),
                *(
                    [op.input_present, op.output_present]
                    if op.input_present is not None and op.output_present is not None
                    else []
                ),
            ]
        elif isinstance(op, SequenceInsertOp):
            op_args = [
                op.input_sequence,
                f"{op.input_sequence}__count",
                *self._sequence_dim_arg_names(op.input_sequence),
                op.tensor,
                *([op.position] if op.position is not None else []),
                op.output_sequence,
                f"{op.output_sequence}__count",
                *self._sequence_dim_arg_names(op.output_sequence),
            ]
        elif isinstance(op, SequenceEraseOp):
            op_args = [
                op.input_sequence,
                f"{op.input_sequence}__count",
                *self._sequence_dim_arg_names(op.input_sequence),
                *([op.position] if op.position is not None else []),
                op.output_sequence,
                f"{op.output_sequence}__count",
                *self._sequence_dim_arg_names(op.output_sequence),
            ]
        elif isinstance(op, LoopSequenceMapOp):
            op_args = [op.trip_count, op.cond]
            for name in op.input_sequences:
                op_args.extend(
                    [name, f"{name}__count", *self._sequence_dim_arg_names(name)]
                )
            for name in op.input_tensors:
                op_args.append(name)
            for name in op.output_sequences:
                op_args.extend(
                    [
                        name,
                        f"{name}__count",
                        *self._sequence_dim_arg_names(name),
                    ]
                )
        elif isinstance(op, SplitToSequenceOp):
            op_args = [op.input0]
            if op.split is not None:
                op_args.append(op.split)
            op_args.extend(
                [
                    op.output_sequence,
                    f"{op.output_sequence}__count",
                    *self._sequence_dim_arg_names(op.output_sequence),
                ]
            )
        elif isinstance(op, LoopSequenceInsertOp):
            op_args = [
                op.trip_count,
                op.cond,
                op.input_sequence,
                f"{op.input_sequence}__count",
            ]
            if op.input_sequence_present is not None:
                op_args.append(op.input_sequence_present)
            op_args.extend(
                [
                    op.output_sequence,
                    f"{op.output_sequence}__count",
                    *self._sequence_dim_arg_names(op.output_sequence),
                ]
            )
        output_count_names: set[str] = set()
        if isinstance(op, SequenceIdentityOp):
            output_count_names.add(f"{op.output_sequence}__count")
        elif isinstance(op, LoopSequenceMapOp):
            output_count_names.update(f"{name}__count" for name in op.output_sequences)
        elif isinstance(
            op,
            (
                SequenceConstructOp,
                SequenceEmptyOp,
                SequenceEraseOp,
                SequenceInsertOp,
                IfOptionalSequenceConstOp,
                SplitToSequenceOp,
                LoopSequenceInsertOp,
            ),
        ):
            output_count_names.add(f"{op.output_sequence}__count")
        if output_count_names:
            for arg_index, arg in enumerate(op_args):
                if arg in output_count_names and arg in sequence_temp_count_names:
                    op_args[arg_index] = f"&{arg}"
        op_args = [
            f"&{arg}" if arg in temp_runtime_dim_names else arg for arg in op_args
        ]
        op_args = [growing_state_args.get(arg, arg) for arg in op_args]
        return op_args

    def _temp_runtime_dim_names(
        self, model: LoweredModel, resolved_ops: Sequence[OpBase]
    ) -> set[str]:
        """Runtime dims of temporaries, locals of the model function."""
        return {
            runtime_dim_name(name, axis)
            for name, axes in self._runtime_output_dims(resolved_ops).items()
            if name not in model.output_names
            for axis in axes
        }

    def _call_arg_lists(
        self,
        model: LoweredModel,
        resolved_ops: Sequence[OpBase],
        temp_buffers: Sequence[TempBuffer],
        dim_order: Sequence[str],
    ) -> list[list[str]]:
        """Per op, all arguments of its call (dims first), before emitting."""
        # A growing state's output is the same buffer (more valid rows).
        growing_state_args = {
            binding.output_name: binding.input_name
            for binding in model.state_bindings
            if binding.is_growing
        }
        sequence_temp_count_names = {
            f"{temp.name}__count" for temp in temp_buffers if temp.is_sequence
        }
        temp_runtime_dim_names = self._temp_runtime_dim_names(model, resolved_ops)
        return [
            [
                *dim_order,
                *self._op_call_args(
                    op,
                    sequence_temp_count_names=sequence_temp_count_names,
                    temp_runtime_dim_names=temp_runtime_dim_names,
                    growing_state_args=growing_state_args,
                    in_place_outputs=self._op_in_place_outputs[index],
                ),
            ]
            for index, op in enumerate(resolved_ops)
        ]

    @staticmethod
    def _in_place_outputs(model: LoweredModel) -> list[frozenset[int]]:
        """Per op, the indices of the outputs it writes in place of an input."""
        outputs = {output for output, _ in model.in_place}
        return [
            frozenset(
                index for index, name in enumerate(op.output_names) if name in outputs
            )
            for op in model.ops
        ]

    def _with_restrict_params(self, text: str, name: str, args: Sequence[str]) -> str:
        """``restrict`` on the array parameters of node function ``name``.

        Only for parameters whose buffer this call passes no second time (C
        would allow it for parameters that are only read, but gcc -Wrestrict
        warns). Such parameters keep their plain declaration, so
        two nodes with the same kernel but different aliasing get different
        functions (variants) when node functions are shared.
        """
        if not self._restrict_arrays:
            return text
        match = re.search(
            rf"^(?P<head>[^\n]*\bvoid {re.escape(name)}\()(?P<params>[^\n]*)\) \{{$",
            text,
            re.MULTILINE,
        )
        if match is None:
            return text
        params = split_params(match["params"])
        if len(params) != len(args):
            return text
        # Array parameters only; restrict may not go into a pointer to array.
        arrays = [
            index
            for index, param in enumerate(params)
            if "[" in param and "(*" not in param
        ]
        if any(not re.fullmatch(r"[A-Za-z_]\w*", args[index]) for index in arrays):
            # An argument that is no plain buffer name may overlap another one.
            return text
        # An array parameter whose buffer the call passes to another parameter
        # (array or pointer) keeps its plain declaration, also when both are
        # only read: C allows that, but gcc -Wrestrict warns.
        aliased = {
            index
            for index in arrays
            for other in range(len(args))
            if other != index and args[other] == args[index]
        }
        declared = [
            (
                param.replace("[", "[restrict ", 1)
                if index in arrays and index not in aliased and "[restrict" not in param
                else param
            )
            for index, param in enumerate(params)
        ]
        return (
            text[: match.start("params")]
            + ", ".join(declared)
            + text[match.end("params") :]
        )

    def _emit_operator_functions(
        self,
        model: LoweredModel,
        resolved_ops: Sequence[OpBase],
        call_args: Sequence[Sequence[str]],
    ) -> tuple[str, tuple[str, ...], dict[int, str]]:
        """The node functions and, per op, the function it calls.

        Also the comments in front of the calls of shared functions: such a
        function's comment describes the kernel, each call names its node.
        """

        rendered_ops: list[str] = []
        # Which accumulation types each kernel asks for and what it passes to
        # the scalar helpers (binding manifest).
        self._op_accumulation_types = []
        self._op_helper_arguments = []
        for index, op in enumerate(resolved_ops):
            self._accumulation_log = set()
            self._in_place_variables = frozenset(
                op.output_names[output] for output in self._op_in_place_outputs[index]
            )
            try:
                rendered_ops.append(op.emit(self, EmitContext(op_index=index)))
                self._op_helper_arguments.append(self._helper_arguments(op))
            except CompilerError as exc:
                summary = self._format_codegen_failure_summary(
                    model,
                    op,
                    op_index=index,
                )
                raise type(exc)(f"{exc} ({summary})") from exc
            finally:
                self._op_accumulation_types.append(
                    tuple(sorted(self._accumulation_log))
                )
                self._accumulation_log = None
                self._in_place_variables = frozenset()
        indices = range(len(rendered_ops))
        names = tuple(self._op_function_name(model, index) for index in indices)
        # Before sharing: nodes with other aliasing get other (variant) code.
        rendered_ops = [
            self._with_restrict_params(text, names[index], call_args[index])
            for index, text in enumerate(rendered_ops)
        ]
        if self._share_node_functions == "off":
            return "\n\n".join(rendered_ops), names, {}
        groups, call_names = _share_node_functions(rendered_ops, names)
        functions: list[str] = []
        call_comments: dict[int, str] = {}
        for group in groups:
            text = rendered_ops[group[0]]
            if len(group) > 1:
                comment = self._shared_function_comment(model, group)
                text = _LEADING_COMMENT.sub(lambda _: comment, text, count=1)
                for index in group:
                    call_comments[index] = self._node_call_comment(model, index)
            functions.append(text)
        return "\n\n".join(functions), call_names, call_comments

    @staticmethod
    def _shared_function_comment(model: LoweredModel, group: Sequence[int]) -> str:
        """The comment of a shared node function: the kernel, not one node.

        The function keeps the name of the first node of the group; the calls
        in the model function name their own nodes.
        """
        infos = [model.node_infos[index] for index in group]
        indices = [str(index) for index in group]
        lines = [
            "Shared by nodes "
            + ", ".join(indices[start : start + 16])
            + ("," if start + 16 < len(indices) else "")
            for start in range(0, len(indices), 16)
        ]
        lines[1:] = ["  " + line.removeprefix("Shared by nodes ") for line in lines[1:]]
        lines.append(f"Named after node {group[0]}, the first of them")
        lines.append(f"OpType: {infos[0].op_type}")
        attrs = infos[0].attrs
        same_attrs = all(info.attrs == attrs for info in infos[1:])
        if attrs:
            lines.append("Attrs:" if same_attrs else f"Attrs of node {group[0]}:")
            for key, value in sorted(attrs.items()):
                rendered = CEmitter._format_node_attr_value(value)
                lines.append(f"  {key}: {rendered}")
        else:
            lines.append(
                "Attrs: n/a" if same_attrs else f"Attrs of node {group[0]}: n/a"
            )
        return "/*\n" + "".join(f" * {line}\n" for line in lines) + " */\n"

    @staticmethod
    def _node_call_comment(model: LoweredModel, index: int) -> str:
        """``/* Node 2: Mul name (in -> out) */`` in front of a shared call.

        The notes of the node follow, since the shared function's comment
        cannot name the tensors of each node.
        """
        node_info = model.node_infos[index]
        name = f" {node_info.name}" if node_info.name else ""
        inputs = ", ".join(node_info.inputs) or "n/a"
        outputs = ", ".join(node_info.outputs) or "n/a"
        text = f"Node {index}: {node_info.op_type}{name} ({inputs} -> {outputs})"
        text = "; ".join((text, *node_info.notes))
        return "/* " + text.replace("*/", "* /") + " */"

    def require_emit_state(self) -> _EmitState:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        return self._emit_state

    def op_function_name(self, model: LoweredModel, index: int) -> str:
        return self._op_function_name(model, index)

    def with_node_comment(
        self,
        model: LoweredModel,
        index: int,
        rendered: str,
    ) -> str:
        node_info = model.node_infos[index]
        node_comment = CEmitter._emit_node_comment(node_info, index)
        return f"{node_comment}\n{_format_c_indentation(rendered)}"

    def shared_param_map(
        self,
        items: Sequence[tuple[str, str | None]],
    ) -> dict[str, str]:
        return self._shared_param_map(items)

    def ctx_shape(self, name: str) -> tuple[int, ...]:
        return self._ctx_shape(name)

    def ctx_dtype(self, name: str) -> ScalarType:
        return self._ctx_dtype(name)

    def derived(self, op: OpBase, key: str) -> object:
        return self._derived(op, key)

    def param_array_suffix(
        self,
        shape: tuple[int | str, ...],
        dim_names: Mapping[int, str | CodegenDim] | None = None,
        *,
        dtype: ScalarType | None = None,
    ) -> str:
        return self._param_array_suffix(shape, dim_names, dtype=dtype)

    def build_param_decls(
        self,
        params: list[tuple[str | None, str, str, bool]],
    ) -> list[str]:
        return self._build_param_decls(params)

    def tensor_param(
        self,
        op: OpBase,
        tensor: str,
        param: str,
        *,
        is_output: bool,
        view: TensorView | None = None,
    ) -> TensorParam:
        dtype = self._ctx_dtype(tensor)
        if self._is_scalar_param(op, tensor):
            return TensorParam(
                param, dtype.c_type, "", is_output, restrict=self._restrict_arrays
            )
        if tensor in self._in_place_variables and self._is_scalar_param(
            op, tensor, in_place=True
        ):
            # Written in place of the input: one pointer for both.
            return TensorParam(
                param, dtype.c_type, "", True, restrict=self._restrict_arrays
            )
        suffix = self._param_array_suffix(
            self._ctx_shape(tensor), self.dim_names_for(tensor), dtype=dtype
        )
        return TensorParam(param, dtype.c_type, suffix, is_output, view=view)

    def _is_scalar_param(
        self, op: OpBase, tensor: str, *, in_place: bool = False
    ) -> bool:
        """Whether `op`'s kernel takes `tensor` as a C scalar (`TensorParam`).

        Not a tensor that the op both reads and writes: the kernel would need it as
        a pointer for the read too. With `in_place`, whether it is a rank-0
        tensor that the kernel could take as a scalar if it only read it.
        """
        return (
            type(op).__scalar_rank0__
            and not self._ctx_shape(tensor)
            and self._ctx_dtype(tensor) != ScalarType.STRING
            and (
                in_place or not (tensor in op.input_names and tensor in op.output_names)
            )
        )

    def _call_arg(self, op: OpBase, arg: str, scalar_buffers: AbstractSet[str]) -> str:
        """`arg` as the call passes it.

        A scalar input parameter gets the value, any other parameter the
        address. A buffer declared as a C scalar (`scalar_buffers`) has the
        type the one-element array of every other buffer decays to.
        """
        by_value = arg in op.input_names and self._is_scalar_param(op, arg)
        if arg in scalar_buffers:
            return arg if by_value else f"&{arg}"
        return f"{arg}[0]" if by_value else arg

    @staticmethod
    def _is_scalar_buffer(buffer: TempBuffer | ConstTensor) -> bool:
        """Whether a rank-0 buffer can be a C scalar variable instead of `[1]`.

        Not a sequence temp: that has a declaration of its own.
        """
        return not buffer.shape and buffer.dtype != ScalarType.STRING

    def accumulation_dtype(self, dtype: ScalarType) -> ScalarType:
        return self._accumulation_dtype(dtype)

    def format_literal(self, dtype: ScalarType, value: float | int | bool) -> str:
        return CEmitter._format_literal(dtype, value)

    def format_floating(self, value: float, dtype: ScalarType) -> str:
        return CEmitter._format_floating(value, dtype)

    def dim_names_for(self, name: str | None) -> Mapping[int, CodegenDim]:
        if self._emit_state is None:
            return {}
        tensor_dim_names = self._emit_state.tensor_dim_names or {}
        return tensor_dim_names.get(name, {})

    def dim_args_str(self) -> str:
        if self._emit_state is None:
            return ""
        return self._emit_state.dim_args

    def rnn_activation_function_name(
        self, kind: int, alpha: float, beta: float, dtype: ScalarType
    ) -> str:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        sr = self._emit_state.scalar_registry
        if sr is None:
            raise CodegenError(
                "Scalar function registry is required for RNN activation codegen."
            )
        return self._rnn_activation_function_name(kind, alpha, beta, dtype, sr)

    @property
    def _template_globals(self) -> dict[str, object]:
        # jinja2's stubs narrow Environment.globals to its default entries.
        return cast(dict[str, object], self._env.globals)

    @property
    def _active_emit_state(self) -> _EmitState:
        if self._emit_state is None:
            raise CodegenError(
                "Emitter state is only available while a model is emitted"
            )
        return self._emit_state

    def scalar_registry(self):
        if self._emit_state is None:
            return None
        return self._emit_state.scalar_registry

    @property
    def replicate_ort_bugs(self) -> bool:
        return self._replicate_ort_bugs

    def op_output_dtype(self, op: OpBase) -> ScalarType:
        return self._op_output_dtype(op)

    def unique_param_map(
        self, items: list[tuple[str, str | None]]
    ) -> dict[str, str | None]:
        return self._unique_param_map(items)

    def optional_input_flag_map(self, model) -> dict[str, str]:
        return self._optional_input_flag_map(model)

    def ctx_sequence_elem_type(self, name: str):
        return self._ctx_sequence_elem_type(name)

    def sequence_storage_shape(self, name: str) -> tuple[int, ...]:
        return self._sequence_storage_shape(name)

    def sequence_dynamic_axes(self, name: str) -> tuple[int, ...]:
        return self._sequence_dynamic_axes(name)

    def sequence_dim_array_name(self, name: str, axis: int) -> str:
        return self._sequence_dim_array_name(name, axis)

    def format_value(self, value: float | int | bool, dtype: ScalarType) -> str:
        return self._format_value(value, dtype)

    def dft_stockham_stage_plan(self, fft_length: int):
        return self._dft_stockham_stage_plan(fft_length)

    def dft_twiddle_table(self, fft_length: int, *, inverse: bool, dtype: ScalarType):
        return self._dft_twiddle_table(fft_length, inverse=inverse, dtype=dtype)

    def format_c_string_literal(self, value: str) -> str:
        return self._format_c_string_literal(value)

    def format_double(self, value: float) -> str:
        return self._format_double(value)

    def emit_initializer_lines(self, values, shape: tuple[int, ...]) -> list[str]:
        return self._emit_initializer_lines(values, shape)

    def index_expr(
        self, shape: tuple[int | str, ...], loop_vars: tuple[str, ...]
    ) -> str:
        return self._index_expr(shape, loop_vars)

    def format_c_indentation(self, text: str) -> str:
        return _format_c_indentation(text)

    def scalar_fn(
        self,
        function: ScalarFunction,
        dtype: ScalarType,
        params: tuple[float, ...] = (),
    ) -> str | None:
        if self._emit_state is None:
            raise CodegenError("Emitter state not initialized")
        sr = self._emit_state.scalar_registry
        if sr is None:
            return None
        return CEmitter._scalar_function_name(function, dtype, sr, params=params)

    def maybe_derived(self, op: OpBase, key: str) -> object | None:
        return self._maybe_derived(op, key)

    def emit_generic_op(self, op: OpBase, ctx: EmitContext) -> str:
        if self._emit_state is None:
            if isinstance(op, TreeEnsembleClassifierOp):
                return ""
            raise CodegenError("Emitter state not initialized")
        state = self._emit_state
        return self._render_op(state, op, ctx.op_index)

    def _render_reduce_like_op(
        self,
        *,
        state: _EmitState,
        op: OpBase,
        op_name: str,
        c_type: str,
        zero_literal: str,
        min_literal: str,
        max_literal: str,
    ) -> str | None:
        model = state.model
        templates = state.templates
        if isinstance(op, ReduceOp) and op.axes_input is None:
            view = input_views(self, op).get("input0")
            input_shape = seen_shape(self._ctx_shape(op.input0), view)
            output_shape_raw = self._ctx_shape(op.output)
            axes = self._derived(op, "axes")
            output_dtype = self._ctx_dtype(op.output)
            acc_dtype = self._accumulation_dtype(output_dtype)
            params = self._shared_param_map(
                [("input0", op.input0), ("output", op.output)]
            )
            input_param = self.tensor_param(
                op, op.input0, params["input0"], is_output=False, view=view
            )
            input_dim_names = seen_dim_names(self.dim_names_for(op.input0), view)
            output_dim_names = self.dim_names_for(op.output)
            loop_nest = ElementLoopNest.over(
                CEmitter._codegen_shape(
                    CEmitter._shape_dim_exprs(output_shape_raw, output_dim_names)
                )
            )
            output_loop_vars = loop_nest.index_vars
            if not input_shape:
                reduce_loop_vars = ("r0",)
                reduce_dims = (1,)
            else:
                reduce_loop_vars = tuple(f"r{idx}" for idx in range(len(axes)))
                reduce_dims = tuple(
                    CEmitter._dim_expr(input_dim_names.get(axis, input_shape[axis]))
                    for axis in axes
                )
            if not input_shape:
                input_indices = [reduce_loop_vars[0]]
            elif op.keepdims:
                input_indices = [
                    (
                        reduce_loop_vars[axes.index(axis)]
                        if axis in axes
                        else output_loop_vars[axis]
                    )
                    for axis in range(len(input_shape))
                ]
            else:
                kept_axes = [
                    axis for axis in range(len(input_shape)) if axis not in axes
                ]
                input_indices = [
                    (
                        reduce_loop_vars[axes.index(axis)]
                        if axis in axes
                        else output_loop_vars[kept_axes.index(axis)]
                    )
                    for axis in range(len(input_shape))
                ]
            output_index_expr = "".join(f"[{var}]" for var in output_loop_vars)
            value_expr = input_param.ref_at(input_indices)
            update_expr = None
            init_literal = None
            final_expr = "acc"
            fabs_fn = self._scalar_function_name(
                ScalarFunction.ABS, acc_dtype, self._active_emit_state.scalar_registry
            )
            exp_fn = self._scalar_function_name(
                ScalarFunction.EXP, acc_dtype, self._active_emit_state.scalar_registry
            )
            log_fn = self._scalar_function_name(
                ScalarFunction.LOG, acc_dtype, self._active_emit_state.scalar_registry
            )
            sqrt_fn = self._scalar_function_name(
                ScalarFunction.SQRT, acc_dtype, self._active_emit_state.scalar_registry
            )
            if op.reduce_kind == "sum":
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {value_expr};"
            elif op.reduce_kind == "mean":
                count_literal = (
                    CEmitter._format_literal(acc_dtype, op.reduce_count)
                    if op.reduce_count is not None
                    else f"({acc_dtype.c_type})({' * '.join(reduce_dims)})"
                )
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {value_expr};"
                final_expr = f"acc / {count_literal}"
            elif op.reduce_kind == "max":
                init_literal = acc_dtype.min_literal
                update_expr = f"if ({value_expr} > acc) acc = {value_expr};"
            elif op.reduce_kind == "min":
                init_literal = acc_dtype.max_literal
                update_expr = f"if ({value_expr} < acc) acc = {value_expr};"
            elif op.reduce_kind == "prod":
                init_literal = CEmitter._format_literal(acc_dtype, 1)
                update_expr = f"acc *= {value_expr};"
            elif op.reduce_kind == "l1":
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {fabs_fn}({value_expr});"
            elif op.reduce_kind == "l2":
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {value_expr} * {value_expr};"
                final_expr = f"{sqrt_fn}(acc)"
            elif op.reduce_kind == "logsum":
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {value_expr};"
                final_expr = f"{log_fn}(acc)"
            elif op.reduce_kind == "logsumexp":
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {exp_fn}({value_expr});"
                final_expr = f"{log_fn}(acc)"
            elif op.reduce_kind == "sumsquare":
                init_literal = CEmitter._format_literal(acc_dtype, 0)
                update_expr = f"acc += {value_expr} * {value_expr};"
            else:
                raise CodegenError(f"Unsupported reduce kind {op.reduce_kind}")
            input_suffix = input_param.suffix
            output_suffix = self._param_array_suffix(output_shape_raw, output_dim_names)
            param_decls = self._build_param_decls(
                [
                    input_param.decl_spec(),
                    (params["output"], c_type, output_suffix, False),
                ]
            )
            return (
                templates["reduce"]
                .render(
                    model_name=model.name,
                    op_name=op_name,
                    input0=params["input0"],
                    output=params["output"],
                    params=param_decls,
                    c_type=c_type,
                    input_suffix=input_suffix,
                    output_suffix=output_suffix,
                    loop_nest=loop_nest,
                    reduce_loop_vars=reduce_loop_vars,
                    reduce_dims=reduce_dims,
                    output_index_expr=output_index_expr,
                    init_literal=init_literal,
                    acc_type=acc_dtype.c_type,
                    acc_zero_literal=CEmitter._format_literal(acc_dtype, 0),
                    update_expr=update_expr,
                    final_expr=final_expr,
                    use_kahan=False,
                    kahan_value_expr=None,
                )
                .rstrip()
            )
        if isinstance(op, ReduceOp):
            name_params = self._shared_param_map(
                [
                    ("input0", op.input0),
                    ("axes_input", op.axes_input),
                    ("output", op.output),
                ]
            )
            view = input_views(self, op).get("input0")
            input_param = TensorParam(
                name_params["input0"],
                c_type,
                self._param_array_suffix(self._ctx_shape(op.input0)),
                False,
                view=view,
            )
            output_shape_raw = self._ctx_shape(op.output)
            output_shape = CEmitter._codegen_shape(output_shape_raw)
            output_loop_vars = CEmitter._loop_vars(output_shape)
            input_shape = CEmitter._codegen_shape(
                seen_shape(self._ctx_shape(op.input0), view)
            )
            input_loop_vars = CEmitter._loop_vars(input_shape)
            axes_shape = (
                self._ctx_shape(op.axes_input) if op.axes_input is not None else ()
            )
            axes_count = 1
            for dim in axes_shape:
                if dim == 0:
                    axes_count = 0
                    break
                axes_count *= dim
            axes_c_type = (
                self._ctx_dtype(op.axes_input).c_type
                if op.axes_input is not None
                else ScalarType.I64.c_type
            )
            input_indices = "".join(f"[{var}]" for var in input_loop_vars)
            output_loop_index_expr = "".join(f"[{var}]" for var in output_loop_vars)
            value_expr = input_param.ref_at(input_loop_vars)
            update_expr = None
            init_literal = None
            post_expr = None
            reduce_dtype = self._ctx_dtype(op.output)
            fabs_fn = self._scalar_function_name(
                ScalarFunction.ABS,
                reduce_dtype,
                self._active_emit_state.scalar_registry,
            )
            exp_fn = self._scalar_function_name(
                ScalarFunction.EXP,
                reduce_dtype,
                self._active_emit_state.scalar_registry,
            )
            log_fn = self._scalar_function_name(
                ScalarFunction.LOG,
                reduce_dtype,
                self._active_emit_state.scalar_registry,
            )
            sqrt_fn = self._scalar_function_name(
                ScalarFunction.SQRT,
                reduce_dtype,
                self._active_emit_state.scalar_registry,
            )
            if op.reduce_kind == "sum":
                init_literal = zero_literal
                update_expr = f"acc += {value_expr};"
            elif op.reduce_kind == "mean":
                init_literal = zero_literal
                update_expr = f"acc += {value_expr};"
                post_expr = "acc = acc / reduce_count;"
            elif op.reduce_kind == "max":
                init_literal = min_literal
                update_expr = f"if ({value_expr} > acc) acc = {value_expr};"
            elif op.reduce_kind == "min":
                init_literal = max_literal
                update_expr = f"if ({value_expr} < acc) acc = {value_expr};"
            elif op.reduce_kind == "prod":
                init_literal = CEmitter._format_literal(reduce_dtype, 1)
                update_expr = f"acc *= {value_expr};"
            elif op.reduce_kind == "l1":
                init_literal = zero_literal
                update_expr = f"acc += {fabs_fn}({value_expr});"
            elif op.reduce_kind == "l2":
                init_literal = zero_literal
                update_expr = f"acc += {value_expr} * {value_expr};"
                post_expr = f"acc = {sqrt_fn}(acc);"
            elif op.reduce_kind == "logsum":
                init_literal = zero_literal
                update_expr = f"acc += {value_expr};"
                post_expr = f"acc = {log_fn}(acc);"
            elif op.reduce_kind == "logsumexp":
                init_literal = zero_literal
                update_expr = f"acc += {exp_fn}({value_expr});"
                post_expr = f"acc = {log_fn}(acc);"
            elif op.reduce_kind == "sumsquare":
                init_literal = zero_literal
                update_expr = f"acc += {value_expr} * {value_expr};"
            else:
                raise CodegenError(f"Unsupported reduce kind {op.reduce_kind}")
            output_suffix = self._param_array_suffix(output_shape_raw)
            axes_suffix = self._param_array_suffix(axes_shape) if axes_shape else ""
            params = self._build_param_decls(
                [
                    input_param.decl_spec(),
                    (
                        (
                            name_params["axes_input"],
                            axes_c_type,
                            axes_suffix,
                            True,
                        )
                        if name_params["axes_input"]
                        else (None, "", "", True)
                    ),
                    (name_params["output"], c_type, output_suffix, False),
                ]
            )
            return (
                templates["reduce_dynamic"]
                .render(
                    model_name=model.name,
                    op_name=op_name,
                    params=params,
                    input_ref=value_expr,
                    axes_input=name_params["axes_input"],
                    output=name_params["output"],
                    c_type=c_type,
                    axes_c_type=axes_c_type,
                    input_shape=input_shape,
                    output_shape=output_shape,
                    input_loop_vars=input_loop_vars,
                    output_loop_vars=output_loop_vars,
                    output_loop_index_expr=output_loop_index_expr,
                    input_index_expr=input_indices,
                    init_literal=init_literal,
                    update_expr=update_expr,
                    post_expr=post_expr,
                    keepdims=op.keepdims,
                    noop_with_empty_axes=op.noop_with_empty_axes,
                    axes_count=axes_count,
                    reduce_mask_vars=tuple(
                        f"reduce_mask_{idx}" for idx in range(len(input_shape))
                    ),
                    output_rank=len(output_shape),
                )
                .rstrip()
            )
        return None

    def _render_op(
        self,
        state: _EmitState,
        op: OpBase,
        index: int,
    ) -> str:
        model = state.model
        dtype = self._op_output_dtype(op)
        c_type = dtype.c_type
        zero_literal = dtype.zero_literal
        min_literal = dtype.min_literal
        max_literal = dtype.max_literal
        node_info = model.node_infos[index]
        node_comment = CEmitter._emit_node_comment(node_info, index)
        op_name = self._op_function_name(model, index)
        tensor_dim_names = state.tensor_dim_names or {}

        def _dim_names_for(name: str) -> Mapping[int, CodegenDim]:
            return tensor_dim_names.get(name, {})

        def with_node_comment(rendered: str) -> str:
            return f"{node_comment}\n{_format_c_indentation(rendered)}"

        reduce_like_rendered = self._render_reduce_like_op(
            state=state,
            op=op,
            op_name=op_name,
            c_type=c_type,
            zero_literal=zero_literal,
            min_literal=min_literal,
            max_literal=max_literal,
        )
        if reduce_like_rendered is not None:
            return with_node_comment(reduce_like_rendered)

        raise CodegenError(f"Unsupported op for rendering: {type(op).__name__}")

    def _op_inputs(
        self,
        op: OpBase,
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return op.c_op_inputs(self)

    def _propagate_tensor_dim_names(
        self,
        resolved_ops: Sequence[OpBase],
        tensor_dim_names: dict[str, dict[int, CodegenDim]],
    ) -> None:
        for op in resolved_ops:
            for output_name, output_shape, _ in self._op_outputs(op):
                propagated = dict(tensor_dim_names.get(output_name, {}))
                if isinstance(op, TransposeOp):
                    input_dim_names = tensor_dim_names.get(op.input0, {})
                    for output_axis, input_axis in enumerate(op.perm):
                        dim_ref = input_dim_names.get(input_axis)
                        if dim_ref is not None:
                            propagated.setdefault(output_axis, dim_ref)
                for input_name, input_shape in self._op_inputs(op):
                    dim_names = tensor_dim_names.get(input_name)
                    if not dim_names:
                        continue
                    for seen, seen_names in self._readings(
                        op, input_name, input_shape, dim_names
                    ):
                        self._match_dim_names(
                            seen, seen_names, output_shape, propagated
                        )
                if propagated:
                    tensor_dim_names[output_name] = propagated

    def _readings(
        self,
        op: OpBase,
        name: str,
        shape: tuple[int, ...],
        dim_names: Mapping[int, CodegenDim],
    ) -> list[tuple[tuple[int, ...], Mapping[int, CodegenDim]]]:
        """Shape and runtime dim names of `name` per distinct way `op` reads it:
        directly, or through a view (then with the axes the op sees)."""
        views: list[TensorView | None] = []
        for key in view_keys(op, op.input_fields_reading(name) or (), name):
            view = input_views(self, op).get(key)
            if view not in views:
                views.append(view)
        return [
            (shape, dim_names)
            if view is None
            else (
                seen_shape(self.ctx_shape(name), view),
                seen_dim_names(dim_names, view),
            )
            for view in views or [None]
        ]

    @staticmethod
    def _match_dim_names(
        input_shape: tuple[int, ...],
        dim_names: Mapping[int, CodegenDim],
        output_shape: tuple[int, ...],
        propagated: dict[int, CodegenDim],
    ) -> None:
        """Give each output axis the dim name of the input axis at the same
        position if both have the same size (all of them if the shapes agree)."""
        if input_shape == output_shape:
            for axis, dim_ref in dim_names.items():
                propagated.setdefault(axis, dim_ref)
            return
        for axis in range(min(len(input_shape), len(output_shape))):
            dim_ref = dim_names.get(axis)
            if dim_ref is not None and input_shape[axis] == output_shape[axis]:
                propagated.setdefault(axis, dim_ref)

    def _op_outputs(
        self,
        op: OpBase,
    ) -> tuple[tuple[str, tuple[int, ...], ScalarType], ...]:
        return op.c_op_outputs(self)

    def _op_output_shape(self, op: OpBase) -> tuple[int, ...]:
        return op.computed_output_shape(self)

    def _op_output_dtype(self, op: OpBase) -> ScalarType:
        return op.computed_output_dtype(self)

    @overload
    @staticmethod
    def _codegen_shape(shape: tuple[int, ...]) -> tuple[int, ...]: ...

    @overload
    @staticmethod
    def _codegen_shape(shape: tuple[int | str, ...]) -> tuple[int | str, ...]: ...

    @staticmethod
    def _codegen_shape(shape: tuple[int | str, ...]) -> tuple[int | str, ...]:
        if not shape:
            return (1,)
        return tuple(max(1, dim) if isinstance(dim, int) else dim for dim in shape)

    @staticmethod
    def _array_suffix(shape: tuple[int, ...], dtype: ScalarType | None = None) -> str:
        shape = CEmitter._codegen_shape(shape)
        suffix = "".join(f"[{dim}]" for dim in shape)
        if dtype == ScalarType.STRING:
            suffix += "[EMX_STRING_MAX_LEN]"
        return suffix

    @staticmethod
    def _dim_expr(dim: int | str | CodegenDim) -> str:
        if isinstance(dim, CodegenDim) and dim.storage is not None:
            return dim.storage
        return str(dim)

    @staticmethod
    def _dim_expected_size(dim: int | CodegenDim) -> int:
        if isinstance(dim, CodegenDim):
            return dim.expected_size
        return int(dim)

    @staticmethod
    def _shape_with_expected_sizes(
        shape: tuple[int, ...],
        dim_names: Mapping[int, CodegenDim] | None = None,
    ) -> tuple[int, ...]:
        dim_names = dim_names or {}
        return tuple(
            dim_names[index].expected_size if index in dim_names else dim
            for index, dim in enumerate(shape)
        )

    def _param_array_suffix(
        self,
        shape: tuple[int | str, ...],
        dim_names: Mapping[int, str | CodegenDim] | None = None,
        *,
        use_restrict: bool = False,
        dtype: ScalarType | None = None,
    ) -> str:
        shape = CEmitter._codegen_shape(shape)
        dim_names = dim_names or {}
        if not (self._restrict_arrays and use_restrict):
            suffix = "".join(
                f"[{self._dim_expr(dim_names.get(index, dim))}]"
                for index, dim in enumerate(shape)
            )
            if dtype == ScalarType.STRING:
                suffix += "[EMX_STRING_MAX_LEN]"
            return suffix
        first, *rest = shape
        first_dim = self._dim_expr(dim_names.get(0, first))
        rest_dims = "".join(
            f"[{self._dim_expr(dim_names.get(index + 1, dim))}]"
            for index, dim in enumerate(rest)
        )
        suffix = f"[restrict {first_dim}]{rest_dims}"
        if dtype == ScalarType.STRING:
            suffix += "[EMX_STRING_MAX_LEN]"
        return suffix

    @staticmethod
    def _format_dim_args(dim_order: Sequence[str]) -> list[str]:
        return [f"int {dim_name}" for dim_name in dim_order]

    @staticmethod
    def _format_dim_args_prefix(dim_order: Sequence[str]) -> str:
        if not dim_order:
            return ""
        return ", ".join(f"int {dim_name}" for dim_name in dim_order) + ", "

    @staticmethod
    def _optional_input_flag_map(model: LoweredModel) -> dict[str, str]:
        return {
            name: flag
            for name, flag in zip(model.input_names, model.input_optional_names)
            if flag is not None
        }

    @staticmethod
    def _optional_output_flag_map(model: LoweredModel) -> dict[str, str]:
        return {
            name: flag
            for name, flag in zip(model.output_names, model.output_optional_names)
            if flag is not None
        }

    def _build_variable_dim_names(
        self,
        model: LoweredModel,
        variable_dim_inputs: Mapping[int, Mapping[int, str]] | None,
        variable_dim_outputs: Mapping[int, Mapping[int, str]] | None,
    ) -> tuple[
        list[str],
        dict[int, dict[int, CodegenDim]],
        dict[int, dict[int, CodegenDim]],
        dict[str, int],
    ]:
        variable_dim_inputs = variable_dim_inputs or {}
        variable_dim_outputs = variable_dim_outputs or {}
        dim_order: list[str] = []
        dim_vars: dict[tuple[str, int, int], CodegenDim] = {}
        dim_values: dict[str, int] = {}
        reserved_names = set(model.input_names) | set(model.output_names)
        reserved_names.update(
            name for name in model.input_optional_names if name is not None
        )
        reserved_names.update(
            name for name in model.output_optional_names if name is not None
        )
        # Dim parameters must not shadow the globals the model function uses,
        # and every kernel takes them: a kernel local of the same name (a loop
        # variable s against a dim s) would shadow it too.
        reserved_names.update(self._model_global_names(model.name))
        used_names = set(reserved_names) | kernel_local_names()
        dim_aliases: dict[str, str] = {}
        spellings = spell_dim_params(
            dim_name
            for dims in (*variable_dim_inputs.values(), *variable_dim_outputs.values())
            for dim_name in dims.values()
        )
        # C text of each derived dim -> its spelling over the final names.
        derived_names: dict[str, DimSpelling] = {}

        def _unique_dim_name(dim_name: str) -> str:
            if dim_name in dim_aliases:
                return dim_aliases[dim_name]
            spelling = spellings.get(dim_name)
            if spelling is not None and spelling.expression is not None:
                # Derived dims are C expressions of parameters, not parameters;
                # spell them with the parameters' final (de-duplicated) names.
                renamed = spelling.expression.subs(
                    {
                        symbol: sympy.Symbol(_unique_dim_name(symbol.name))
                        for symbol in expression_symbols(spelling.expression)
                    }
                )
                derived = DimSpelling(f"({sympy.ccode(renamed)})", renamed)
                derived_names[derived.text] = derived
                dim_aliases[dim_name] = derived.text
                return derived.text
            base_name = spelling.text if spelling is not None else dim_name
            if base_name in used_names:
                base_name = f"{base_name}_dim"
            candidate = base_name
            counter = 1
            while candidate in used_names:
                counter += 1
                candidate = f"{base_name}{counter}"
            dim_aliases[dim_name] = candidate
            used_names.add(candidate)
            return candidate

        def _register_dim(
            kind: str,
            tensor_index: int,
            dim_index: int,
            dim_name: str,
            dim_value: int,
        ) -> CodegenDim:
            key = (kind, tensor_index, dim_index)
            dim_name = _unique_dim_name(dim_name)
            expected_size = (
                dim_value if dim_value > 1 else CodegenDim(dim_name).expected_size
            )
            if key not in dim_vars:
                dim_ref = CodegenDim(dim_name, expected_size)
                dim_vars[key] = dim_ref
                if dim_name not in dim_order and dim_name not in derived_names:
                    dim_order.append(dim_name)
                dim_values.setdefault(dim_name, expected_size)
            else:
                expected_size = max(dim_values[dim_name], expected_size)
                dim_values[dim_name] = expected_size
                dim_vars[key] = CodegenDim(dim_name, expected_size)
            return dim_vars[key]

        def _build_dim_names(
            kind: str,
            tensor_index: int,
            shape: tuple[int, ...],
            variable_dims: Mapping[int, Mapping[int, str]],
        ) -> dict[int, CodegenDim]:
            dim_names: dict[int, CodegenDim] = {}
            for dim_index, dim_name in variable_dims.get(tensor_index, {}).items():
                if dim_index < 0 or dim_index >= len(shape):
                    raise CodegenError(
                        f"Variable {kind} dim {dim_index} is out of range for shape {shape}"
                    )
                dim_names[dim_index] = _register_dim(
                    kind,
                    tensor_index,
                    dim_index,
                    dim_name,
                    shape[dim_index],
                )
            return dim_names

        input_dim_names: dict[int, dict[int, CodegenDim]] = {}
        for index, (shape, value_type) in enumerate(
            zip(model.input_shapes, model.input_types)
        ):
            if isinstance(value_type, SequenceType):
                continue
            dim_names = _build_dim_names("input", index, shape, variable_dim_inputs)
            if dim_names:
                input_dim_names[index] = dim_names

        output_dim_names: dict[int, dict[int, CodegenDim]] = {}
        for index, (shape, value_type) in enumerate(
            zip(model.output_shapes, model.output_types)
        ):
            if isinstance(value_type, SequenceType):
                continue
            dim_names = _build_dim_names("output", index, shape, variable_dim_outputs)
            if dim_names:
                output_dim_names[index] = dim_names

        self._dim_upper_bounds_by_c_name = {
            dim_aliases[name]: bound
            for name, bound in self._dim_param_upper_bounds.items()
            if name in dim_aliases and dim_aliases[name] in dim_order
        }
        self._dim_lower_bounds_by_c_name = {
            dim_aliases[name]: bound
            for name, bound in self._dim_param_lower_bounds.items()
            if name in dim_aliases and dim_aliases[name] in dim_order
        }
        if derived_names:
            # Size derived dims from the parameter sizes they are computed from.
            parameter_sizes = {
                name: size for name, size in dim_values.items() if name in dim_order
            }

            def _sized(dim_ref: CodegenDim) -> CodegenDim:
                spelling = derived_names.get(dim_ref.name)
                if spelling is None:
                    return dim_ref
                size = spelling.expected_size(parameter_sizes, dim_ref.expected_size)
                dim_values[dim_ref.name] = size
                return CodegenDim(dim_ref.name, size)

            for per_tensor in (input_dim_names, output_dim_names):
                for tensor_dims in per_tensor.values():
                    for axis, dim_ref in tensor_dims.items():
                        tensor_dims[axis] = _sized(dim_ref)

        return dim_order, input_dim_names, output_dim_names, dim_values

    @staticmethod
    def _shape_dim_exprs(
        shape: tuple[int, ...],
        dim_names: Mapping[int, str | CodegenDim] | None,
    ) -> tuple[str | int, ...]:
        dim_names = dim_names or {}
        if not shape:
            shape = (1,)
        return tuple(
            str(dim_names[index]) if index in dim_names else dim
            for index, dim in enumerate(shape)
        )

    @staticmethod
    def _element_count_expr(shape_exprs: Sequence[str | int]) -> str:
        if not shape_exprs:
            return "1"
        return " * ".join(str(dim) for dim in shape_exprs)

    def _build_tensor_dim_names(
        self,
        model: LoweredModel,
        input_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        output_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        name_map: Mapping[str, str] | None = None,
    ) -> dict[str, dict[int, CodegenDim]]:
        dim_names: dict[str, dict[int, CodegenDim]] = {}
        symbol_dims: dict[str, CodegenDim] = {}

        def _tensor_type(value_type: ValueType) -> TensorType | None:
            if isinstance(value_type, TensorType):
                return value_type
            if isinstance(value_type, SequenceType):
                return value_type.elem
            return None

        def _remember_symbol_dims(
            value_types: Sequence[ValueType],
            per_tensor_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        ) -> None:
            for index, value_type in enumerate(value_types):
                tensor_type = _tensor_type(value_type)
                if tensor_type is None:
                    continue
                tensor_dim_names = per_tensor_dim_names.get(index, {})
                for axis, dim_param in enumerate(tensor_type.dim_params):
                    dim_ref = tensor_dim_names.get(axis)
                    if dim_param and dim_ref is not None:
                        symbol_dims.setdefault(dim_param, dim_ref)

        _remember_symbol_dims(model.input_types, input_dim_names)
        _remember_symbol_dims(model.output_types, output_dim_names)

        def _derived_dim(dim_param: str) -> CodegenDim | None:
            # An internal dim named by an expression of interface dims
            # (16*sequence_length behind a Reshape), spelled like derived dims.
            expression = parse_dim_param(dim_param)
            if expression is None or not expression_symbols(expression):
                return None
            sizes = {}
            c_names = {}
            for symbol in expression_symbols(expression):
                dim_ref = symbol_dims.get(symbol.name)
                if dim_ref is None or not dim_ref.name.isidentifier():
                    return None
                sizes[symbol] = dim_ref.expected_size
                # The parameter may be renamed in C (s -> s_dim).
                c_names[symbol] = sympy.Symbol(dim_ref.name)
            size = expression.subs(sizes)
            dim_ref = CodegenDim(
                f"({sympy.ccode(expression.subs(c_names))})",
                max(int(size), 0) if size.is_Integer else 10,
            )
            symbol_dims[dim_param] = dim_ref
            return dim_ref

        for index, name in enumerate(model.input_names):
            if index in input_dim_names:
                dim_names[name] = dict(input_dim_names[index])
        for index, name in enumerate(model.output_names):
            if index in output_dim_names:
                dim_names[name] = dict(output_dim_names[index])
        for value in (
            model.op_context.graph.inputs
            + model.op_context.graph.values
            + model.op_context.graph.outputs
        ):
            tensor_type = _tensor_type(value.type)
            if tensor_type is None:
                continue
            tensor_dim_names = {}
            for axis, dim_param in enumerate(tensor_type.dim_params):
                if not dim_param:
                    continue
                dim_ref = symbol_dims.get(dim_param) or _derived_dim(dim_param)
                if dim_ref is not None:
                    tensor_dim_names[axis] = dim_ref
            if not tensor_dim_names:
                continue
            mapped_name = (
                name_map.get(value.name, value.name) if name_map else value.name
            )
            dim_names.setdefault(mapped_name, {}).update(tensor_dim_names)
        for binding in model.state_bindings:
            if not binding.is_growing:
                continue
            # Both ends of a growing state are the one buffer: declare its
            # capacity, keep the logical length as loop bound.
            axis = binding.growth_axis
            capacity = str(binding.shape[axis])
            for name in (binding.input_name, binding.output_name):
                tensor_dims = dim_names.get(name, {})
                if axis not in tensor_dims:
                    # Without it the kernels would use dense strides.
                    raise CodegenError(
                        f"Growing state {binding.input_name}="
                        f"{binding.output_name}: {name!r} has no runtime "
                        f"dimension on its growing axis {axis}"
                    )
                tensor_dims[axis] = dataclasses.replace(
                    tensor_dims[axis], storage=capacity
                )
        return dim_names

    @staticmethod
    def _copy_temp_buffer_dim_names(
        tensor_dim_names: dict[str, dict[int, CodegenDim]],
        temp_name_map: Mapping[str, str],
    ) -> None:
        # A temporary written in place (after its input in the map) keeps the
        # dim names of the tensor that owns the variable.
        for original_name, temp_name in temp_name_map.items():
            dim_names = tensor_dim_names.get(original_name)
            if dim_names:
                tensor_dim_names.setdefault(temp_name, dict(dim_names))

    @staticmethod
    def _loop_vars(shape: tuple[int | str, ...]) -> tuple[str, ...]:
        shape = CEmitter._codegen_shape(shape)
        return tuple(f"i{index}" for index in range(len(shape)))

    @staticmethod
    def _broadcast_index_expr(
        name: str,
        input_shape: tuple[int, ...],
        output_shape: tuple[int, ...],
        loop_vars: tuple[str, ...],
    ) -> str:
        if not input_shape:
            return f"{name}[0]"
        output_shape = CEmitter._codegen_shape(output_shape)
        if len(output_shape) != len(loop_vars):
            raise CodegenError("Loop variables must match output shape rank")
        offset = len(output_shape) - len(input_shape)
        indices: list[str] = []
        for input_dim, dim_size in enumerate(input_shape):
            output_dim = input_dim + offset
            if dim_size == 1:
                indices.append("[0]")
            else:
                indices.append(f"[{loop_vars[output_dim]}]")
        return f"{name}{''.join(indices)}"

    @staticmethod
    def _element_count(shape: tuple[int, ...]) -> int:
        if not shape:
            return 1
        count = 1
        for dim in shape:
            if dim < 0:
                raise CodegenError(
                    f"Cannot compute static element count for dynamic shape {shape}"
                )
            if dim == 0:
                return 0
            count *= dim
        return count

    @staticmethod
    def _matmul_index_exprs(
        batch_vars: tuple[str, ...],
        row_var: str | None,
        col_var: str | None,
        batch_rank: int,
        *,
        input0: str,
        input1: str,
        left_vector: bool,
        right_vector: bool,
        input0_shape: tuple[int, ...],
        input1_shape: tuple[int, ...],
        input0_batch_shape: tuple[int, ...],
        input1_batch_shape: tuple[int, ...],
    ) -> tuple[str, str]:
        def batch_indices(batch_shape: tuple[int, ...], actual_rank: int) -> list[str]:
            if actual_rank == 0:
                return []
            offset = batch_rank - actual_rank
            indices: list[str] = []
            for idx in range(actual_rank):
                dim = batch_shape[offset + idx]
                var = batch_vars[offset + idx]
                indices.append("0" if dim == 1 else var)
            return indices

        if left_vector:
            input0_indices = ["k"]
        else:
            input0_batch_rank = len(input0_shape) - 2
            input0_indices = batch_indices(input0_batch_shape, input0_batch_rank)
            input0_indices.append(row_var if row_var is not None else "0")
            input0_indices.append("k")
        if right_vector:
            input1_indices = ["k"]
        else:
            input1_batch_rank = len(input1_shape) - 2
            input1_indices = batch_indices(input1_batch_shape, input1_batch_rank)
            input1_indices.append("k")
            input1_indices.append(col_var if col_var is not None else "0")
        input0_index_expr = f"{input0}" + "".join(
            f"[{index}]" for index in input0_indices
        )
        input1_index_expr = f"{input1}" + "".join(
            f"[{index}]" for index in input1_indices
        )
        return input0_index_expr, input1_index_expr

    def _emit_testbench(
        self,
        model: LoweredModel,
        testbench_template,
        *,
        testbench_output_format: str,
        testbench_inputs: Mapping[str, tuple[float | int | bool, ...]] | None = None,
        testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None,
        testbench_optional_inputs: Mapping[str, bool] | None = None,
        input_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        output_dim_names: Mapping[int, Mapping[int, CodegenDim]],
        dim_order: Sequence[str],
        dim_values: Mapping[str, int],
        weight_data_filename: str,
        state_testbench: StateTestbenchData | None = None,
    ) -> str:
        scalar_registry = self._active_emit_state.scalar_registry
        state_inputs: dict[str, StateBinding] = {
            binding.input_name: binding for binding in model.state_bindings
        }
        state_outputs: dict[str, StateBinding] = {
            binding.output_name: binding for binding in model.state_bindings
        }
        step_input_values: dict[str, np.ndarray] = {}
        initial_state_values: dict[str, np.ndarray] = {}
        # Keep index-like inputs (e.g. TensorScatter write positions) inside
        # the buffers they address.
        index_bounds = self._sanitized_index_input_bounds(model)
        state_steps = 0
        if model.state_bindings:
            state_testbench = state_testbench or StateTestbenchData(steps=1)
            state_steps = state_testbench.steps
            self._check_state_testbench_model(
                model, dim_order, state_testbench, testbench_inputs
            )
            step_input_values = {
                name: np.asarray(values)
                for name, values in state_testbench.step_inputs.items()
            }
            initial_state_values = {
                name: np.asarray(values)
                for name, values in state_testbench.initial_state.items()
            }
            # The first step drives the shape handling shared with the
            # single-call testbench; all steps are emitted further below.
            testbench_inputs = {
                name: values[0] for name, values in step_input_values.items()
            }

        def concrete_shape_for_testbench(
            shape: tuple[int, ...],
            dim_names: Mapping[int, CodegenDim] | None,
            *,
            actual_shape: tuple[int, ...] | None = None,
        ) -> tuple[int, ...]:
            dim_names = dim_names or {}
            resolved: list[int] = []
            for axis, dim in enumerate(shape):
                if actual_shape is not None and axis < len(actual_shape):
                    actual_dim = int(actual_shape[axis])
                    if actual_dim >= 0 and (dim < 0 or axis in dim_names):
                        resolved.append(actual_dim)
                        continue
                dim_ref = dim_names.get(axis)
                if dim_ref is not None and is_derived_dim_text(dim_ref.name):
                    resolved.append(
                        derived_dim_size(
                            dim_ref.name, dim_values, dim_ref.expected_size
                        )
                    )
                elif dim_ref is not None:
                    resolved.append(dim_values.get(dim_ref.name, dim_ref.expected_size))
                elif dim < 0:
                    resolved.append(CodegenDim(f"dim_{axis}").expected_size)
                else:
                    resolved.append(dim)
            return tuple(resolved)

        testbench_inputs = testbench_inputs or {}
        testbench_optional_inputs = testbench_optional_inputs or {}
        observed_dim_values: dict[str, int] = {}
        rng_requires_u64 = False
        rng_requires_float = False
        rng_requires_double = False
        rng_requires_i64 = False
        inputs = []
        for index, (name, shape, dtype, optional_flag, value_type) in enumerate(
            zip(
                model.input_names,
                model.input_shapes,
                model.input_dtypes,
                model.input_optional_names,
                model.input_types,
            )
        ):
            if name in state_inputs:
                continue
            json_name = self._ctx_name(name)
            dim_names = input_dim_names.get(index) or self.dim_names_for(name)
            is_sequence_input = isinstance(value_type, SequenceType)
            constant_values = testbench_inputs.get(name)
            # Its values size the input like a literal, but the binary reads
            # them from the input file.
            file_input = (
                constant_values
                if isinstance(constant_values, FileTestbenchInput)
                else None
            )
            if file_input is not None:
                constant_values = file_input.values
            sequence_dim_axes = (
                self._sequence_dynamic_axes(name) if is_sequence_input else ()
            )
            sequence_items = (
                [np.asarray(item) for item in constant_values]
                if is_sequence_input and isinstance(constant_values, list)
                else None
            )
            input_actual_shape: tuple[int, ...] | None = None
            if isinstance(constant_values, np.ndarray):
                if is_sequence_input and constant_values.ndim >= 1:
                    input_actual_shape = tuple(
                        int(dim) for dim in constant_values.shape[1:]
                    )
                else:
                    input_actual_shape = tuple(
                        int(dim) for dim in constant_values.shape
                    )
            if input_actual_shape is not None and dim_names:
                for axis, actual_dim in enumerate(input_actual_shape):
                    dim_ref = dim_names.get(axis)
                    if dim_ref is not None:
                        observed_dim_values[dim_ref.name] = max(
                            observed_dim_values.get(dim_ref.name, 0),
                            int(actual_dim),
                        )
                        dim_values[dim_ref.name] = observed_dim_values[dim_ref.name]
            if is_sequence_input:
                concrete_codegen_shape = self._sequence_storage_shape(name)
            else:
                concrete_codegen_shape = concrete_shape_for_testbench(
                    shape,
                    dim_names,
                    actual_shape=input_actual_shape,
                )
            runtime_shape = tuple(
                (
                    dim_names[axis].name
                    if dim_names is not None and axis in dim_names
                    else concrete_codegen_shape[axis]
                )
                for axis in range(len(concrete_codegen_shape))
            )
            input_file_shape = tuple(
                (
                    (
                        _derived_dim_read_local(name, axis)
                        if is_derived_dim_text(dim_names[axis].name)
                        else f"*{dim_names[axis].name}__ptr"
                    )
                    if dim_names is not None and axis in dim_names
                    else concrete_codegen_shape[axis]
                )
                for axis in range(len(concrete_codegen_shape))
            )
            if is_sequence_input and isinstance(constant_values, np.ndarray):
                target_shape = (int(constant_values.shape[0]), *concrete_codegen_shape)
                if constant_values.shape != target_shape:
                    normalized = np.zeros(target_shape, dtype=constant_values.dtype)
                    if constant_values.ndim == len(target_shape):
                        overlap = (slice(0, target_shape[0]),) + tuple(
                            slice(0, min(cur_dim, tgt_dim))
                            for cur_dim, tgt_dim in zip(
                                constant_values.shape[1:], concrete_codegen_shape
                            )
                        )
                        normalized[overlap] = constant_values[overlap]
                    constant_values = normalized
            elif is_sequence_input and sequence_items is not None:
                constant_values = None
            loop_shape = CEmitter._codegen_shape(concrete_codegen_shape)
            if is_sequence_input:
                if (
                    isinstance(constant_values, np.ndarray)
                    and constant_values.ndim >= 1
                ):
                    loop_shape = (int(constant_values.shape[0]), *loop_shape)
                else:
                    loop_shape = (32, *loop_shape)
                runtime_shape = (32, *runtime_shape)
                input_file_shape = (32, *input_file_shape)
            elif not runtime_shape:
                runtime_shape = (1,)
                input_file_shape = (1,)
            loop_vars = self._loop_vars(loop_shape)
            if file_input is not None:
                constant_values = None
                # The dims are known from the values: no runtime dims in the file.
                input_file_shape = loop_shape
            if constant_values is None:
                if dtype in {ScalarType.F16, ScalarType.BF16, ScalarType.F32}:
                    rng_requires_u64 = True
                    rng_requires_float = True
                elif dtype == ScalarType.F64:
                    rng_requires_u64 = True
                    rng_requires_double = True
                elif dtype == ScalarType.BOOL:
                    rng_requires_u64 = True
                    pass
                elif dtype == ScalarType.STRING:
                    pass
                elif dtype.is_typedef_float:
                    rng_requires_u64 = True
                    rng_requires_i64 = True
                else:
                    rng_requires_u64 = True
                    # Bounded integers and those of the multi-step testbench
                    # are drawn from u64.
                    if not model.state_bindings and name not in index_bounds:
                        rng_requires_i64 = True
            if dtype in {ScalarType.F16, ScalarType.BF16, ScalarType.F32}:
                random_expr = "rng_next_float()"
            elif dtype == ScalarType.F64:
                random_expr = "rng_next_double()"
            elif dtype == ScalarType.BOOL:
                random_expr = "((rng_next_u64() & 1ull) != 0)"
            elif dtype == ScalarType.STRING:
                random_expr = '""'
            elif dtype.is_typedef_float:
                mask = "0x0F" if dtype.is_float4 else "0xFF"
                random_expr = f"({dtype.c_type})(rng_next_i64() & {mask})"
            elif model.state_bindings or name in index_bounds:
                random_bound = max(1, index_bounds.get(name, 4))
                random_expr = f"({dtype.c_type})(rng_next_u64() % {random_bound}ull)"
            else:
                random_expr = f"({dtype.c_type})rng_next_i64()"
            constant_name = None
            constant_lines = None
            if constant_values is not None:
                constant_name = f"{name}_testbench_data"
                if isinstance(constant_values, np.ndarray):
                    flat_values = constant_values.reshape(-1).tolist()
                else:
                    flat_values = list(constant_values)
                formatted_values = [
                    self._format_value(value, dtype) for value in flat_values
                ]
                if (
                    formatted_values
                    and dtype == ScalarType.STRING
                    and isinstance(constant_values, np.ndarray)
                    and constant_values.ndim > 0
                ):
                    constant_lines = self._emit_initializer_lines(
                        formatted_values,
                        tuple(int(dim) for dim in constant_values.shape),
                    )
                elif formatted_values:
                    constant_lines = self._emit_initializer_lines(
                        formatted_values,
                        (len(formatted_values),),
                    )
                else:
                    storage_shape = self._codegen_shape(concrete_codegen_shape)
                    default_value = "" if dtype == ScalarType.STRING else 0
                    initializer_shape = (
                        storage_shape
                        if dtype == ScalarType.STRING
                        else (self._element_count(storage_shape),)
                    )
                    constant_lines = self._emit_initializer_lines(
                        [
                            self._format_value(default_value, dtype)
                            for _ in range(self._element_count(storage_shape))
                        ],
                        initializer_shape,
                    )
            if name in step_input_values:
                # One block of values per testbench step.
                constant_lines = self._emit_initializer_lines(
                    [
                        self._format_value(value, dtype)
                        for value in step_input_values[name].reshape(-1).tolist()
                    ],
                    (int(step_input_values[name].size),),
                )
            optional_present = (
                testbench_optional_inputs.get(name, True)
                if optional_flag is not None
                else None
            )
            input_array_suffix = (
                f"[EMX_SEQUENCE_MAX_LEN]{self._array_suffix(concrete_codegen_shape, dtype)}"
                if is_sequence_input
                else self._array_suffix(concrete_codegen_shape, dtype)
            )
            input_declaration = self._local_array_declaration(
                f"{dtype.c_type} {name}{input_array_suffix}",
                concrete_codegen_shape,
                dtype,
                is_sequence=is_sequence_input,
            )
            inputs.append(
                {
                    "name": name,
                    "shape": loop_shape,
                    "runtime_shape": runtime_shape,
                    "input_file_shape": input_file_shape,
                    "shape_literal": ",".join(
                        str(dim) for dim in concrete_codegen_shape
                    ),
                    "count": self._element_count(concrete_codegen_shape),
                    "array_suffix": input_array_suffix,
                    "array_index_expr": "".join(f"[{var}]" for var in loop_vars),
                    "loop_vars": loop_vars,
                    "rank": len(loop_shape),
                    "index_expr": self._index_expr(loop_shape, loop_vars),
                    "dtype": dtype,
                    "is_string": dtype == ScalarType.STRING,
                    "c_type": dtype.c_type,
                    "random_expr": random_expr,
                    "print_format": self._testbench_print_format(dtype),
                    "print_cast": self._testbench_print_cast(dtype, scalar_registry),
                    "print_suffix": self._testbench_print_suffix(dtype),
                    "constant_name": constant_name,
                    "constant_lines": constant_lines,
                    "json_name": json_name,
                    "optional_flag_name": optional_flag,
                    "optional_present": optional_present,
                    "is_sequence": is_sequence_input,
                    "file_digest": (
                        file_input.digest() if file_input is not None else None
                    ),
                    "runtime_dim_reads": (
                        tuple(
                            {
                                "axis": axis,
                                "name": dim_ref.name,
                                "derived": is_derived_dim_text(dim_ref.name),
                                "local": _derived_dim_read_local(name, axis),
                            }
                            for axis, dim_ref in sorted((dim_names or {}).items())
                        )
                        if not is_sequence_input and file_input is None
                        else ()
                    ),
                    "count_name": f"{name}__count",
                    "count_value": loop_shape[0] if is_sequence_input else 1,
                    "declaration": input_declaration,
                    "sequence_dim_arrays": tuple(
                        {
                            "axis": axis,
                            "name": self._sequence_dim_array_name(name, axis),
                            "default_value": concrete_codegen_shape[axis],
                        }
                        for axis in sequence_dim_axes
                    ),
                }
            )
        outputs = []
        runtime_dims = self._runtime_output_dims(model.ops)
        for index, (name, shape, dtype, value_type, optional_flag) in enumerate(
            zip(
                model.output_names,
                model.output_shapes,
                model.output_dtypes,
                model.output_types,
                model.output_optional_names,
            )
        ):
            json_name = self._ctx_name(name)
            dim_names = output_dim_names.get(index) or self.dim_names_for(name)
            output_values = testbench_outputs.get(name) if testbench_outputs else None
            sequence_dim_axes = (
                self._sequence_dynamic_axes(name)
                if isinstance(value_type, SequenceType)
                else ()
            )
            output_actual_shape: tuple[int, ...] | None = None
            if isinstance(output_values, np.ndarray):
                output_actual_shape = tuple(int(dim) for dim in output_values.shape)
            if output_actual_shape is not None and dim_names:
                for axis, actual_dim in enumerate(output_actual_shape):
                    dim_ref = dim_names.get(axis)
                    if dim_ref is not None:
                        observed_dim_values[dim_ref.name] = max(
                            observed_dim_values.get(dim_ref.name, 0),
                            int(actual_dim),
                        )
                        dim_values[dim_ref.name] = observed_dim_values[dim_ref.name]
            if isinstance(value_type, SequenceType):
                concrete_codegen_shape = self._sequence_storage_shape(name)
            else:
                concrete_codegen_shape = concrete_shape_for_testbench(
                    shape,
                    dim_names,
                    actual_shape=output_actual_shape,
                )
            is_sequence_output = isinstance(value_type, SequenceType)
            loop_shape = (1,) if not concrete_codegen_shape else concrete_codegen_shape
            if is_sequence_output:
                loop_shape = (32, *loop_shape)
            output_loop_vars = self._loop_vars(loop_shape)
            runtime_axes = () if is_sequence_output else runtime_dims.get(name, ())
            # A runtime extent bounds the printed region of a max-sized buffer.
            loop_bounds = tuple(
                runtime_dim_name(name, axis) if axis in runtime_axes else str(dim)
                for axis, dim in enumerate(loop_shape)
            )
            output_array_suffix = (
                f"[EMX_SEQUENCE_MAX_LEN]{self._array_suffix(concrete_codegen_shape, dtype)}"
                if is_sequence_output
                else self._array_suffix(concrete_codegen_shape, dtype)
            )
            output_declaration = self._local_array_declaration(
                f"{dtype.c_type} {name}{output_array_suffix}",
                concrete_codegen_shape,
                dtype,
                is_sequence=is_sequence_output,
            )
            outputs.append(
                {
                    "name": name,
                    "shape": loop_shape,
                    "shape_literal": ",".join(
                        str(dim) for dim in concrete_codegen_shape
                    ),
                    "shape_format": ",".join(
                        "%d" if axis in runtime_axes else str(dim)
                        for axis, dim in enumerate(concrete_codegen_shape)
                    ),
                    "shape_args": "".join(
                        f", (int){runtime_dim_name(name, axis)}"
                        for axis in runtime_axes
                    ),
                    "runtime_dims": tuple(
                        {"axis": axis, "name": runtime_dim_name(name, axis)}
                        for axis in runtime_axes
                    ),
                    "loop_bounds": loop_bounds,
                    "count": self._element_count(concrete_codegen_shape),
                    "array_suffix": output_array_suffix,
                    "array_index_expr": "".join(f"[{var}]" for var in output_loop_vars),
                    "loop_vars": output_loop_vars,
                    "rank": len(loop_shape),
                    "index_expr": (
                        self._runtime_index_expr(loop_bounds, output_loop_vars)
                        if runtime_axes
                        else self._index_expr(loop_shape, output_loop_vars)
                    ),
                    "dtype": dtype,
                    "is_string": dtype == ScalarType.STRING,
                    "c_type": dtype.c_type,
                    "print_format": self._testbench_print_format(dtype),
                    "print_cast": self._testbench_print_cast(dtype, scalar_registry),
                    "print_suffix": self._testbench_print_suffix(dtype),
                    "json_name": json_name,
                    "is_sequence": is_sequence_output,
                    "count_name": f"{name}__count",
                    "optional_flag_name": optional_flag,
                    "declaration": output_declaration,
                    "sequence_dim_arrays": tuple(
                        {
                            "axis": axis,
                            "name": self._sequence_dim_array_name(name, axis),
                            "value": concrete_codegen_shape[axis],
                        }
                        for axis in sequence_dim_axes
                    ),
                    "sequence_item_shape_dims": tuple(
                        {
                            "axis": axis,
                            "name": (
                                self._sequence_dim_array_name(name, axis)
                                if axis in sequence_dim_axes
                                else None
                            ),
                            "value": concrete_codegen_shape[axis],
                        }
                        for axis in range(len(concrete_codegen_shape))
                    ),
                }
            )
        try:
            parsed_output_format = parse_testbench_output_format(
                testbench_output_format
            )
        except ValueError as exc:
            raise CodegenError(str(exc)) from exc
        step_outputs: list[dict[str, object]] = []
        state_testbench_inputs: list[dict[str, object]] = []
        # Testbench-local identifiers must not shadow the model's values.
        used_names = {
            model.name,
            *model.input_names,
            *model.output_names,
            *(str(entry["name"]) for entry in (*inputs, *outputs)),
        }

        def unique_name(base: str) -> str:
            name = self._ensure_unique_identifier(base, used_names)
            used_names.add(name)
            return name

        loop_var_names: list[str] = []

        def loop_vars_for(rank: int) -> tuple[str, ...]:
            while len(loop_var_names) < rank:
                loop_var_names.append(unique_name(f"i{len(loop_var_names)}"))
            return tuple(loop_var_names[:rank])

        step_var = "step"
        if model.state_bindings:
            step_var = unique_name(step_var)
            steps = state_steps
            inputs = [
                self._with_testbench_loop_vars(
                    entry, loop_vars_for(len(entry["shape"]))
                )
                for entry in inputs
            ]
            step_outputs = [
                output for output in outputs if output["name"] not in state_outputs
            ]
            outputs = [
                self._stacked_testbench_output(
                    output,
                    steps,
                    name=unique_name(f"{output['name']}_steps"),
                    loop_vars=loop_vars_for(len(output["shape"]) + 1),
                    source=(
                        state_outputs[output["name"]].input_name
                        if output["name"] in state_outputs
                        else str(output["name"])
                    ),
                )
                for output in outputs
            ]
            state_testbench_inputs = [
                self._state_testbench_input(
                    binding,
                    initial_state_values.get(binding.input_name),
                    constant_name=unique_name(
                        f"{binding.input_name}_testbench_initial_state"
                    ),
                    loop_vars=loop_vars_for(len(self._codegen_shape(binding.shape))),
                )
                for binding in model.state_bindings
            ]
        rendered = testbench_template.render(
            state_steps=state_steps,
            step_var=step_var,
            state_reset=self._state_reset_name(model),
            unload_name=self._unload_name(model),
            state_inputs=state_testbench_inputs,
            step_outputs=step_outputs,
            model_name=model.name,
            testbench_output_format=parsed_output_format.kind,
            testbench_emmtrix_ulp_tag=(
                parsed_output_format.emmtrix_ulp_tag
                if parsed_output_format.kind == "txt-emmtrix"
                else None
            ),
            rng_requires_u64=rng_requires_u64,
            rng_requires_float=rng_requires_float,
            rng_requires_double=rng_requires_double,
            rng_requires_i64=rng_requires_i64,
            dim_args=[
                {"name": dim_name, "value": dim_values[dim_name]}
                for dim_name in dim_order
            ],
            inputs=inputs,
            outputs=outputs,
            weight_data_filename=weight_data_filename,
        ).rstrip()
        # Optional template blocks leave runs of blank lines behind.
        rendered = re.sub(r"\n{3,}", "\n\n", rendered)
        return _format_c_indentation(rendered)

    def _check_state_testbench_model(
        self,
        model: LoweredModel,
        dim_order: Sequence[str],
        state_testbench: StateTestbenchData,
        testbench_inputs: Mapping[str, object] | None,
    ) -> None:
        # Report the ONNX names, not the C names.
        original = self._ctx_name
        growing = [binding for binding in model.state_bindings if binding.is_growing]
        if growing:
            raise CodegenError(
                "The testbench does not support growing state pairs yet "
                f"({', '.join(f'{original(b.input_name)}={original(b.output_name)}' for b in growing)}): "
                "the inputs change their shape from step to step. Compile without "
                "--emit-testbench and drive the model from your own loop, or "
                "verify with --no-state-pairs."
            )
        steps = state_testbench.steps
        if steps < 1:
            raise CodegenError(f"Testbench step count must be >= 1, got {steps}")
        if testbench_inputs:
            raise CodegenError(
                "A model with state pairs takes its testbench values from "
                "state_testbench (initial_state and step_inputs), not from "
                "testbench_inputs"
            )
        state_names = {binding.input_name for binding in model.state_bindings}
        for name in state_testbench.initial_state:
            if name not in state_names:
                raise CodegenError(
                    f"Initial state {original(name)!r} is not the input of a state pair"
                )
        state_shapes = {
            binding.input_name: binding.shape for binding in model.state_bindings
        }
        for name, values in state_testbench.initial_state.items():
            if tuple(np.shape(values)) != state_shapes[name]:
                raise CodegenError(
                    f"Initial state {original(name)!r} needs shape "
                    f"{list(state_shapes[name])}, got {list(np.shape(values))}"
                )
        input_shapes = dict(zip(model.input_names, model.input_shapes))
        for name, values in state_testbench.step_inputs.items():
            if name in state_names or name not in input_shapes:
                raise CodegenError(
                    f"Step input {original(name)!r} is not a non-state graph input"
                )
            expected = (steps, *input_shapes[name])
            if tuple(np.shape(values)) != expected:
                raise CodegenError(
                    f"Step input {original(name)!r} needs shape {list(expected)} (steps "
                    f"first), got {list(np.shape(values))}"
                )
        reason = None
        if dim_order:
            reason = f"dynamic dimensions {', '.join(dim_order)}"
        elif any(
            not isinstance(value_type, TensorType) or value_type.is_optional
            for value_type in (*model.input_types, *model.output_types)
        ):
            reason = "sequence or optional inputs/outputs"
        elif ScalarType.STRING in (*model.input_dtypes, *model.output_dtypes):
            reason = "string inputs/outputs"
        elif self._runtime_output_dims(model.ops):
            reason = "outputs with data-dependent extents"
        if reason is not None:
            raise CodegenError(
                f"The testbench of a model with state pairs does not support {reason}"
            )

    def _with_testbench_loop_vars(
        self, entry: Mapping[str, object], loop_vars: tuple[str, ...]
    ) -> dict[str, object]:
        """Rename the loop variables of a testbench input description."""
        shape = tuple(entry["shape"])
        return {
            **entry,
            "loop_vars": loop_vars,
            "array_index_expr": "".join(f"[{var}]" for var in loop_vars),
            "index_expr": self._index_expr(shape, loop_vars),
        }

    @staticmethod
    def _testbench_value_arrays(
        testbench_inputs: Mapping[str, object] | None,
        state_testbench: StateTestbenchData | None,
    ) -> Mapping[str, object] | None:
        """All input values the testbench embeds (single-call or multi-step)."""
        if state_testbench is None:
            return testbench_inputs
        return {
            **(testbench_inputs or {}),
            **state_testbench.step_inputs,
            **state_testbench.initial_state,
        }

    def _stacked_testbench_output(
        self,
        output: Mapping[str, object],
        steps: int,
        *,
        name: str,
        loop_vars: tuple[str, ...],
        source: str,
    ) -> dict[str, object]:
        """Describe a ``[steps, ...]`` array collecting ``output`` of every step."""
        shape = (steps, *output["shape"])
        array_suffix = f"[{steps}]{output['array_suffix']}"
        shape_literal = ",".join(
            part for part in (str(steps), str(output["shape_literal"])) if part
        )
        return {
            **output,
            "name": name,
            "shape": shape,
            "shape_literal": shape_literal,
            "shape_format": shape_literal,
            "shape_args": "",
            "runtime_dims": (),
            "loop_bounds": tuple(str(dim) for dim in shape),
            "array_suffix": array_suffix,
            "array_index_expr": "".join(f"[{var}]" for var in loop_vars),
            "loop_vars": loop_vars,
            "rank": len(shape),
            "index_expr": self._index_expr(shape, loop_vars),
            "declaration": f"    static {output['c_type']} {name}{array_suffix};",
            "source": source,
            "source_index_expr": "".join(f"[{var}]" for var in loop_vars[1:]),
        }

    def _state_testbench_input(
        self,
        binding: StateBinding,
        initial_values: np.ndarray | None,
        *,
        constant_name: str,
        loop_vars: tuple[str, ...],
    ) -> dict[str, object]:
        shape = self._codegen_shape(binding.shape)
        constant_lines = None
        initial_constant: str | None = constant_name
        if initial_values is None:
            initial_constant = None
        else:
            flat_values = initial_values.reshape(-1).tolist()
            constant_lines = self._emit_initializer_lines(
                [self._format_value(value, binding.dtype) for value in flat_values],
                (len(flat_values),),
            )
        return {
            "member": binding.input_name,
            "c_type": binding.dtype.c_type,
            "shape": shape,
            "rank": len(shape),
            "loop_vars": loop_vars,
            "array_index_expr": "".join(f"[{var}]" for var in loop_vars),
            "index_expr": self._index_expr(shape, loop_vars),
            "constant_name": initial_constant,
            "constant_lines": constant_lines,
        }

    @staticmethod
    def _testbench_requires_math(
        model: LoweredModel,
        testbench_inputs: (
            Mapping[str, tuple[float | int | bool, ...] | np.ndarray] | None
        ),
    ) -> bool:
        if not testbench_inputs:
            return False
        dtype_map = dict(zip(model.input_names, model.input_dtypes))
        float_dtypes = {ScalarType.F16, ScalarType.BF16, ScalarType.F32, ScalarType.F64}
        for name, values in testbench_inputs.items():
            if dtype_map.get(name) not in float_dtypes:
                continue
            if isinstance(values, FileTestbenchInput):
                continue  # read from the file, no literal
            if isinstance(values, np.ndarray):
                flat_values = values.reshape(-1).tolist()
            elif isinstance(values, list):
                flat_values = [
                    item
                    for tensor in values
                    for item in np.asarray(tensor).reshape(-1).tolist()
                ]
            else:
                flat_values = values
            for value in flat_values:
                if not math.isfinite(float(value)):
                    return True
        return False

    def _partition_constants(
        self, constants: tuple[ConstTensor, ...]
    ) -> tuple[tuple[ConstTensor, ...], tuple[ConstTensor, ...]]:
        if self._large_weight_threshold <= 0:
            return constants, ()
        sorted_constants = sorted(
            enumerate(constants),
            key=lambda item: (
                (
                    0
                    if item[1].dtype == ScalarType.STRING
                    else self._element_count(item[1].shape)
                    * item[1].dtype.np_dtype.itemsize
                ),
                item[0],
            ),
        )
        inline_set: set[ConstTensor] = set()
        total_bytes = 0
        for _, const in sorted_constants:
            if const.dtype == ScalarType.STRING:
                inline_set.add(const)
                continue
            const_bytes = (
                self._element_count(const.shape) * const.dtype.np_dtype.itemsize
            )
            if total_bytes + const_bytes <= self._large_weight_threshold:
                inline_set.add(const)
                total_bytes += const_bytes
        inline: list[ConstTensor] = []
        large: list[ConstTensor] = []
        for const in constants:
            if const in inline_set:
                inline.append(const)
            else:
                large.append(const)
        return tuple(inline), tuple(large)

    @staticmethod
    def _weight_data_filename(model: LoweredModel) -> str:
        return f"{model.name}.bin"

    def _emit_weight_loader(
        self,
        model: LoweredModel,
        large_constants: tuple[ConstTensor, ...],
        pool_plan: PoolPlan,
    ) -> str:
        heap = self._weight_storage == "malloc"
        lines = [
            *self._temp_pool_definition_lines(model, pool_plan),
            *self._state_free_lines(model),
            *(self._weights_free_lines(model, large_constants) if heap else ()),
        ]
        pool_lines = [
            *self._temp_pool_allocation_lines(model, pool_plan),
            *self._state_allocation_lines(model),
        ]
        if not large_constants:
            lines.append(f"_Bool {model.name}_load(const char *path) {{")
            lines.append("    (void)path;")
            lines.extend(pool_lines)
            lines.append("    return 1;")
            lines.append("}")
            lines.extend(self._unload_lines(model, pool_plan))
            return _format_c_indentation("\n".join(lines))
        lines.append(f"static _Bool {model.name}_load_file(FILE *file);")
        lines.append("")
        lines.append(f"_Bool {model.name}_load(const char *path) {{")
        lines.extend(pool_lines)
        # A failed load frees the heap weights, so that the model function,
        # which checks the first one, does not run on unfilled buffers.
        free_weights = (
            [f"        {self._weights_free_name_for(model.name)}();"] if heap else []
        )
        if heap:
            lines.extend(self._weight_allocation_lines(model, large_constants))
        lines.append('    FILE *file = fopen(path, "rb");')
        lines.append("    if (!file) {")
        lines.append(
            '        fprintf(stderr, "Failed to open weight file: %s\\n", path);'
        )
        lines.extend(free_weights)
        lines.append("        return 0;")
        lines.append("    }")
        lines.append(f"    _Bool ok = {model.name}_load_file(file);")
        lines.append("    fclose(file);")
        if heap:
            lines.append("    if (!ok) {")
            lines.extend(free_weights)
            lines.append("    }")
        lines.append("    return ok;")
        lines.append("}")
        lines.extend(self._unload_lines(model, pool_plan))
        lines.append("")
        lines.append(f"static _Bool {model.name}_load_file(FILE *file) {{")
        for const in large_constants:
            # One call per row of the last axis: a call per element made
            # loading 617 MiB of weights take 27 s.
            shape = self._codegen_shape(const.shape)
            loop_vars = self._loop_vars(shape)[:-1]
            for depth, var in enumerate(loop_vars):
                lines.append(
                    f"    for (idx_t {var} = 0; {var} < {shape[depth]}; ++{var}) {{"
                )
            row_expr = "".join(f"[{var}]" for var in loop_vars) + "[0]"
            zero_index = "[0]" * len(shape)
            count = shape[-1]
            lines.append(
                f"        if (fread(&{const.name}{row_expr}, "
                f"sizeof({const.name}{zero_index}), {count}, file) != {count}) {{"
            )
            lines.append("            return 0;")
            lines.append("        }")
            for _ in loop_vars[::-1]:
                lines.append("    }")
        lines.append("    return 1;")
        lines.append("}")
        return _format_c_indentation("\n".join(lines))

    def _temp_pool_definition_lines(
        self, model: LoweredModel, pool_plan: PoolPlan
    ) -> list[str]:
        if self._large_temp_storage != "malloc-pool" or not pool_plan.offsets:
            return []
        count = len(pool_plan.offsets)
        return [
            f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}",
            f"/* pool: {pool_plan.size} bytes for {count}"
            f" {'temporary' if count == 1 else 'temporaries'},"
            f" {pool_plan.unshared_size} without sharing */",
            f"static unsigned char *{self._temp_pool_name(model)};",
            "#endif",
            "",
        ]

    def _temp_pool_allocation_lines(
        self, model: LoweredModel, pool_plan: PoolPlan
    ) -> list[str]:
        if self._large_temp_storage != "malloc-pool" or not pool_plan.offsets:
            return []
        pool = self._temp_pool_name(model)
        # A repeated _load keeps the pool it already has.
        return [
            f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}",
            f"    if ({pool} == NULL) {{",
            f"        {pool} = malloc({pool_plan.size});",
            f"        if ({pool} == NULL) {{",
            "            return 0;",
            "        }",
            "    }",
            "#endif",
        ]

    def _unload_lines(self, model: LoweredModel, pool_plan: PoolPlan) -> list[str]:
        """``<model>_unload()``, the counterpart of ``_load()``.

        It always exists, so that the API does not depend on the storage
        options: it frees the ``malloc-pool`` pool and the heap state, and is
        empty without them.
        """
        lines = ["", f"void {self._unload_name(model)}(void) {{"]
        if self._large_temp_storage == "malloc-pool" and pool_plan.offsets:
            pool = self._temp_pool_name(model)
            lines.extend(
                [
                    f"#ifndef {LARGE_TEMPS_ON_STACK_MACRO}",
                    f"    free({pool});",
                    f"    {pool} = NULL;",
                    "#endif",
                ]
            )
        if self._state_on_heap(model):
            lines.append(f"    {self._state_free_name_for(model.name)}();")
        if self._heap_weights(model):
            lines.append(f"    {self._weights_free_name_for(model.name)}();")
        lines.append("}")
        return lines

    def _weights_free_lines(
        self, model: LoweredModel, large_constants: Sequence[ConstTensor]
    ) -> list[str]:
        """``<model>_weights_free()``: frees the heap weights, all or nothing."""
        if not large_constants:
            return []
        lines = [f"static void {self._weights_free_name_for(model.name)}(void) {{"]
        for const in large_constants:
            lines.extend([f"    free({const.name});", f"    {const.name} = NULL;"])
        lines.extend(["}", ""])
        return lines

    def _weight_allocation_lines(
        self, model: LoweredModel, large_constants: Sequence[ConstTensor]
    ) -> list[str]:
        """Heap weights, allocated by the first ``_load``, together or not
        at all; a repeated ``_load`` reads the file into the same buffers."""
        first = large_constants[0].name
        free_name = self._weights_free_name_for(model.name)
        lines = [f"    if ({first} == NULL) {{"]
        for const in large_constants:
            rows = self._first_extent_parts(
                self._array_suffix(self._codegen_shape(const.shape), const.dtype)
            )["rows"]
            lines.extend(
                [
                    f"        {const.name} = malloc({rows} * sizeof(*{const.name}));",
                    f"        if ({const.name} == NULL) {{",
                    f"            {free_name}();",
                    "            return 0;",
                    "        }",
                ]
            )
        lines.append("    }")
        return lines

    def _state_free_lines(self, model: LoweredModel) -> list[str]:
        """``<model>_state_free()``: frees the heap state, all or nothing."""
        if not self._state_on_heap(model):
            return []
        lines = [f"static void {self._state_free_name_for(model.name)}(void) {{"]
        for binding in model.state_bindings:
            lines.extend(
                [
                    f"    free({binding.input_name});",
                    f"    {binding.input_name} = NULL;",
                ]
            )
        lines.extend(["}", ""])
        return lines

    def _state_allocation_lines(self, model: LoweredModel) -> list[str]:
        """Zeroed heap state, allocated by the first successful ``_load``.

        The buffers are allocated together or not at all, so the model
        function and the reset only check the first one. A repeated ``_load``
        keeps the state it has.
        """
        if not self._state_on_heap(model):
            return []
        first = model.state_bindings[0].input_name
        free_name = self._state_free_name_for(model.name)
        lines = [f"    if ({first} == NULL) {{"]
        for binding in model.state_bindings:
            rows = self._heap_state_parts(binding)["rows"]
            name = binding.input_name
            lines.extend(
                [
                    f"        {name} = calloc({rows}, sizeof(*{name}));",
                    f"        if ({name} == NULL) {{",
                    f"            {free_name}();",
                    "            return 0;",
                    "        }",
                ]
            )
        lines.append("    }")
        return lines

    def _emit_constant_definitions(
        self,
        constants: tuple[ConstTensor, ...],
        *,
        storage_prefix: str = "static const",
    ) -> str:
        if not constants:
            return ""
        lines: list[str] = []
        for index, const in enumerate(constants, start=1):
            lines.append(self._emit_constant_comment(const, index))
            c_type = const.dtype.c_type
            shape = self._codegen_shape(const.shape)
            array_suffix = self._array_suffix(shape, const.dtype)
            values = [
                self._format_weight_value(value, const.dtype) for value in const.data
            ]
            if self._is_scalar_buffer(const):
                lines.append(
                    f"{storage_prefix} EMX_UNUSED {c_type} {const.name} = {values[0]};"
                )
                lines.append("")
                continue
            lines.append(
                f"{storage_prefix} EMX_UNUSED {c_type} {const.name}{array_suffix} = {{"
            )
            if values:
                if (
                    self._truncate_weights_after is not None
                    and len(values) > self._truncate_weights_after
                ):
                    truncated_lines, _, _, _ = self._emit_initializer_lines_truncated(
                        values, shape, self._truncate_weights_after
                    )
                    lines.extend(truncated_lines)
                else:
                    lines.extend(self._emit_initializer_lines(values, shape))
            lines.append("};")
            lines.append("")
        if lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines)

    def _emit_constant_declarations(self, constants: tuple[ConstTensor, ...]) -> str:
        if not constants:
            return ""
        lines = []
        for index, const in enumerate(constants, start=1):
            c_type = const.dtype.c_type
            array_suffix = (
                ""
                if self._is_scalar_buffer(const)
                else self._array_suffix(const.shape, const.dtype)
            )
            lines.append(f"extern const {c_type} {const.name}{array_suffix};")
        return "\n".join(lines)

    def _emit_constant_storage_declarations(
        self, constants: tuple[ConstTensor, ...], *, heap: bool = False
    ) -> str:
        if not constants:
            return ""
        lines = []
        for const in constants:
            lines.append(f"extern {self._weight_storage_declarator(const, heap)};")
        return "\n".join(lines)

    def _weight_storage_declarator(self, const: ConstTensor, heap: bool) -> str:
        """``float w[4][8]``, or with ``heap`` the pointer to its rows
        ``float (*restrict w)[8]``, indexed the same way and passed to the
        kernels like the array. Each heap weight is a buffer of its own, only
        reached through its pointer, hence ``restrict``."""
        suffix = self._array_suffix(const.shape, const.dtype)
        if not heap:
            return f"{const.dtype.c_type} {const.name}{suffix}"
        pointer = (
            f"*restrict {const.name}" if self._restrict_arrays else (f"*{const.name}")
        )
        row_suffix = self._first_extent_parts(suffix)["row_suffix"]
        if not row_suffix:
            return f"{const.dtype.c_type} {pointer}"
        return f"{const.dtype.c_type} ({pointer}){row_suffix}"

    def _emit_constant_storage_definitions(
        self,
        constants: tuple[ConstTensor, ...],
        *,
        storage_prefix: str = "static",
        heap: bool = False,
    ) -> str:
        if not constants:
            return ""
        lines: list[str] = []
        prefix = f"{storage_prefix} " if storage_prefix else ""
        for index, const in enumerate(constants, start=1):
            lines.append(self._emit_constant_comment(const, index))
            lines.append(f"{prefix}{self._weight_storage_declarator(const, heap)};")
            lines.append("")
        if lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines)

    def collect_weight_data(self, constants: tuple[ConstTensor, ...]) -> bytes | None:
        _, large_constants = self._partition_constants(constants)
        if not large_constants:
            return None
        chunks: list[bytes] = []
        for const in large_constants:
            array = np.asarray(const.data, dtype=const.dtype.np_dtype)
            chunks.append(array.tobytes(order="C"))
        return b"".join(chunks)

    @staticmethod
    def _index_expr(shape: tuple[int | str, ...], loop_vars: tuple[str, ...]) -> str:
        shape = CEmitter._codegen_shape(shape)
        if len(shape) != len(loop_vars):
            raise CodegenError("Loop variables must match shape rank")
        if not shape:
            return "0"
        expr = loop_vars[0]
        for dim, var in zip(shape[1:], loop_vars[1:]):
            expr = f"({expr} * {dim} + {var})"
        return expr

    @staticmethod
    def _format_float(value: float) -> str:
        if math.isnan(value):
            return "NAN"
        if math.isinf(value):
            return "-INFINITY" if value < 0 else "INFINITY"
        formatted = f"{value:.9g}"
        if "e" not in formatted and "E" not in formatted and "." not in formatted:
            formatted = f"{formatted}.0"
        return f"{formatted}f"

    @staticmethod
    def _format_float16(value: float) -> str:
        return f"(_Float16){CEmitter._format_float(value)}"

    @staticmethod
    def _format_bfloat16(value: float) -> str:
        return f"(__bf16){CEmitter._format_float(value)}"

    @staticmethod
    def _format_float8(value: float, dtype: ScalarType) -> str:
        import ml_dtypes  # noqa: F811

        _ML_DTYPE_MAP = {
            ScalarType.F4E2M1: ml_dtypes.float4_e2m1fn,
            ScalarType.F8E4M3FN: ml_dtypes.float8_e4m3fn,
            ScalarType.F8E4M3FNUZ: ml_dtypes.float8_e4m3fnuz,
            ScalarType.F8E5M2: ml_dtypes.float8_e5m2,
            ScalarType.F8E5M2FNUZ: ml_dtypes.float8_e5m2fnuz,
            ScalarType.F8E8M0FNU: ml_dtypes.float8_e8m0fnu,
        }
        import numpy as np

        f8_dtype = _ML_DTYPE_MAP[dtype]
        f8_val = np.array(value, dtype=np.float32).astype(f8_dtype)
        byte_val = f8_val.view(np.uint8).item()
        return f"0x{byte_val:02X}u"

    @staticmethod
    def _format_double(value: float) -> str:
        if math.isnan(value):
            return "NAN"
        if math.isinf(value):
            return "-INFINITY" if value < 0 else "INFINITY"
        formatted = f"{value:.17g}"
        if "e" not in formatted and "E" not in formatted and "." not in formatted:
            formatted = f"{formatted}.0"
        return formatted

    @staticmethod
    def _format_float32_hex(value: float) -> str:
        bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        sign = "-" if (bits >> 31) else ""
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        if exponent == 0 and mantissa == 0:
            return f"{sign}0x0.0p+0"
        if exponent == 0xFF:
            if mantissa == 0:
                return f"{sign}INFINITY"
            return "NAN"
        if exponent == 0:
            shift = mantissa.bit_length() - 1
            exponent_val = shift - 149
            fraction = (mantissa - (1 << shift)) << (24 - shift)
        else:
            exponent_val = exponent - 127
            fraction = mantissa << 1
        return f"{sign}0x1.{fraction:06x}p{exponent_val:+d}"

    @staticmethod
    def _format_float64_hex(value: float) -> str:
        bits = struct.unpack("<Q", struct.pack("<d", float(value)))[0]
        sign = "-" if (bits >> 63) else ""
        exponent = (bits >> 52) & 0x7FF
        mantissa = bits & 0xFFFFFFFFFFFFF
        if exponent == 0 and mantissa == 0:
            return f"{sign}0x0.0p+0"
        if exponent == 0x7FF:
            if mantissa == 0:
                return f"{sign}INFINITY"
            return "NAN"
        if exponent == 0:
            shift = mantissa.bit_length() - 1
            exponent_val = shift - 1074
            fraction = (mantissa - (1 << shift)) << (52 - shift)
        else:
            exponent_val = exponent - 1023
            fraction = mantissa
        return f"{sign}0x1.{fraction:013x}p{exponent_val:+d}"

    @staticmethod
    def _format_floating(value: float, dtype: ScalarType) -> str:
        if dtype == ScalarType.F64:
            return CEmitter._format_double(value)
        if dtype == ScalarType.F16:
            return CEmitter._format_float16(value)
        if dtype == ScalarType.BF16:
            return CEmitter._format_bfloat16(value)
        if dtype.is_typedef_float:
            return CEmitter._format_float8(value, dtype)
        return CEmitter._format_float(value)

    @staticmethod
    def _format_int64(value: int) -> str:
        min_value = -(2**63)
        if value == min_value:
            return "INT64_MIN"
        return f"{int(value)}LL"

    @staticmethod
    def _format_int(value: int, bits: int, min_macro: str) -> str:
        min_value = -(2 ** (bits - 1))
        if value == min_value:
            return min_macro
        return str(int(value))

    @staticmethod
    def _format_uint(value: int, bits: int, max_macro: str) -> str:
        max_value = 2**bits - 1
        if value == max_value:
            return max_macro
        if bits == 64:
            return f"{int(value)}ULL"
        if bits == 32 and int(value) > 2147483647:
            return f"{int(value)}U"
        return str(int(value))

    @staticmethod
    def _format_c_string_literal(value: str) -> str:
        escaped_parts: list[str] = []
        for byte in value.encode("utf-8"):
            if byte == 0x5C:
                escaped_parts.append("\\\\")
            elif byte == 0x22:
                escaped_parts.append('\\"')
            elif byte == 0x0A:
                escaped_parts.append("\\n")
            elif byte == 0x0D:
                escaped_parts.append("\\r")
            elif byte == 0x09:
                escaped_parts.append("\\t")
            elif 0x20 <= byte <= 0x7E:
                escaped_parts.append(chr(byte))
            else:
                escaped_parts.append(f"\\x{byte:02X}")
        return f'"{"".join(escaped_parts)}"'

    @staticmethod
    def _format_literal(dtype: ScalarType, value: float | int | bool) -> str:
        if dtype == ScalarType.F16:
            return CEmitter._format_float16(float(value))
        if dtype == ScalarType.BF16:
            return CEmitter._format_bfloat16(float(value))
        if dtype.is_typedef_float:
            return CEmitter._format_float8(float(value), dtype)
        if dtype == ScalarType.F32:
            return CEmitter._format_float(float(value))
        if dtype == ScalarType.F64:
            return CEmitter._format_double(float(value))
        if dtype == ScalarType.BOOL:
            return "true" if bool(value) else "false"
        if dtype == ScalarType.U64:
            return CEmitter._format_uint(int(value), 64, "UINT64_MAX")
        if dtype == ScalarType.U32:
            return CEmitter._format_uint(int(value), 32, "UINT32_MAX")
        if dtype == ScalarType.U16:
            return CEmitter._format_uint(int(value), 16, "UINT16_MAX")
        if dtype == ScalarType.U8:
            return CEmitter._format_uint(int(value), 8, "UINT8_MAX")
        if dtype == ScalarType.U4:
            return CEmitter._format_uint(int(value), 4, "15")
        if dtype == ScalarType.U2:
            return CEmitter._format_uint(int(value), 2, "3")
        if dtype == ScalarType.I64:
            return CEmitter._format_int64(int(value))
        if dtype == ScalarType.I32:
            return CEmitter._format_int(int(value), 32, "INT32_MIN")
        if dtype == ScalarType.I16:
            return CEmitter._format_int(int(value), 16, "INT16_MIN")
        if dtype == ScalarType.I8:
            return CEmitter._format_int(int(value), 8, "INT8_MIN")
        if dtype == ScalarType.I4:
            return CEmitter._format_int(int(value), 4, "-8")
        if dtype == ScalarType.I2:
            return CEmitter._format_int(int(value), 2, "-2")
        raise CodegenError(f"Unsupported dtype {dtype.onnx_name}")

    def _format_value(self, value: float | int | bool, dtype: ScalarType) -> str:
        if dtype == ScalarType.F16:
            return self._format_float16(float(value))
        if dtype == ScalarType.BF16:
            return self._format_bfloat16(float(value))
        if dtype.is_typedef_float:
            return self._format_float8(float(value), dtype)
        if dtype == ScalarType.F32:
            return self._format_float(float(value))
        if dtype == ScalarType.F64:
            return self._format_double(float(value))
        if dtype == ScalarType.BOOL:
            return "true" if bool(value) else "false"
        if dtype == ScalarType.U64:
            return self._format_uint(int(value), 64, "UINT64_MAX")
        if dtype == ScalarType.U32:
            return self._format_uint(int(value), 32, "UINT32_MAX")
        if dtype == ScalarType.U16:
            return self._format_uint(int(value), 16, "UINT16_MAX")
        if dtype == ScalarType.U8:
            return self._format_uint(int(value), 8, "UINT8_MAX")
        if dtype == ScalarType.U4:
            return self._format_uint(int(value), 4, "15")
        if dtype == ScalarType.U2:
            return self._format_uint(int(value), 2, "3")
        if dtype == ScalarType.I64:
            return self._format_int64(int(value))
        if dtype == ScalarType.I32:
            return self._format_int(int(value), 32, "INT32_MIN")
        if dtype == ScalarType.I16:
            return self._format_int(int(value), 16, "INT16_MIN")
        if dtype == ScalarType.I8:
            return self._format_int(int(value), 8, "INT8_MIN")
        if dtype == ScalarType.I4:
            return self._format_int(int(value), 4, "-8")
        if dtype == ScalarType.I2:
            return self._format_int(int(value), 2, "-2")
        if dtype == ScalarType.STRING:
            if isinstance(value, bytes):
                return self._format_c_string_literal(value.decode("utf-8"))
            return self._format_c_string_literal(str(value))
        raise CodegenError(f"Unsupported dtype {dtype.onnx_name}")

    def _format_weight_value(
        self, value: float | int | bool | bytes | str, dtype: ScalarType
    ) -> str:
        if dtype == ScalarType.F16:
            formatted = self._format_float32_hex(float(value))
            if formatted == "NAN" or formatted.endswith("INFINITY"):
                return f"(_Float16){formatted}"
            return f"(_Float16){formatted}f"
        if dtype == ScalarType.BF16:
            formatted = self._format_float32_hex(float(value))
            if formatted == "NAN" or formatted.endswith("INFINITY"):
                return f"(__bf16){formatted}"
            return f"(__bf16){formatted}f"
        if dtype.is_typedef_float:
            return self._format_float8(float(value), dtype)
        if dtype == ScalarType.F32:
            formatted = self._format_float32_hex(float(value))
            if formatted == "NAN" or formatted.endswith("INFINITY"):
                return formatted
            return f"{formatted}f"
        if dtype == ScalarType.F64:
            return self._format_float64_hex(float(value))
        if dtype == ScalarType.BOOL:
            return "true" if bool(value) else "false"
        if dtype == ScalarType.U64:
            return self._format_uint(int(value), 64, "UINT64_MAX")
        if dtype == ScalarType.U32:
            return self._format_uint(int(value), 32, "UINT32_MAX")
        if dtype == ScalarType.U16:
            return self._format_uint(int(value), 16, "UINT16_MAX")
        if dtype == ScalarType.U8:
            return self._format_uint(int(value), 8, "UINT8_MAX")
        if dtype == ScalarType.U4:
            return self._format_uint(int(value), 4, "15")
        if dtype == ScalarType.U2:
            return self._format_uint(int(value), 2, "3")
        if dtype == ScalarType.I64:
            return self._format_int64(int(value))
        if dtype == ScalarType.I32:
            return self._format_int(int(value), 32, "INT32_MIN")
        if dtype == ScalarType.I16:
            return self._format_int(int(value), 16, "INT16_MIN")
        if dtype == ScalarType.I8:
            return self._format_int(int(value), 8, "INT8_MIN")
        if dtype == ScalarType.I4:
            return self._format_int(int(value), 4, "-8")
        if dtype == ScalarType.I2:
            return self._format_int(int(value), 2, "-2")
        if dtype == ScalarType.STRING:
            if isinstance(value, bytes):
                decoded = value.decode("utf-8")
            else:
                decoded = str(value)
            return self._format_c_string_literal(decoded)
        raise CodegenError(f"Unsupported dtype {dtype.onnx_name}")

    @staticmethod
    def _emit_initializer_lines(
        values: Sequence[str],
        shape: tuple[int, ...],
        indent: str = "    ",
        per_line: int = 8,
    ) -> list[str]:
        if len(shape) == 1:
            lines: list[str] = []
            for index in range(0, len(values), per_line):
                chunk = ", ".join(values[index : index + per_line])
                lines.append(f"{indent}{chunk},")
            if lines:
                lines[-1] = lines[-1].rstrip(",")
            return lines
        sub_shape = shape[1:]
        sub_size = prod(sub_shape)
        lines = []
        for index in range(shape[0]):
            start = index * sub_size
            end = start + sub_size
            lines.append(f"{indent}{{")
            lines.extend(
                CEmitter._emit_initializer_lines(
                    values[start:end],
                    sub_shape,
                    indent + "    ",
                    per_line,
                )
            )
            lines.append(f"{indent}}},")
        if lines:
            lines[-1] = lines[-1].rstrip(",")
        return lines

    @staticmethod
    def _emit_initializer_lines_truncated(
        values: Sequence[str],
        shape: tuple[int, ...],
        truncate_after: int,
        indent: str = "    ",
        per_line: int = 8,
        start_index: int = 0,
        emitted: int = 0,
    ) -> tuple[list[str], int, int, bool]:
        if len(shape) == 1:
            items: list[str] = []
            truncated = False
            index = start_index
            for _ in range(shape[0]):
                if emitted >= truncate_after:
                    items.append("...")
                    truncated = True
                    break
                items.append(values[index])
                index += 1
                emitted += 1
            lines: list[str] = []
            for item_index in range(0, len(items), per_line):
                chunk = ", ".join(items[item_index : item_index + per_line])
                lines.append(f"{indent}{chunk},")
            if lines:
                lines[-1] = lines[-1].rstrip(",")
            return lines, index, emitted, truncated
        sub_shape = shape[1:]
        lines: list[str] = []
        index = start_index
        truncated = False
        for _ in range(shape[0]):
            lines.append(f"{indent}{{")
            sub_lines, index, emitted, sub_truncated = (
                CEmitter._emit_initializer_lines_truncated(
                    values,
                    sub_shape,
                    truncate_after,
                    indent + "    ",
                    per_line,
                    index,
                    emitted,
                )
            )
            lines.extend(sub_lines)
            lines.append(f"{indent}}},")
            if sub_truncated:
                truncated = True
                break
        if lines:
            lines[-1] = lines[-1].rstrip(",")
        return lines, index, emitted, truncated

    @staticmethod
    def _print_format(dtype: ScalarType) -> str:
        if dtype in {ScalarType.F16, ScalarType.BF16}:
            return '\\"%a\\"'
        if dtype == ScalarType.F32:
            return '\\"%a\\"'
        if dtype == ScalarType.F64:
            return '\\"%a\\"'
        if dtype.is_typedef_float:
            return "%hhu"
        if dtype == ScalarType.BOOL:
            return "%d"
        if dtype == ScalarType.U64:
            return "%llu"
        if dtype == ScalarType.U32:
            return "%u"
        if dtype == ScalarType.U16:
            return "%hu"
        if dtype == ScalarType.U8:
            return "%hhu"
        if dtype in {ScalarType.U4, ScalarType.U2}:
            return "%u"
        if dtype == ScalarType.I64:
            return "%lld"
        if dtype == ScalarType.I32:
            return "%d"
        if dtype == ScalarType.I16:
            return "%hd"
        if dtype == ScalarType.I8:
            return "%hhd"
        if dtype in {ScalarType.I4, ScalarType.I2}:
            return "%d"
        if dtype == ScalarType.STRING:
            return '"%s"'
        raise CodegenError(f"Unsupported dtype {dtype.onnx_name}")

    @staticmethod
    def _print_cast(dtype: ScalarType) -> str:
        if dtype.is_typedef_float:
            return "(unsigned int)"
        if dtype.is_float:
            return "(double)"
        if dtype == ScalarType.BOOL:
            return "(int)"
        if dtype == ScalarType.U64:
            return "(unsigned long long)"
        if dtype in {
            ScalarType.U32,
            ScalarType.U16,
            ScalarType.U8,
            ScalarType.U4,
            ScalarType.U2,
        }:
            return "(unsigned int)"
        if dtype == ScalarType.I64:
            return "(long long)"
        if dtype in {
            ScalarType.I32,
            ScalarType.I16,
            ScalarType.I8,
            ScalarType.I4,
            ScalarType.I2,
        }:
            return "(int)"
        if dtype == ScalarType.STRING:
            return ""
        raise CodegenError(f"Unsupported dtype {dtype.onnx_name}")

    def _testbench_print_format(self, dtype: ScalarType) -> str:
        if dtype.is_typedef_float:
            return '\\"%a\\"'
        return self._print_format(dtype)

    def _testbench_print_cast(
        self, dtype: ScalarType, scalar_registry: ScalarFunctionRegistry
    ) -> str:
        if dtype.is_typedef_float:
            fn_name = scalar_registry.request(
                ScalarFunctionKey(
                    function=ScalarFunction.CONVERT_FROM_BOOL,
                    return_type=dtype,
                )
            )
            return f"(double){fn_name}("
        return self._print_cast(dtype)

    @staticmethod
    def _testbench_print_suffix(dtype: ScalarType) -> str:
        if dtype.is_typedef_float:
            return ")"
        return ""


def _format_multiline_value(value: str | None) -> list[str]:
    if not value:
        return ["  n/a"]
    lines = value.splitlines() or [""]
    return [f"  {line}" if line else "  " for line in lines]


def _derived_dim_read_local(input_name: str, axis: int) -> str:
    # A derived dim (e.g. `(n + 1)`) may depend on a parameter that a later
    # input provides, so the testbench reads such an input with the extent
    # stored in its own file header.
    return f"{input_name}__rt{axis}"
