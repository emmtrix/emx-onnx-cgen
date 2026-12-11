from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from itertools import chain
import os
from pathlib import Path
import time
from typing import Callable, Mapping, Sequence, TypeVar

import numpy as np
import onnx

from shared.scalar_types import ScalarType

from .codegen.c_emitter import (
    DEFAULT_LARGE_TEMP_STORAGE,
    DEFAULT_INLINE_NODE_FUNCTIONS,
    DEFAULT_SHARE_NODE_FUNCTIONS,
    DEFAULT_STATE_STORAGE,
    DEFAULT_WEIGHT_STORAGE,
    CEmitter,
    ConstTensor,
    LoweredModel,
    ModelHeader,
    NodeInfo,
)
from .codegen.image_decoder_libs import DEFAULT_IMAGE_DECODER_LIBS
from .errors import (
    CompilerError,
    ShapeInferenceError,
    UnsupportedOpError,
    unsupported_op_message,
)
from .invariants import (
    check_graph_integrity,
    check_inferred_shapes,
    check_inferred_types,
    check_lowered_ops,
)
from .ir.context import GraphContext
from .ir.model import (
    Graph,
    Node,
    SequenceType,
    TensorType,
    Value,
    ValueType,
)
from .ir.op_base import OpBase
from .ir.op_context import OpContext
from .ir.state import StatePair, index_input_bounds
from .lowering import load_lowering_registry
from .lowering.common import ensure_supported_dtype, shape_product
from .dim_params import expression_symbols, parse_dim_param
from .lowering.registry import get_lowering_registry, lowering_key
from .explicit_padding import (
    DEFAULT_EXPLICIT_PADDING,
    EXPLICIT_PADDING_MODES,
    make_padding_explicit,
)
from .binding_manifest import BindingManifest
from .node_paths import strip_node_paths
from .onnx_import import import_onnx, prepare_onnx_model
from .sequence_shape_hints import (
    SequenceElementShapeHint,
)
from .shape_inference_report import build_shape_inference_report
from .testbench import StateTestbenchData
from .in_place import plan_in_place
from .view_folding import (
    DEFAULT_TENSOR_VIEWS,
    TENSOR_VIEWS_CHOICES,
    fold_views,
    place_concat_parts,
)
from .state_aliasing import (
    apply_state_aliasing,
    growing_state_ends,
    growing_state_view_sources,
    resolve_state_pairs,
)

# Keep this env var near the lowering loop so future shape-debug work can find it fast.
_DEBUG_LOWERING_FAILURES_ENV = "EMX_DEBUG_LOWERING_FAILURES"


def _value_requires_explicit_shape_concretization(
    value: Value,
    *,
    allow_top_level_tensor_dims: bool,
    check_sequence_dims: bool,
    allowed_tensor_dim_params: set[str] | None = None,
) -> str | None:
    value_type = value.type
    if isinstance(value_type, SequenceType):
        if check_sequence_dims and any(
            dim_param is not None for dim_param in value_type.elem.dim_params
        ):
            return (
                f"sequence '{value.name}' has dynamic element dimensions "
                f"{value_type.elem.dim_params}"
            )
        return None
    if allow_top_level_tensor_dims:
        return None
    unresolved_dim_params = tuple(
        dim_param
        for dim_param in value_type.dim_params
        if dim_param is not None
        and (
            allowed_tensor_dim_params is None
            or dim_param not in allowed_tensor_dim_params
        )
    )
    if unresolved_dim_params:
        return f"tensor '{value.name}' has dynamic dimensions {value_type.dim_params}"
    return None


def _drop_bounded_output_dims(
    variable_dim_outputs: dict[int, dict[int, str]], lowered: LoweredModel
) -> dict[int, dict[int, str]]:
    """Drop output dim params that an op with runtime output dims resolved.

    Such ops (e.g. Unique) size their outputs to a static upper bound and
    report the data-dependent extent through ``<output>__dim_<axis>``; the
    declared dim param must not become a caller-supplied VLA extent.
    """
    bounded_outputs = {
        name
        for op in lowered.ops
        if op.runtime_output_dims()
        for name in op.output_names
    }
    result: dict[int, dict[int, str]] = {}
    for index, dims in variable_dim_outputs.items():
        name = lowered.output_names[index]
        shape = lowered.output_shapes[index]
        if name in bounded_outputs:
            dims = {axis: param for axis, param in dims.items() if shape[axis] < 0}
        if dims:
            result[index] = dims
    return result


@dataclass(frozen=True)
class CompiledWithBinding:
    source: str
    # The data file of --emit-data-file, else None.
    data_source: str | None
    weight_data: bytes | None
    binding: BindingManifest


@dataclass(frozen=True)
class CompilerOptions:
    template_dir: Path | None = None
    model_name: str = "model"
    emit_testbench: bool = False
    command_line: str | None = None
    model_checksum: str | None = None
    restrict_arrays: bool = True
    # Which nodes call one shared node function (--share-node-functions).
    share_node_functions: str = DEFAULT_SHARE_NODE_FUNCTIONS
    # Whether node functions are inlined (--inline-node-functions).
    inline_node_functions: str = DEFAULT_INLINE_NODE_FUNCTIONS
    # Whether ops that only move data fold into the kernels that read their
    # output (--tensor-views, docs/tensor-views.md).
    tensor_views: str = DEFAULT_TENSOR_VIEWS
    fp32_accumulation_strategy: str = "simple"
    fp16_accumulation_strategy: str = "fp32"
    testbench_inputs: (
        Mapping[str, tuple[float | int | bool, ...] | np.ndarray] | None
    ) = None
    testbench_outputs: Mapping[str, np.ndarray | list[np.ndarray]] | None = None
    testbench_optional_inputs: Mapping[str, bool] | None = None
    testbench_output_format: str = "json"
    truncate_weights_after: int | None = None
    large_temp_threshold_bytes: int = 1024
    large_temp_storage: str = DEFAULT_LARGE_TEMP_STORAGE
    state_storage: str = DEFAULT_STATE_STORAGE
    weight_storage: str = DEFAULT_WEIGHT_STORAGE
    large_weight_threshold: int = 100 * 1024
    replicate_ort_bugs: bool = False
    sequence_element_shapes: Mapping[str, SequenceElementShapeHint] | None = None
    # Upper bounds of dynamic dim_params (``--input-dim NAME<=N``); symbolic
    # shape inference relies on them, the model function rejects larger values.
    dim_param_upper_bounds: Mapping[str, int] | None = None
    # Smallest values of dynamic dim_params (``--input-dim NAME>=N``); shape
    # inference may rely on them, the model function rejects smaller values.
    dim_param_lower_bounds: Mapping[str, int] | None = None
    image_decoder_libs: tuple[str, ...] = DEFAULT_IMAGE_DECODER_LIBS
    # File name of the API header (``--header-out``) that the C file
    # includes, so that a prototype that does not match its definition is a
    # compile error; None: no include.
    api_header: str | None = None
    # Move the padding of Conv nodes into Pad nodes (see explicit_padding):
    # off, internal (not for graph inputs) or all
    explicit_padding: str | bool = DEFAULT_EXPLICIT_PADDING
    # Graph input/output pairs that share one persistent state buffer.
    # ``None`` takes them from the model metadata key
    # ``emx_onnx_cgen.state_pairs``; ``()`` disables state aliasing.
    state_pairs: tuple[StatePair, ...] | None = None
    # Multi-step testbench of a model with state pairs (replaces
    # testbench_inputs for such models); default: one call, random inputs.
    state_testbench: StateTestbenchData | None = None
    # Developer-only switch: attach the failing lowering node with typed I/O context.
    debug_lowering_failures: bool = False
    timings: dict[str, float] | None = None


_T = TypeVar("_T")


def _onnx_elem_type(dtype: np.dtype) -> int:
    for elem_type, info in onnx._mapping.TENSOR_TYPE_MAP.items():
        if info.np_dtype == dtype:
            return elem_type
    raise UnsupportedOpError(f"Unsupported dtype {dtype} for ONNX output")


def _optional_flag_name(name: str) -> str:
    return f"{name}_present"


class Compiler:
    def __init__(self, options: CompilerOptions | None = None) -> None:
        if options is None:
            options = CompilerOptions()
        self._options = options
        env_debug_lowering = os.environ.get(_DEBUG_LOWERING_FAILURES_ENV)
        self._debug_lowering_failures = options.debug_lowering_failures or (
            env_debug_lowering is not None
            and env_debug_lowering.strip().lower()
            not in {"", "0", "false", "no", "off"}
        )
        self._emitter = CEmitter(
            options.template_dir,
            restrict_arrays=options.restrict_arrays,
            share_node_functions=options.share_node_functions,
            inline_node_functions=options.inline_node_functions,
            fp32_accumulation_strategy=options.fp32_accumulation_strategy,
            fp16_accumulation_strategy=options.fp16_accumulation_strategy,
            truncate_weights_after=options.truncate_weights_after,
            large_temp_threshold_bytes=options.large_temp_threshold_bytes,
            large_temp_storage=options.large_temp_storage,
            state_storage=options.state_storage,
            weight_storage=options.weight_storage,
            large_weight_threshold=options.large_weight_threshold,
            replicate_ort_bugs=options.replicate_ort_bugs,
            sequence_element_shapes=options.sequence_element_shapes,
            image_decoder_libs=options.image_decoder_libs,
            dim_param_upper_bounds=options.dim_param_upper_bounds,
            dim_param_lower_bounds=options.dim_param_lower_bounds,
            api_header=options.api_header,
        )
        load_lowering_registry()

    @dataclass(frozen=True)
    class _CompileContext:
        lowered: LoweredModel
        variable_dim_inputs: dict[int, dict[int, str]]
        variable_dim_outputs: dict[int, dict[int, str]]

    def _try_lower_without_shape_concretization(
        self,
        model: onnx.ModelProto,
        graph: Graph,
    ) -> LoweredModel | None:
        try:
            return self._lower_model(model, graph)
        except (ShapeInferenceError, UnsupportedOpError):
            return None

    def _time_step(self, label: str, func: Callable[[], _T]) -> _T:
        timings = self._options.timings
        if timings is None:
            return func()
        started = time.perf_counter()
        result = func()
        timings[label] = time.perf_counter() - started
        return result

    def _build_compile_context(self, model: onnx.ModelProto) -> _CompileContext:
        prepared_model = self._time_step(
            "prepare_onnx_model",
            lambda: prepare_onnx_model(
                model,
                dim_param_upper_bounds=self._options.dim_param_upper_bounds,
                dim_param_lower_bounds=self._options.dim_param_lower_bounds,
            ),
        )
        explicit_padding = self._options.explicit_padding
        if isinstance(explicit_padding, bool):
            # The option was a flag before it got the internal mode.
            explicit_padding = "all" if explicit_padding else "off"
        if explicit_padding not in EXPLICIT_PADDING_MODES:
            raise ValueError(
                f"Unknown explicit padding mode {explicit_padding!r}; expected one of "
                f"{', '.join(EXPLICIT_PADDING_MODES)}"
            )
        if explicit_padding != "off":
            prepared_model = self._time_step(
                "make_padding_explicit",
                lambda: make_padding_explicit(
                    prepared_model, internal_only=explicit_padding == "internal"
                )[0],
            )
        graph = self._time_step(
            "import_onnx",
            lambda: import_onnx(prepared_model, _prepared=True),
        )
        # The graph keeps the paths as node origins; without them, the prepared
        # model hashes as before (the header checksum when none is given).
        strip_node_paths(prepared_model)
        self._validate_sequence_element_shape_hints(graph)
        missing_shape_reason = self._shape_concretization_requirement_reason(
            graph, prepared_model
        )
        if missing_shape_reason is not None:
            lowered = self._time_step(
                "lower_model_without_dynamic_shape_support",
                lambda: self._try_lower_without_shape_concretization(
                    prepared_model, graph
                ),
            )
            if lowered is not None:
                ragged_input_reason = self._ragged_sequence_input_requirement_reason(
                    graph, prepared_model
                )
                if ragged_input_reason is not None:
                    raise UnsupportedOpError(
                        "Code generation requires explicit ragged-sequence bounds. "
                        f"Reason: {ragged_input_reason}"
                    )
                variable_dim_inputs, variable_dim_outputs = self._time_step(
                    "collect_variable_dims", lambda: self._collect_variable_dims(graph)
                )
                return Compiler._CompileContext(
                    lowered=lowered,
                    variable_dim_inputs=variable_dim_inputs,
                    variable_dim_outputs=_drop_bounded_output_dims(
                        variable_dim_outputs, lowered
                    ),
                )
            raise UnsupportedOpError(
                "Code generation requires static shapes. "
                f"Reason: {missing_shape_reason}. "
                "Hint: pin dynamic input dimensions with --input-dim "
                "(e.g. --input-dim batch=1) or export the model with static shapes."
            )
        variable_dim_inputs, variable_dim_outputs = self._time_step(
            "collect_variable_dims", lambda: self._collect_variable_dims(graph)
        )
        lowered = self._time_step(
            "lower_model", lambda: self._lower_model(prepared_model, graph)
        )
        return Compiler._CompileContext(
            lowered=lowered,
            variable_dim_inputs=variable_dim_inputs,
            variable_dim_outputs=_drop_bounded_output_dims(
                variable_dim_outputs, lowered
            ),
        )

    def _ragged_sequence_input_requirement_reason(
        self,
        graph: Graph,
        model: onnx.ModelProto,
    ) -> str | None:
        sequence_hints = self._options.sequence_element_shapes or {}
        for value in graph.inputs:
            if not isinstance(value.type, SequenceType):
                continue
            if value.name in sequence_hints:
                continue
            if not self._model_sequence_input_requires_shape_hint(model, value.name):
                continue
            return (
                f"sequence '{value.name}' has unknown or dynamic element dimensions. "
                f"Hint: pass --sequence-element-shape {value.name}=[...]"
            )
        return None

    def compile(self, model: onnx.ModelProto) -> str:
        ctx = self._build_compile_context(model)
        return self._time_step(
            "emit_model",
            lambda: self._emitter.emit_model(
                ctx.lowered,
                emit_testbench=self._options.emit_testbench,
                testbench_optional_inputs=self._options.testbench_optional_inputs,
                testbench_output_format=self._options.testbench_output_format,
                testbench_inputs=self._options.testbench_inputs,
                state_testbench=self._options.state_testbench,
                testbench_outputs=self._options.testbench_outputs,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )

    def shape_inference_report(self, model: onnx.ModelProto) -> dict[str, object]:
        """Return the shape inference report for ``model``.

        ``model`` must be the original model so the report only contains
        tensor names and declared shapes from the model file.
        """
        ctx = self._build_compile_context(model)
        return build_shape_inference_report(model, ctx.lowered.op_context)

    def compile_testbench(self, model: onnx.ModelProto) -> str:
        ctx = self._build_compile_context(model)
        return self._time_step(
            "emit_testbench",
            lambda: self._emitter.emit_testbench(
                ctx.lowered,
                testbench_inputs=self._options.testbench_inputs,
                state_testbench=self._options.state_testbench,
                testbench_outputs=self._options.testbench_outputs,
                testbench_optional_inputs=self._options.testbench_optional_inputs,
                testbench_output_format=self._options.testbench_output_format,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )

    def index_input_bounds(self, model: onnx.ModelProto) -> dict[str, int]:
        """Exclusive upper bounds of graph inputs the model uses as indices."""
        lowered = self.lower(model).lowered
        return index_input_bounds(lowered.ops, lowered.op_context, lowered.input_names)

    def compile_testbench_declarations(self, model: onnx.ModelProto) -> str:
        ctx = self._build_compile_context(model)
        return self._time_step(
            "emit_testbench_decls",
            lambda: self._emitter.emit_testbench_declarations(
                ctx.lowered,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )

    def compile_with_data_file(self, model: onnx.ModelProto) -> tuple[str, str]:
        ctx = self._build_compile_context(model)
        return self._time_step(
            "emit_model_with_data_file",
            lambda: self._emitter.emit_model_with_data_file(
                ctx.lowered,
                emit_testbench=self._options.emit_testbench,
                testbench_optional_inputs=self._options.testbench_optional_inputs,
                testbench_output_format=self._options.testbench_output_format,
                testbench_inputs=self._options.testbench_inputs,
                state_testbench=self._options.state_testbench,
                testbench_outputs=self._options.testbench_outputs,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )

    def lower(self, model: onnx.ModelProto) -> _CompileContext:
        """Import and lower ``model`` without emitting code.

        The result can be passed as ``context`` to :meth:`compile_with_weight_data`
        of a compiler whose options differ only in emission settings
        (testbench, output format, thresholds), so the model is lowered once.
        """
        return self._build_compile_context(model)

    def compile_with_weight_data(
        self, model: onnx.ModelProto, *, context: _CompileContext | None = None
    ) -> tuple[str, bytes | None]:
        ctx = context if context is not None else self._build_compile_context(model)
        generated = self._time_step(
            "emit_model",
            lambda: self._emitter.emit_model(
                ctx.lowered,
                emit_testbench=self._options.emit_testbench,
                testbench_optional_inputs=self._options.testbench_optional_inputs,
                testbench_output_format=self._options.testbench_output_format,
                testbench_inputs=self._options.testbench_inputs,
                state_testbench=self._options.state_testbench,
                testbench_outputs=self._options.testbench_outputs,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )
        weight_data = self._time_step(
            "collect_weight_data",
            lambda: self._emitter.collect_weight_data(ctx.lowered.constants),
        )
        return generated, weight_data

    def compile_with_weight_data_and_binding(
        self, model: onnx.ModelProto, *, context: _CompileContext | None = None
    ) -> tuple[str, bytes | None, BindingManifest]:
        """Like ``compile_with_weight_data``, plus the binding manifest of the
        emitted functions (for the unit specification, ``--spec-out``)."""
        compiled = self.compile_with_binding(model, context=context)
        return compiled.source, compiled.weight_data, compiled.binding

    def compile_with_binding(
        self,
        model: onnx.ModelProto,
        *,
        data_file: bool = False,
        context: _CompileContext | None = None,
    ) -> CompiledWithBinding:
        """The C file, its data file (``data_file``, ``--emit-data-file``), the
        weight file and the binding manifest of the emitted functions."""
        ctx = context if context is not None else self._build_compile_context(model)
        generated, data_source, binding = self._time_step(
            "emit_model",
            lambda: self._emitter.emit_model_with_binding(
                ctx.lowered,
                data_file=data_file,
                emit_testbench=self._options.emit_testbench,
                testbench_optional_inputs=self._options.testbench_optional_inputs,
                testbench_output_format=self._options.testbench_output_format,
                testbench_inputs=self._options.testbench_inputs,
                state_testbench=self._options.state_testbench,
                testbench_outputs=self._options.testbench_outputs,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )
        weight_data = self._time_step(
            "collect_weight_data",
            lambda: self._emitter.collect_weight_data(ctx.lowered.constants),
        )
        return CompiledWithBinding(generated, data_source, weight_data, binding)

    def compile_with_data_file_and_weight_data(
        self, model: onnx.ModelProto
    ) -> tuple[str, str, bytes | None]:
        ctx = self._build_compile_context(model)
        generated, data_source = self._time_step(
            "emit_model_with_data_file",
            lambda: self._emitter.emit_model_with_data_file(
                ctx.lowered,
                emit_testbench=self._options.emit_testbench,
                testbench_optional_inputs=self._options.testbench_optional_inputs,
                testbench_output_format=self._options.testbench_output_format,
                testbench_inputs=self._options.testbench_inputs,
                state_testbench=self._options.state_testbench,
                testbench_outputs=self._options.testbench_outputs,
                variable_dim_inputs=ctx.variable_dim_inputs,
                variable_dim_outputs=ctx.variable_dim_outputs,
            ),
        )
        weight_data = self._time_step(
            "collect_weight_data",
            lambda: self._emitter.collect_weight_data(ctx.lowered.constants),
        )
        return generated, data_source, weight_data

    def _validate_sequence_element_shape_hints(self, graph: Graph) -> None:
        hints = self._options.sequence_element_shapes or {}
        if not hints:
            return
        input_values = {value.name: value for value in graph.inputs}
        for input_name, hint in hints.items():
            value = input_values.get(input_name)
            if value is None:
                raise UnsupportedOpError(
                    "Unknown sequence input in --sequence-element-shape: "
                    f"{input_name!r}."
                )
            if not isinstance(value.type, SequenceType):
                raise UnsupportedOpError(
                    f"--sequence-element-shape {input_name}={hint.format()} requires "
                    "a sequence input."
                )
            model_rank = len(value.type.elem.shape)
            if model_rank and model_rank != hint.rank:
                raise UnsupportedOpError(
                    f"Sequence input {input_name!r} has rank {model_rank} in the "
                    f"model, but --sequence-element-shape specifies rank {hint.rank}."
                )
            for axis, model_dim in enumerate(value.type.elem.shape):
                if axis >= hint.rank:
                    break
                if model_dim >= 0 and hint.dims[axis].max_size != int(model_dim):
                    raise UnsupportedOpError(
                        f"Sequence input {input_name!r} axis {axis} is fixed to "
                        f"{model_dim} in the model, but "
                        f"--sequence-element-shape specifies {hint.format()}."
                    )

    @staticmethod
    def _model_sequence_input_requires_shape_hint(
        model: onnx.ModelProto, input_name: str
    ) -> bool:
        initializer_names = {
            initializer.name for initializer in model.graph.initializer
        }
        for value_info in model.graph.input:
            if value_info.name in initializer_names or value_info.name != input_name:
                continue
            if value_info.type.WhichOneof("value") != "sequence_type":
                return False
            elem_type = value_info.type.sequence_type.elem_type
            if elem_type.WhichOneof("value") != "tensor_type":
                return False
            tensor_type = elem_type.tensor_type
            if not tensor_type.HasField("shape"):
                return True
            return any(
                dim.HasField("dim_param") or not dim.HasField("dim_value")
                for dim in tensor_type.shape.dim
            )
        return False

    def _shape_concretization_requirement_reason(
        self, graph: Graph, model: onnx.ModelProto
    ) -> str | None:
        sequence_hints = self._options.sequence_element_shapes or {}
        allowed_internal_dim_params = Compiler._allowed_internal_dim_params(graph)

        for value in graph.inputs:
            if isinstance(value.type, SequenceType):
                hint = sequence_hints.get(value.name)
                requires_hint = self._model_sequence_input_requires_shape_hint(
                    model, value.name
                )
                if requires_hint and hint is None:
                    return (
                        f"sequence '{value.name}' has unknown or dynamic element "
                        "dimensions. Hint: pass "
                        f"--sequence-element-shape {value.name}=[...]"
                    )
                continue
            reason = _value_requires_explicit_shape_concretization(
                value,
                allow_top_level_tensor_dims=True,
                check_sequence_dims=False,
                allowed_tensor_dim_params=None,
            )
            if reason is not None:
                return reason

        concretization_checks: list[tuple[tuple[Value, ...], bool, set[str] | None]] = [
            (graph.values, False, allowed_internal_dim_params),
            (graph.outputs, True, None),
        ]
        for values, allow_top_level, allowed_params in concretization_checks:
            for value in values:
                reason = _value_requires_explicit_shape_concretization(
                    value,
                    allow_top_level_tensor_dims=allow_top_level,
                    check_sequence_dims=False,
                    allowed_tensor_dim_params=allowed_params,
                )
                if reason is not None:
                    return reason
        return None

    @staticmethod
    def _allowed_internal_dim_params(graph: Graph) -> set[str]:
        dim_params: set[str] = set()
        for value in chain(graph.inputs, graph.outputs):
            if isinstance(value.type, TensorType):
                dim_params.update(
                    dim_param for dim_param in value.type.dim_params if dim_param
                )
            elif isinstance(value.type, SequenceType):
                dim_params.update(
                    dim_param for dim_param in value.type.elem.dim_params if dim_param
                )
        # Internal values may also carry a polynomial of the interface's
        # dimension names (symbolic_shapes names e.g. 16*sequence_length).
        identifiers = {
            symbol.name
            for dim_param in dim_params
            if (expression := parse_dim_param(dim_param)) is not None
            for symbol in expression_symbols(expression)
        }
        for value in graph.values:
            if not isinstance(value.type, TensorType):
                continue
            for dim_param in value.type.dim_params:
                if not dim_param or dim_param in dim_params:
                    continue
                expression = parse_dim_param(dim_param)
                if (
                    expression is not None
                    and {symbol.name for symbol in expression_symbols(expression)}
                    <= identifiers
                ):
                    dim_params.add(dim_param)
        return dim_params

    @staticmethod
    def _collect_variable_dims(
        graph: Graph,
    ) -> tuple[dict[int, dict[int, str]], dict[int, dict[int, str]]]:
        def tensor_type(value: Value) -> TensorType | None:
            if isinstance(value.type, TensorType):
                return value.type
            if isinstance(value.type, SequenceType):
                return value.type.elem
            return None

        def collect(values: tuple[Value, ...]) -> dict[int, dict[int, str]]:
            dim_map: dict[int, dict[int, str]] = {}
            for index, value in enumerate(values):
                value_tensor_type = tensor_type(value)
                if value_tensor_type is None:
                    continue
                dims = {
                    dim_index: dim_param
                    for dim_index, dim_param in enumerate(value_tensor_type.dim_params)
                    if dim_param
                }
                if dims:
                    dim_map[index] = dims
            return dim_map

        return collect(graph.inputs), collect(graph.outputs)

    def _lower_model(self, model: onnx.ModelProto, graph: Graph) -> LoweredModel:
        graph = self._materialize_initializer_outputs(graph)
        ctx = GraphContext(graph)
        constants = _lowered_constants(ctx)
        self._validate_graph(graph)
        (
            input_names,
            input_optional_names,
            input_shapes,
            input_dtypes,
            input_types,
            output_names,
            output_optional_names,
            output_shapes,
            output_dtypes,
            output_types,
        ) = self._collect_io_specs(graph)
        ops, node_infos = self._lower_nodes(ctx)
        self._check_lowered_ops(ops, node_infos, ctx)
        op_ctx = OpContext(ctx)
        self._run_op_phase(
            "validate",
            ops,
            node_infos,
            ctx,
            lambda op: op.validate(op_ctx),
        )
        self._run_op_phase(
            "infer_types",
            ops,
            node_infos,
            ctx,
            lambda op: op.infer_types(op_ctx),
        )
        self._check_inferred_types(ops, node_infos, op_ctx)
        self._run_op_phase(
            "infer_shapes",
            ops,
            node_infos,
            ctx,
            lambda op: op.infer_shapes(op_ctx),
        )
        self._check_inferred_shapes(ops, node_infos, op_ctx)
        ops, node_infos = self._prune_dead_ops(ops, node_infos, output_names)
        state_pairs = resolve_state_pairs(self._options.state_pairs, model)
        if self._options.tensor_views not in TENSOR_VIEWS_CHOICES:
            raise ValueError(
                f"Unknown tensor views mode {self._options.tensor_views!r}; "
                f"expected one of {', '.join(TENSOR_VIEWS_CHOICES)}"
            )
        kept_names = frozenset(
            [
                *(name for name in output_names if name),
                *(pair.input_name for pair in state_pairs),
            ]
        )
        in_place: tuple[tuple[str, str], ...] = ()
        if self._options.tensor_views != "off":
            ops, node_infos = fold_views(
                ops,
                node_infos,
                op_ctx,
                kept_names=kept_names,
                view_sources=growing_state_view_sources(state_pairs, ops, op_ctx),
            )
        if self._options.tensor_views == "multi-write":
            ops, node_infos = place_concat_parts(
                ops,
                node_infos,
                op_ctx,
                kept_names=kept_names,
                growing_states=growing_state_ends(state_pairs, op_ctx),
            )
            in_place = plan_in_place(ops, node_infos, op_ctx, kept_names=kept_names)
        constants = _live_constants(constants, ops, (*input_names, *output_names))
        refreshed_output_types: list[ValueType] = []
        refreshed_output_shapes: list[tuple[int, ...]] = []
        refreshed_output_dtypes: list[ScalarType] = []
        for value, original_type, original_shape, original_dtype in zip(
            graph.outputs,
            output_types,
            output_shapes,
            output_dtypes,
        ):
            if isinstance(original_type, TensorType):
                inferred_shape = op_ctx.shape(value.name)
                inferred_dtype = op_ctx.dtype(value.name)
                refreshed_output_types.append(
                    TensorType(
                        dtype=inferred_dtype,
                        shape=inferred_shape,
                        dim_params=(None,) * len(inferred_shape),
                        is_optional=original_type.is_optional,
                    )
                )
                refreshed_output_shapes.append(inferred_shape)
                refreshed_output_dtypes.append(inferred_dtype)
                continue
            refreshed_output_types.append(original_type)
            refreshed_output_shapes.append(original_shape)
            refreshed_output_dtypes.append(original_dtype)
        output_types = tuple(refreshed_output_types)
        output_shapes = tuple(refreshed_output_shapes)
        output_dtypes = tuple(refreshed_output_dtypes)
        header = self._build_header(model, graph, state_pairs)
        lowered = LoweredModel(
            name=self._options.model_name,
            input_names=input_names,
            input_optional_names=input_optional_names,
            input_shapes=input_shapes,
            input_dtypes=input_dtypes,
            input_types=input_types,
            output_names=output_names,
            output_optional_names=output_optional_names,
            output_shapes=output_shapes,
            output_dtypes=output_dtypes,
            output_types=output_types,
            constants=constants,
            ops=tuple(ops),
            node_infos=tuple(node_infos),
            header=header,
            op_context=op_ctx,
            in_place=in_place,
        )
        return apply_state_aliasing(
            lowered, state_pairs, self._options.dim_param_upper_bounds
        )

    def _materialize_initializer_outputs(self, graph: Graph) -> Graph:
        """Copy initializers that are graph outputs into their output parameters.

        Such an output would otherwise share its name with the weight, so the generated
        code never writes it and the nodes that read the initializer read the (unwritten)
        output parameter instead. The initializer gets a new name, the nodes read it under
        that name, and an Identity node in front of them writes the output.
        """
        input_names = {value.name for value in graph.inputs}
        initializer_names = {initializer.name for initializer in graph.initializers}
        constant_outputs = [
            output.name
            for output in graph.outputs
            if output.name in initializer_names and output.name not in input_names
        ]
        if not constant_outputs:
            return graph

        reserved_names = {
            *input_names,
            *(value.name for value in graph.outputs),
            *(value.name for value in graph.values),
            *initializer_names,
            *(name for node in graph.nodes for name in (*node.inputs, *node.outputs)),
        }
        renamed: dict[str, str] = {}
        for name in dict.fromkeys(constant_outputs):
            new_name = f"{name}__const"
            suffix = 0
            while new_name in reserved_names:
                suffix += 1
                new_name = f"{name}__const_{suffix}"
            reserved_names.add(new_name)
            renamed[name] = new_name

        identity_nodes = tuple(
            Node(
                op_type="Identity",
                name=f"materialize_output_{index}",
                inputs=(const_name,),
                outputs=(output_name,),
                attrs={},
            )
            for index, (output_name, const_name) in enumerate(renamed.items())
        )
        # Subgraphs (If, Loop) that read the initializer from the outer scope keep its old
        # name and read the output written by the Identity node, which holds the same value.
        nodes = tuple(
            replace(
                node,
                inputs=tuple(renamed.get(name, name) for name in node.inputs),
            )
            for node in graph.nodes
        )
        initializers = tuple(
            replace(initializer, name=renamed.get(initializer.name, initializer.name))
            for initializer in graph.initializers
        )
        return replace(
            graph,
            nodes=identity_nodes + nodes,
            initializers=initializers,
        )

    def _validate_graph(self, graph: Graph) -> None:
        check_graph_integrity(graph)
        for value in graph.outputs:
            if isinstance(value.type, TensorType):
                if any(value.type.dim_params):
                    continue
                shape_product(value.type.shape)

    def _collect_io_specs(
        self, graph: Graph
    ) -> tuple[
        tuple[str, ...],
        tuple[str | None, ...],
        tuple[tuple[int, ...], ...],
        tuple[ScalarType, ...],
        tuple[ValueType, ...],
        tuple[str, ...],
        tuple[str | None, ...],
        tuple[tuple[int, ...], ...],
        tuple[ScalarType, ...],
        tuple[ValueType, ...],
    ]:
        def tensor_type(value_name: str, value_type: ValueType) -> TensorType:
            if isinstance(value_type, TensorType):
                return value_type
            elem = value_type.elem
            if elem.shape and all(dim_param is None for dim_param in elem.dim_params):
                return elem

            def _split_chunk_size(split_name: str | None, axis_size: int) -> int:
                if split_name is None:
                    return 1
                initializer = next(
                    (item for item in graph.initializers if item.name == split_name),
                    None,
                )
                if initializer is None:
                    # Runtime-provided split can span up to the full axis extent.
                    return axis_size
                values = initializer.data.reshape(-1).tolist()
                if not values:
                    return axis_size
                if initializer.data.ndim == 0:
                    scalar_split = int(values[0])
                    if scalar_split <= 0:
                        return axis_size
                    return min(axis_size, scalar_split)
                chunk_sizes = [int(size) for size in values if int(size) > 0]
                if not chunk_sizes:
                    return axis_size
                return min(axis_size, max(chunk_sizes))

            if isinstance(value_type, SequenceType):
                for node in graph.nodes:
                    if node.op_type != "SplitToSequence":
                        continue
                    if value_name != node.outputs[0]:
                        continue
                    input_name = node.inputs[0]
                    try:
                        input_value = graph.find_value(input_name)
                    except KeyError:
                        continue
                    if not isinstance(input_value.type, TensorType):
                        continue
                    input_shape = input_value.type.shape
                    if not input_shape:
                        continue
                    axis = node.attr_int("axis", 0)
                    if axis < 0:
                        axis += len(input_shape)
                    if axis < 0 or axis >= len(input_shape):
                        continue
                    keepdims = bool(node.attr_int("keepdims", 1))
                    split_name = None
                    if len(node.inputs) > 1 and node.inputs[1]:
                        split_name = node.inputs[1]
                        keepdims = True
                    if keepdims:
                        output_shape = list(input_shape)
                        output_shape[axis] = _split_chunk_size(
                            split_name, input_shape[axis]
                        )
                    else:
                        output_shape = list(input_shape)
                        del output_shape[axis]
                    return TensorType(
                        dtype=elem.dtype,
                        shape=tuple(output_shape),
                        dim_params=(None,) * len(output_shape),
                        is_optional=elem.is_optional,
                    )

            for node in graph.nodes:
                if node.op_type != "SequenceInsert":
                    continue
                if value_name in {node.inputs[0], node.outputs[0]}:
                    tensor_name = node.inputs[1]
                    try:
                        tensor_value = graph.find_value(tensor_name)
                    except KeyError:
                        continue
                    if isinstance(tensor_value.type, TensorType):
                        return TensorType(
                            dtype=elem.dtype,
                            shape=tensor_value.type.shape,
                            dim_params=tensor_value.type.dim_params,
                            is_optional=elem.is_optional,
                        )
            return elem

        input_names = tuple(value.name for value in graph.inputs)

        def _optional_name(value: Value) -> str | None:
            return (
                _optional_flag_name(value.name)
                if getattr(value.type, "is_optional", False)
                else None
            )

        def _collect_specs(values: tuple[Value, ...]):
            names = tuple(v.name for v in values)
            optional = tuple(_optional_name(v) for v in values)
            types = tuple(v.type for v in values)
            shapes = tuple(tensor_type(v.name, v.type).shape for v in values)
            dtypes = tuple(tensor_type(v.name, v.type).dtype for v in values)
            return names, optional, shapes, dtypes, types

        (
            input_names,
            input_optional_names,
            input_shapes,
            input_dtypes,
            input_types,
        ) = _collect_specs(graph.inputs)
        (
            output_names,
            output_optional_names,
            output_shapes,
            output_dtypes,
            output_types,
        ) = _collect_specs(graph.outputs)
        return (
            input_names,
            input_optional_names,
            input_shapes,
            input_dtypes,
            input_types,
            output_names,
            output_optional_names,
            output_shapes,
            output_dtypes,
            output_types,
        )

    @staticmethod
    def _format_debug_value_type(value_type: ValueType) -> str:
        if isinstance(value_type, TensorType):
            suffix = "?" if value_type.is_optional else ""
            if value_type.dim_params:
                return (
                    f"tensor{suffix}[dtype={value_type.dtype.onnx_name}, "
                    f"shape={value_type.shape}, dim_params={value_type.dim_params}]"
                )
            return f"tensor{suffix}[dtype={value_type.dtype.onnx_name}, shape={value_type.shape}]"
        elem = value_type.elem
        suffix = "?" if value_type.is_optional else ""
        return (
            f"sequence{suffix}[dtype={elem.dtype.onnx_name}, "
            f"elem_shape={elem.shape}, elem_dim_params={elem.dim_params}]"
        )

    def _format_debug_value(self, ctx: GraphContext, name: str) -> str:
        if not name:
            return "<omitted>"
        try:
            value = ctx.find_value(name)
        except KeyError:
            return f"{name}: <missing>"
        return f"{name}: {self._format_debug_value_type(value.type)}"

    def _format_lowering_debug_context(
        self,
        ctx: GraphContext,
        node: Node,
        *,
        node_index: int,
    ) -> str:
        lines = [
            f"node_index: {node_index}",
            f"op_type: {node.op_type}",
            f"name: {node.name or '<unnamed>'}",
            f"attrs: {dict(node.attrs)}",
            "inputs:",
        ]
        for name in node.inputs:
            lines.append(f"  - {self._format_debug_value(ctx, name)}")
        lines.append("outputs:")
        for name in node.outputs:
            lines.append(f"  - {self._format_debug_value(ctx, name)}")
        return "\n".join(lines)

    def _format_lowering_failure_summary(
        self,
        ctx: GraphContext,
        node: Node,
        *,
        node_index: int,
    ) -> str:
        inputs = ", ".join(self._format_debug_value(ctx, name) for name in node.inputs)
        outputs = ", ".join(
            self._format_debug_value(ctx, name) for name in node.outputs
        )
        return (
            f"while lowering node_index={node_index}, op_type={node.op_type}, "
            f"name={node.name or '<unnamed>'}, inputs=[{inputs}], "
            f"outputs=[{outputs}]"
        )

    def _format_node_info_failure_summary(
        self,
        ctx: GraphContext,
        node_info: NodeInfo,
        *,
        node_index: int,
        phase: str,
        op: OpBase | None = None,
    ) -> str:
        inputs = ", ".join(
            self._format_debug_value(ctx, name) for name in node_info.inputs
        )
        outputs = ", ".join(
            self._format_debug_value(ctx, name) for name in node_info.outputs
        )
        op_class = f", op_class={type(op).__name__}" if op is not None else ""
        return (
            f"during {phase} for node_index={node_index}, "
            f"op_type={node_info.op_type}, name={node_info.name or '<unnamed>'}"
            f"{op_class}, inputs=[{inputs}], outputs=[{outputs}]"
        )

    def _raise_with_node_info_context(
        self,
        exc: CompilerError,
        ctx: GraphContext,
        node_info: NodeInfo,
        *,
        node_index: int,
        phase: str,
        op: OpBase | None = None,
    ) -> None:
        summary = self._format_node_info_failure_summary(
            ctx,
            node_info,
            node_index=node_index,
            phase=phase,
            op=op,
        )
        raise type(exc)(f"{exc} ({summary})") from exc

    def _run_op_phase(
        self,
        phase: str,
        ops: Sequence[OpBase],
        node_infos: Sequence[NodeInfo],
        ctx: GraphContext,
        action: Callable[[OpBase], None],
    ) -> None:
        for node_index, (op, node_info) in enumerate(zip(ops, node_infos, strict=True)):
            try:
                action(op)
            except CompilerError as exc:
                self._raise_with_node_info_context(
                    exc,
                    ctx,
                    node_info,
                    node_index=node_index,
                    phase=phase,
                    op=op,
                )

    def _check_lowered_ops(
        self,
        ops: Sequence[OpBase],
        node_infos: Sequence[NodeInfo],
        ctx: GraphContext,
    ) -> None:
        try:
            check_lowered_ops(ops)
        except CompilerError as exc:
            for node_index, (op, node_info) in enumerate(
                zip(ops, node_infos, strict=True)
            ):
                try:
                    check_lowered_ops((op,))
                except CompilerError:
                    self._raise_with_node_info_context(
                        exc,
                        ctx,
                        node_info,
                        node_index=node_index,
                        phase="check_lowered_ops",
                        op=op,
                    )
            raise

    def _check_inferred_types(
        self,
        ops: Sequence[OpBase],
        node_infos: Sequence[NodeInfo],
        op_ctx: OpContext,
    ) -> None:
        try:
            check_inferred_types(ops, op_ctx)
        except CompilerError as exc:
            for node_index, (op, node_info) in enumerate(
                zip(ops, node_infos, strict=True)
            ):
                try:
                    check_inferred_types((op,), op_ctx)
                except CompilerError:
                    self._raise_with_node_info_context(
                        exc,
                        op_ctx.graph,
                        node_info,
                        node_index=node_index,
                        phase="check_inferred_types",
                        op=op,
                    )
            raise

    def _check_inferred_shapes(
        self,
        ops: Sequence[OpBase],
        node_infos: Sequence[NodeInfo],
        op_ctx: OpContext,
    ) -> None:
        try:
            check_inferred_shapes(ops, op_ctx)
        except CompilerError as exc:
            for node_index, (op, node_info) in enumerate(
                zip(ops, node_infos, strict=True)
            ):
                try:
                    check_inferred_shapes((op,), op_ctx)
                except CompilerError:
                    self._raise_with_node_info_context(
                        exc,
                        op_ctx.graph,
                        node_info,
                        node_index=node_index,
                        phase="check_inferred_shapes",
                        op=op,
                    )
            raise

    def _lower_nodes(self, ctx: GraphContext) -> tuple[list[OpBase], list[NodeInfo]]:
        ops: list[OpBase] = []
        node_infos: list[NodeInfo] = []
        registry = get_lowering_registry()
        for node_index, node in enumerate(ctx.nodes):
            lowering = registry.get(lowering_key(node.op_type, node.domain))
            if lowering is None:
                raise UnsupportedOpError(
                    unsupported_op_message(node.op_type, node.domain)
                )
            try:
                ops.append(lowering(ctx, node))
            except CompilerError as exc:
                summary = self._format_lowering_failure_summary(
                    ctx,
                    node,
                    node_index=node_index,
                )
                message = f"{exc} ({summary})"
                if self._debug_lowering_failures:
                    debug_context = self._format_lowering_debug_context(
                        ctx,
                        node,
                        node_index=node_index,
                    )
                    message = f"{message}\n\nLowering debug context:\n{debug_context}"
                raise type(exc)(message) from exc
            node_infos.append(
                NodeInfo(
                    op_type=node.op_type,
                    name=node.name,
                    inputs=tuple(node.inputs),
                    outputs=tuple(node.outputs),
                    attrs=dict(node.attrs),
                    origin=node.origin,
                )
            )
        return ops, node_infos

    @staticmethod
    def _prune_dead_ops(
        ops: Sequence[OpBase],
        node_infos: Sequence[NodeInfo],
        model_output_names: Sequence[str],
    ) -> tuple[list[OpBase], list[NodeInfo]]:
        needed = {name for name in model_output_names if name}
        kept_ops: list[OpBase] = []
        kept_node_infos: list[NodeInfo] = []
        for op, node_info in zip(reversed(ops), reversed(node_infos), strict=True):
            output_names = tuple(name for name in op.output_names if name)
            if not output_names or not any(name in needed for name in output_names):
                continue
            kept_ops.append(op)
            kept_node_infos.append(node_info)
            needed.update(name for name in op.input_names if name)
        kept_ops.reverse()
        kept_node_infos.reverse()
        return kept_ops, kept_node_infos

    def _build_header(
        self,
        model: onnx.ModelProto,
        graph: Graph,
        state_pairs: Sequence[StatePair] = (),
    ) -> ModelHeader:
        metadata_props = tuple((prop.key, prop.value) for prop in model.metadata_props)
        opset_imports = tuple(
            (opset.domain, opset.version) for opset in model.opset_import
        )
        checksum = self._options.model_checksum
        if checksum is None:
            checksum = hashlib.sha256(model.SerializeToString()).hexdigest()
        codegen_settings = [
            ("emit_testbench", str(self._options.emit_testbench)),
            ("restrict_arrays", str(self._options.restrict_arrays)),
            (
                "fp32_accumulation_strategy",
                self._options.fp32_accumulation_strategy,
            ),
            (
                "fp16_accumulation_strategy",
                self._options.fp16_accumulation_strategy,
            ),
        ]
        if state_pairs:
            codegen_settings.append(
                ("state_pairs", ",".join(pair.format() for pair in state_pairs))
            )
        if self._options.truncate_weights_after is not None:
            codegen_settings.append(
                ("truncate_weights_after", str(self._options.truncate_weights_after))
            )
        codegen_settings.append(
            ("large_temp_threshold", str(self._options.large_temp_threshold_bytes))
        )
        # Only listed when not the default, like the other optional settings.
        if self._options.large_temp_storage != DEFAULT_LARGE_TEMP_STORAGE:
            codegen_settings.append(
                ("large_temp_storage", self._options.large_temp_storage)
            )
        if self._options.state_storage != DEFAULT_STATE_STORAGE:
            codegen_settings.append(("state_storage", self._options.state_storage))
        if self._options.weight_storage != DEFAULT_WEIGHT_STORAGE:
            codegen_settings.append(("weight_storage", self._options.weight_storage))
        if self._options.inline_node_functions != DEFAULT_INLINE_NODE_FUNCTIONS:
            codegen_settings.append(
                ("inline_node_functions", self._options.inline_node_functions)
            )
        if self._options.share_node_functions != DEFAULT_SHARE_NODE_FUNCTIONS:
            codegen_settings.append(
                ("share_node_functions", self._options.share_node_functions)
            )
        if self._options.tensor_views != DEFAULT_TENSOR_VIEWS:
            codegen_settings.append(("tensor_views", self._options.tensor_views))
        codegen_settings.extend(
            [
                (
                    "large_weight_threshold",
                    str(self._options.large_weight_threshold),
                ),
            ]
        )
        return ModelHeader(
            generator="Generated by emmtrix ONNX-to-C Code Generator (emx-onnx-cgen)",
            model_checksum=checksum,
            model_name=self._options.model_name,
            graph_name=model.graph.name or None,
            description=model.doc_string or None,
            graph_description=model.graph.doc_string or None,
            producer_name=model.producer_name or None,
            producer_version=model.producer_version or None,
            domain=model.domain or None,
            model_version=model.model_version or None,
            ir_version=model.ir_version or None,
            opset_imports=opset_imports,
            metadata_props=metadata_props,
            input_count=len(graph.inputs),
            output_count=len(graph.outputs),
            node_count=len(graph.nodes),
            initializer_count=len(graph.initializers),
            codegen_settings=tuple(codegen_settings),
        )


def _live_constants(
    constants: Sequence[ConstTensor],
    ops: Sequence[OpBase],
    io_names: Sequence[str | None],
) -> tuple[ConstTensor, ...]:
    """The constants that a lowered op or the graph interface refers to.

    A lowering may read a constant input at compile time and keep no reference to it
    (the `axes` of Unsqueeze, the `shape` of Reshape); such a constant is not emitted.
    """
    live = {name for name in io_names if name}
    for op in ops:
        live.update(op.referenced_names())
    return tuple(const for const in constants if const.name in live)


def _lowered_constants(graph: Graph | GraphContext) -> tuple[ConstTensor, ...]:
    used_initializers = {value.name for value in graph.outputs}
    for node in graph.nodes:
        used_initializers.update(node.inputs)
    constants: list[ConstTensor] = []
    for initializer in graph.initializers:
        if initializer.name not in used_initializers:
            continue
        dtype = ensure_supported_dtype(initializer.type.dtype)
        data_array = initializer.data.astype(dtype.np_dtype, copy=False)
        data_tuple = tuple(data_array.ravel().tolist())
        constants.append(
            ConstTensor(
                name=initializer.name,
                shape=initializer.type.shape,
                data=data_tuple,
                dtype=dtype,
            )
        )
    return tuple(constants)
