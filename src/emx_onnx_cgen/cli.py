from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

import numpy as np
import onnx
from onnx import numpy_helper
from shared.scalar_types import ScalarType

from ._build_info import BUILD_DATE, GIT_VERSION
from .compiler import Compiler, CompilerOptions
from .codegen.c_emitter import (
    DEFAULT_LARGE_TEMP_STORAGE,
    AUTO_INLINE_MAX_NODES,
    DEFAULT_INLINE_NODE_FUNCTIONS,
    DEFAULT_SHARE_NODE_FUNCTIONS,
    INLINE_NODE_FUNCTIONS_CHOICES,
    DEFAULT_STATE_STORAGE,
    DEFAULT_WEIGHT_STORAGE,
    LARGE_TEMP_STORAGE_CHOICES,
    SHARE_NODE_FUNCTIONS_CHOICES,
    STATE_STORAGE_CHOICES,
    WEIGHT_STORAGE_CHOICES,
)
from .explicit_padding import DEFAULT_EXPLICIT_PADDING, EXPLICIT_PADDING_MODES
from .view_folding import DEFAULT_TENSOR_VIEWS, TENSOR_VIEWS_CHOICES
from .input_values import apply_input_values, parse_input_values
from .codegen.memory_report import (
    MEMORY_TITLE,
    memory_section_lines,
    without_memory_section,
)
from .codegen.image_decoder_libs import (
    DEFAULT_IMAGE_DECODER_LIBS,
    model_uses_image_decoder,
    parse_image_decoder_libs,
    prepare_image_decoder_build,
    resolve_image_decoder_plan,
    support_header_text,
)
from .binding_manifest import BindingManifest
from .errors import (
    CodegenError,
    CompilerError,
    ReferenceVectorError,
    ShapeInferenceError,
    UnitSpecError,
    UnsupportedOpError,
)
from .ir.model import SequenceType, TensorType
from .onnx_import import import_onnx, prepare_onnx_model
from .input_dim_overrides import (
    AppliedInputDim,
    DynamicInputDim,
    InputDimOverrides,
    apply_input_dim_overrides,
    collect_dynamic_input_dims,
    parse_input_dim_overrides,
)
from .reference_vectors import (
    VectorComparison,
    VectorFile,
    VectorOptions,
    build_reference_vectors,
    load_vector_file,
)
from .unit_spec import SpecOptions, UnitSpec, build_unit_spec
from .unit_spec.header import HeaderOptions, build_api_header
from .verification_runtime import (
    AUTO,
    ONNX_REFERENCE,
    ONNX_RUNTIME,
    RUNTIME_CHOICES,
    reference_session,
    select_runtime,
)
from .sparse_inputs import coo_arrays, sparse_input_names
from .sequence_shape_hints import (
    SequenceElementShapeHint,
    parse_sequence_element_shape_hints,
    validate_runtime_shape,
)
from .testbench_output_format import parse_testbench_output_format
from .testbench import (
    FileTestbenchInput,
    StateTestbenchData,
    decode_testbench_array,
)
from .ir.state import StatePair, index_input_bounds
from .state_aliasing import (
    STATE_PAIRS_METADATA_KEY,
    parse_state_pair_args,
    parse_state_pairs,
    resolve_state_pairs,
)
from .sensitive_ops import Sensitivity, sensitivity
from .verification import worst_ulp_diff

LOGGER = logging.getLogger(__name__)
_NONDETERMINISTIC_OPERATORS = {"Bernoulli", "RandomUniform", "RandomUniformLike"}
_EMX_STRING_MAX_LEN = 256
_ENABLE_SANITIZE_ENV = "EMX_ENABLE_SANITIZE"
VERIFICATION_MODES = ("global", "segmented", "local")


def _serialize_string_tensor(array: np.ndarray) -> bytes:
    encoded = bytearray()
    for item in array.reshape(-1):
        value = item.decode("utf-8") if isinstance(item, bytes) else str(item)
        chunk = value.encode("utf-8")
        if len(chunk) >= _EMX_STRING_MAX_LEN:
            chunk = chunk[: _EMX_STRING_MAX_LEN - 1]
        encoded.extend(chunk)
        encoded.extend(b"\0" * (_EMX_STRING_MAX_LEN - len(chunk)))
    return bytes(encoded)


def _tensor_runtime_dim_values(value: Any, input_data: object) -> tuple[int, ...]:
    if not isinstance(value.type, TensorType):
        return ()
    dynamic_axes = tuple(
        index
        for index, dim_param in enumerate(value.type.dim_params)
        if dim_param is not None
    )
    if not dynamic_axes:
        return ()
    array = np.asarray(input_data)
    expected_rank = len(value.type.shape)
    if array.ndim != expected_rank:
        raise ValueError(
            f"Input {value.name!r} rank {array.ndim} does not match expected rank "
            f"{expected_rank}."
        )
    return tuple(int(array.shape[axis]) for axis in dynamic_axes)


def _sequence_input_items(input_data: object) -> list[np.ndarray]:
    if isinstance(input_data, list):
        return [np.asarray(item) for item in input_data]
    array = np.asarray(input_data)
    if array.ndim < 1:
        raise ValueError("Sequence input data must be at least rank 1.")
    return [np.asarray(array[index]) for index in range(int(array.shape[0]))]


def _loop_sequence_insert_capacity_from_body(body: onnx.GraphProto) -> int | None:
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


def _infer_sequence_fixture_storage_shape(
    model: onnx.ModelProto, input_name: str
) -> tuple[int, ...] | None:
    for node in model.graph.node:
        if node.op_type != "Loop" or input_name not in node.input[2:]:
            continue
        body = next((attr.g for attr in node.attribute if attr.name == "body"), None)
        if body is None:
            continue
        capacity = _loop_sequence_insert_capacity_from_body(body)
        if capacity is not None:
            return (capacity,)
    return None


def _random_tensor_input(
    shape: tuple[int, ...],
    dtype: ScalarType,
    rng: np.random.Generator,
    *,
    integer_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Random values; integers from ``integer_range`` if given, else from
    ``[-4, 4)`` (signed) or ``[0, 8)`` (unsigned)."""
    resolved_shape = tuple(10 if dim < 0 else dim for dim in shape)
    np_dtype = dtype.np_dtype
    if dtype == ScalarType.STRING:
        return np.full(resolved_shape, "", dtype=np_dtype)
    if np.issubdtype(np_dtype, np.floating):
        return rng.uniform(-1.0, 1.0, size=resolved_shape).astype(np_dtype)
    if np.issubdtype(np_dtype, np.bool_):
        return rng.integers(0, 2, size=resolved_shape, dtype=np.int8).astype(np_dtype)
    if np.issubdtype(np_dtype, np.unsignedinteger):
        low, high = integer_range or (0, 8)
        return rng.integers(
            max(0, low), high, size=resolved_shape, dtype=np.uint64
        ).astype(np_dtype)
    if np.issubdtype(np_dtype, np.integer):
        return rng.integers(
            *(integer_range or (-4, 4)), size=resolved_shape, dtype=np.int64
        ).astype(np_dtype)
    return np.zeros(resolved_shape, dtype=np_dtype)


def _generate_random_testbench_inputs(
    graph_inputs: Sequence[Any],
    index_bounds: Mapping[str, int],
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Random values for a single call of the model.

    Integer inputs used as indices are drawn from their valid range
    ``[0, index_bounds[name])``, all others from ``[-4, 4)``.
    """
    rng = np.random.default_rng(0)
    generated_inputs: dict[str, np.ndarray] = {}
    optional_inputs: dict[str, bool] = {}
    for value in graph_inputs:
        if not isinstance(value.type, TensorType):
            continue
        optional_inputs[value.name] = True
        bound = index_bounds.get(value.name)
        generated_inputs[value.name] = _random_tensor_input(
            tuple(value.type.shape),
            value.type.dtype,
            rng,
            integer_range=None if bound is None else (0, max(1, bound)),
        )
    return generated_inputs, optional_inputs


def _generate_random_state_testbench(
    graph_inputs: Sequence[Any],
    state_pairs: Sequence[StatePair],
    steps: int,
    index_bounds: Mapping[str, int],
) -> StateTestbenchData:
    """Random values for a multi-step run of a model with state pairs.

    State inputs get one initial value; every other input gets one value per
    step. Integer step inputs are non-negative: inputs used as indices (e.g.
    TensorScatter write positions) are drawn from their valid range
    ``[0, index_bounds[name])``, all others from ``[0, 4)``.
    """
    rng = np.random.default_rng(0)
    state_input_names = {pair.input_name for pair in state_pairs}
    initial_state: dict[str, np.ndarray] = {}
    step_inputs: dict[str, np.ndarray] = {}
    for value in graph_inputs:
        if not isinstance(value.type, TensorType):
            continue
        shape = tuple(value.type.shape)
        if value.name in state_input_names:
            initial_state[value.name] = _random_tensor_input(
                shape, value.type.dtype, rng
            )
            continue
        integer_range = (0, max(1, index_bounds.get(value.name, 4)))
        step_inputs[value.name] = np.stack(
            [
                _random_tensor_input(
                    shape, value.type.dtype, rng, integer_range=integer_range
                )
                for _ in range(steps)
            ]
        )
    return StateTestbenchData(
        steps=steps, initial_state=initial_state, step_inputs=step_inputs
    )


def _run_reference_model(
    run: Callable[[Any, dict[str, Any]], Sequence[Any]],
    inputs: dict[str, Any],
    output_names: Sequence[str],
    state_pairs: Sequence[StatePair],
    steps: int,
) -> list[Any]:
    """Run the reference once, or ``steps`` times feeding the state pairs.

    With state pairs the reference model keeps its explicit inputs/outputs:
    each step feeds the previous step's state outputs back as state inputs.
    The result stacks every output over the steps (leading step axis), which
    matches the layout of the multi-step testbench.
    """
    if not state_pairs:
        return list(run(None, inputs))
    state_feed = {pair.input_name: inputs[pair.input_name] for pair in state_pairs}
    per_step: list[Sequence[Any]] = []
    for step in range(steps):
        feed = {
            name: value[step]
            for name, value in inputs.items()
            if name not in state_feed
        }
        feed.update(state_feed)
        outputs = run(None, feed)
        by_name = dict(zip(output_names, outputs))
        state_feed = {
            pair.input_name: by_name[pair.output_name] for pair in state_pairs
        }
        per_step.append(outputs)
    return [
        np.stack([np.asarray(outputs[index]) for outputs in per_step])
        for index in range(len(output_names))
    ]


def _run_reference_runtime(
    runtime_name: str,
    model: onnx.ModelProto,
    inputs: dict[str, Any],
    output_names: Sequence[str],
    state_pairs: Sequence[StatePair],
    steps: int,
) -> list[Any]:
    """Compute the reference outputs of ``model`` with ``runtime_name``."""
    with reference_session(runtime_name, model) as run:
        return _run_reference_model(run, inputs, output_names, state_pairs, steps)


def _env_flag(name: str) -> bool:
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _resolve_sanitize_enabled(cli_requested: bool) -> tuple[bool, str | None]:
    env_value = os.environ.get(_ENABLE_SANITIZE_ENV)
    if env_value is None:
        return cli_requested, None
    env_enabled = _env_flag(_ENABLE_SANITIZE_ENV)
    if env_enabled == cli_requested:
        return env_enabled, None
    return env_enabled, f"{_ENABLE_SANITIZE_ENV}={env_value!r}"


def _summarize_build_failure(stderr: str) -> str | None:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return None
    preferred_markers = ("error:", "undefined reference", "ld returned", "failed:")
    for line in reversed(lines):
        lowered = line.lower()
        if any(marker in lowered for marker in preferred_markers):
            return line[:240]
    return lines[-1][:240]


def _parse_testbench_output_format_arg(value: str) -> str:
    try:
        parse_testbench_output_format(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _parse_sequence_element_shape_arg(value: str) -> str:
    try:
        parse_sequence_element_shape_hints([value])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _parse_input_dim_arg(value: str) -> str:
    try:
        parse_input_dim_overrides([value])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _parse_input_value_arg(value: str) -> str:
    try:
        parse_input_values([value])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _copy_for_reference(
    model: onnx.ModelProto, args: argparse.Namespace
) -> onnx.ModelProto:
    """The model the reference runtime runs, taken before the input overrides.

    Pinned dims would make the runtime type-check the branch of an If that the
    overrides rule out (a decode-only ``then`` branch fails for a prompt);
    :func:`_pin_reference_values` adds the ``--input-value`` constants.
    """

    if not getattr(args, "input_dim", None):
        return model
    reference = onnx.ModelProto()
    reference.CopyFrom(model)
    return reference


def _pin_reference_values(
    reference: onnx.ModelProto, model: onnx.ModelProto, args: argparse.Namespace
) -> None:
    if reference is model:
        return
    pinned = set(parse_input_values(getattr(args, "input_value", [])))
    reference.graph.initializer.extend(
        init for init in model.graph.initializer if init.name in pinned
    )


def _apply_input_overrides(model: onnx.ModelProto, args: argparse.Namespace):
    """--input-dim, then --input-value (which needs the static shapes)."""

    fixed = apply_input_dim_overrides(model, _input_dim_overrides(args))
    apply_input_values(model, parse_input_values(getattr(args, "input_value", [])))
    return fixed


@dataclass(frozen=True)
class CliResult:
    exit_code: int
    command_line: str
    result: str | None = None
    generated: str | None = None
    data_source: str | None = None
    operators: list[str] | None = None
    opset_version: int | None = None
    generated_checksum: str | None = None
    verification_mode: str | None = None


# result_meta key of the runtime that --runtime resolved to.
_REFERENCE_RUNTIME_META = "reference_runtime"


def _format_verification_mode(
    input_source: "_VerificationInputSource | str",
    reference_source: "_VerificationReferenceSource | str",
) -> str:
    left = input_source.value if isinstance(input_source, Enum) else input_source
    right = (
        reference_source.value
        if isinstance(reference_source, Enum)
        else reference_source
    )
    return f"{left}/{right}"


class _VerificationInputSource(str, Enum):
    RANDOM = "Random"
    DATA = "Data"


class _VerificationReferenceSource(str, Enum):
    ORT = "ORT"
    ONNX_REF = "ONNXRef"
    DATA = "Data"


@dataclass
class _VerificationModeState:
    input_source: _VerificationInputSource
    reference_source: _VerificationReferenceSource

    @classmethod
    def from_args(
        cls, args: argparse.Namespace, runtime: str
    ) -> "_VerificationModeState":
        """Mode for ``args``; ``runtime`` is the resolved ``--runtime``."""
        input_source = (
            _VerificationInputSource.DATA
            if args.test_data_dir is not None
            else _VerificationInputSource.RANDOM
        )
        reference_source = (
            _VerificationReferenceSource.ONNX_REF
            if runtime == ONNX_REFERENCE
            else _VerificationReferenceSource.ORT
        )
        if args.test_data_dir is not None and not (
            _exposes_node_outputs(args) or args.test_data_inputs_only
        ):
            reference_source = _VerificationReferenceSource.DATA
        if getattr(args, "vectors", None) is not None:
            input_source = _VerificationInputSource.DATA
            reference_source = _VerificationReferenceSource.DATA
        return cls(input_source=input_source, reference_source=reference_source)

    def format(self) -> str:
        return _format_verification_mode(self.input_source, self.reference_source)

    def use_random_inputs(self) -> None:
        self.input_source = _VerificationInputSource.RANDOM

    def use_test_data_reference(self) -> None:
        self.reference_source = _VerificationReferenceSource.DATA

    def use_runtime_reference(self, runtime_name: str) -> None:
        self.reference_source = (
            _VerificationReferenceSource.ONNX_REF
            if runtime_name == ONNX_REFERENCE
            else _VerificationReferenceSource.ORT
        )


@dataclass(frozen=True)
class _WorstDiff:
    output_name: str
    node_name: str | None
    index: tuple[int, ...]
    got: float
    reference: float
    ulp: int


@dataclass(frozen=True)
class _WorstAbsDiff:
    output_name: str
    node_name: str | None
    index: tuple[int, ...]
    got: object
    reference: object
    abs_diff: float | int


@dataclass
class _ComparisonMetrics:
    has_abs_diff: bool = False
    max_abs_diff: float | int = 0
    has_ulp: bool = False
    max_ulp: int = 0
    worst_diff: _WorstDiff | None = None
    worst_abs_diff: _WorstAbsDiff | None = None

    def observe_ulp(
        self,
        *,
        output_name: str,
        node_name: str | None,
        index: tuple[int, ...],
        got: float,
        reference: float,
        ulp: int,
    ) -> None:
        self.has_ulp = True
        if ulp <= self.max_ulp:
            return
        self.max_ulp = ulp
        self.worst_diff = _WorstDiff(
            output_name=output_name,
            node_name=node_name,
            index=index,
            got=got,
            reference=reference,
            ulp=ulp,
        )

    def observe_abs(
        self,
        *,
        output_name: str,
        node_name: str | None,
        index: tuple[int, ...],
        got: object,
        reference: object,
        abs_diff: float | int,
    ) -> None:
        self.has_abs_diff = True
        if abs_diff <= self.max_abs_diff:
            return
        self.max_abs_diff = abs_diff
        self.worst_abs_diff = _WorstAbsDiff(
            output_name=output_name,
            node_name=node_name,
            index=index,
            got=got,
            reference=reference,
            abs_diff=abs_diff,
        )

    def format_metrics(self) -> str:
        parts: list[str] = []
        if self.has_abs_diff:
            parts.append(f"max abs diff {self.max_abs_diff}")
        if self.has_ulp:
            parts.append(f"max ULP {self.max_ulp}")
        if not parts:
            return "no numeric comparisons"
        return ", ".join(parts)

    def failing_metric_detail(self, *, max_ulp_limit: int) -> str | None:
        if self.has_abs_diff and self.max_abs_diff > 0:
            return f"max abs diff {self.max_abs_diff}"
        if self.has_ulp and self.max_ulp > max_ulp_limit:
            return f"max ULP {self.max_ulp}"
        return None

    def format_ok_with_metrics(self) -> str:
        return f"OK ({self.format_metrics()})"


@dataclass(frozen=True)
class _VerificationIssue:
    code: str
    message: str
    metrics: _ComparisonMetrics | None = None
    details: Mapping[str, object] | None = None

    def format(self) -> str:
        parts: list[str] = []
        if self.metrics is not None:
            parts.append(self.metrics.format_metrics())
        if self.details:
            parts.extend(
                f"{key}={value}" for key, value in sorted(self.details.items())
            )
        if not parts:
            return self.message
        return f"{self.message} ({', '.join(parts)})"

    @classmethod
    def missing_output(cls, output_name: str) -> "_VerificationIssue":
        return cls(
            code="missing_output",
            message=f"Missing output {output_name} in testbench data",
            details={"output": output_name},
        )

    @classmethod
    def sequence_length_mismatch(
        cls,
        *,
        output_name: str,
        actual_count: int,
        expected_count: int,
    ) -> "_VerificationIssue":
        return cls(
            code="sequence_length_mismatch",
            message=f"Sequence length mismatch for {output_name}",
            details={
                "output": output_name,
                "actual_count": actual_count,
                "expected_count": expected_count,
            },
        )

    @classmethod
    def shape_mismatch(
        cls,
        *,
        output_name: str,
        actual_shape: tuple[int, ...],
        expected_shape: tuple[int, ...],
        actual_size: int,
        expected_size: int,
    ) -> "_VerificationIssue":
        return cls(
            code="shape_mismatch",
            message=f"Output shape mismatch for {output_name}",
            details={
                "output": output_name,
                "actual_shape": actual_shape,
                "expected_shape": expected_shape,
                "actual_size": actual_size,
                "expected_size": expected_size,
            },
        )

    @classmethod
    def out_of_tolerance(
        cls, metrics: _ComparisonMetrics, *, max_ulp_limit: int
    ) -> "_VerificationIssue":
        assert metrics.failing_metric_detail(max_ulp_limit=max_ulp_limit) is not None
        return cls(
            code="out_of_tolerance",
            message="Out of tolerance",
            metrics=metrics,
        )

    @classmethod
    def value_mismatch(
        cls,
        *,
        output_name: str,
        index: tuple[int, ...],
        got: object,
        reference: object,
    ) -> "_VerificationIssue":
        return cls(
            code="value_mismatch",
            message=f"Output value mismatch for {output_name}",
            details={
                "output": output_name,
                "index": index,
                "got": got,
                "reference": reference,
            },
        )


def _is_scalar_equivalent_shape(shape: Sequence[int]) -> bool:
    return len(shape) == 0 or all(int(dim) == 1 for dim in shape)


def _normalize_scalar_equivalent_sequence_items(
    actual_item: np.ndarray,
    expected_item: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    actual_shape = tuple(int(dim) for dim in actual_item.shape)
    expected_shape = tuple(int(dim) for dim in expected_item.shape)
    if actual_shape == expected_shape:
        return actual_item, expected_item
    if actual_item.size != 1 or expected_item.size != 1:
        return None
    if not _is_scalar_equivalent_shape(actual_shape):
        return None
    if not _is_scalar_equivalent_shape(expected_shape):
        return None
    return actual_item.reshape((1,)), expected_item.reshape((1,))


class _VerifyReporter:
    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        color_mode: str = "auto",
    ) -> None:
        self._stream = stream or sys.stdout
        self._use_color = self._should_use_color(color_mode)
        self._deferred_actions: list[Callable[[], None]] = []

    def _should_use_color(self, color_mode: str) -> bool:
        if color_mode == "always":
            return True
        if color_mode == "never":
            return False
        if not hasattr(self._stream, "isatty"):
            return False
        return bool(self._stream.isatty())

    def _color(self, text: str, code: str) -> str:
        if not self._use_color:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def start_step(self, label: str) -> float:
        print(f"{label} ...", end=" ", file=self._stream, flush=True)
        return time.perf_counter()

    def step_ok(self, started_at: float) -> None:
        duration = time.perf_counter() - started_at
        ok = self._color("OK", "32")
        dim = self._color(f"({duration:.3f}s)", "90")
        print(f"{ok} {dim}", file=self._stream)

    def step_ok_simple(self) -> None:
        ok = self._color("OK", "32")
        print(ok, file=self._stream)

    def step_ok_detail(self, detail: str) -> None:
        ok = self._color("OK", "32")
        dim = self._color(f"({detail})", "90")
        print(f"{ok} {dim}", file=self._stream)

    def step_fail(self, reason: str) -> None:
        fail = self._color("FAIL", "31")
        print(f"{fail} ({reason})", file=self._stream)

    def note(self, message: str) -> None:
        label = self._color("Note:", "33")
        print(f"{label} {message}", file=self._stream)

    def info(self, message: str) -> None:
        print(message, file=self._stream)

    def result(self, message: str, *, ok: bool) -> None:
        colored = self._color(message, "32" if ok else "31")
        print(f"Result: {colored}", file=self._stream)

    def defer(self, action: Callable[[], None]) -> None:
        self._deferred_actions.append(action)

    def flush_deferred(self) -> None:
        if not self._deferred_actions:
            return
        print("", file=self._stream)
        while self._deferred_actions:
            action = self._deferred_actions.pop(0)
            action()


class _NullVerifyReporter(_VerifyReporter):
    def __init__(self) -> None:
        super().__init__(stream=sys.stdout, color_mode="never")

    def start_step(self, label: str) -> float:
        return time.perf_counter()

    def step_ok(self, started_at: float) -> None:
        return None

    def step_ok_simple(self) -> None:
        return None

    def step_ok_detail(self, detail: str) -> None:
        return None

    def step_fail(self, reason: str) -> None:
        return None

    def note(self, message: str) -> None:
        return None

    def info(self, message: str) -> None:
        return None

    def result(self, message: str, *, ok: bool) -> None:
        return None


def _format_artifact_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} bytes"
    return f"{size_bytes / 1024:.1f} KiB"


def _report_generated_artifacts(
    reporter: _VerifyReporter,
    *,
    artifacts: Sequence[tuple[str, int]],
) -> None:
    for name, size_bytes in artifacts:
        reporter.info(f"  {name} ({_format_artifact_size(size_bytes)})")


def _report_memory(reporter: _VerifyReporter, generated: str) -> None:
    """The memory section of the generated header comment."""

    lines = memory_section_lines(generated)
    if lines:
        reporter.info(f"  {MEMORY_TITLE}")
        for line in lines:
            reporter.info(f"    {line}")


def _worst_abs_diff(
    actual: "np.ndarray", expected: "np.ndarray"
) -> tuple[float | int, tuple[tuple[int, ...], object, object] | None]:
    if actual.shape != expected.shape:
        raise ValueError(
            f"Shape mismatch for diff calculation: {actual.shape} vs {expected.shape}"
        )
    if actual.size == 0:
        return 0, None
    dtype = expected.dtype
    if not (np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_)):
        raise ValueError(
            f"Absolute diff only supports integer and bool dtypes, got {dtype}"
        )
    actual_cast = actual.astype(dtype, copy=False)
    expected_cast = expected.astype(dtype, copy=False)
    max_diff: float | int = 0
    worst: tuple[tuple[int, ...], object, object] | None = None
    iterator = np.nditer([actual_cast, expected_cast], flags=["refs_ok", "multi_index"])
    for actual_value, expected_value in iterator:
        actual_scalar = actual_value[()]
        expected_scalar = expected_value[()]
        if actual_scalar == expected_scalar:
            continue
        diff: float | int = abs(int(actual_scalar) - int(expected_scalar))
        if diff > max_diff:
            max_diff = diff
            worst = (
                iterator.multi_index,
                actual_scalar,
                expected_scalar,
            )
    return max_diff, worst


def _first_exact_mismatch(
    actual: "np.ndarray", expected: "np.ndarray"
) -> tuple[tuple[int, ...], object, object] | None:
    if actual.shape != expected.shape:
        raise ValueError(
            f"Shape mismatch for exact comparison: {actual.shape} vs {expected.shape}"
        )
    if actual.size == 0:
        return None
    dtype = expected.dtype
    actual_cast = actual.astype(dtype, copy=False)
    expected_cast = expected.astype(dtype, copy=False)
    iterator = np.nditer([actual_cast, expected_cast], flags=["refs_ok", "multi_index"])
    for actual_value, expected_value in iterator:
        actual_scalar = actual_value[()]
        expected_scalar = expected_value[()]
        if actual_scalar == expected_scalar:
            continue
        return (
            iterator.multi_index,
            (
                actual_scalar.item()
                if isinstance(actual_scalar, np.generic)
                else actual_scalar
            ),
            (
                expected_scalar.item()
                if isinstance(expected_scalar, np.generic)
                else expected_scalar
            ),
        )
    return None


def _supports_ulp_comparison(dtype: ScalarType) -> bool:
    return dtype in {ScalarType.F16, ScalarType.BF16, ScalarType.F32, ScalarType.F64}


def _supports_abs_diff_dtype(dtype: np.dtype) -> bool:
    resolved = np.dtype(dtype)
    return np.issubdtype(resolved, np.integer) or np.issubdtype(resolved, np.bool_)


def _supports_numeric_output_comparison(dtype: ScalarType) -> bool:
    return dtype.is_float or _supports_abs_diff_dtype(dtype.np_dtype)


def _worst_non_ulp_float_diff(
    actual: "np.ndarray", expected: "np.ndarray"
) -> tuple[float, tuple[tuple[int, ...], float, float] | None]:
    if actual.shape != expected.shape:
        raise ValueError(
            f"Shape mismatch for diff calculation: {actual.shape} vs {expected.shape}"
        )
    if actual.size == 0:
        return 0.0, None
    dtype = expected.dtype
    if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
        raise ValueError(f"Non-ULP float diff requires a floating dtype, got {dtype}")
    actual_cast = actual.astype(dtype, copy=False)
    expected_cast = expected.astype(dtype, copy=False)
    max_diff = 0.0
    worst: tuple[tuple[int, ...], float, float] | None = None
    iterator = np.nditer([actual_cast, expected_cast], flags=["refs_ok", "multi_index"])
    for actual_value, expected_value in iterator:
        actual_scalar = float(actual_value[()])
        expected_scalar = float(expected_value[()])
        if np.isnan(actual_scalar) and np.isnan(expected_scalar):
            continue
        if actual_scalar == expected_scalar:
            continue
        if np.isnan(actual_scalar) or np.isnan(expected_scalar):
            diff = float("inf")
        else:
            diff = abs(actual_scalar - expected_scalar)
        if diff > max_diff:
            max_diff = diff
            worst = (
                iterator.multi_index,
                actual_scalar,
                expected_scalar,
            )
    return max_diff, worst


def _compare_numeric_outputs(
    actual: "np.ndarray",
    expected: "np.ndarray",
    *,
    dtype: ScalarType,
    atol_eps: float,
) -> tuple[str, float | int, tuple[tuple[int, ...], object, object] | None]:
    if dtype.is_float:
        if _supports_ulp_comparison(dtype):
            return "ulp", *worst_ulp_diff(actual, expected, atol_eps=atol_eps)
        return "abs", *_worst_non_ulp_float_diff(actual, expected)
    if not _supports_abs_diff_dtype(dtype.np_dtype):
        raise ValueError(
            f"Numeric comparison requires a numeric dtype, got {dtype.np_dtype}"
        )
    return "abs", *_worst_abs_diff(actual, expected)


def run_cli_command(
    argv: Sequence[str],
) -> CliResult:
    raw_argv = list(argv)
    parse_argv = raw_argv
    if raw_argv and raw_argv[0] == "emx-onnx-cgen":
        parse_argv = raw_argv[1:]
    parser = _build_parser()
    args = parser.parse_args(parse_argv)
    args.command_line = _format_command_line(raw_argv)
    _apply_base_dir(args, parser)
    _check_spec_flags(args, parser)

    if args.command == "vectors":
        return CliResult(
            exit_code=_handle_vectors(args), command_line=args.command_line
        )
    try:
        if args.command != "compile":
            result_meta: dict[str, str] = {}
            (
                success_message,
                error,
                operators,
                opset_version,
                generated_checksum,
            ) = _verify_model(
                args, reporter=_NullVerifyReporter(), result_meta=result_meta
            )
            # The mode as set up by the arguments, with the runtime that
            # --runtime resolved to for this model.
            verification_mode = _VerificationModeState.from_args(
                args, result_meta.get(_REFERENCE_RUNTIME_META, args.runtime)
            ).format()
            return CliResult(
                exit_code=0 if error is None else 1,
                command_line=args.command_line,
                result=error or success_message,
                operators=operators,
                opset_version=opset_version,
                generated_checksum=generated_checksum,
                verification_mode=verification_mode,
            )
        compile_result = _compile_model(args)
        if compile_result.error:
            return CliResult(
                exit_code=1,
                command_line=args.command_line,
                result=compile_result.error,
            )
        return CliResult(
            exit_code=0,
            command_line=args.command_line,
            result="",
            generated=compile_result.generated,
            data_source=compile_result.data_source,
        )
    except Exception as exc:  # pragma: no cover - defensive reporting
        LOGGER.exception("Unhandled exception while running CLI command.")
        return CliResult(
            exit_code=1,
            command_line=args.command_line,
            result=str(exc),
        )


def _build_parser() -> argparse.ArgumentParser:
    description = (
        "emmtrix ONNX-to-C Code Generator "
        f"(build date: {BUILD_DATE}, git: {GIT_VERSION})"
    )
    parser = argparse.ArgumentParser(prog="emx-onnx-cgen", description=description)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_color_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--color",
            choices=("auto", "always", "never"),
            default="auto",
            help=("Colorize CLI output (default: auto; options: auto, always, never)"),
        )

    def add_verbose_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--verbose",
            "-v",
            action="store_true",
            help="Enable verbose logging (includes codegen timing).",
        )

    def add_restrict_flags(subparser: argparse.ArgumentParser) -> None:
        restrict_group = subparser.add_mutually_exclusive_group()
        restrict_group.add_argument(
            "--restrict-arrays",
            dest="restrict_arrays",
            action="store_true",
            help="Enable restrict qualifiers on generated array parameters",
        )
        restrict_group.add_argument(
            "--no-restrict-arrays",
            dest="restrict_arrays",
            action="store_false",
            help="Disable restrict qualifiers on generated array parameters",
        )
        subparser.set_defaults(restrict_arrays=True)

    def add_inline_node_functions_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--inline-node-functions",
            choices=INLINE_NODE_FUNCTIONS_CHOICES,
            default=DEFAULT_INLINE_NODE_FUNCTIONS,
            help=(
                "Whether node functions are inlined into the model function: "
                "always (inline), none (no specifier, the compiler decides), "
                "noinline (EMX_NOINLINE, inlining forbidden) or auto "
                f"(always below {AUTO_INLINE_MAX_NODES} nodes of the lowered model, noinline from there "
                "on, so that large models compile fast) (default: %(default)s)"
            ),
        )

    def add_share_node_functions_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--share-node-functions",
            choices=SHARE_NODE_FUNCTIONS_CHOICES,
            default=DEFAULT_SHARE_NODE_FUNCTIONS,
            help=(
                "Which nodes call one shared node function: identical (nodes "
                "whose kernel code is the same) or off (one node function per "
                "node) (default: %(default)s)"
            ),
        )

    def add_tensor_views_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--tensor-views",
            choices=TENSOR_VIEWS_CHOICES,
            default=DEFAULT_TENSOR_VIEWS,
            help=(
                "Whether kernels read the source of an op that only moves data "
                "through a view instead of a copy: single-write (such an op whose "
                "readers all accept a view is dropped; every variable keeps one "
                "writer), multi-write (also: an elementwise op writes its output "
                "into the variable of an input that no other op reads and that is "
                "not broadcast, and the op that computes a part of a Concat or the "
                "input of a constant Pad writes it into their output) or off "
                "(every such op copies) "
                "(default: %(default)s)"
            ),
        )

    def add_fp32_accumulation_strategy_flag(
        subparser: argparse.ArgumentParser,
    ) -> None:
        subparser.add_argument(
            "--fp32-accumulation-strategy",
            choices=("simple", "fp64"),
            default="simple",
            help=(
                "Accumulation strategy for float32 inputs "
                "(simple uses float32, fp64 uses double; default: simple)"
            ),
        )

    def add_fp16_accumulation_strategy_flag(
        subparser: argparse.ArgumentParser,
    ) -> None:
        subparser.add_argument(
            "--fp16-accumulation-strategy",
            choices=("simple", "fp32"),
            default="fp32",
            help=(
                "Accumulation strategy for float16 inputs "
                "(simple uses float16, fp32 uses float; default: fp32)"
            ),
        )

    def add_explicit_padding_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--explicit-padding",
            choices=EXPLICIT_PADDING_MODES,
            default=DEFAULT_EXPLICIT_PADDING,
            help=(
                "Move the padding of Conv operators into Pad operators, so that their "
                "kernels need no bounds checks (faster, one more tensor per padded "
                "operator). all: every padded Conv; internal: "
                "not for Conv nodes that read a graph input, whose padded copy is an "
                "extra buffer; off: keep the padding (default: off)"
            ),
        )

    def add_runtime_compat_flag(
        subparser: argparse.ArgumentParser,
    ) -> None:
        subparser.add_argument(
            "--replicate-ort-bugs",
            action="store_true",
            default=False,
            help=(
                "Verification/debug compatibility mode: replicate known behavior "
                "differences of the ONNX Runtime version pinned in "
                "requirements-ci.txt (default: disabled)"
            ),
        )

    def add_sequence_shape_hint_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--sequence-element-shape",
            action="append",
            default=[],
            type=_parse_sequence_element_shape_arg,
            help=(
                "Declare the rank and per-axis maxima for a sequence input with "
                "variable element shapes, for example "
                "--sequence-element-shape sequence=[<=8] or "
                "--sequence-element-shape boxes=[<=100,4]."
            ),
        )

    def add_image_decoder_libs_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--image-decoder-libs",
            type=_parse_image_decoder_libs_arg,
            default=DEFAULT_IMAGE_DECODER_LIBS,
            help=(
                "Comma-separated priority list of decoding libraries backing the "
                "ImageDecoder operator; the first library supporting a format "
                "wins (default: stb). Known libraries: stb (bundled; bmp, jpeg, "
                "png, pnm), libjpeg-turbo (jpeg, bit-exact with ONNX reference "
                "outputs), libwebp (webp), libtiff (tiff), openjpeg (jpeg2000). "
                "Non-stb libraries need their system dev packages and add "
                "linker flags to the build."
            ),
        )

    def add_input_dim_flag(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--input-value",
            action="append",
            default=[],
            type=_parse_input_value_arg,
            metavar="NAME=VALUE",
            help=(
                "Pin a graph input to a constant value (a number, or [v0,v1,...] "
                "for a static non-scalar shape), e.g. --input-value "
                "num_logits_to_keep=1. The input gets that value as its default: "
                "the model function no longer takes it and shapes that depend "
                "on it become static. Test data for it must hold the same value. "
                "Repeatable."
            ),
        )
        subparser.add_argument(
            "--input-dim",
            action="append",
            default=[],
            type=_parse_input_dim_arg,
            help=(
                "Pin a dynamic input dimension to a fixed value so the generated "
                "code uses a static shape instead of a runtime parameter. Repeatable. "
                "Use a dim parameter name (--input-dim batch=1) to fix every axis "
                "carrying that name, or an input position (--input-dim images:0=1) "
                "to fix a single axis. NAME<=N keeps the dimension dynamic with an "
                "upper bound, NAME>=N or N<=NAME<=M adds a lower bound (the model "
                "function rejects smaller values); NAME=EXPRESSION makes it an "
                "expression of other "
                "dynamic input dimensions "
                "(--input-dim total_sequence_length=past_sequence_length+1)."
            ),
        )

    def add_spec_flags(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--spec-out",
            type=Path,
            default=None,
            metavar="BASE",
            help=(
                "Write the unit specification of the generated functions to "
                "BASE.json (Sphinx-Needs needs.json) and BASE.rst "
                "(Sphinx-Needs RST); see docs/unit-spec.md"
            ),
        )
        subparser.add_argument(
            "--spec-id-prefix",
            type=str,
            default=None,
            help=(
                "Prefix of the need IDs (default: the model metadata "
                "com.emmtrix.spec.id_prefix, else the model name in upper case)"
            ),
        )
        subparser.add_argument(
            "--reference-vectors",
            type=str,
            default=None,
            metavar="PATH",
            help=(
                "Name the reference vector file PATH (as given) in the "
                "requirement on numerical equivalence of --spec-out; needs "
                "com.emmtrix.spec.reference_tolerance_abs. See "
                "docs/reference-vectors.md"
            ),
        )

    def add_state_pair_flags(subparser: argparse.ArgumentParser) -> None:
        state_group = subparser.add_mutually_exclusive_group()
        state_group.add_argument(
            "--no-state-pairs",
            action="store_true",
            help=(
                "Ignore the state pairs declared in the model metadata key "
                f"{STATE_PAIRS_METADATA_KEY!r} and keep separate input/output "
                "buffers."
            ),
        )
        state_group.add_argument(
            "--state-pair",
            action="append",
            default=[],
            type=_parse_state_pair_arg,
            metavar="INPUT=OUTPUT",
            help=(
                "Short-circuit a graph input with a graph output of the same "
                "shape and dtype (e.g. a KV cache: --state-pair past_k_0=new_k_0). "
                "Both share one global buffer <model>_state_<INPUT> that persists "
                "across calls; <model>_state_reset() clears it. "
                "Repeatable, or comma-separated. A pair with * is a pattern "
                "(past_key_values.*=present.*): one pair per matching graph "
                "input, with the output that gets the same * parts. Overrides "
                f"the model metadata key {STATE_PAIRS_METADATA_KEY!r}."
            ),
        )
        subparser.add_argument(
            "--state-storage",
            choices=STATE_STORAGE_CHOICES,
            default=DEFAULT_STATE_STORAGE,
            help=(
                "Storage of the state arrays: static (global arrays), malloc "
                "(global pointers to zeroed heap buffers that <model>_load() "
                "allocates and <model>_unload() frees; for states too large "
                "for static data, e.g. above the 2 GB a Windows executable "
                "can hold) or auto (static, or malloc once weights, static "
                "temporaries and state together reach 1 GiB) "
                "(default: %(default)s)"
            ),
        )
        subparser.add_argument(
            "--weight-storage",
            choices=WEIGHT_STORAGE_CHOICES,
            default=DEFAULT_WEIGHT_STORAGE,
            help=(
                "Storage of the weights in the weight file "
                "(--large-weight-threshold): static (global arrays), malloc "
                "(global pointers to heap buffers that <model>_load() allocates "
                "and fills and <model>_unload() frees; for weights above the "
                "2 GB of static data a Windows executable can hold) or auto "
                "(static, or malloc once weights, static temporaries and state "
                "together reach 1 GiB) (default: %(default)s)"
            ),
        )
        subparser.add_argument(
            "--state-steps",
            type=int,
            default=3,
            help=(
                "Number of consecutive model calls the testbench runs for a "
                "model with state pairs; the state is fed through the shared "
                "buffer (default: 3). Only affects the testbench."
            ),
        )

    compile_parser = subparsers.add_parser(
        "compile", help="Compile an ONNX model into C source"
    )
    add_color_flag(compile_parser)
    add_verbose_flag(compile_parser)
    compile_parser.add_argument(
        "--model-base-dir",
        "-B",
        type=Path,
        default=None,
        help=(
            "Base directory for resolving the model path "
            "(example: tool --model-base-dir /data model.onnx)"
        ),
    )
    compile_parser.add_argument("model", type=Path, help="Path to the ONNX model")
    compile_parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help=(
            "Output C file path (default: use model filename with .c suffix, "
            "e.g., model.onnx -> model.c)"
        ),
    )
    compile_parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Override the generated model name (default: output file stem)",
    )
    compile_parser.add_argument(
        "--emit-testbench",
        action="store_true",
        help="Emit a testbench main() for validation",
    )
    compile_parser.add_argument(
        "--testbench-output-format",
        type=_parse_testbench_output_format_arg,
        default="json",
        help=(
            "Output format used by the generated testbench "
            "(json, txt, txt-emmtrix, or txt-emmtrix:<float>; default: json)"
        ),
    )
    compile_parser.add_argument(
        "--testbench-file",
        type=str,
        default=None,
        help=(
            "If set, emit the testbench into a separate C file at this path "
            "(implies --emit-testbench)."
        ),
    )
    compile_parser.add_argument(
        "--shape-inference-json",
        type=Path,
        default=None,
        help=(
            "Write a JSON report of the shape inference results to this path. "
            "The report lists the model-declared and the inferred shape for "
            "every named tensor of the model (inputs, outputs, and internal "
            "node outputs); compiler-internal temporary names are excluded. "
            "Shapes reflect the model after --input-dim pinning."
        ),
    )
    compile_parser.add_argument(
        "--header-out",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Write the API header (prototypes of the model, load and unload "
            "functions, sizes of the graph inputs and outputs, class labels) "
            "to FILE; the C file includes it by its file name. With "
            "--spec-out it names the need IDs; see docs/unit-spec.md"
        ),
    )
    compile_parser.add_argument(
        "--class-macro-prefix",
        type=str,
        default=None,
        help=(
            "Prefix of the class label macros in the --header-out header "
            "(default: <MODEL>_CLASS_)"
        ),
    )
    compile_parser.add_argument(
        "--emit-data-file",
        action="store_true",
        help=(
            "Emit constant data arrays to a separate C file "
            "named like the output with a _data suffix"
        ),
    )
    compile_parser.add_argument(
        "--truncate-weights-after",
        type=int,
        default=None,
        help=(
            "Truncate inline weight initializers after N values and insert "
            '"..." placeholders (default: no truncation)'
        ),
    )
    compile_parser.add_argument(
        "--large-temp-threshold",
        type=int,
        default=1024,
        dest="large_temp_threshold_bytes",
        help=(
            "Move temporary buffers larger than this byte threshold off the "
            "stack into the storage of --large-temp-storage (default: one "
            "pool, static below 1 GiB); smaller buffers stay on "
            "the stack (default: 1024; "
            "set to 0 to keep all temporaries on the stack)"
        ),
    )
    compile_parser.add_argument(
        "--large-temp-storage",
        choices=LARGE_TEMP_STORAGE_CHOICES,
        default=DEFAULT_LARGE_TEMP_STORAGE,
        help=(
            "Storage of temporaries above --large-temp-threshold: "
            "auto-pool (static-pool, or malloc-pool from a pool of 1 GiB on), "
            "static-pool (one static array for the program's lifetime, no "
            "allocator; temporaries get planned offsets in it and share "
            "memory when their uses do not overlap, runtime-sized ones get "
            "the room of their --input-dim bounds), malloc-pool (the same "
            "pool, allocated by <model>_load() and freed by "
            "<model>_unload()), static (one static buffer each), malloc "
            "(allocated and freed on every call) or malloc-scoped (like "
            "malloc, but each one is allocated right before its first use "
            "and freed right after its last one). Runtime-sized temporaries "
            "without a bound always use malloc (default: %(default)s)"
        ),
    )
    compile_parser.add_argument(
        "--large-weight-threshold",
        type=int,
        default=100 * 1024,
        help=(
            "Store weights in a binary file once the cumulative byte size "
            "exceeds this threshold (default: 102400; set to 0 to disable)"
        ),
    )
    add_restrict_flags(compile_parser)
    add_share_node_functions_flag(compile_parser)
    add_tensor_views_flag(compile_parser)
    add_inline_node_functions_flag(compile_parser)
    add_fp32_accumulation_strategy_flag(compile_parser)
    add_fp16_accumulation_strategy_flag(compile_parser)
    add_runtime_compat_flag(compile_parser)
    add_explicit_padding_flag(compile_parser)
    add_sequence_shape_hint_flag(compile_parser)
    add_input_dim_flag(compile_parser)
    add_image_decoder_libs_flag(compile_parser)
    add_state_pair_flags(compile_parser)
    add_spec_flags(compile_parser)

    verify_parser = subparsers.add_parser(
        "verify",
        help="Compile an ONNX model and verify its outputs against a reference runtime",
    )
    add_color_flag(verify_parser)
    add_verbose_flag(verify_parser)
    verify_parser.add_argument(
        "--model-base-dir",
        "-B",
        type=Path,
        default=None,
        help=(
            "Base directory for resolving the model and test data paths "
            "(example: tool --model-base-dir /data model.onnx --test-data-dir inputs)"
        ),
    )
    verify_parser.add_argument("model", type=Path, help="Path to the ONNX model")
    verify_parser.add_argument(
        "--cc",
        type=str,
        default=None,
        help="C compiler command to build the testbench binary",
    )
    verify_parser.add_argument(
        "--sanitize",
        action="store_true",
        help=(
            "Build the verification binary with sanitizers enabled "
            "(-fsanitize=address,undefined); when set, "
            f"{_ENABLE_SANITIZE_ENV} overrides this flag"
        ),
    )
    verify_parser.add_argument(
        "--verification",
        choices=VERIFICATION_MODES,
        default="global",
        help=(
            "global (default): compare the model outputs with the reference "
            "runtime; segmented: run the model in ONNX Runtime with the "
            "generated values at the outputs of rounding-sensitive nodes "
            "(e.g. DynamicQuantizeLinear), so that a rounding that flips does "
            "not travel on, and compare their inputs and the model outputs; "
            "local: run every node on its own in ONNX Runtime (both also "
            "with --runtime onnx-reference), fed "
            "with the values the generated code computed for its inputs, and "
            "compare only its outputs, so that differences from earlier nodes "
            "do not count again (see docs/verification.md)"
        ),
    )
    verify_parser.add_argument(
        "--per-node-accuracy",
        action="store_true",
        help=(
            "Compare intermediate tensor outputs and print accuracy per node "
            "(runs verification with all tensor node outputs exposed)"
        ),
    )
    verify_parser.add_argument(
        "--truncate-weights-after",
        type=int,
        default=None,
        help=(
            "Truncate inline weight initializers after N values and insert "
            '"..." placeholders (default: no truncation)'
        ),
    )
    verify_parser.add_argument(
        "--large-temp-threshold",
        type=int,
        default=1024,
        dest="large_temp_threshold_bytes",
        help=(
            "Move temporary buffers larger than this byte threshold off the "
            "stack into the storage of --large-temp-storage (default: one "
            "pool, static below 1 GiB); smaller buffers stay on "
            "the stack (default: 1024; "
            "set to 0 to keep all temporaries on the stack)"
        ),
    )
    verify_parser.add_argument(
        "--large-temp-storage",
        choices=LARGE_TEMP_STORAGE_CHOICES,
        default=DEFAULT_LARGE_TEMP_STORAGE,
        help=(
            "Storage of temporaries above --large-temp-threshold: "
            "auto-pool (static-pool, or malloc-pool from a pool of 1 GiB on), "
            "static-pool (one static array for the program's lifetime, no "
            "allocator; temporaries get planned offsets in it and share "
            "memory when their uses do not overlap, runtime-sized ones get "
            "the room of their --input-dim bounds), malloc-pool (the same "
            "pool, allocated by <model>_load() and freed by "
            "<model>_unload()), static (one static buffer each), malloc "
            "(allocated and freed on every call) or malloc-scoped (like "
            "malloc, but each one is allocated right before its first use "
            "and freed right after its last one). Runtime-sized temporaries "
            "without a bound always use malloc (default: %(default)s)"
        ),
    )
    verify_parser.add_argument(
        "--large-weight-threshold",
        type=int,
        default=100 * 1024,
        help=(
            "Store weights in a binary file once the cumulative byte size "
            "exceeds this threshold (default: 102400)"
        ),
    )
    verify_parser.add_argument(
        "--vectors",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Run the testbench on every vector of the reference vector FILE "
            "(emx-onnx-cgen vectors) and compare the outputs with its expected "
            "values within its absolute tolerance, instead of random inputs "
            "and a reference runtime; see docs/reference-vectors.md"
        ),
    )
    verify_parser.add_argument(
        "--test-data-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing input_*.pb files to seed verification inputs "
            "(default: use random testbench inputs)"
        ),
    )
    verify_parser.add_argument(
        "--test-data-inputs-only",
        action="store_true",
        help=(
            "Load input_*.pb from --test-data-dir but ignore output_*.pb and "
            "compare against the selected runtime instead"
        ),
    )
    verify_parser.add_argument(
        "--temp-dir-root",
        type=Path,
        default=None,
        help=(
            "Root directory in which to create a temporary verification "
            "directory (default: system temp dir)"
        ),
    )
    verify_parser.add_argument(
        "--temp-dir",
        type=Path,
        default=None,
        help=(
            "Exact directory to use for temporary verification files "
            "(default: create a temporary directory)"
        ),
    )
    verify_parser.add_argument(
        "--keep-temp-dir",
        action="store_true",
        help="Keep the temporary verification directory (default: delete it)",
    )
    verify_parser.add_argument(
        "--max-ulp",
        type=int,
        default=100,
        help="Maximum allowed ULP difference for floating outputs (default: 100)",
    )
    verify_parser.add_argument(
        "--atol-eps",
        type=float,
        default=1.0,
        help=(
            "Absolute tolerance as a multiple of machine epsilon for ULP checks "
            "(default: 1.0)"
        ),
    )
    verify_parser.add_argument(
        "--runtime",
        choices=RUNTIME_CHOICES,
        default=AUTO,
        help=(
            "Runtime that computes the reference outputs (default: auto; "
            "options: auto, onnxruntime, onnx-reference). auto uses the ONNX "
            "reference implementation if every operator is an ONNX operator "
            "and onnxruntime otherwise (e.g. for com.microsoft operators); "
            "onnx-reference also switches to onnxruntime for such models"
        ),
    )
    verify_parser.add_argument(
        "--expected-checksum",
        type=str,
        default=None,
        help=(
            "Expected generated C checksum (sha256). When it matches the "
            "computed checksum, verification exits early with CHECKSUM."
        ),
    )
    add_restrict_flags(verify_parser)
    add_share_node_functions_flag(verify_parser)
    add_tensor_views_flag(verify_parser)
    add_inline_node_functions_flag(verify_parser)
    add_fp32_accumulation_strategy_flag(verify_parser)
    add_fp16_accumulation_strategy_flag(verify_parser)
    add_runtime_compat_flag(verify_parser)
    add_explicit_padding_flag(verify_parser)
    add_sequence_shape_hint_flag(verify_parser)
    add_input_dim_flag(verify_parser)
    add_image_decoder_libs_flag(verify_parser)
    add_state_pair_flags(verify_parser)
    add_spec_flags(verify_parser)

    vectors_parser = subparsers.add_parser(
        "vectors",
        help=(
            "Write reference vectors (inputs with the expected outputs of the "
            "reference runtime) for the model function"
        ),
    )
    add_color_flag(vectors_parser)
    vectors_parser.add_argument(
        "--model-base-dir",
        "-B",
        type=Path,
        default=None,
        help="Base directory for resolving the model path",
    )
    vectors_parser.add_argument("model", type=Path, help="Path to the ONNX model")
    vectors_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Vector file (default: <model stem>_vectors.json next to the model)",
    )
    vectors_parser.add_argument(
        "--model-name",
        type=str,
        default="model",
        help="Name of the model function, as for compile (default: model)",
    )
    vectors_parser.add_argument(
        "--spec-id-prefix",
        type=str,
        default=None,
        help=(
            "Prefix of the need IDs, as for --spec-out (default: the model "
            "metadata com.emmtrix.spec.id_prefix, else the model name)"
        ),
    )
    vectors_parser.add_argument(
        "--runtime",
        choices=RUNTIME_CHOICES,
        default=AUTO,
        help=(
            "Runtime that computes the expected outputs, as for verify "
            "(default: auto: onnx-reference, onnxruntime for operators "
            "outside the ONNX domains)"
        ),
    )
    vectors_parser.add_argument(
        "--count",
        type=int,
        default=64,
        help=(
            "Number of random candidates besides the edge vectors, from "
            "which the vectors are selected (default: 64)"
        ),
    )
    vectors_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the random candidates and of the fault sample (default: 0)",
    )
    vectors_parser.add_argument(
        "--max-faults",
        type=int,
        default=2000,
        help=(
            "Seeded weight faults (and Relu states) the selection uses at most, "
            "a seeded sample above; 0 writes every candidate without a "
            "selection (default: 2000)"
        ),
    )
    vectors_parser.add_argument(
        "--min-hits",
        type=int,
        default=1,
        help=("Selected vectors that find each fault the candidates find (default: 1)"),
    )
    vectors_parser.add_argument(
        "--fault-delta",
        type=float,
        default=0.01,
        help=("A seeded fault scales one weight element by 1 + DELTA (default: 0.01)"),
    )
    vectors_parser.add_argument(
        "--real",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Real inputs as further candidates: an .npz file with one array "
            "per graph input (for one input also a .npy file or an ONNX "
            "tensor file, .pb or .pbtxt), the samples along the first axis; "
            "or a directory of ONNX test data sets "
            "(test_data_set_*/input_<k>.pb), one sample per set; those "
            "outside the range are dropped"
        ),
    )
    vectors_parser.add_argument(
        "--real-count",
        type=int,
        default=64,
        help="Real inputs used at most, a seeded sample above (default: 64)",
    )
    vectors_parser.add_argument(
        "--real-per-class",
        type=int,
        default=1,
        help=(
            "For a classifier, real inputs per class with a clear decision "
            "that are always selected (default: 1)"
        ),
    )
    vectors_parser.add_argument(
        "--range",
        dest="value_range",
        type=str,
        default=None,
        metavar="[LOW..HIGH]",
        help=(
            "Range of the input elements, for the graph inputs without "
            "com.emmtrix.spec.range"
        ),
    )
    vectors_parser.add_argument(
        "--tolerance",
        type=str,
        default=None,
        help=(
            "Absolute tolerance, for a model without "
            "com.emmtrix.spec.reference_tolerance_abs"
        ),
    )
    vectors_parser.add_argument(
        "--input-dim",
        action="append",
        default=[],
        type=_parse_input_dim_arg,
        help=(
            "Pin a dynamic input dimension, as for compile (--input-dim batch=1, "
            "--input-dim images:0=1); the vectors hold for the C code compiled "
            "with the same options. Every input dimension must end up fixed. "
            "Repeatable."
        ),
    )
    return parser


def _parse_state_pair_arg(value: str) -> str:
    try:
        parse_state_pairs([value])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _state_pairs(
    args: argparse.Namespace, model: onnx.ModelProto
) -> tuple[StatePair, ...]:
    requested = parse_state_pair_args(
        getattr(args, "state_pair", None),
        disabled=getattr(args, "no_state_pairs", False),
    )
    return resolve_state_pairs(requested, model)


def _state_steps(args: argparse.Namespace) -> int:
    return int(getattr(args, "state_steps", 3))


def _parse_image_decoder_libs_arg(value: str) -> tuple[str, ...]:
    try:
        return parse_image_decoder_libs(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _resolve_with_base_dir(base_dir: Path, path: Path) -> Path:
    if path.is_absolute():
        return path
    return Path(os.path.normpath(os.path.join(base_dir, path)))


def _apply_base_dir(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    model_base_dir: Path | None = args.model_base_dir
    if model_base_dir is None:
        return
    if not model_base_dir.exists() or not model_base_dir.is_dir():
        parser.error(
            f"--model-base-dir {model_base_dir} does not exist or is not a directory"
        )
    path_fields = ("model", "test_data_dir", "vectors", "real")
    for field in path_fields:
        value = getattr(args, field, None)
        if value is None:
            continue
        if not isinstance(value, Path):
            continue
        setattr(args, field, _resolve_with_base_dir(model_base_dir, value))


def _check_spec_flags(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    vectors = getattr(args, "reference_vectors", None)
    if vectors is None:
        return
    if getattr(args, "spec_out", None) is None:
        parser.error("--reference-vectors requires --spec-out")
    if not vectors.strip():
        parser.error("--reference-vectors requires a non-empty PATH")


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.command_line = _format_command_line(argv)
    _apply_base_dir(args, parser)
    _check_spec_flags(args, parser)

    if args.command == "compile":
        return _handle_compile(args)
    if args.command == "vectors":
        return _handle_vectors(args)
    if args.command == "verify":
        return _handle_verify(args)
    parser.error(f"Unknown command {args.command}")
    return 1


def _handle_vectors(args: argparse.Namespace) -> int:
    reporter = _VerifyReporter(color_mode=args.color)
    model_path: Path = args.model
    output_path: Path = args.output or model_path.with_name(
        f"{model_path.stem}_vectors.json"
    )
    options = VectorOptions(
        model_name=args.model_name,
        id_prefix=args.spec_id_prefix,
        runtime=args.runtime,
        count=args.count,
        seed=args.seed,
        max_faults=args.max_faults,
        min_hits=args.min_hits,
        fault_delta=args.fault_delta,
        real=args.real,
        real_count=args.real_count,
        real_per_class=args.real_per_class,
        value_range=args.value_range,
        tolerance=args.tolerance,
        input_dims=tuple(args.input_dim),
    )
    try:
        vectors = build_reference_vectors(model_path, options)
    except (CompilerError, OSError) as exc:
        reporter.result(str(exc), ok=False)
        return 1
    for note in vectors.notes:
        reporter.note(note)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(vectors.to_json(), encoding="utf-8")
    reporter.result(f"Wrote {vectors.vector_count} vectors to {output_path}", ok=True)
    return 0


def _handle_compile(args: argparse.Namespace) -> int:
    reporter = _VerifyReporter(color_mode=args.color)
    model_path: Path = args.model
    output_path: Path = args.output or model_path.with_suffix(".c")
    model_name = args.model_name or "model"
    if args.testbench_file:
        args.emit_testbench = True
    compile_result = _compile_model(args, reporter=reporter)
    if compile_result.error:
        reporter.info("")
        reporter.result(compile_result.error, ok=False)
        return 1
    generated = compile_result.generated
    testbench = compile_result.testbench
    data_source = compile_result.data_source
    weight_data = compile_result.weight_data

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(generated or "", encoding="utf-8")
    if testbench is not None:
        testbench_path = _resolve_testbench_output_path(
            output_path, args.testbench_file
        )
        if args.testbench_file:
            testbench_decls = _compile_testbench_declarations(args, reporter=reporter)
            testbench_path.write_text(
                _wrap_separate_testbench_source(testbench_decls, testbench),
                encoding="utf-8",
            )
        else:
            # Embedded testbench: no separate file.
            pass
    if data_source is not None:
        data_path = output_path.with_name(
            f"{output_path.stem}_data{output_path.suffix}"
        )
        data_path.write_text(data_source, encoding="utf-8")
    if weight_data is not None:
        weights_path = output_path.with_name(f"{model_name}.bin")
        weights_path.write_bytes(weight_data)
    if compile_result.support_files:
        for header, text in sorted(compile_result.support_files.items()):
            output_path.with_name(header).write_text(text, encoding="utf-8")
    if compile_result.unit_spec is not None:
        _write_unit_spec(args.spec_out, compile_result.unit_spec)
    if compile_result.api_header is not None:
        args.header_out.parent.mkdir(parents=True, exist_ok=True)
        args.header_out.write_text(compile_result.api_header, encoding="utf-8")
    if compile_result.shape_inference_json is not None:
        shape_json_path: Path = args.shape_inference_json
        shape_json_path.parent.mkdir(parents=True, exist_ok=True)
        shape_json_path.write_text(
            compile_result.shape_inference_json, encoding="utf-8"
        )
    return 0


@dataclass(frozen=True)
class _CompileModelResult:
    generated: str | None = None
    testbench: str | None = None
    data_source: str | None = None
    weight_data: bytes | None = None
    support_files: dict[str, str] | None = None
    shape_inference_json: str | None = None
    unit_spec: UnitSpec | None = None
    api_header: str | None = None
    error: str | None = None


def _compile_model(
    args: argparse.Namespace,
    *,
    reporter: _VerifyReporter | None = None,
) -> _CompileModelResult:
    model_path: Path = args.model
    model_name = args.model_name or "model"
    active_reporter = reporter or _NullVerifyReporter()
    sequence_element_shapes = _sequence_element_shape_map(args)
    load_started = active_reporter.start_step(f"Loading model {model_path.name}")
    timings: dict[str, float] = {}
    try:
        model, model_checksum = _load_model_and_checksum(model_path)
        active_reporter.step_ok(load_started)
    except OSError as exc:
        active_reporter.step_fail(str(exc))
        return _CompileModelResult(error=str(exc))
    operators = _collect_model_operators(model)
    opset_version = _model_opset_version(model)
    dynamic_input_dims = collect_dynamic_input_dims(model)
    try:
        fixed_input_dims = _apply_input_overrides(model, args)
    except ValueError as exc:
        return _CompileModelResult(error=str(exc))
    _report_model_details(
        active_reporter,
        model_path=model_path,
        model_checksum=model_checksum,
        operators=operators,
        opset_version=opset_version,
        node_count=len(model.graph.node),
        initializer_count=len(model.graph.initializer),
        input_count=len(model.graph.input),
        output_count=len(model.graph.output),
        dynamic_input_dims=dynamic_input_dims,
        fixed_input_dims=fixed_input_dims,
    )
    active_reporter.info("")
    codegen_started = active_reporter.start_step("Generating C code")
    header_out: Path | None = getattr(args, "header_out", None)
    try:
        separate_testbench = bool(args.testbench_file)
        options = CompilerOptions(
            dim_param_upper_bounds=_input_dim_overrides(args).upper_bounds,
            dim_param_lower_bounds=_input_dim_overrides(args).lower_bounds,
            model_name=model_name,
            emit_testbench=args.emit_testbench and not separate_testbench,
            testbench_output_format=args.testbench_output_format,
            command_line=args.command_line,
            model_checksum=model_checksum,
            restrict_arrays=args.restrict_arrays,
            share_node_functions=args.share_node_functions,
            tensor_views=args.tensor_views,
            inline_node_functions=args.inline_node_functions,
            fp32_accumulation_strategy=args.fp32_accumulation_strategy,
            fp16_accumulation_strategy=args.fp16_accumulation_strategy,
            replicate_ort_bugs=args.replicate_ort_bugs,
            explicit_padding=args.explicit_padding,
            sequence_element_shapes=sequence_element_shapes,
            image_decoder_libs=args.image_decoder_libs,
            truncate_weights_after=args.truncate_weights_after,
            large_temp_threshold_bytes=args.large_temp_threshold_bytes,
            large_temp_storage=args.large_temp_storage,
            state_storage=args.state_storage,
            weight_storage=args.weight_storage,
            large_weight_threshold=args.large_weight_threshold,
            state_pairs=_state_pairs(args, model),
            state_testbench=StateTestbenchData(steps=_state_steps(args)),
            api_header=header_out.name if header_out is not None else None,
            timings=timings,
        )
        compiler = Compiler(options)
        unit_spec = None
        api_header = None
        if args.spec_out is not None or header_out is not None:
            compiled = compiler.compile_with_binding(
                model, data_file=bool(args.emit_data_file)
            )
            generated = compiled.source
            data_source = compiled.data_source
            weight_data = compiled.weight_data
            binding = compiled.binding
            if args.spec_out is not None:
                unit_spec = _build_unit_spec(
                    args, model, binding, model_name, model_path, model_checksum
                )
            if header_out is not None:
                api_header = build_api_header(
                    generated,
                    binding,
                    model,
                    HeaderOptions(
                        file_name=header_out.name,
                        c_file_name=(args.output or model_path.with_suffix(".c")).name,
                        model_name=model_name,
                        class_macro_prefix=args.class_macro_prefix,
                    ),
                    unit_spec.content.needs if unit_spec is not None else (),
                )
        elif args.emit_data_file:
            generated, data_source, weight_data = (
                compiler.compile_with_data_file_and_weight_data(model)
            )
        else:
            generated, weight_data = compiler.compile_with_weight_data(model)
            data_source = None
        testbench = None
        if separate_testbench:
            testbench = compiler.compile_testbench(model)
        shape_inference_json = None
        if getattr(args, "shape_inference_json", None) is not None:
            report = compiler.shape_inference_report(model)
            shape_inference_json = json.dumps(report, indent=2) + "\n"
        active_reporter.step_ok(codegen_started)
        if args.verbose:
            _report_codegen_timings(active_reporter, timings=timings)
    except (
        CodegenError,
        ShapeInferenceError,
        UnsupportedOpError,
        UnitSpecError,
    ) as exc:
        active_reporter.step_fail(str(exc))
        return _CompileModelResult(error=str(exc))
    if unit_spec is not None:
        for warning in unit_spec.warnings:
            active_reporter.note(f"Unit spec: {warning}")
    support_files: dict[str, str] | None = None
    if model_uses_image_decoder(model):
        plan = resolve_image_decoder_plan(args.image_decoder_libs)
        support_files = {
            header: support_header_text(header) for header in plan.support_headers
        }
        build_hints = [f"-l{name}" for name in plan.link_libraries]
        if build_hints:
            active_reporter.info(
                "  ImageDecoder link libraries required: " + " ".join(build_hints)
            )
    output_path: Path = args.output or model_path.with_suffix(".c")
    artifacts = [(str(output_path), len(generated.encode("utf-8")))]
    if testbench is not None:
        testbench_path = _resolve_testbench_output_path(
            output_path, args.testbench_file
        )
        if args.testbench_file:
            testbench_decls = _compile_testbench_declarations(args, reporter=reporter)
            wrapped_testbench = _wrap_separate_testbench_source(
                testbench_decls, testbench
            )
            artifacts.append(
                (str(testbench_path), len(wrapped_testbench.encode("utf-8")))
            )
    if data_source is not None:
        data_path = output_path.with_name(
            f"{output_path.stem}_data{output_path.suffix}"
        )
        artifacts.append((str(data_path), len(data_source.encode("utf-8"))))
    if weight_data is not None:
        weights_path = output_path.with_name(f"{model_name}.bin")
        artifacts.append((str(weights_path), len(weight_data)))
    if support_files:
        for header, text in sorted(support_files.items()):
            artifacts.append(
                (str(output_path.with_name(header)), len(text.encode("utf-8")))
            )
    if shape_inference_json is not None:
        artifacts.append(
            (str(args.shape_inference_json), len(shape_inference_json.encode("utf-8")))
        )
    if unit_spec is not None:
        for path, text in _unit_spec_files(args.spec_out, unit_spec):
            artifacts.append((str(path), len(text.encode("utf-8"))))
    if api_header is not None:
        artifacts.append((str(header_out), len(api_header.encode("utf-8"))))
    _report_generated_artifacts(active_reporter, artifacts=artifacts)
    _report_memory(active_reporter, generated)
    active_reporter.info(
        f"  Generated checksum (sha256): {_generated_checksum(generated)}"
    )
    return _CompileModelResult(
        generated=generated,
        testbench=testbench,
        data_source=data_source,
        weight_data=weight_data,
        support_files=support_files,
        shape_inference_json=shape_inference_json,
        unit_spec=unit_spec,
        api_header=api_header,
    )


def _build_unit_spec(
    args: argparse.Namespace,
    model: onnx.ModelProto,
    binding: BindingManifest,
    model_name: str,
    model_path: Path,
    model_checksum: str,
) -> UnitSpec:
    """The unit spec (--spec-out) of the model as compiled."""
    return build_unit_spec(
        model,
        binding,
        SpecOptions(
            model_name=model_name,
            source_model=_source_model(model, model_path, model_checksum),
            id_prefix=args.spec_id_prefix,
            reference_vectors=args.reference_vectors,
        ),
    )


def _source_model(model: onnx.ModelProto, model_path: Path, model_checksum: str) -> str:
    """The ONNX file and its external data files with their SHA-256 hashes.

    The import reads external data relative to the working directory
    (``numpy_helper.to_array`` without a base directory), so the hashes are
    of the files found there.
    """
    files = [f"{model_path.name} sha256:{model_checksum}"]
    for location in _external_data_locations(model):
        digest = hashlib.sha256(Path(location).read_bytes()).hexdigest()
        files.append(f"{location} sha256:{digest}")
    return ", ".join(files)


def _external_data_locations(model: onnx.ModelProto) -> list[str]:
    """The external data files of the model's tensors, in order of first use."""
    locations: dict[str, None] = {}

    def visit_tensor(tensor: onnx.TensorProto) -> None:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            return
        for entry in tensor.external_data:
            if entry.key == "location":
                locations.setdefault(entry.value)

    def visit_graph(graph: onnx.GraphProto) -> None:
        for tensor in graph.initializer:
            visit_tensor(tensor)
        for sparse in graph.sparse_initializer:
            visit_tensor(sparse.values)
            visit_tensor(sparse.indices)
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.HasField("t"):
                    visit_tensor(attribute.t)
                for tensor in attribute.tensors:
                    visit_tensor(tensor)
                if attribute.HasField("sparse_tensor"):
                    visit_tensor(attribute.sparse_tensor.values)
                    visit_tensor(attribute.sparse_tensor.indices)
                if attribute.HasField("g"):
                    visit_graph(attribute.g)
                for subgraph in attribute.graphs:
                    visit_graph(subgraph)

    visit_graph(model.graph)
    return list(locations)


def _unit_spec_files(base: Path, unit_spec: UnitSpec) -> tuple[tuple[Path, str], ...]:
    return (
        (base.with_name(base.name + ".json"), unit_spec.to_json()),
        (base.with_name(base.name + ".rst"), unit_spec.to_rst()),
    )


def _write_unit_spec(base: Path, unit_spec: UnitSpec) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for path, text in _unit_spec_files(base, unit_spec):
        path.write_text(text, encoding="utf-8")


def _compile_testbench_declarations(
    args: argparse.Namespace,
    *,
    reporter: _VerifyReporter | None = None,
) -> str:
    model_path: Path = args.model
    model_name = args.model_name or "model"
    active_reporter = reporter or _NullVerifyReporter()
    sequence_element_shapes = _sequence_element_shape_map(args)
    try:
        model, _model_checksum = _load_model_and_checksum(model_path)
    except OSError as exc:
        raise CodegenError(str(exc)) from exc
    try:
        _apply_input_overrides(model, args)
    except ValueError as exc:
        raise CodegenError(str(exc)) from exc
    try:
        state_pairs = _state_pairs(args, model)
    except CodegenError as exc:
        active_reporter.step_fail(str(exc))
        raise
    options = CompilerOptions(
        dim_param_upper_bounds=_input_dim_overrides(args).upper_bounds,
        dim_param_lower_bounds=_input_dim_overrides(args).lower_bounds,
        model_name=model_name,
        emit_testbench=False,
        command_line=args.command_line,
        model_checksum=None,
        state_pairs=state_pairs,
        restrict_arrays=args.restrict_arrays,
        share_node_functions=args.share_node_functions,
        tensor_views=args.tensor_views,
        inline_node_functions=args.inline_node_functions,
        fp32_accumulation_strategy=args.fp32_accumulation_strategy,
        fp16_accumulation_strategy=args.fp16_accumulation_strategy,
        replicate_ort_bugs=args.replicate_ort_bugs,
        explicit_padding=args.explicit_padding,
        sequence_element_shapes=sequence_element_shapes,
        image_decoder_libs=args.image_decoder_libs,
        truncate_weights_after=args.truncate_weights_after,
        large_temp_threshold_bytes=args.large_temp_threshold_bytes,
        large_temp_storage=args.large_temp_storage,
        state_storage=args.state_storage,
        weight_storage=args.weight_storage,
        large_weight_threshold=args.large_weight_threshold,
        testbench_optional_inputs=None,
        timings=None,
    )
    compiler = Compiler(options)
    try:
        return compiler.compile_testbench_declarations(model)
    except (CodegenError, ShapeInferenceError, UnsupportedOpError) as exc:
        active_reporter.step_fail(str(exc))
        raise


def _wrap_separate_testbench_source(declarations: str, testbench_source: str) -> str:
    preamble = "\n".join(
        [
            "/* Testbench (separate translation unit). */",
            "#include <stdint.h>",
            "#include <stdbool.h>",
            "#include <stdio.h>",
            "#include <math.h>",
            "#include <float.h>",
            "#include <string.h>",
            "",
            "#ifndef idx_t",
            "#define idx_t int32_t",
            "#endif",
            "#ifndef EMX_STRING_MAX_LEN",
            "#define EMX_STRING_MAX_LEN 256",
            "#endif",
            "#ifndef EMX_SEQUENCE_MAX_LEN",
            "#define EMX_SEQUENCE_MAX_LEN 32",
            "#endif",
            "",
            declarations.rstrip(),
            "",
        ]
    )
    return f"{preamble}\n{testbench_source}"


def _resolve_testbench_output_path(output_path: Path, testbench_file: str) -> Path:
    requested = Path(testbench_file)
    if not requested.suffix:
        requested = requested.with_suffix(output_path.suffix)
    if requested.is_absolute():
        return requested
    return output_path.with_name(str(requested))


def _resolve_compiler(cc: str | None, prefer_ccache: bool = False) -> list[str] | None:
    def maybe_prefix_ccache(tokens: list[str]) -> list[str]:
        if not prefer_ccache:
            return tokens
        ccache = shutil.which("ccache")
        if not ccache:
            return tokens
        return [ccache, *tokens]

    def resolve_tokens(tokens: list[str]) -> list[str] | None:
        if not tokens:
            return None
        if shutil.which(tokens[0]):
            return tokens
        for token in reversed(tokens):
            if shutil.which(token):
                return [token]
        return None

    if cc:
        return resolve_tokens(shlex.split(cc))
    env_cc = os.environ.get("CC")
    if env_cc:
        return resolve_tokens(shlex.split(env_cc))
    for candidate in ("cc", "gcc", "clang"):
        if shutil.which(candidate):
            return maybe_prefix_ccache([candidate])
    return None


def _handle_verify(args: argparse.Namespace) -> int:
    reporter = _VerifyReporter(color_mode=args.color)
    (
        success_message,
        error,
        _operators,
        _opset_version,
        generated_checksum,
    ) = _verify_model(args, reporter=reporter)
    if error is not None:
        reporter.flush_deferred()
        reporter.info("")
        reporter.result(error, ok=False)
        return 1
    reporter.flush_deferred()
    if success_message:
        reporter.info("")
        reporter.result(success_message, ok=True)
    return 0


def _augment_model_with_tensor_node_outputs(
    model: onnx.ModelProto,
    graph: Any,
) -> onnx.ModelProto:
    augmented = onnx.ModelProto()
    augmented.CopyFrom(model)
    existing_output_names = {output.name for output in augmented.graph.output}
    top_level_output_names = {
        output_name
        for node in augmented.graph.node
        for output_name in node.output
        if output_name
    }
    value_by_name = {
        value.name: value
        for value in (*graph.values, *graph.outputs)
        if isinstance(value.type, TensorType)
    }
    for node in graph.nodes:
        for output_name in node.outputs:
            if not output_name or output_name in existing_output_names:
                continue
            if output_name not in top_level_output_names:
                continue
            value = value_by_name.get(output_name)
            if value is None:
                continue
            dims: list[int | str | None] = []
            for index, dim in enumerate(value.type.shape):
                dim_param = None
                if index < len(value.type.dim_params):
                    dim_param = value.type.dim_params[index]
                if dim_param:
                    dims.append(dim_param)
                else:
                    dims.append(int(dim) if dim is not None else None)
            elem_type = onnx.helper.np_dtype_to_tensor_dtype(value.type.dtype.np_dtype)
            value_info = onnx.helper.make_tensor_value_info(
                output_name,
                elem_type,
                dims,
            )
            augmented.graph.output.append(value_info)
            existing_output_names.add(output_name)
    return augmented


def _exposes_node_outputs(args: argparse.Namespace) -> bool:
    """Whether verify needs the intermediate tensors of the generated code."""
    return args.per_node_accuracy or args.verification != "global"


def _report_model_outputs(
    reporter: _VerifyReporter,
    args: argparse.Namespace,
    *,
    decoded_outputs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    output_dtypes: Mapping[str, ScalarType],
    original_output_names: Sequence[str],
) -> None:
    """The global result, for information next to a local or segmented one."""
    global_ulp = 0
    for name in original_output_names:
        pair = decoded_outputs.get(name)
        dtype = output_dtypes.get(name)
        if pair is None or dtype is None or not dtype.is_float:
            continue
        kind, value, _ = _compare_numeric_outputs(
            *pair, dtype=dtype, atol_eps=args.atol_eps
        )
        if kind == "ulp":
            global_ulp = max(global_ulp, int(value))
    reporter.info(f"  Model outputs (not used for the result): max ULP {global_ulp}")


def _tensor_compare_fn(
    args: argparse.Namespace, output_dtypes: Mapping[str, ScalarType]
) -> Callable[[np.ndarray, np.ndarray, str], tuple[str, float, bool]]:
    """Compares one tensor like a model output: (metric kind, max, failed)."""

    def compare(
        actual: np.ndarray, reference: np.ndarray, name: str
    ) -> tuple[str, float, bool]:
        dtype = output_dtypes[name]
        reference = reference.astype(dtype.np_dtype, copy=False)
        if actual.shape != reference.shape:
            return "abs", float("inf"), True
        if not _supports_numeric_output_comparison(dtype):
            mismatch = _first_exact_mismatch(actual, reference)
            return "abs", 0 if mismatch is None else 1, mismatch is not None
        kind, value, _ = _compare_numeric_outputs(
            actual, reference, dtype=dtype, atol_eps=args.atol_eps
        )
        failed = value > args.max_ulp if kind == "ulp" else value > 0
        return kind, value, failed

    return compare


def _report_node_checks(reporter: _VerifyReporter, result: Any) -> None:
    """Tolerated, unchecked and failing nodes of a LocalVerification."""
    if result.tolerated:
        reporter.info(
            f"    Tolerated (not counted as failures): {len(result.tolerated)} "
            "outputs (rounding ties of rounding-sensitive nodes, MatMul sums "
            "within their accumulation error bound)"
        )
        for tolerated in result.tolerated[:10]:
            metric = "ULP" if tolerated.metric_kind == "ulp" else "abs diff"
            reporter.info(
                f"      {tolerated.node_name} [{tolerated.op_type}] "
                f"{tolerated.output_name}: max {metric} {tolerated.max_value} "
                f"({tolerated.tolerated})"
            )
    if result.skipped:
        reporter.info(f"    Not checked: {len(result.skipped)} nodes")
        for skipped in result.skipped[:10]:
            reporter.info(
                f"      {skipped.node_name} [{skipped.op_type}]: {skipped.reason}"
            )
    for failure in result.failures[:20]:
        metric = "ULP" if failure.metric_kind == "ulp" else "abs diff"
        reporter.info(
            f"    {failure.node_name} [{failure.op_type}] {failure.output_name}: "
            f"max {metric} {failure.max_value}"
        )


def _verify_nodes_locally(
    reporter: _VerifyReporter,
    args: argparse.Namespace,
    *,
    reference_model: onnx.ModelProto,
    inputs: Mapping[str, Any],
    decoded_outputs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    output_dtypes: Mapping[str, ScalarType],
    original_output_names: Sequence[str],
) -> tuple[str | None, str | None]:
    """--verification local: (success message, error) of the node checks."""
    from .local_verification import verify_locally

    _report_model_outputs(
        reporter,
        args,
        decoded_outputs=decoded_outputs,
        output_dtypes=output_dtypes,
        original_output_names=original_output_names,
    )
    started = reporter.start_step(
        f"  Comparing nodes locally [--max-ulp={args.max_ulp}]"
    )
    result = verify_locally(
        reference_model,
        inputs,
        {name: pair[0] for name, pair in decoded_outputs.items()},
        _tensor_compare_fn(args, output_dtypes),
    )
    failures = result.failures
    summary = (
        f"{result.checked_nodes} nodes, max ULP {int(result.max_of('ulp'))}, "
        f"max abs diff {result.max_of('abs')}"
    )
    if result.skipped:
        summary += f", {len(result.skipped)} not checked"
    if failures or result.checked_nodes == 0:
        reporter.step_fail(f"{len(failures)} outputs out of tolerance")
    else:
        reporter.step_ok(started)
    reporter.info(f"    Checked: {summary}")
    _report_node_checks(reporter, result)
    if result.checked_nodes == 0:
        return None, (
            "Local verification checked no node: ONNX Runtime ran none of "
            "them on its own (see 'Not checked'). Hint: use --verification "
            "global."
        )
    if failures:
        first = failures[0]
        return None, (
            f"Out of tolerance locally: {len(failures)} node outputs, first "
            f"{first.node_name} [{first.op_type}]"
        )
    return f"OK (local: {summary})", None


def _verify_segments(
    reporter: _VerifyReporter,
    args: argparse.Namespace,
    *,
    reference_model: onnx.ModelProto,
    inputs: Mapping[str, Any],
    decoded_outputs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    output_dtypes: Mapping[str, ScalarType],
    original_output_names: Sequence[str],
) -> tuple[str | None, str | None]:
    """--verification segmented: (success message, error)."""
    from .segmented_verification import verify_segmented

    _report_model_outputs(
        reporter,
        args,
        decoded_outputs=decoded_outputs,
        output_dtypes=output_dtypes,
        original_output_names=original_output_names,
    )
    started = reporter.start_step(
        f"  Comparing segments between rounding-sensitive nodes "
        f"[--max-ulp={args.max_ulp}]"
    )
    try:
        result = verify_segmented(
            reference_model,
            inputs,
            {name: pair[0] for name, pair in decoded_outputs.items()},
            _tensor_compare_fn(args, output_dtypes),
            output_names=original_output_names,
        )
    except Exception as exc:  # ORT rejects the cut model
        message = str(exc).strip().splitlines()[0] if str(exc).strip() else "error"
        reporter.step_fail(message)
        return None, (
            f"onnxruntime failed to run the segments of the model: {message}. "
            "Hint: use --verification local."
        )
    summary = (
        f"{result.cut_nodes} cut nodes, {len(result.tensors)} tensors, "
        f"max ULP {int(result.max_of('ulp'))}, max abs diff {result.max_of('abs')}"
    )
    if result.kept:
        summary += f", {len(result.kept)} kept in their segment"
    failures = result.failures
    node_failures = result.nodes.failures
    if result.failed:
        reporter.step_fail(
            f"{len(failures) + len(node_failures)} tensors out of tolerance"
        )
    else:
        reporter.step_ok(started)
    reporter.info(f"    Checked: {summary}")
    if result.kept:
        reporter.info(
            f"    Kept in their segment (ONNX Runtime cannot check them on "
            f"their own): {len(result.kept)} nodes"
        )
        for kept in result.kept[:10]:
            reporter.info(f"      {kept.node_name} [{kept.op_type}]: {kept.reason}")
    _report_node_checks(reporter, result.nodes)
    for failure in failures[:20]:
        metric = "ULP" if failure.metric_kind == "ulp" else "abs diff"
        producer = (
            f" (from {failure.producer} [{failure.op_type}])"
            if failure.producer
            else ""
        )
        reporter.info(f"    {failure.name}{producer}: max {metric} {failure.max_value}")
    if failures:
        first = failures[0]
        where = f" from {first.producer} [{first.op_type}]" if first.producer else ""
        return None, (
            f"Out of tolerance in the segments: {len(failures)} tensors, first "
            f"{first.name}{where}. Hint: --verification local names the node "
            "that computes something else."
        )
    if node_failures:
        first = node_failures[0]
        return None, (
            f"Out of tolerance at the cut nodes: {len(node_failures)} node "
            f"outputs, first {first.node_name} [{first.op_type}]"
        )
    return f"OK (segmented: {summary})", None


def _report_per_node_accuracy(
    reporter: _VerifyReporter,
    *,
    graph: Any,
    decoded_outputs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    output_dtypes: Mapping[str, ScalarType],
    atol_eps: float,
    max_ulp_limit: int,
) -> None:
    producer_by_output: dict[str, int] = {}
    for node_index, node in enumerate(graph.nodes):
        for output_name in node.outputs:
            if output_name:
                producer_by_output[output_name] = node_index

    node_dependencies: dict[int, set[int]] = {
        index: set() for index, _ in enumerate(graph.nodes)
    }
    for node_index, node in enumerate(graph.nodes):
        for input_name in node.inputs:
            if not input_name:
                continue
            producer_index = producer_by_output.get(input_name)
            if producer_index is None:
                continue
            if producer_index != node_index:
                node_dependencies[node_index].add(producer_index)

    reporter.info("Per-node accuracy:")
    compared_nodes = 0
    node_failed: dict[int, bool] = {}
    node_max_ulp: dict[int, int] = {}
    node_max_abs: dict[int, float | int] = {}
    for node_index, node in enumerate(graph.nodes):
        compared_output_names = [
            output_name
            for output_name in node.outputs
            if output_name in decoded_outputs
        ]
        if not compared_output_names:
            continue
        compared_nodes += 1
        node_has_failure = False
        node_peak_ulp = 0
        node_peak_abs: float | int = 0
        node_name = node.name or f"node_{node_index}"
        reporter.info(f"    {node_name} [{node.op_type}]")
        for output_name in compared_output_names:
            actual, reference = decoded_outputs[output_name]
            scalar_type = output_dtypes[output_name]
            reporter.start_step(f"      {output_name}")
            metric_kind, output_max, _ = _compare_numeric_outputs(
                actual,
                reference,
                dtype=scalar_type,
                atol_eps=atol_eps,
            )
            if metric_kind == "ulp":
                output_max_ulp = int(output_max)
                if output_max_ulp > node_peak_ulp:
                    node_peak_ulp = output_max_ulp
                if output_max_ulp > max_ulp_limit:
                    node_has_failure = True
                    reporter.step_fail(f"max ULP {output_max_ulp}")
                else:
                    reporter.step_ok_detail(f"max ULP {output_max_ulp}")
            else:
                output_max_abs = output_max
                if output_max_abs > node_peak_abs:
                    node_peak_abs = output_max_abs
                if output_max_abs > 0:
                    node_has_failure = True
                    reporter.step_fail(f"max abs diff {output_max_abs}")
                else:
                    reporter.step_ok_detail("max abs diff 0")
        node_failed[node_index] = node_has_failure
        node_max_ulp[node_index] = node_peak_ulp
        node_max_abs[node_index] = node_peak_abs
    if compared_nodes == 0:
        reporter.note("Per-node accuracy: no tensor node outputs were comparable.")
        return

    failing_nodes = {node_index for node_index, failed in node_failed.items() if failed}
    if not failing_nodes:
        reporter.info("Suspects: none (no failing nodes).")
        return

    suspects = [
        node_index
        for node_index in sorted(failing_nodes)
        if not any(parent in failing_nodes for parent in node_dependencies[node_index])
    ]
    if not suspects:
        reporter.info(
            "Suspects: none (every failing node depends on earlier failing nodes)."
        )
        return

    failing_children: dict[int, set[int]] = {
        node_index: set() for node_index in failing_nodes
    }
    for child_index in failing_nodes:
        for parent_index in node_dependencies[child_index]:
            if parent_index in failing_nodes:
                failing_children[parent_index].add(child_index)

    def impact_score(source_node_index: int) -> int:
        seen: set[int] = set()
        stack = [source_node_index]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(failing_children.get(current, ()))
        return len(seen)

    ranked_suspects = sorted(
        suspects,
        key=lambda node_index: (-impact_score(node_index), node_index),
    )
    reporter.info("Suspects (likely root causes):")
    for node_index in ranked_suspects:
        node = graph.nodes[node_index]
        name = node.name or f"node_{node_index}"
        reporter.info(
            "    "
            f"{name} [{node.op_type}] "
            f"(impact={impact_score(node_index)}, "
            f"max_ulp={node_max_ulp.get(node_index, 0)}, "
            f"max_abs={node_max_abs.get(node_index, 0)})"
        )
    amplifiers = [
        (node_index, op)
        for node_index in sorted(failing_nodes)
        if (op := _node_sensitivity(graph, graph.nodes[node_index])) is not None
    ]
    if amplifiers:
        reporter.info(
            "Rounding-sensitive failing nodes (a small input difference can "
            "change their result; --verification local checks each node on "
            "its own inputs):"
        )
        for node_index, op in amplifiers[:10]:
            node = graph.nodes[node_index]
            name = node.name or f"node_{node_index}"
            reporter.info(
                f"    {name} [{node.op_type}] {op.reason} "
                f"(max_abs={node_max_abs.get(node_index, 0)})"
            )


def _node_sensitivity(graph: Any, node: Any) -> Sensitivity | None:
    """The rounding sensitivity of an IR node; a Cast only from a float."""
    if node.op_type == "Cast" and node.inputs:
        try:
            source = graph.find_value(node.inputs[0]).type
        except KeyError:
            return None
        if not (isinstance(source, TensorType) and source.dtype.is_float):
            return None
    return sensitivity(node.op_type, getattr(node, "domain", ""))


def _sensitive_nodes_before(graph: Any, output_name: str) -> list[Any]:
    """Rounding-sensitive nodes that `output_name` depends on, in graph order."""
    producer = {
        name: index
        for index, node in enumerate(graph.nodes)
        for name in node.outputs
        if name
    }
    seen: set[int] = set()
    stack = [producer[output_name]] if output_name in producer else []
    while stack:
        index = stack.pop()
        if index in seen:
            continue
        seen.add(index)
        stack.extend(
            producer[name] for name in graph.nodes[index].inputs if name in producer
        )
    return [
        graph.nodes[index]
        for index in sorted(seen)
        if _node_sensitivity(graph, graph.nodes[index]) is not None
    ]


def _report_sensitive_nodes_hint(
    reporter: _VerifyReporter,
    graph: Any,
    output_name: str,
    *,
    with_state_pairs: bool = False,
) -> None:
    """Point at a possible rounding cascade behind a failing model output."""
    nodes = _sensitive_nodes_before(graph, output_name)
    if not nodes:
        return
    counts: dict[str, int] = {}
    for node in nodes:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    ops = ", ".join(f"{op} x{count}" for op, count in sorted(counts.items()))
    subject = (
        "1 rounding-sensitive node lies"
        if len(nodes) == 1
        else f"{len(nodes)} rounding-sensitive nodes lie"
    )
    check = "--verification segmented or local"
    if with_state_pairs:
        check += " (with --no-state-pairs)"
    reporter.note(
        f"{subject} before output {output_name} ({ops}). The difference may "
        f"be a rounding cascade rather than a kernel error; check with {check}."
    )


def _verify_model(
    args: argparse.Namespace,
    *,
    reporter: _VerifyReporter | None = None,
    result_meta: dict[str, str] | None = None,
) -> tuple[str | None, str | None, list[str], int | None, str | None]:
    active_reporter = reporter or _NullVerifyReporter()
    operators: list[str] = []
    opset_version: int | None = None
    generated_checksum: str | None = None
    sequence_element_shapes = _sequence_element_shape_map(args)

    def _set_verification_mode() -> None:
        if result_meta is None:
            return
        result_meta["verification_mode"] = verification_mode.format()

    def describe_exit_code(returncode: int) -> str:
        if returncode >= 0:
            return f"exit code {returncode}"
        signal_id = -returncode
        try:
            signal_name = signal.Signals(signal_id).name
        except ValueError:
            signal_name = "unknown"
        return f"exit code {returncode} (signal {signal_id}: {signal_name})"

    model_path: Path = args.model
    model_name = "model"
    model, model_checksum = _load_model_and_checksum(model_path)
    compiler_cmd = _resolve_compiler(args.cc, prefer_ccache=False)
    if compiler_cmd is None:
        return (
            None,
            "No C compiler found (set --cc or CC environment variable).",
            [],
            None,
            None,
        )
    temp_dir_root: Path | None = args.temp_dir_root
    explicit_temp_dir: Path | None = args.temp_dir
    if temp_dir_root is not None and explicit_temp_dir is not None:
        return (
            None,
            "Cannot set both --temp-dir-root and --temp-dir.",
            operators,
            opset_version,
            generated_checksum,
        )
    if temp_dir_root is not None:
        if temp_dir_root.exists() and not temp_dir_root.is_dir():
            return (
                None,
                f"Verification temp dir root is not a directory: {temp_dir_root}",
                operators,
                opset_version,
                generated_checksum,
            )
        temp_dir_root.mkdir(parents=True, exist_ok=True)
    if explicit_temp_dir is not None:
        if explicit_temp_dir.exists() and not explicit_temp_dir.is_dir():
            return (
                None,
                f"Verification temp dir is not a directory: {explicit_temp_dir}",
                operators,
                opset_version,
                generated_checksum,
            )
    temp_dir: tempfile.TemporaryDirectory | None = None
    cleanup_created_dir = False
    if explicit_temp_dir is not None:
        temp_path = explicit_temp_dir
        if not temp_path.exists():
            temp_path.mkdir(parents=True, exist_ok=True)
            cleanup_created_dir = not args.keep_temp_dir
    elif args.keep_temp_dir:
        temp_path = Path(
            tempfile.mkdtemp(
                dir=str(temp_dir_root) if temp_dir_root is not None else None
            )
        )
    else:
        temp_dir = tempfile.TemporaryDirectory(
            dir=str(temp_dir_root) if temp_dir_root is not None else None
        )
        temp_path = Path(temp_dir.name)
    keep_label = (
        "--keep-temp-dir set" if args.keep_temp_dir else "--keep-temp-dir not set"
    )
    active_reporter.note(f"Using temporary folder [{keep_label}]: {temp_path}")
    active_reporter.info("")
    load_started = active_reporter.start_step(f"Loading model {model_path.name}")
    try:
        model, model_checksum = _load_model_and_checksum(model_path)
    except OSError as exc:
        active_reporter.step_fail(str(exc))
        return None, str(exc), [], None, None
    active_reporter.step_ok(load_started)
    vector_file = None
    if args.vectors is not None:
        try:
            vector_file = _load_vectors_for(args, model_checksum)
        except ReferenceVectorError as exc:
            return None, str(exc), [], None, None

    runtime_choice = select_runtime(args.runtime, model)
    verification_mode = _VerificationModeState.from_args(args, runtime_choice.runtime)
    if result_meta is not None:
        result_meta[_REFERENCE_RUNTIME_META] = runtime_choice.runtime
    operators = _collect_model_operators(model)
    opset_version = _model_opset_version(model)
    dynamic_input_dims = collect_dynamic_input_dims(model)
    reference_model = _copy_for_reference(model, args)
    try:
        fixed_input_dims = _apply_input_overrides(model, args)
    except ValueError as exc:
        return None, str(exc), operators, opset_version, None
    _pin_reference_values(reference_model, model, args)
    _report_model_details(
        active_reporter,
        model_path=model_path,
        model_checksum=model_checksum,
        operators=operators,
        opset_version=opset_version,
        node_count=len(model.graph.node),
        initializer_count=len(model.graph.initializer),
        input_count=len(model.graph.input),
        output_count=len(model.graph.output),
        dynamic_input_dims=dynamic_input_dims,
        fixed_input_dims=fixed_input_dims,
    )

    try:
        graph = _import_with_bounds(model, args)
    except (KeyError, UnsupportedOpError, ShapeInferenceError) as exc:
        return (
            None,
            str(exc),
            operators,
            opset_version,
            None,
        )
    original_output_names = tuple(value.name for value in graph.outputs)
    if _exposes_node_outputs(args):
        original_output_count = len(model.graph.output)
        model = _augment_model_with_tensor_node_outputs(model, graph)
        reference_model = _augment_model_with_tensor_node_outputs(
            reference_model, graph
        )
        added_outputs = len(model.graph.output) - original_output_count
        if added_outputs > 0:
            active_reporter.note(
                f"Intermediate outputs exposed: added {added_outputs} tensor "
                "node outputs."
            )
        try:
            graph = _import_with_bounds(model, args)
        except (KeyError, UnsupportedOpError, ShapeInferenceError) as exc:
            return (
                None,
                str(exc),
                operators,
                opset_version,
                None,
            )
    output_compare_names = set(original_output_names)
    timings: dict[str, float] = {}
    lowered_sequence_input_shapes: dict[str, tuple[int, ...]] = {}
    state_steps = _state_steps(args)
    try:
        state_pairs = _state_pairs(args, model)
    except CodegenError as exc:
        return None, str(exc), operators, opset_version, None
    if state_pairs:
        unsupported = [
            flag
            for flag, enabled in (
                ("--test-data-dir", args.test_data_dir is not None),
                ("--vectors", args.vectors is not None),
                ("--per-node-accuracy", args.per_node_accuracy),
                (
                    f"--verification {args.verification}",
                    args.verification != "global",
                ),
            )
            if enabled
        ]
        if unsupported:
            return (
                None,
                f"{' and '.join(unsupported)} cannot be combined with state pairs; "
                "the multi-step state verification uses generated random inputs. "
                "Hint: pass --no-state-pairs to verify with separate input/output "
                "buffers.",
                operators,
                opset_version,
                None,
            )
        if state_steps < 1:
            return (
                None,
                f"--state-steps must be >= 1, got {state_steps}",
                operators,
                opset_version,
                None,
            )
        active_reporter.note(
            "State pairs: "
            + ", ".join(pair.format() for pair in state_pairs)
            + f" [{state_steps} steps]"
        )
    try:
        active_reporter.info("")
        codegen_started = active_reporter.start_step("Generating C code")
        (
            testbench_inputs,
            testbench_optional_inputs,
            adjusted_test_inputs,
            _loaded_test_data_inputs,
        ) = _load_test_data_inputs(
            model,
            args.test_data_dir,
            sequence_element_shapes=sequence_element_shapes,
        )
        if vector_file is not None:
            testbench_inputs = _vector_testbench_inputs(vector_file, graph)
        if testbench_inputs is not None:
            model = _annotate_unranked_model_inputs(model, testbench_inputs)
        if args.test_data_dir is not None and testbench_inputs is None:
            raise CodegenError(
                "Failed to load test inputs from --test-data-dir; "
                "strict mode is enabled for explicit test data."
            )
        testbench_outputs = None
        if not _exposes_node_outputs(args) and not args.test_data_inputs_only:
            testbench_outputs = _load_test_data_outputs(model, args.test_data_dir)
            if adjusted_test_inputs and testbench_outputs is not None:
                raise CodegenError(
                    "Unsupported test-data sequence input for verify: variable "
                    "sequence element shapes are not supported"
                )
        elif args.test_data_inputs_only and args.test_data_dir is not None:
            active_reporter.note(
                "Ignoring test-data outputs by request; using runtime reference instead."
            )
        random_inputs = bool(state_pairs) or testbench_inputs is None
        if random_inputs:
            # Generated below, once the lowered model gives the index bounds.
            verification_mode.use_random_inputs()
        if testbench_outputs is not None:
            verification_mode.use_test_data_reference()
        if _exposes_node_outputs(args):
            active_reporter.note(
                "Node outputs compared: ignoring --test-data-dir reference "
                "outputs and running runtime backend for all node outputs."
            )
        options = CompilerOptions(
            dim_param_upper_bounds=_input_dim_overrides(args).upper_bounds,
            dim_param_lower_bounds=_input_dim_overrides(args).lower_bounds,
            model_name=model_name,
            emit_testbench=True,
            command_line=None,
            model_checksum=model_checksum,
            restrict_arrays=args.restrict_arrays,
            share_node_functions=args.share_node_functions,
            tensor_views=args.tensor_views,
            inline_node_functions=args.inline_node_functions,
            fp32_accumulation_strategy=args.fp32_accumulation_strategy,
            fp16_accumulation_strategy=args.fp16_accumulation_strategy,
            replicate_ort_bugs=args.replicate_ort_bugs,
            explicit_padding=args.explicit_padding,
            sequence_element_shapes=sequence_element_shapes,
            image_decoder_libs=args.image_decoder_libs,
            truncate_weights_after=args.truncate_weights_after,
            large_temp_threshold_bytes=args.large_temp_threshold_bytes,
            large_temp_storage=args.large_temp_storage,
            state_storage=args.state_storage,
            weight_storage=args.weight_storage,
            large_weight_threshold=args.large_weight_threshold,
            testbench_inputs=(
                None
                if state_pairs
                else _with_file_inputs(
                    testbench_inputs, graph, any_size=vector_file is not None
                )
            ),
            testbench_outputs=testbench_outputs,
            testbench_optional_inputs=testbench_optional_inputs,
            state_pairs=state_pairs,
            timings=timings,
        )
        # Lower once; the testbench options below only affect emission.
        compile_ctx = Compiler(options).lower(model)
        if random_inputs:
            lowered = compile_ctx.lowered
            index_bounds = index_input_bounds(
                lowered.ops, lowered.op_context, lowered.input_names
            )
        if state_pairs:
            state_testbench = _generate_random_state_testbench(
                graph.inputs, state_pairs, state_steps, index_bounds
            )
            # The reference run feeds the same values: the initial state plus
            # the per-step arrays (leading step axis).
            testbench_inputs = {
                **state_testbench.initial_state,
                **state_testbench.step_inputs,
            }
            testbench_optional_inputs = {name: True for name in testbench_inputs}
            options = replace(
                options,
                state_testbench=state_testbench,
                testbench_optional_inputs=testbench_optional_inputs,
            )
        elif random_inputs:
            testbench_inputs, testbench_optional_inputs = (
                _generate_random_testbench_inputs(graph.inputs, index_bounds)
            )
            options = replace(
                options,
                testbench_inputs=_with_file_inputs(testbench_inputs, graph),
                testbench_optional_inputs=testbench_optional_inputs,
            )
        compiler = Compiler(options)
        if args.spec_out is not None:
            if _exposes_node_outputs(args):
                # The compiled model then has the intermediate tensors as
                # extra outputs; its spec would not describe the real model.
                raise UnitSpecError(
                    "--spec-out does not support --per-node-accuracy or "
                    "--verification other than global. Hint: write the spec "
                    "with compile --spec-out or a separate verify run"
                )
            generated, weight_data, binding = (
                compiler.compile_with_weight_data_and_binding(
                    model, context=compile_ctx
                )
            )
            unit_spec = _build_unit_spec(
                args, model, binding, model_name, model_path, model_checksum
            )
            for warning in unit_spec.warnings:
                active_reporter.note(f"Unit spec: {warning}")
            _write_unit_spec(args.spec_out, unit_spec)
        else:
            generated, weight_data = compiler.compile_with_weight_data(
                model, context=compile_ctx
            )
        if testbench_inputs is not None:
            lowered_sequence_input_shapes = {}
            for name, shape, value_type in zip(
                compile_ctx.lowered.input_names,
                compile_ctx.lowered.input_shapes,
                compile_ctx.lowered.input_types,
            ):
                if isinstance(value_type, TensorType):
                    continue
                concrete_shape = tuple(shape)
                hint = sequence_element_shapes.get(name)
                if hint is not None:
                    concrete_shape = hint.max_shape
                input_data = testbench_inputs.get(name)
                if hint is None and isinstance(input_data, list):
                    seq_items = [np.asarray(item) for item in input_data]
                    if seq_items:
                        ranks = {item.ndim for item in seq_items}
                        if len(ranks) == 1:
                            concrete_shape = tuple(
                                max(int(item.shape[axis]) for item in seq_items)
                                for axis in range(seq_items[0].ndim)
                            )
                    elif concrete_shape == ():
                        inferred_shape = _infer_sequence_fixture_storage_shape(
                            model, name
                        )
                        if inferred_shape is not None:
                            concrete_shape = inferred_shape
                inferred_shape = _infer_sequence_fixture_storage_shape(model, name)
                if inferred_shape is not None:
                    if concrete_shape == () or len(concrete_shape) != len(
                        inferred_shape
                    ):
                        concrete_shape = inferred_shape
                    else:
                        concrete_shape = tuple(
                            max(int(cur), int(inferred))
                            for cur, inferred in zip(concrete_shape, inferred_shape)
                        )
                if (
                    hint is None
                    and isinstance(input_data, np.ndarray)
                    and input_data.ndim >= 1
                    and any(dim < 0 for dim in concrete_shape)
                ):
                    concrete_shape = tuple(int(dim) for dim in input_data.shape[1:])
                lowered_sequence_input_shapes[name] = concrete_shape
        active_reporter.step_ok(codegen_started)
        if args.verbose:
            _report_codegen_timings(active_reporter, timings=timings)
        artifacts = [("model.c", len(generated.encode("utf-8")))]
        if weight_data is not None:
            artifacts.append((f"{model_name}.bin", len(weight_data)))
        _report_generated_artifacts(active_reporter, artifacts=artifacts)
        _report_memory(active_reporter, generated)
    except (
        CodegenError,
        ShapeInferenceError,
        UnsupportedOpError,
        UnitSpecError,
    ) as exc:
        active_reporter.step_fail(str(exc))
        return None, str(exc), operators, opset_version, None
    generated_checksum = _generated_checksum(generated)
    active_reporter.info(f"  Generated checksum (sha256): {generated_checksum}")
    expected_checksum = args.expected_checksum
    if expected_checksum and expected_checksum == generated_checksum:
        return "CHECKSUM", None, operators, opset_version, generated_checksum

    try:
        output_dtypes = {
            value.name: value.type.dtype
            for value in graph.outputs
            if isinstance(value.type, TensorType)
        }
        input_dtypes = {
            value.name: value.type.dtype
            for value in graph.inputs
            if isinstance(value.type, TensorType)
        }
    except (KeyError, UnsupportedOpError, ShapeInferenceError) as exc:
        return (
            None,
            f"Failed to resolve model dtype: {exc}",
            operators,
            opset_version,
            None,
        )

    def _cleanup_temp() -> None:
        if temp_dir is None and not cleanup_created_dir:
            return
        if temp_dir is None:
            shutil.rmtree(temp_path)
        else:
            temp_dir.cleanup()

    try:
        payload: dict[str, Any] | None = None
        testbench_input_path: Path | None = None
        if testbench_inputs is not None:
            testbench_input_path = temp_path / "testbench_inputs.bin"
            # testbench_read_input_file() reads in the lowered input order.
            lowered_position = {
                name: index
                for index, name in enumerate(compile_ctx.lowered.input_names)
            }
            file_order = sorted(
                (value for value in graph.inputs if value.name in lowered_position),
                key=lambda value: lowered_position[value.name],
            )
            with testbench_input_path.open("wb") as handle:
                for value in file_order:
                    name = value.name
                    input_data = testbench_inputs.get(name)
                    if input_data is None:
                        return (
                            None,
                            f"Missing testbench input data for {name}.",
                            operators,
                            opset_version,
                            generated_checksum,
                        )
                    if isinstance(value.type, TensorType):
                        # The generated testbench inlines small tensor fixture
                        # inputs as static data and reads large ones and
                        # non-constant sequence inputs from testbench_inputs.bin.
                        # Keep the file layout aligned with
                        # testbench_read_input_file().
                        file_input = _file_input(
                            input_data, value.type, any_size=vector_file is not None
                        )
                        if file_input is not None:
                            handle.write(file_input.payload())
                        continue
                    seq_type = value.type
                    seq_dtype = seq_type.elem.dtype.np_dtype
                    seq_items = _sequence_input_items(input_data)
                    hint = sequence_element_shapes.get(name)
                    if hint is None and _model_sequence_input_requires_shape_hint(
                        model, name
                    ):
                        return (
                            None,
                            f"Sequence input {name!r} requires --sequence-element-shape.",
                            operators,
                            opset_version,
                            generated_checksum,
                        )
                    present = bool((testbench_optional_inputs or {}).get(name, True))
                    elem_shape = lowered_sequence_input_shapes.get(
                        name, tuple(seq_type.elem.shape)
                    )
                    dynamic_axes = hint.dynamic_axes if hint is not None else ()
                    if seq_type.is_optional:
                        handle.write(struct.pack("<B", 1 if present else 0))
                        if not present:
                            handle.write(struct.pack("<i", 0))
                            zero_payload = np.zeros((32, *elem_shape), dtype=seq_dtype)
                            handle.write(
                                np.ascontiguousarray(zero_payload).tobytes(order="C")
                            )
                            continue
                    seq_count = len(seq_items)
                    if seq_count > 32:
                        return (
                            None,
                            f"Sequence input {name!r} has length {seq_count}, "
                            "but the generated testbench ABI supports at most 32 "
                            "items.",
                            operators,
                            opset_version,
                            generated_checksum,
                        )
                    handle.write(struct.pack("<i", seq_count))
                    for axis in dynamic_axes:
                        dims = [int(item.shape[axis]) for item in seq_items]
                        if dims:
                            handle.write(struct.pack(f"<{len(dims)}i", *dims))
                    normalized = np.zeros((32, *elem_shape), dtype=seq_dtype)
                    limit = min(seq_count, 32)
                    if limit > 0:
                        for idx in range(limit):
                            item = np.asarray(seq_items[idx]).astype(
                                seq_dtype, copy=False
                            )
                            target = normalized[idx]
                            if target.ndim == item.ndim:
                                slices = tuple(
                                    slice(0, min(cur, tgt))
                                    for cur, tgt in zip(item.shape, target.shape)
                                )
                                if slices:
                                    target[slices] = item[slices]
                                elif item.ndim == 0:
                                    normalized[idx] = item
                                else:
                                    flat_src = item.reshape(-1)
                                    flat_dst = target.reshape(-1)
                                    copy_count = min(flat_src.size, flat_dst.size)
                                    if copy_count:
                                        flat_dst[:copy_count] = flat_src[:copy_count]
                            else:
                                flat_src = item.reshape(-1)
                                flat_dst = target.reshape(-1)
                                copy_count = min(flat_src.size, flat_dst.size)
                                if copy_count:
                                    flat_dst[:copy_count] = flat_src[:copy_count]
                    handle.write(np.ascontiguousarray(normalized).tobytes(order="C"))
        c_path = temp_path / "model.c"
        weights_path = temp_path / f"{model_name}.bin"
        exe_path = temp_path / "model"
        c_path.write_text(generated, encoding="utf-8")
        if weight_data is not None:
            weights_path.write_bytes(weight_data)
        image_decoder_cflags, image_decoder_link_flags = prepare_image_decoder_build(
            model, args.image_decoder_libs, temp_path
        )
        try:
            c_std = "-std=c23" if "_BitInt(" in generated else "-std=c99"
            compile_cmd = [
                *compiler_cmd,
                c_std,
                "-O1",
                *image_decoder_cflags,
            ]
            sanitize_enabled, sanitize_override = _resolve_sanitize_enabled(
                args.sanitize
            )
            if sanitize_override is not None:
                active_reporter.note(
                    f"Sanitizer mode overridden by {sanitize_override}."
                )
            if sanitize_enabled:
                compile_cmd.append("-fsanitize=address,undefined")
            compile_cmd.extend(
                [
                    "-Wall",
                    "-Werror",
                    str(c_path.name),
                    "-o",
                    str(exe_path.name),
                    "-lm",
                    *image_decoder_link_flags,
                ]
            )
            active_reporter.info("")
            compile_started = active_reporter.start_step("Compiling C code")
            subprocess.run(
                compile_cmd,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=temp_path,
            )
            active_reporter.step_ok(compile_started)
            active_reporter.info(f"  Compile command: {shlex.join(compile_cmd)}")
            active_reporter.info("")
            if vector_file is not None:
                active_reporter.info(
                    f"Verifying using reference vectors: {args.vectors.name}"
                )
            elif args.test_data_dir is not None:
                active_reporter.info(
                    f"Verifying using test data set: {args.test_data_dir.name}"
                )
            else:
                active_reporter.info("Verifying using generated random inputs")
        except subprocess.CalledProcessError as exc:
            message = "Failed to build testbench."
            details = _summarize_build_failure(exc.stderr)
            if details:
                message = f"Failed to build testbench ({details})."
            active_reporter.step_fail(message)
            return None, message, operators, opset_version, generated_checksum
        if vector_file is not None:
            message, error = _check_vectors(
                active_reporter,
                vector_file,
                exe_path=exe_path,
                temp_path=temp_path,
                # testbench_read_input_file() reads in the lowered input order.
                input_names=[
                    name
                    for name in compile_ctx.lowered.input_names
                    if name in vector_file.vectors[0].inputs
                ],
                describe_exit_code=describe_exit_code,
            )
            return message, error, operators, opset_version, generated_checksum
        try:
            run_started = active_reporter.start_step("  Running generated binary")
            run_cmd = [str(exe_path)]
            if testbench_input_path is not None:
                run_cmd.append(str(testbench_input_path))
            result = subprocess.run(
                run_cmd,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=temp_path,
            )
            active_reporter.step_ok(run_started)
            result_json_path = temp_path / "testbench.json"
            result_json_path.write_text(result.stdout, encoding="utf-8")
            try:
                payload = json.loads(result_json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                return (
                    None,
                    f"Failed to parse testbench JSON: {exc}",
                    operators,
                    opset_version,
                    generated_checksum,
                )
        except subprocess.CalledProcessError as exc:
            active_reporter.step_fail(describe_exit_code(exc.returncode))
            return (
                None,
                ("Testbench execution failed: " + describe_exit_code(exc.returncode)),
                operators,
                opset_version,
                generated_checksum,
            )
        if payload is None:
            return (
                None,
                "Failed to parse testbench JSON: missing output.",
                operators,
                opset_version,
                generated_checksum,
            )

        if testbench_inputs is not None:
            inputs = {}
            for value in graph.inputs:
                values = testbench_inputs.get(value.name)
                if values is None:
                    return (
                        None,
                        f"Missing input {value.name} in testbench data.",
                        operators,
                        opset_version,
                        generated_checksum,
                    )
                if isinstance(value.type, TensorType):
                    assert isinstance(values, np.ndarray)
                    inputs[value.name] = values.astype(
                        input_dtypes[value.name].np_dtype, copy=False
                    )
                    continue
                if isinstance(value.type, SequenceType):
                    seq_dtype = value.type.elem.dtype.np_dtype
                    inputs[value.name] = [
                        np.asarray(item).astype(seq_dtype, copy=False)
                        for item in _sequence_input_items(values)
                    ]
        else:
            payload_inputs = payload.get("inputs", {})
            inputs = {}
            for value in graph.inputs:
                if not isinstance(value.type, TensorType):
                    continue
                input_payload = payload_inputs.get(value.name)
                if input_payload is None:
                    return (
                        None,
                        f"Missing input {value.name} in testbench data.",
                        operators,
                        opset_version,
                        generated_checksum,
                    )
                inputs[value.name] = decode_testbench_array(
                    input_payload["data"], input_dtypes[value.name].np_dtype
                )
        runtime_outputs: dict[str, np.ndarray] | None = None
        if testbench_outputs is not None:
            runtime_outputs = {}
            for value in graph.outputs:
                if not isinstance(value.type, TensorType):
                    continue
                output = testbench_outputs.get(value.name)
                if output is None:
                    continue
                assert isinstance(output, np.ndarray)
                runtime_outputs[value.name] = output.astype(
                    output_dtypes[value.name].np_dtype, copy=False
                )
        else:
            sparse_inputs = [
                value_info.name
                for value_info in model.graph.input
                if value_info.type.WhichOneof("value") == "sparse_tensor_type"
            ]
            if sparse_inputs:
                return (
                    None,
                    "Verifying sparse tensor inputs "
                    f"({', '.join(sparse_inputs)}) needs reference outputs; "
                    "pass --test-data-dir with output_*.pb files.",
                    operators,
                    opset_version,
                    generated_checksum,
                )
            if runtime_choice.note is not None:
                active_reporter.note(runtime_choice.note)
            reference_output_names = [value.name for value in graph.outputs]
            runtime_name = runtime_choice.runtime
            while True:
                verification_mode.use_runtime_reference(runtime_name)
                if result_meta is not None:
                    result_meta[_REFERENCE_RUNTIME_META] = runtime_name
                runtime_started = active_reporter.start_step(
                    f"  Running {runtime_name} [--runtime={args.runtime}]"
                )
                try:
                    runtime_outputs_list = _run_reference_runtime(
                        runtime_name,
                        reference_model,
                        inputs,
                        reference_output_names,
                        state_pairs,
                        state_steps,
                    )
                    break
                except Exception as exc:
                    active_reporter.step_fail(str(exc))
                    message = str(exc)
                    fallback = runtime_choice.fallback
                    if fallback is not None and runtime_name != fallback:
                        active_reporter.note(
                            f"Runtime: {runtime_name} failed, falling back to "
                            f"{fallback}"
                        )
                        runtime_name = fallback
                        continue
                    if runtime_name == ONNX_RUNTIME and "NOT_IMPLEMENTED" in message:
                        active_reporter.note(
                            f"Skipping verification for {model_path}: "
                            "ONNX Runtime does not support the model "
                            f"({message})"
                        )
                        return "", None, operators, opset_version, generated_checksum
                    return (
                        None,
                        f"{runtime_name} failed to run {model_path}: {message}",
                        operators,
                        opset_version,
                        generated_checksum,
                    )
            active_reporter.step_ok(runtime_started)
            runtime_outputs = {
                value.name: output
                for value, output in zip(graph.outputs, runtime_outputs_list)
            }
        _set_verification_mode()
        nondeterministic_ops = sorted(
            set(operators).intersection(_NONDETERMINISTIC_OPERATORS)
        )
        if nondeterministic_ops:
            active_reporter.note(
                "Skipping output comparison for non-deterministic operator(s): "
                f"{', '.join(nondeterministic_ops)}"
            )
            return (
                "OK (non-deterministic output)",
                None,
                operators,
                opset_version,
                generated_checksum,
            )
        payload_outputs = payload.get("outputs", {})
        decoded_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        output_nodes = {
            output_name: node for node in graph.nodes for output_name in node.outputs
        }
        metrics = _ComparisonMetrics()
        for value in graph.outputs:
            if not isinstance(value.type, TensorType):
                continue
            output_name = value.name
            runtime_out = runtime_outputs.get(output_name)
            output_payload = payload_outputs.get(output_name)
            if runtime_out is None or output_payload is None:
                continue
            info = output_dtypes.get(output_name)
            if info is None:
                continue
            output_data = decode_testbench_array(
                output_payload["data"], info.np_dtype
            ).astype(info.np_dtype, copy=False)
            runtime_cast = runtime_out.astype(info.np_dtype, copy=False)
            try:
                output_data = output_data.reshape(runtime_cast.shape)
            except ValueError:
                issue = _VerificationIssue.shape_mismatch(
                    output_name=output_name,
                    actual_shape=tuple(output_data.shape),
                    expected_shape=tuple(runtime_cast.shape),
                    actual_size=int(output_data.size),
                    expected_size=int(runtime_cast.size),
                )
                active_reporter.step_fail(issue.message)
                return (
                    None,
                    issue.format(),
                    operators,
                    opset_version,
                    generated_checksum,
                )
            decoded_outputs[output_name] = (output_data, runtime_cast)

        if args.verification != "global":
            check = (
                _verify_nodes_locally
                if args.verification == "local"
                else _verify_segments
            )
            return (
                *check(
                    active_reporter,
                    args,
                    reference_model=reference_model,
                    inputs=inputs,
                    decoded_outputs=decoded_outputs,
                    output_dtypes=output_dtypes,
                    original_output_names=original_output_names,
                ),
                operators,
                opset_version,
                generated_checksum,
            )
        active_reporter.start_step(f"  Comparing outputs [--max-ulp={args.max_ulp}]")
        try:
            for value in graph.outputs:
                if value.name not in output_compare_names:
                    continue
                if isinstance(value.type, TensorType):
                    continue
                expected_sequence: Any
                if testbench_outputs is None:
                    expected_sequence = (
                        None
                        if runtime_outputs is None
                        else runtime_outputs.get(value.name)
                    )
                else:
                    expected_sequence = testbench_outputs.get(value.name)
                if not isinstance(expected_sequence, list):
                    raise AssertionError(
                        f"Missing sequence reference output for {value.name}."
                    )
                output_payload = payload_outputs.get(value.name)
                if output_payload is None:
                    issue = _VerificationIssue.missing_output(value.name)
                    raise AssertionError(issue.format())
                actual_data = decode_testbench_array(
                    output_payload["data"], value.type.elem.dtype.np_dtype
                )
                sequence_count = int(output_payload.get("sequence_count", 0))
                expected_count = len(expected_sequence)
                if sequence_count != expected_count:
                    issue = _VerificationIssue.sequence_length_mismatch(
                        output_name=value.name,
                        actual_count=sequence_count,
                        expected_count=expected_count,
                    )
                    raise AssertionError(issue.format())
                item_shapes = output_payload.get("item_shapes")
                actual_sequence: list[np.ndarray] = []
                for index in range(sequence_count):
                    actual_item = actual_data[index]
                    if item_shapes is not None:
                        actual_shape = tuple(int(dim) for dim in item_shapes[index])
                        actual_item = np.asarray(
                            actual_item[tuple(slice(0, dim) for dim in actual_shape)]
                        )
                    actual_sequence.append(actual_item)
                for sequence_index, (actual_item, expected_item) in enumerate(
                    zip(actual_sequence, expected_sequence)
                ):
                    normalized_items = _normalize_scalar_equivalent_sequence_items(
                        actual_item, expected_item
                    )
                    if normalized_items is None and (
                        actual_item.ndim != expected_item.ndim
                        or actual_item.shape != expected_item.shape
                    ):
                        issue = _VerificationIssue.shape_mismatch(
                            output_name=f"{value.name}[{sequence_index}]",
                            actual_shape=tuple(actual_item.shape),
                            expected_shape=tuple(expected_item.shape),
                            actual_size=int(actual_item.size),
                            expected_size=int(expected_item.size),
                        )
                        raise AssertionError(issue.format())
                    if normalized_items is not None:
                        actual_trimmed, expected_trimmed = normalized_items
                    else:
                        actual_trimmed = actual_item
                        expected_trimmed = expected_item
                    node = output_nodes.get(value.name)
                    node_name = node.name if node else None
                    scalar_type = value.type.elem.dtype
                    if not _supports_numeric_output_comparison(scalar_type):
                        output_mismatch = _first_exact_mismatch(
                            actual_trimmed, expected_trimmed
                        )
                        if output_mismatch is not None:
                            issue = _VerificationIssue.value_mismatch(
                                output_name=value.name,
                                index=(sequence_index, *output_mismatch[0]),
                                got=output_mismatch[1],
                                reference=output_mismatch[2],
                            )
                            raise AssertionError(issue.format())
                        continue
                    metric_kind, output_max, output_worst = _compare_numeric_outputs(
                        actual_trimmed,
                        expected_trimmed,
                        dtype=scalar_type,
                        atol_eps=args.atol_eps,
                    )
                    if metric_kind == "ulp":
                        if output_worst is not None:
                            metrics.observe_ulp(
                                output_name=value.name,
                                node_name=node_name,
                                index=(sequence_index, *output_worst[0]),
                                got=float(output_worst[1]),
                                reference=float(output_worst[2]),
                                ulp=int(output_max),
                            )
                        else:
                            metrics.has_ulp = True
                    else:
                        if output_worst is not None:
                            metrics.observe_abs(
                                output_name=value.name,
                                node_name=node_name,
                                index=(sequence_index, *output_worst[0]),
                                got=output_worst[1],
                                reference=output_worst[2],
                                abs_diff=output_max,
                            )
                        else:
                            metrics.has_abs_diff = True

            for value in graph.outputs:
                if value.name not in output_compare_names:
                    continue
                if not isinstance(value.type, TensorType):
                    continue
                pair = decoded_outputs.get(value.name)
                if pair is None:
                    issue = _VerificationIssue.missing_output(value.name)
                    raise AssertionError(issue.format())
                output_data, runtime_out = pair
                node = output_nodes.get(value.name)
                node_name = node.name if node else None
                scalar_type = output_dtypes[value.name]
                if not _supports_numeric_output_comparison(scalar_type):
                    output_mismatch = _first_exact_mismatch(output_data, runtime_out)
                    if output_mismatch is not None:
                        issue = _VerificationIssue.value_mismatch(
                            output_name=value.name,
                            index=output_mismatch[0],
                            got=output_mismatch[1],
                            reference=output_mismatch[2],
                        )
                        raise AssertionError(issue.format())
                    continue
                metric_kind, output_max, output_worst = _compare_numeric_outputs(
                    output_data,
                    runtime_out,
                    dtype=scalar_type,
                    atol_eps=args.atol_eps,
                )
                if metric_kind == "ulp":
                    if output_worst is not None:
                        metrics.observe_ulp(
                            output_name=value.name,
                            node_name=node_name,
                            index=output_worst[0],
                            got=float(output_worst[1]),
                            reference=float(output_worst[2]),
                            ulp=int(output_max),
                        )
                    else:
                        metrics.has_ulp = True
                else:
                    if output_worst is not None:
                        metrics.observe_abs(
                            output_name=value.name,
                            node_name=node_name,
                            index=output_worst[0],
                            got=output_worst[1],
                            reference=output_worst[2],
                            abs_diff=output_max,
                        )
                    else:
                        metrics.has_abs_diff = True
        except AssertionError as exc:
            active_reporter.step_fail(str(exc))
            return None, str(exc), operators, opset_version, generated_checksum
        failure_detail = metrics.failing_metric_detail(max_ulp_limit=args.max_ulp)
        if failure_detail is not None:
            active_reporter.step_fail(failure_detail)
        if metrics.has_abs_diff and metrics.max_abs_diff > 0:
            if metrics.worst_abs_diff is not None:
                node_label = metrics.worst_abs_diff.node_name or "(unknown)"
                index_display = ", ".join(
                    str(dim) for dim in metrics.worst_abs_diff.index
                )
                active_reporter.info(
                    "  Worst diff: output="
                    f"{metrics.worst_abs_diff.output_name} node={node_label} "
                    f"index=[{index_display}] "
                    f"got={metrics.worst_abs_diff.got} "
                    f"ref={metrics.worst_abs_diff.reference} "
                    f"abs_diff={metrics.worst_abs_diff.abs_diff}"
                )
                _report_sensitive_nodes_hint(
                    active_reporter,
                    graph,
                    metrics.worst_abs_diff.output_name,
                    with_state_pairs=bool(state_pairs),
                )
            if args.per_node_accuracy:
                active_reporter.defer(
                    lambda: _report_per_node_accuracy(
                        active_reporter,
                        graph=graph,
                        decoded_outputs=decoded_outputs,
                        output_dtypes=output_dtypes,
                        atol_eps=args.atol_eps,
                        max_ulp_limit=args.max_ulp,
                    )
                )
            issue = _VerificationIssue.out_of_tolerance(
                metrics, max_ulp_limit=args.max_ulp
            )
            return (
                None,
                issue.format(),
                operators,
                opset_version,
                generated_checksum,
            )
        if metrics.has_ulp and metrics.max_ulp > args.max_ulp:
            if metrics.worst_diff is not None:
                node_label = metrics.worst_diff.node_name or "(unknown)"
                index_display = ", ".join(str(dim) for dim in metrics.worst_diff.index)
                active_reporter.info(
                    "  Worst diff: output="
                    f"{metrics.worst_diff.output_name} node={node_label} "
                    f"index=[{index_display}] "
                    f"got={metrics.worst_diff.got:.8g} "
                    f"ref={metrics.worst_diff.reference:.8g} "
                    f"ulp={metrics.worst_diff.ulp}"
                )
                _report_sensitive_nodes_hint(
                    active_reporter,
                    graph,
                    metrics.worst_diff.output_name,
                    with_state_pairs=bool(state_pairs),
                )
            if args.per_node_accuracy:
                active_reporter.defer(
                    lambda: _report_per_node_accuracy(
                        active_reporter,
                        graph=graph,
                        decoded_outputs=decoded_outputs,
                        output_dtypes=output_dtypes,
                        atol_eps=args.atol_eps,
                        max_ulp_limit=args.max_ulp,
                    )
                )
            issue = _VerificationIssue.out_of_tolerance(
                metrics, max_ulp_limit=args.max_ulp
            )
            return (
                None,
                issue.format(),
                operators,
                opset_version,
                generated_checksum,
            )
        active_reporter.step_ok_simple()
        active_reporter.info(f"    Output metrics: {metrics.format_metrics()}")
        if args.per_node_accuracy:
            active_reporter.defer(
                lambda: _report_per_node_accuracy(
                    active_reporter,
                    graph=graph,
                    decoded_outputs=decoded_outputs,
                    output_dtypes=output_dtypes,
                    atol_eps=args.atol_eps,
                    max_ulp_limit=args.max_ulp,
                )
            )
        return (
            metrics.format_ok_with_metrics(),
            None,
            operators,
            opset_version,
            generated_checksum,
        )
    finally:
        active_reporter.info("")
        _cleanup_temp()


def _annotate_unranked_model_inputs(
    model: onnx.ModelProto,
    testbench_inputs: dict[str, "np.ndarray | list[np.ndarray]"],
) -> onnx.ModelProto:
    """Annotate model inputs that lack shape info with shapes from test data.

    Some ONNX models export inputs without any shape annotation
    (``has_shape=False``).  When explicit test data is provided the actual
    input shapes are known, so we inject them into the model before
    compilation.  This allows shape inference to proceed and avoids
    confusing "out of bounds for shape ()" errors.

    Returns the original model unchanged when no annotation is needed, or a
    new model proto with the relevant inputs annotated otherwise.
    """
    initializer_names = {init.name for init in model.graph.initializer}
    initializer_names.update(
        sparse_init.values.name for sparse_init in model.graph.sparse_initializer
    )
    needs_annotation = any(
        inp.name not in initializer_names
        and inp.type.WhichOneof("value") == "tensor_type"
        and not inp.type.tensor_type.HasField("shape")
        and inp.name in testbench_inputs
        and isinstance(testbench_inputs[inp.name], np.ndarray)
        for inp in model.graph.input
    )
    if not needs_annotation:
        return model

    annotated = onnx.ModelProto()
    annotated.CopyFrom(model)
    new_inputs: list[onnx.ValueInfoProto] = []
    for inp in annotated.graph.input:
        arr = testbench_inputs.get(inp.name)
        if (
            inp.name not in initializer_names
            and inp.type.WhichOneof("value") == "tensor_type"
            and not inp.type.tensor_type.HasField("shape")
            and isinstance(arr, np.ndarray)
        ):
            new_vi = onnx.helper.make_tensor_value_info(
                inp.name,
                inp.type.tensor_type.elem_type,
                list(arr.shape),
            )
            new_inputs.append(new_vi)
        else:
            new_inputs.append(inp)
    del annotated.graph.input[:]
    annotated.graph.input.extend(new_inputs)
    return annotated


def _load_test_data_inputs(
    model: onnx.ModelProto,
    data_dir: Path | None,
    *,
    sequence_element_shapes: Mapping[str, SequenceElementShapeHint] | None = None,
) -> tuple[
    dict[str, "np.ndarray | list[np.ndarray]"] | None,
    dict[str, bool] | None,
    bool,
    dict[str, "np.ndarray | list[np.ndarray]"] | None,
]:
    sequence_element_shapes = sequence_element_shapes or {}
    if data_dir is None:
        return None, None, False, None
    if not data_dir.exists():
        raise CodegenError(f"Test data directory not found: {data_dir}")
    input_files = sorted(
        data_dir.glob("input_*.pb"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    initializer_names = {init.name for init in model.graph.initializer}
    initializer_names.update(
        sparse_init.values.name for sparse_init in model.graph.sparse_initializer
    )
    model_inputs = [
        value_info
        for value_info in model.graph.input
        if value_info.name not in initializer_names
    ]
    if not input_files and model_inputs:
        raise CodegenError(f"No input_*.pb files found in {data_dir}")
    if len(input_files) == len(model.graph.input) != len(model_inputs):
        # Files for every graph input, also for those with a value
        # (--input-value): those must match it and are left out.
        pinned = {
            init.name: numpy_helper.to_array(init) for init in model.graph.initializer
        }
        kept_files = []
        for path, value_info in zip(input_files, model.graph.input):
            if value_info.name not in initializer_names:
                kept_files.append(path)
                continue
            tensor = onnx.TensorProto()
            tensor.ParseFromString(path.read_bytes())
            given = numpy_helper.to_array(tensor)
            expected = pinned.get(value_info.name)
            if expected is not None and not np.array_equal(
                np.asarray(given).reshape(expected.shape), expected
            ):
                raise CodegenError(
                    f"Test data {path.name} gives {value_info.name}={given.tolist()}, "
                    f"but the model gives it the constant value {expected.tolist()} "
                    "(an initializer, e.g. from --input-value)."
                )
        input_files = kept_files
    if len(input_files) != len(model_inputs):
        raise CodegenError(
            "Test data input count does not match model inputs: "
            f"{len(input_files)} vs {len(model_inputs)}."
        )
    for value_info in model_inputs:
        value_kind = value_info.type.WhichOneof("value")
        if value_kind not in {
            "tensor_type",
            "optional_type",
            "sequence_type",
            "sparse_tensor_type",
        }:
            LOGGER.warning(
                "Skipping test data load for unsupported input %s (type %s).",
                value_info.name,
                value_kind or "unknown",
            )
            return None, None, False, None
    inputs: dict[str, np.ndarray | list[np.ndarray]] = {}
    optional_flags: dict[str, bool] = {}
    reshaped_tensor_inputs = False
    normalized_sequence_inputs = False

    def _sequence_tensor_values_to_list(
        *,
        name: str,
        tensors: list[np.ndarray],
        tensor_type: onnx.TypeProto.Tensor,
    ) -> list[np.ndarray]:
        nonlocal normalized_sequence_inputs
        hint = sequence_element_shapes.get(name)
        if not tensors:
            dtype_info = onnx._mapping.TENSOR_TYPE_MAP.get(tensor_type.elem_type)
            if dtype_info is None:
                raise CodegenError(f"Sequence input {name} has unsupported elem_type.")
            if hint is not None:
                return []
            shape = tuple(
                dim.dim_value if dim.HasField("dim_value") else 1
                for dim in tensor_type.shape.dim
            )
            return [np.zeros(shape, dtype=dtype_info.np_dtype) for _ in range(0)]
        for tensor in tensors:
            if hint is not None:
                mismatch = validate_runtime_shape(hint, tensor.shape)
                if mismatch is not None:
                    raise CodegenError(f"Sequence input {name} item shape {mismatch}.")
                continue
            if tensor_type.shape.dim and len(tensor.shape) != len(
                tensor_type.shape.dim
            ):
                raise CodegenError(
                    f"Sequence input {name} has rank {tensor.ndim}, but the model "
                    f"expects rank {len(tensor_type.shape.dim)}."
                )
        first_shape = tensors[0].shape
        if any(tensor.shape != first_shape for tensor in tensors[1:]):
            if hint is not None:
                return [np.asarray(tensor) for tensor in tensors]
            if any(tensor.ndim != tensors[0].ndim for tensor in tensors[1:]):
                LOGGER.warning(
                    "Skipping sequence input %s with mixed tensor ranks in test data.",
                    name,
                )
                raise CodegenError(f"Sequence input {name} has mixed tensor ranks.")
            LOGGER.warning(
                "Sequence test input %s has variable element shapes; "
                "ragged inputs require explicit --sequence-element-shape hints.",
                name,
            )
            normalized_sequence_inputs = True
        return [np.asarray(tensor) for tensor in tensors]

    for index, path in enumerate(input_files):
        value_info = model_inputs[index]
        value_kind = value_info.type.WhichOneof("value")
        if value_kind == "tensor_type":
            tensor = onnx.TensorProto()
            tensor.ParseFromString(path.read_bytes())
            array = numpy_helper.to_array(tensor)
            tensor_type = value_info.type.tensor_type
            if tensor_type.HasField("shape"):
                target_shape: list[int] = []
                shape_known = True
                for dim in tensor_type.shape.dim:
                    if dim.HasField("dim_value"):
                        target_shape.append(int(dim.dim_value))
                    elif dim.HasField("dim_param"):
                        target_shape.append(1)
                    else:
                        shape_known = False
                        break
                if shape_known and target_shape:
                    expected = tuple(target_shape)
                    if array.shape != expected and array.size == int(
                        np.prod(target_shape, dtype=np.int64)
                    ):
                        LOGGER.warning(
                            "Reshaping test input %s from %s to %s to match model input.",
                            value_info.name,
                            array.shape,
                            expected,
                        )
                        array = array.reshape(expected)
                        reshaped_tensor_inputs = True
            inputs[value_info.name] = array
            continue
        if value_kind == "sparse_tensor_type":
            sparse = onnx.SparseTensorProto()
            sparse.ParseFromString(path.read_bytes())
            names = sparse_input_names(value_info.name)
            inputs[names.values], inputs[names.indices] = coo_arrays(sparse)
            continue
        if value_kind == "sequence_type":
            elem_type = value_info.type.sequence_type.elem_type
            if elem_type.WhichOneof("value") != "tensor_type":
                return None, None, False, None
            seq = onnx.SequenceProto()
            seq.ParseFromString(path.read_bytes())
            tensors = [numpy_helper.to_array(tensor) for tensor in seq.tensor_values]
            inputs[value_info.name] = _sequence_tensor_values_to_list(
                name=value_info.name,
                tensors=tensors,
                tensor_type=elem_type.tensor_type,
            )
            continue
        optional = onnx.OptionalProto()
        optional.ParseFromString(path.read_bytes())
        elem_type = value_info.type.optional_type.elem_type
        elem_kind = elem_type.WhichOneof("value")
        if elem_kind == "tensor_type":
            tensor_type = elem_type.tensor_type
            if optional.HasField("tensor_value"):
                inputs[value_info.name] = numpy_helper.to_array(optional.tensor_value)
                optional_flags[value_info.name] = True
                continue
            if not tensor_type.HasField("elem_type"):
                raise CodegenError(
                    f"Optional input {value_info.name} is missing elem_type."
                )
            dtype_info = onnx._mapping.TENSOR_TYPE_MAP.get(tensor_type.elem_type)
            if dtype_info is None:
                raise CodegenError(
                    f"Optional input {value_info.name} has unsupported elem_type."
                )
            shape: list[int] = []
            for dim in tensor_type.shape.dim:
                if dim.HasField("dim_value"):
                    shape.append(dim.dim_value)
                elif dim.HasField("dim_param"):
                    shape.append(1)
                else:
                    raise CodegenError(
                        f"Optional input {value_info.name} has unknown shape."
                    )
            inputs[value_info.name] = np.zeros(tuple(shape), dtype=dtype_info.np_dtype)
            optional_flags[value_info.name] = False
            continue
        if elem_kind == "sequence_type":
            seq_elem = elem_type.sequence_type.elem_type
            if seq_elem.WhichOneof("value") != "tensor_type":
                LOGGER.warning(
                    "Skipping test data load for non-tensor optional sequence input %s.",
                    value_info.name,
                )
                return None, None, False, None
            if optional.HasField("sequence_value"):
                tensors = [
                    numpy_helper.to_array(tensor)
                    for tensor in optional.sequence_value.tensor_values
                ]
                inputs[value_info.name] = _sequence_tensor_values_to_list(
                    name=value_info.name,
                    tensors=tensors,
                    tensor_type=seq_elem.tensor_type,
                )
                optional_flags[value_info.name] = True
            else:
                inputs[value_info.name] = _sequence_tensor_values_to_list(
                    name=value_info.name,
                    tensors=[],
                    tensor_type=seq_elem.tensor_type,
                )
                optional_flags[value_info.name] = False
            continue
        LOGGER.warning(
            "Skipping test data load for unsupported optional input %s.",
            value_info.name,
        )
        return None, None, False, None
    return (
        inputs,
        optional_flags,
        reshaped_tensor_inputs or normalized_sequence_inputs,
        inputs,
    )


def _load_test_data_outputs(
    model: onnx.ModelProto, data_dir: Path | None
) -> dict[str, "np.ndarray | list[np.ndarray]"] | None:
    if data_dir is None:
        return None
    if not data_dir.exists():
        raise CodegenError(f"Test data directory not found: {data_dir}")
    output_files = sorted(
        data_dir.glob("output_*.pb"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if not output_files:
        return None
    model_outputs = list(model.graph.output)
    if len(output_files) != len(model_outputs):
        raise CodegenError(
            "Test data output count does not match model outputs: "
            f"{len(output_files)} vs {len(model_outputs)}."
        )
    for value_info in model_outputs:
        value_kind = value_info.type.WhichOneof("value")
        if value_kind not in {"tensor_type", "sequence_type", "optional_type"}:
            LOGGER.warning(
                "Skipping test data load for unsupported output %s (type %s).",
                value_info.name,
                value_kind or "unknown",
            )
            return None
    outputs: dict[str, np.ndarray | list[np.ndarray]] = {}
    for index, path in enumerate(output_files):
        value_info = model_outputs[index]
        value_kind = value_info.type.WhichOneof("value")
        if value_kind == "tensor_type":
            tensor = onnx.TensorProto()
            tensor.ParseFromString(path.read_bytes())
            outputs[value_info.name] = numpy_helper.to_array(tensor)
            continue
        if value_kind == "sequence_type":
            seq = onnx.SequenceProto()
            seq.ParseFromString(path.read_bytes())
            outputs[value_info.name] = [
                numpy_helper.to_array(tensor) for tensor in seq.tensor_values
            ]
            continue
        optional = onnx.OptionalProto()
        optional.ParseFromString(path.read_bytes())
        elem_kind = value_info.type.optional_type.elem_type.WhichOneof("value")
        if elem_kind == "sequence_type":
            if optional.HasField("sequence_value"):
                outputs[value_info.name] = [
                    numpy_helper.to_array(tensor)
                    for tensor in optional.sequence_value.tensor_values
                ]
            else:
                outputs[value_info.name] = []
            continue
        if elem_kind == "tensor_type":
            if optional.HasField("tensor_value"):
                outputs[value_info.name] = numpy_helper.to_array(optional.tensor_value)
            else:
                tensor_type = value_info.type.optional_type.elem_type.tensor_type
                dtype_info = onnx._mapping.TENSOR_TYPE_MAP.get(tensor_type.elem_type)
                if dtype_info is None:
                    return None
                shape = [
                    dim.dim_value if dim.HasField("dim_value") else 1
                    for dim in tensor_type.shape.dim
                ]
                outputs[value_info.name] = np.zeros(shape, dtype=dtype_info.np_dtype)
            continue
        return None
    return outputs


def _format_command_line(argv: Sequence[str] | None) -> str:
    if argv is None:
        argv = sys.argv
    args = [str(arg) for arg in argv[1:]]
    if not args:
        return ""
    filtered: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--expected-checksum":
            skip_next = True
            continue
        if arg.startswith("--expected-checksum="):
            continue
        filtered.append(arg.replace("\\", "/"))
    if not filtered:
        return ""
    return shlex.join(filtered)


def _sequence_element_shape_map(
    args: argparse.Namespace,
) -> dict[str, SequenceElementShapeHint]:
    return parse_sequence_element_shape_hints(args.sequence_element_shape)


def _load_vectors_for(args: argparse.Namespace, model_checksum: str) -> VectorFile:
    """The vector file of ``verify --vectors``, checked against the model."""
    conflicts = [
        flag
        for flag, used in (
            ("--test-data-dir", args.test_data_dir is not None),
            ("--per-node-accuracy", args.per_node_accuracy),
            (f"--verification {args.verification}", args.verification != "global"),
        )
        if used
    ]
    if conflicts:
        raise ReferenceVectorError(
            f"--vectors cannot be combined with {', '.join(conflicts)}"
        )
    vector_file = load_vector_file(args.vectors)
    if vector_file.model_sha256 != model_checksum:
        raise ReferenceVectorError(
            f"The vector file {args.vectors} belongs to another model (sha256 "
            f"{vector_file.model_sha256}; {args.model.name} has "
            f"{model_checksum}). Hint: write the vectors again with "
            "emx-onnx-cgen vectors"
        )
    if not vector_file.vectors:
        raise ReferenceVectorError(f"The vector file {args.vectors} has no vectors")
    return vector_file


def _vector_testbench_inputs(vector_file: VectorFile, graph: Any) -> dict[str, Any]:
    """The inputs of the first vector; the binary reads every vector's inputs
    from its input file (``_check_vectors``)."""
    inputs = vector_file.vectors[0].inputs
    for value in graph.inputs:
        if value.name not in inputs:
            raise CodegenError(
                f"The vector file has no values for the graph input {value.name!r}"
            )
        if (
            not isinstance(value.type, TensorType)
            or value.type.is_optional
            or value.type.dtype.np_dtype != inputs[value.name].dtype
        ):
            raise CodegenError(
                f"The vector file gives {inputs[value.name].dtype} values for the "
                f"graph input {value.name!r}, which is not a tensor of that type"
            )
        shape = tuple(inputs[value.name].shape)
        if any(value.type.dim_params) or tuple(value.type.shape) != shape:
            stated = tuple(
                param or dim
                for param, dim in zip(value.type.dim_params, value.type.shape)
            )
            raise CodegenError(
                f"The vector file gives values of the shape {shape} for the graph "
                f"input {value.name!r}, which has the shape {stated}. Hint: pass "
                "the --input-dim options of the vector file (generator.input_dim)"
            )
    return dict(inputs)


def _check_vectors(
    reporter: Any,
    vector_file: VectorFile,
    *,
    exe_path: Path,
    temp_path: Path,
    input_names: Sequence[str],
    describe_exit_code: Callable[[int], str],
) -> tuple[str | None, str | None]:
    """Run the testbench on every vector and compare its outputs with the
    expected values of the file within its tolerance."""
    comparison = VectorComparison(vector_file.tolerance)
    started = reporter.start_step(
        f"  Running {len(vector_file.vectors)} reference vectors"
    )
    input_path = temp_path / "vector_inputs.bin"
    for vector in vector_file.vectors:
        with input_path.open("wb") as handle:
            for name in input_names:
                handle.write(np.ascontiguousarray(vector.inputs[name]).tobytes())
        try:
            result = subprocess.run(
                [str(exe_path), str(input_path)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=temp_path,
            )
            payload = json.loads(result.stdout)
        except subprocess.CalledProcessError as exc:
            message = (
                f"Testbench execution failed for vector {vector.id}: "
                + describe_exit_code(exc.returncode)
            )
            reporter.step_fail(message)
            return None, message
        except json.JSONDecodeError as exc:
            message = f"Failed to parse testbench JSON of vector {vector.id}: {exc}"
            reporter.step_fail(message)
            return None, message
        outputs = payload.get("outputs", {})
        for name, expected in vector.outputs.items():
            entry = outputs.get(name)
            actual = (
                None
                if entry is None
                else decode_testbench_array(entry["data"], expected.dtype).reshape(-1)
            )
            if actual is None or actual.size != expected.size:
                message = (
                    f"The testbench output {name!r} of vector {vector.id} does "
                    f"not have the {expected.size} values of the vector file"
                )
                reporter.step_fail(message)
                return None, message
            comparison.add(vector.id, name, expected, actual)
    summary = (
        f"vectors: {len(vector_file.vectors)}, tolerance "
        f"{vector_file.tolerance_text}, max abs diff {comparison.max_diff:.3g}, "
        f"bit-identical {comparison.bit_identical}/{comparison.values}"
    )
    if comparison.outside:
        reporter.step_fail(summary)
        for deviation in comparison.outside[:10]:
            reporter.info(f"    {deviation.format()} (diff {deviation.diff:.3g})")
        return None, (
            f"{len(comparison.outside)} of {comparison.values} values outside "
            f"the tolerance {vector_file.tolerance_text} ({summary}); worst "
            f"{comparison.worst.format()}"
        )
    reporter.step_ok(started)
    if comparison.worst is not None:
        reporter.info(f"  Largest deviation: {comparison.worst.format()}")
    return f"OK ({summary})", None


def _file_input(
    values: object, value_type: object, *, any_size: bool = False
) -> FileTestbenchInput | None:
    """A large tensor input, in the model's dtype, for the testbench input file;
    with ``any_size`` every tensor input of a supported dtype."""

    if not isinstance(value_type, TensorType) or not isinstance(values, np.ndarray):
        return None
    if value_type.is_optional:
        return None  # the file would need its presence flag first
    values = values.astype(value_type.dtype.np_dtype, copy=False)
    suits = FileTestbenchInput.suits(values, any_size=any_size)
    return FileTestbenchInput(values) if suits else None


def _with_file_inputs(
    testbench_inputs: dict[str, Any] | None, graph: Any, *, any_size: bool = False
):
    """Testbench values for codegen; large tensors (with ``any_size`` all
    tensors) are marked to be read from file."""

    if testbench_inputs is None:
        return None
    types = {value.name: value.type for value in graph.inputs}
    marked: dict[str, Any] = {}
    for name, values in testbench_inputs.items():
        file_input = _file_input(values, types.get(name), any_size=any_size)
        marked[name] = values if file_input is None else file_input
    return marked


def _import_with_bounds(model: onnx.ModelProto, args: argparse.Namespace):
    """Import as the compiler does: the --input-dim bounds decide If branches."""

    overrides = _input_dim_overrides(args)
    prepared = prepare_onnx_model(
        model,
        dim_param_upper_bounds=overrides.upper_bounds,
        dim_param_lower_bounds=overrides.lower_bounds,
    )
    return import_onnx(prepared, _prepared=True)


def _input_dim_overrides(args: argparse.Namespace) -> InputDimOverrides:
    return parse_input_dim_overrides(getattr(args, "input_dim", []))


def _model_sequence_input_requires_shape_hint(
    model: onnx.ModelProto, input_name: str
) -> bool:
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    initializer_names.update(
        sparse_init.values.name for sparse_init in model.graph.sparse_initializer
    )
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


def _load_model_and_checksum(
    model_path: Path,
) -> tuple[onnx.ModelProto, str]:
    model_bytes = model_path.read_bytes()
    digest = hashlib.sha256()
    digest.update(model_bytes)
    model = onnx.load_model_from_string(model_bytes)
    return model, digest.hexdigest()


def _generated_checksum(generated: str) -> str:
    # The memory section derives from the code, so it does not change the
    # checksum (the expectation files keep theirs).
    digest = hashlib.sha256()
    digest.update(without_memory_section(generated).encode("utf-8"))
    return digest.hexdigest()


def _report_model_details(
    reporter: _VerifyReporter,
    *,
    model_path: Path,
    model_checksum: str,
    operators: Sequence[str],
    opset_version: int | None,
    node_count: int,
    initializer_count: int,
    input_count: int,
    output_count: int,
    dynamic_input_dims: Sequence[DynamicInputDim] = (),
    fixed_input_dims: Sequence[AppliedInputDim] = (),
) -> None:
    operators_display = ", ".join(operators) if operators else "(none)"
    reporter.info(f"  Model operators ({len(operators)}): {operators_display}")
    reporter.info(
        f"  Model file size: {_format_artifact_size(model_path.stat().st_size)}"
    )
    reporter.info(f"  Model checksum (sha256): {model_checksum}")
    if opset_version is not None:
        reporter.info(f"  Opset version: {opset_version}")
    reporter.info(
        "  Counts: "
        f"nodes={node_count}, "
        f"initializers={initializer_count}, "
        f"inputs={input_count}, "
        f"outputs={output_count}"
    )
    fixed_by_position = {
        (dim.input_name, dim.axis): dim.value for dim in fixed_input_dims
    }

    def format_dynamic_dim(dim: DynamicInputDim) -> str:
        text = dim.format()
        value = fixed_by_position.get((dim.input_name, dim.axis))
        if value is not None:
            text += f" -> {value}"
        return text

    dynamic_display = (
        ", ".join(format_dynamic_dim(dim) for dim in dynamic_input_dims)
        if dynamic_input_dims
        else "(none)"
    )
    reporter.info(
        f"  Dynamic input dimensions ({len(dynamic_input_dims)}): {dynamic_display}"
    )


def _report_codegen_timings(
    reporter: _VerifyReporter, *, timings: Mapping[str, float]
) -> None:
    if not timings:
        return
    order = [
        ("import_onnx", "import"),
        ("concretize_shapes", "concretize"),
        ("collect_variable_dims", "var_dims"),
        ("lower_model", "lower"),
        ("emit_model", "emit"),
        ("emit_model_with_data_file", "emit_data"),
        ("collect_weight_data", "weights"),
    ]
    seen = set()
    parts: list[str] = []
    for key, label in order:
        if key not in timings:
            continue
        parts.append(f"{label}={timings[key]:.3f}s")
        seen.add(key)
    for key in sorted(k for k in timings if k not in seen):
        parts.append(f"{key}={timings[key]:.3f}s")
    reporter.info(f"  Codegen timing: {', '.join(parts)}")


def _collect_model_operators(model: onnx.ModelProto) -> list[str]:
    operators: list[str] = []
    seen: set[str] = set()
    for node in model.graph.node:
        op_name = f"{node.domain}.{node.op_type}" if node.domain else node.op_type
        if op_name in seen:
            continue
        seen.add(op_name)
        operators.append(op_name)
    return operators


def _model_opset_version(model: onnx.ModelProto, *, domain: str = "") -> int | None:
    if not model.opset_import:
        return None
    domains = (domain,) if domain else ("", "ai.onnx")
    for target_domain in domains:
        for opset in model.opset_import:
            if opset.domain == target_domain:
                return opset.version
    return None
