from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import hashlib

import numpy as np
import numpy.typing as npt

# Larger tensor inputs are read from the testbench input file: as C literals,
# the 5.5M floats of an LLM's SSM state made gcc the slowest step of verify.
FILE_INPUT_MIN_ELEMENTS = 4096
_FILE_INPUT_DTYPES = frozenset(
    np.dtype(name)
    for name in (
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float32",
        "float64",
    )
)


@dataclass(frozen=True, eq=False)
class FileTestbenchInput:
    """A testbench input the binary reads from its input file, not a literal.

    The file holds the values in C order with the dtype's native layout; the
    generated code names their SHA-256 so that its checksum still covers them.
    """

    values: np.ndarray

    @staticmethod
    def suits(values: object, *, any_size: bool = False) -> bool:
        """Whether the binary reads ``values`` from its input file: large
        inputs, or every input of a supported dtype with ``any_size`` (one
        binary for several input sets, ``verify --vectors``)."""
        return (
            isinstance(values, np.ndarray)
            and values.dtype in _FILE_INPUT_DTYPES
            and (any_size or values.size >= FILE_INPUT_MIN_ELEMENTS)
        )

    def payload(self) -> bytes:
        return np.ascontiguousarray(self.values).tobytes(order="C")

    def digest(self) -> str:
        return hashlib.sha256(self.payload()).hexdigest()


@dataclass(frozen=True)
class StateTestbenchData:
    """Values for the multi-step testbench of a model with state pairs.

    The testbench resets the state, loads ``initial_state`` (per state input;
    missing entries stay zero) and calls the model ``steps`` times. Every other
    graph input takes its value of each call from ``step_inputs``, whose
    arrays carry a leading axis of length ``steps``; inputs without an entry
    are filled with random values.
    """

    steps: int
    initial_state: Mapping[str, np.ndarray] = field(default_factory=dict)
    step_inputs: Mapping[str, np.ndarray] = field(default_factory=dict)


def _convert_hex_floats(value: Any) -> Any:
    if isinstance(value, list):
        return [_convert_hex_floats(item) for item in value]
    if isinstance(value, str):
        return float.fromhex(value)
    return value


def _is_float_like_dtype(dtype: npt.DTypeLike) -> bool:
    resolved = np.dtype(dtype)
    return np.issubdtype(resolved, np.floating) or resolved.name == "bfloat16"


def _is_float8_dtype(dtype: npt.DTypeLike) -> bool:
    resolved = np.dtype(dtype)
    return resolved.name.startswith("float8_") or resolved.name.startswith("float4_")


def decode_testbench_array(data: object, dtype: npt.DTypeLike) -> np.ndarray:
    """Decode testbench JSON data into a numpy array.

    Floating-point values are expected to be hex strings (C99 %a formatting).
    Float8 values are emitted as semantic float hex strings as well.
    """
    if _is_float8_dtype(dtype):
        return np.array(_convert_hex_floats(data), dtype=dtype)
    if _is_float_like_dtype(dtype):
        data = _convert_hex_floats(data)
    return np.array(data, dtype=dtype)
