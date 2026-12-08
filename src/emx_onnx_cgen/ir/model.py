from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import Iterable, Mapping, Sequence

import numpy as np

from shared.scalar_types import ScalarType

from ..errors import UnsupportedOpError


@dataclass(frozen=True)
class TensorType:
    dtype: ScalarType
    shape: tuple[int, ...]
    dim_params: tuple[str | None, ...]
    is_optional: bool = False


@dataclass(frozen=True)
class SequenceType:
    elem: TensorType
    is_optional: bool = False


ValueType = TensorType | SequenceType


@dataclass(frozen=True)
class Value:
    name: str
    type: ValueType

    @property
    def tensor_type(self) -> TensorType:
        """The tensor type of this value; a sequence value is rejected."""
        if not isinstance(self.type, TensorType):
            raise UnsupportedOpError(
                f"Value '{self.name}' is a sequence where an op expects a tensor; "
                "only ops that take sequences accept it"
            )
        return self.type

    @property
    def sequence_type(self) -> SequenceType:
        """The sequence type of this value; a tensor value is rejected."""
        if not isinstance(self.type, SequenceType):
            raise UnsupportedOpError(
                f"Value '{self.name}' is a tensor where an op expects a sequence; "
                "only ops that take sequences accept it"
            )
        return self.type


# np.bool_ is not an np.number, but int() and float() accept it.
_NUMERIC_ATTR_TYPES = (int, float, np.number, np.bool_)


@dataclass(frozen=True)
class Node:
    op_type: str
    name: str | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: Mapping[str, object]
    domain: str | None = None
    # Path of the ONNX node this node implements (see node_paths), or None
    # for a node the import created.
    origin: str | None = None

    def attr_int(self, name: str, default: int | None = None) -> int:
        """Integer attribute ``name``, or ``default``; required if ``default`` is None."""
        return int(self._numeric_attr(name, default, "an integer"))

    def attr_float(self, name: str, default: float | None = None) -> float:
        """Float attribute ``name``, or ``default``; required if ``default`` is None."""
        return float(self._numeric_attr(name, default, "a number"))

    def optional_attr_int(self, name: str) -> int | None:
        """Integer attribute ``name``, or None if the node does not set it."""
        return self.attr_int(name) if name in self.attrs else None

    def optional_attr_float(self, name: str) -> float | None:
        """Float attribute ``name``, or None if the node does not set it."""
        return self.attr_float(name) if name in self.attrs else None

    def attr_ints(
        self, name: str, default: Sequence[int] | None = None
    ) -> tuple[int, ...]:
        """Integer list attribute ``name``, or ``default``; required if ``default`` is None."""
        return tuple(int(v) for v in self._list_attr(name, default, "integers"))

    def attr_floats(
        self, name: str, default: Sequence[float] | None = None
    ) -> tuple[float, ...]:
        """Float list attribute ``name``, or ``default``; required if ``default`` is None."""
        return tuple(float(v) for v in self._list_attr(name, default, "numbers"))

    def optional_attr_ints(self, name: str) -> tuple[int, ...] | None:
        """Integer list attribute ``name``, or None if the node does not set it."""
        return self.attr_ints(name) if name in self.attrs else None

    def optional_attr_floats(self, name: str) -> tuple[float, ...] | None:
        """Float list attribute ``name``, or None if the node does not set it."""
        return self.attr_floats(name) if name in self.attrs else None

    def attr_str(self, name: str, default: str | None = None) -> str:
        """String attribute ``name``, or ``default``; required if ``default`` is None."""
        if name not in self.attrs:
            if default is None:
                raise self._missing_attr_error(name)
            return default
        return self._decode_str(name, self.attrs[name], "a string")

    def optional_attr_str(self, name: str) -> str | None:
        """String attribute ``name``, or None if the node does not set it."""
        return self.attr_str(name) if name in self.attrs else None

    def attr_strs(
        self, name: str, default: Sequence[str] | None = None
    ) -> tuple[str, ...]:
        """String list attribute ``name``, or ``default``; required if ``default`` is None."""
        if name not in self.attrs:
            if default is None:
                raise self._missing_attr_error(name)
            return tuple(default)
        value = self.attrs[name]
        if not isinstance(value, (list, tuple, np.ndarray)):
            raise self._attr_type_error(name, value, "a list of strings")
        return tuple(
            self._decode_str(name, item, "a list of strings") for item in value
        )

    def optional_attr_strs(self, name: str) -> tuple[str, ...] | None:
        """String list attribute ``name``, or None if the node does not set it."""
        return self.attr_strs(name) if name in self.attrs else None

    def _decode_str(self, name: str, value: object, kind: str) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                pass
        raise self._attr_type_error(name, value, kind)

    def _numeric_attr(
        self, name: str, default: float | None, kind: str
    ) -> int | float | np.number | np.bool_:
        if name not in self.attrs:
            if default is None:
                raise self._missing_attr_error(name)
            return default
        value = self.attrs[name]
        if isinstance(value, _NUMERIC_ATTR_TYPES):
            return value
        raise self._attr_type_error(name, value, kind)

    def _list_attr(
        self, name: str, default: Sequence[float] | None, kind: str
    ) -> Iterable[float | np.integer | np.floating | np.bool_]:
        if name not in self.attrs:
            if default is None:
                raise self._missing_attr_error(name)
            return default
        value = self.attrs[name]
        if isinstance(value, (list, tuple, np.ndarray)) and all(
            isinstance(item, _NUMERIC_ATTR_TYPES) for item in value
        ):
            return value
        raise self._attr_type_error(name, value, f"a list of {kind}")

    def _missing_attr_error(self, name: str) -> UnsupportedOpError:
        return UnsupportedOpError(
            f"{self.op_type} node {self.name or '<unnamed>'}: required attribute "
            f"'{name}' is missing. "
            "Hint: check the model with onnx.checker.check_model."
        )

    def _attr_type_error(
        self, name: str, value: object, kind: str
    ) -> UnsupportedOpError:
        return UnsupportedOpError(
            f"{self.op_type} node {self.name or '<unnamed>'}: attribute "
            f"'{name}' must be {kind}, got {type(value).__name__}. "
            "Hint: check the model with onnx.checker.check_model."
        )


@dataclass(frozen=True)
class Initializer:
    name: str
    type: TensorType
    data: np.ndarray


@dataclass(frozen=True)
class Graph:
    inputs: tuple[Value, ...]
    outputs: tuple[Value, ...]
    nodes: tuple[Node, ...]
    initializers: tuple[Initializer, ...]
    values: tuple[Value, ...] = ()
    opset_imports: tuple[tuple[str, int], ...] = ()

    def find_value(self, name: str) -> Value:
        for value in chain(self.inputs, self.outputs, self.values):
            if value.name == name:
                return value
        for initializer in self.initializers:
            if initializer.name == name:
                return Value(name=initializer.name, type=initializer.type)
        raise KeyError(name)
