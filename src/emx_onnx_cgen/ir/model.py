from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import Mapping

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


@dataclass(frozen=True)
class Node:
    op_type: str
    name: str | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: Mapping[str, object]
    domain: str | None = None

    def attr_int(self, name: str, default: int | None = None) -> int:
        """Integer attribute ``name``, or ``default``; required if ``default`` is None."""
        return int(self._numeric_attr(name, default, "an integer"))

    def attr_float(self, name: str, default: float | None = None) -> float:
        """Float attribute ``name``, or ``default``; required if ``default`` is None."""
        return float(self._numeric_attr(name, default, "a number"))

    def _numeric_attr(
        self, name: str, default: float | None, kind: str
    ) -> int | float | np.number:
        if name not in self.attrs:
            if default is None:
                raise KeyError(name)
            return default
        value = self.attrs[name]
        if isinstance(value, (int, float, np.number)):
            return value
        raise UnsupportedOpError(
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
