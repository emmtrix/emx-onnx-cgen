"""Typed accessors of the IR: node attributes and tensor values."""

from __future__ import annotations

import pytest

from emx_onnx_cgen.errors import UnsupportedOpError
from emx_onnx_cgen.ir.model import Node, SequenceType, TensorType, Value
from shared.scalar_types import ScalarType


def _node(**attrs: object) -> Node:
    return Node(op_type="Foo", name="foo0", inputs=("x",), outputs=("y",), attrs=attrs)


def test_attr_int_and_float_convert_numeric_attributes() -> None:
    node = _node(axis=2, alpha=0.5, flag=True)
    assert node.attr_int("axis", 0) == 2
    assert node.attr_float("alpha", 1.0) == 0.5
    assert node.attr_float("axis") == 2.0
    assert node.attr_int("flag") == 1


def test_attr_defaults_apply_only_to_missing_attributes() -> None:
    node = _node(axis=0)
    assert node.attr_int("axis", 5) == 0
    assert node.attr_int("missing", 5) == 5
    assert node.attr_float("missing", 1e-5) == 1e-5


def test_required_attribute_raises_key_error() -> None:
    with pytest.raises(KeyError):
        _node().attr_int("axis")


def test_non_numeric_attribute_names_op_node_and_attribute() -> None:
    with pytest.raises(UnsupportedOpError, match="Foo node foo0: attribute 'axes'"):
        _node(axes=[0, 1]).attr_int("axes", 0)
    with pytest.raises(UnsupportedOpError, match="must be a number, got bytes"):
        _node(mode=b"linear").attr_float("mode")


def test_tensor_type_rejects_sequences() -> None:
    tensor = TensorType(ScalarType.F32, (2,), (None,))
    assert Value("x", tensor).tensor_type is tensor
    with pytest.raises(UnsupportedOpError, match="'s' is a sequence"):
        _ = Value("s", SequenceType(tensor)).tensor_type
