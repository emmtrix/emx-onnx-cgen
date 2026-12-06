"""Typed accessors of the IR: node attributes and tensor values."""

from __future__ import annotations

import numpy as np
import onnx
import pytest

from emx_onnx_cgen.errors import UnsupportedOpError
from emx_onnx_cgen.ir.model import Node, SequenceType, TensorType, Value
from emx_onnx_cgen.lowering.common import optional_tensor_attr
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


def test_missing_required_attribute_names_op_node_and_attribute() -> None:
    with pytest.raises(
        UnsupportedOpError, match="Foo node foo0: required attribute 'axis' is missing"
    ):
        _node().attr_int("axis")
    with pytest.raises(UnsupportedOpError, match="required attribute 'pads'"):
        _node().attr_ints("pads")


def test_non_numeric_attribute_names_op_node_and_attribute() -> None:
    with pytest.raises(UnsupportedOpError, match="Foo node foo0: attribute 'axes'"):
        _node(axes=[0, 1]).attr_int("axes", 0)
    with pytest.raises(UnsupportedOpError, match="must be a number, got bytes"):
        _node(mode=b"linear").attr_float("mode")


def test_optional_attributes_return_none_when_missing() -> None:
    node = _node(axis=np.int64(-1), clip=3, pads=[1, 2])
    assert node.optional_attr_int("axis") == -1
    assert node.optional_attr_float("clip") == 3.0
    assert node.optional_attr_ints("pads") == (1, 2)
    assert node.optional_attr_floats("pads") == (1.0, 2.0)
    assert node.optional_attr_int("missing") is None
    assert node.optional_attr_float("missing") is None
    assert node.optional_attr_ints("missing") is None
    assert node.optional_attr_floats("missing") is None


def test_list_attributes_convert_to_tuples() -> None:
    node = _node(pads=[0, np.int64(1)], scales=np.array([1.5, 2.0]))
    assert node.attr_ints("pads") == (0, 1)
    assert node.attr_floats("scales") == (1.5, 2.0)
    assert node.attr_ints("strides", (1,) * 2) == (1, 1)
    assert node.attr_floats("missing", ()) == ()


def test_numpy_bool_attributes_are_numeric() -> None:
    node = _node(upper=np.bool_(True), flags=np.array([True, False]))
    assert node.attr_int("upper") == 1
    assert node.attr_ints("flags") == (1, 0)


def test_non_list_attribute_names_op_node_and_attribute() -> None:
    with pytest.raises(
        UnsupportedOpError, match="attribute 'axis' must be a list of integers, got int"
    ):
        _node(axis=1).attr_ints("axis")
    with pytest.raises(UnsupportedOpError, match="must be a list of numbers, got list"):
        _node(modes=[b"a"]).attr_floats("modes")


def test_tensor_type_rejects_sequences() -> None:
    tensor = TensorType(ScalarType.F32, (2,), (None,))
    assert Value("x", tensor).tensor_type is tensor
    with pytest.raises(UnsupportedOpError, match="'s' is a sequence"):
        _ = Value("s", SequenceType(tensor)).tensor_type


def test_sequence_type_rejects_tensors() -> None:
    tensor = TensorType(ScalarType.F32, (2,), (None,))
    sequence = SequenceType(tensor)
    assert Value("s", sequence).sequence_type is sequence
    with pytest.raises(UnsupportedOpError, match="'x' is a tensor"):
        _ = Value("x", tensor).sequence_type


def test_string_attributes_decode_bytes() -> None:
    node = _node(mode=b"linear", name="already str", modes=[b"LEAF", "BRANCH_LT"])
    assert node.attr_str("mode") == "linear"
    assert node.attr_str("name") == "already str"
    assert node.attr_str("missing", "nearest") == "nearest"
    assert node.optional_attr_str("missing") is None
    assert node.attr_strs("modes") == ("LEAF", "BRANCH_LT")
    assert node.attr_strs("missing", ("Tanh",)) == ("Tanh",)
    assert node.optional_attr_strs("missing") is None


def test_non_string_attribute_names_op_node_and_attribute() -> None:
    with pytest.raises(UnsupportedOpError, match="'mode' must be a string, got int"):
        _node(mode=1).attr_str("mode")
    with pytest.raises(
        UnsupportedOpError, match="must be a list of strings, got bytes"
    ):
        _node(modes=b"LEAF").attr_strs("modes")
    with pytest.raises(UnsupportedOpError, match="must be a list of strings, got int"):
        _node(modes=[b"LEAF", 3]).attr_strs("modes")
    with pytest.raises(UnsupportedOpError, match="required attribute 'equation'"):
        _node().attr_str("equation")
    with pytest.raises(UnsupportedOpError, match="'mode' must be a string, got bytes"):
        _node(mode=b"\xff").attr_str("mode")


def test_string_list_attribute_accepts_numpy_arrays() -> None:
    assert _node(acts=np.array(["Tanh", "Relu"])).attr_strs("acts") == ("Tanh", "Relu")


def test_tensor_attribute_is_checked() -> None:
    tensor = onnx.helper.make_tensor("value", onnx.TensorProto.FLOAT, (1,), [2.0])
    assert optional_tensor_attr(_node(value=tensor), "value") is tensor
    assert optional_tensor_attr(_node(), "value") is None
    with pytest.raises(UnsupportedOpError, match="'value' must be a tensor, got float"):
        optional_tensor_attr(_node(value=2.0), "value")
