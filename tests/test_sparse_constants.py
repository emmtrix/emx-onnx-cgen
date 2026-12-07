"""Sparse tensors that are part of the model: Constant(sparse_value), sparse initializers."""

from __future__ import annotations

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen.errors import UnsupportedOpError
from emx_onnx_cgen.onnx_import import import_onnx
from emx_onnx_cgen.sparse_inputs import dense_array


def _sparse(indices: list[int], index_dims: list[int]) -> onnx.SparseTensorProto:
    values = helper.make_tensor("w", TensorProto.FLOAT, [2], [1.5, -2.0])
    index_tensor = helper.make_tensor("w_idx", TensorProto.INT64, index_dims, indices)
    return helper.make_sparse_tensor(values, index_tensor, [2, 3])


def test_dense_array_accepts_linear_and_coordinate_indices() -> None:
    expected = np.array([[1.5, 0.0, 0.0], [0.0, 0.0, -2.0]], dtype=np.float32)
    np.testing.assert_array_equal(dense_array(_sparse([0, 5], [2])), expected)
    np.testing.assert_array_equal(dense_array(_sparse([0, 0, 1, 2], [2, 2])), expected)


@pytest.mark.parametrize(
    ("indices", "index_dims"), [([0, 6], [2]), ([0, 0, 2, 0], [2, 2])]
)
def test_dense_array_rejects_indices_outside_the_dims(
    indices: list[int], index_dims: list[int]
) -> None:
    with pytest.raises(UnsupportedOpError, match="'w' has indices that do not fit"):
        dense_array(_sparse(indices, index_dims))


def _model(
    nodes: list[onnx.NodeProto],
    sparse_initializer: list[onnx.SparseTensorProto] | None = None,
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        "sparse",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        sparse_initializer=sparse_initializer,
    )
    return helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])


def test_constant_sparse_value_becomes_dense_initializer() -> None:
    model = _model(
        [
            helper.make_node("Constant", [], ["w"], sparse_value=_sparse([0, 5], [2])),
            helper.make_node("Add", ["x", "w"], ["y"]),
        ]
    )
    (initializer,) = import_onnx(model).initializers
    assert initializer.name == "w"
    np.testing.assert_array_equal(initializer.data, [[1.5, 0.0, 0.0], [0.0, 0.0, -2.0]])


def test_sparse_initializer_names_are_read_from_their_values() -> None:
    # SparseTensorProto has no name field; reading it raised AttributeError.
    model = _model(
        [helper.make_node("Add", ["x", "w"], ["y"])],
        sparse_initializer=[_sparse([0, 5], [2])],
    )
    import_onnx(model)
