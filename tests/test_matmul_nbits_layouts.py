"""MatMulNBits with the 1-D `scales`/`zero_points` of older ONNX Runtime exports
(`[N * k_blocks]`), checked against ORT."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.contrib_layouts import reshape_flat_matmul_nbits_params
from emx_onnx_cgen.errors import UnsupportedOpError

_M, _K, _N, _BLOCK_SIZE = 2, 48, 3, 16
_K_BLOCKS = math.ceil(_K / _BLOCK_SIZE)


def _model(
    *,
    bits: int = 4,
    zero_points: str | None = None,
    flat: bool = True,
    scales_as_input: bool = False,
) -> onnx.ModelProto:
    """A [M, K] times the N x K weights, three blocks per column.

    `zero_points` is None, "packed" (uint8, `bits` per block) or "float";
    `flat` gives scales and zero points the 1-D layout.
    """
    blob_size = _BLOCK_SIZE * bits // 8
    b = (np.arange(_N * _K_BLOCKS * blob_size) * 37 % 256).astype(np.uint8)
    scales = np.linspace(0.25, 1.0, _N * _K_BLOCKS, dtype=np.float32)
    initializers = [
        numpy_helper.from_array(b.reshape(_N, _K_BLOCKS, blob_size), "b"),
    ]
    inputs = [helper.make_tensor_value_info("a", TensorProto.FLOAT, [_M, _K])]
    scales = scales if flat else scales.reshape(_N, _K_BLOCKS)
    if scales_as_input:
        inputs.append(
            helper.make_tensor_value_info("scales", TensorProto.FLOAT, scales.shape)
        )
    else:
        initializers.append(numpy_helper.from_array(scales, "scales"))
    node_inputs = ["a", "b", "scales"]
    if zero_points is not None:
        if zero_points == "packed":
            columns = math.ceil(_K_BLOCKS * bits / 8)
            values = (np.arange(_N * columns) * 53 % 256).astype(np.uint8)
        else:
            columns = _K_BLOCKS
            values = np.linspace(-3.0, 9.0, _N * columns, dtype=np.float32)
        values = values if flat else values.reshape(_N, columns)
        initializers.append(numpy_helper.from_array(values, "zero_points"))
        node_inputs.append("zero_points")
    node = helper.make_node(
        "MatMulNBits",
        node_inputs,
        ["y"],
        domain="com.microsoft",
        K=_K,
        N=_N,
        bits=bits,
        block_size=_BLOCK_SIZE,
    )
    graph = helper.make_graph(
        [node],
        "matmul_nbits_layouts",
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [_M, _N])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 18),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 8
    return model


@pytest.mark.parametrize(
    ("bits", "zero_points"),
    [(4, None), (4, "packed"), (8, "packed"), (4, "float")],
)
def test_flat_scales_and_zero_points_match_ort(
    bits: int, zero_points: str | None, tmp_path: Path
) -> None:
    verify_for_dims(_model(bits=bits, zero_points=zero_points), tmp_path, [{}])


def test_flat_and_2d_layouts_generate_the_same_kernel() -> None:
    flat = Compiler(CompilerOptions()).compile(_model(zero_points="packed"))
    nested = Compiler(CompilerOptions()).compile(
        _model(zero_points="packed", flat=False)
    )
    assert flat == nested


def test_flat_scales_from_a_graph_input_are_rejected() -> None:
    with pytest.raises(UnsupportedOpError, match=r"shape \(3, 3\)"):
        Compiler(CompilerOptions()).compile(_model(scales_as_input=True))


def test_flat_scales_read_in_a_subgraph_keep_their_shape() -> None:
    model = _model()
    branch = helper.make_graph(
        [helper.make_node("Identity", ["scales"], ["s"])],
        "branch",
        [],
        [helper.make_tensor_value_info("s", TensorProto.FLOAT, [_N * _K_BLOCKS])],
    )
    model.graph.node.append(
        helper.make_node(
            "If", ["cond"], ["s_out"], then_branch=branch, else_branch=branch
        )
    )
    model.graph.initializer.append(numpy_helper.from_array(np.array(True), "cond"))
    reshape_flat_matmul_nbits_params(model)
    scales = next(t for t in model.graph.initializer if t.name == "scales")
    assert list(scales.dims) == [_N * _K_BLOCKS]
