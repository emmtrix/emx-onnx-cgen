"""Reshape indexes its input and output directly where it merges or splits axes."""

from __future__ import annotations

from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.axis_loops import ReshapeLoopNest


def test_merge_loops_over_the_input_axes() -> None:
    nest = ReshapeLoopNest.between((2, 3, 4), (2, 12))
    assert nest is not None
    assert nest.loop_vars == ("i0", "j1", "j2")
    assert nest.loop_sizes == (2, 3, 4)
    assert nest.input_index == "[i0][j1][j2]"
    assert nest.output_index == "[i0][j1 * 4 + j2]"


def test_split_loops_over_the_output_axes() -> None:
    nest = ReshapeLoopNest.between((1, 24), (2, 3, 4))
    assert nest is not None
    assert nest.loop_vars == ("i0", "i1", "i2")
    assert nest.input_index == "[0][(i0 * 3 + i1) * 4 + i2]"
    assert nest.output_index == "[i0][i1][i2]"


def test_merge_and_split_in_one_reshape() -> None:
    nest = ReshapeLoopNest.between((2, 3, 20), (6, 4, 5))
    assert nest is not None
    assert nest.loop_vars == ("j0", "j1", "i1", "i2")
    assert nest.input_index == "[j0][j1][i1 * 5 + i2]"
    assert nest.output_index == "[j0 * 3 + j1][i1][i2]"


def test_axes_of_extent_1_take_the_subscript_0() -> None:
    nest = ReshapeLoopNest.between((3, 4), (3, 1, 4))
    assert nest is not None
    assert nest.loop_vars == ("i0", "i2")
    assert nest.input_index == "[i0][i2]"
    assert nest.output_index == "[i0][0][i2]"


def test_rank_0_is_an_array_of_one_element() -> None:
    nest = ReshapeLoopNest.between((), (1, 1))
    assert nest is not None
    assert nest.loop_vars == ()
    assert nest.input_index == "[0]"
    assert nest.output_index == "[0][0]"


def test_dynamic_axis_matches_by_name() -> None:
    nest = ReshapeLoopNest.between(("n", 3, 4), ("n", 12))
    assert nest is not None
    assert nest.loop_sizes == ("n", 3, 4)
    assert nest.output_index == "[i0][j1 * 4 + j2]"


@pytest.mark.parametrize(
    ("input_dims", "output_dims"),
    [
        ((6, 4), (4, 6)),  # regroups on both sides
        (("n", 2), ("m", 2)),
        (("n", 4), (2, "m")),
        ((-1, 4), (-1, 4)),  # unnamed dynamic dims
        ((0, 4), (4, 0)),
    ],
)
def test_no_direct_nest(
    input_dims: tuple[int | str, ...], output_dims: tuple[int | str, ...]
) -> None:
    assert ReshapeLoopNest.between(input_dims, output_dims) is None


def _reshape_model(
    input_shape: list[int | str], shape: list[int], output_shape: list[int | str]
) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["x", "shape"], ["y"])],
        "reshape",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        initializer=[
            helper.make_tensor("shape", TensorProto.INT64, [len(shape)], shape)
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


@pytest.mark.parametrize(
    ("input_shape", "shape", "output_shape", "assignment"),
    [
        (
            [2, 3, 4],
            [2, 12],
            [2, 12],
            "output[i0][j1 * 4 + j2] = input0[i0][j1][j2];",
        ),
        (
            [2, 12],
            [2, 3, 4],
            [2, 3, 4],
            "output[i0][i1][i2] = input0[i0][i1 * 4 + i2];",
        ),
        (
            [2, 3, 20],
            [6, 4, 5],
            [6, 4, 5],
            "output[j0 * 3 + j1][i1][i2] = input0[j0][j1][i1 * 5 + i2];",
        ),
        (
            ["n", 3, 4],
            [0, 12],
            ["n", 12],
            "output[i0][j1 * 4 + j2] = input0[i0][j1][j2];",
        ),
    ],
)
def test_reshape_without_flat_view(
    tmp_path: Path,
    input_shape: list[int | str],
    shape: list[int],
    output_shape: list[int | str],
    assignment: str,
) -> None:
    model = _reshape_model(input_shape, shape, output_shape)
    generated = Compiler(CompilerOptions()).compile(model)
    assert assignment in generated
    assert "(const float *)" not in generated
    dim_sets = [{"n": 1}, {"n": 3}] if "n" in input_shape else [{}]
    verify_for_dims(model, tmp_path, dim_sets)


def test_regrouping_reshape_reads_a_flat_view(tmp_path: Path) -> None:
    model = _reshape_model([6, 4], [4, 6], [4, 6])
    generated = Compiler(CompilerOptions()).compile(model)
    assert "output[i0][i1] = input0_data[(i0 * 6 + i1)];" in generated
    verify_for_dims(model, tmp_path, [{}])
