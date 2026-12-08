"""Elementwise kernels have no loops over static axes of extent 1."""

from __future__ import annotations

import re
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.axis_loops import ElementLoopNest


def test_static_axes_of_extent_1_get_no_loop() -> None:
    nest = ElementLoopNest.over((1, 14, 1, "n"))
    assert nest.index_vars == ("0", "i1", "0", "i3")
    assert nest.loop_vars == ("i1", "i3")
    assert nest.loop_sizes == (14, "n")
    assert nest.index == "[0][i1][0][i3]"


def test_dynamic_axis_keeps_its_loop() -> None:
    nest = ElementLoopNest.over(("n", 0))
    assert nest.loop_vars == ("i0", "i1")
    assert nest.index == "[i0][i1]"


def test_one_element_needs_no_loop() -> None:
    nest = ElementLoopNest.over((1,))
    assert nest.loop_vars == ()
    assert nest.index == "[0]"


def _broadcast_add_model() -> onnx.ModelProto:
    """The attention-mask Add of a decode step: batch and query length 1."""

    graph = helper.make_graph(
        [helper.make_node("Add", ["scores", "mask"], ["out"])],
        "broadcast_add",
        [
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 3, 1, "n"]),
            helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 1, "n"]),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 1, "n"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_broadcast_add_loops_over_the_other_axes_only(tmp_path: Path) -> None:
    generated = Compiler(CompilerOptions()).compile(_broadcast_add_model())
    assert re.search(r"< 1;", generated) is None
    assert "output[0][i1][0][i3] = " in generated
    # n may be 1 at run time, too
    verify_for_dims(_broadcast_add_model(), tmp_path, [{"n": 1}, {"n": 5}])
