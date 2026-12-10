"""The memory report in the header comment and on the console."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from emx_onnx_cgen import cli
from emx_onnx_cgen.codegen.memory_report import (
    MemoryReport,
    TemporaryMemory,
    format_bytes,
    memory_section_lines,
    without_memory_section,
)
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.state import StatePair


def _chain_model(width: int = 512) -> onnx.ModelProto:
    """x -> Relu -> Neg -> Add(x) -> y: two float[1][width] temporaries."""

    nodes = [
        helper.make_node("Relu", ["x"], ["a"]),
        helper.make_node("Neg", ["a"], ["b"]),
        helper.make_node("Add", ["b", "x"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "chain",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, width])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, width])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_format_bytes() -> None:
    assert format_bytes(108) == "108 bytes"
    assert format_bytes(2048) == "2.0 KiB"
    assert format_bytes(3 * 1024**2) == "3.0 MiB"
    assert format_bytes(5 * 1024**3) == "5.00 GiB"


def test_report_lines_and_total() -> None:
    report = MemoryReport(
        weights_file=4 * 1024**2,
        weights_source=100,
        state=2048,
        state_arrays=2,
        state_on_heap=True,
        temporaries=TemporaryMemory(stack=64, static=0, heap_peak=4096),
        weight_file_name="model.bin",
    )
    assert report.total == 4 * 1024**2 + 100 + 2048 + 64 + 4096
    assert report.lines() == [
        "weights: 4.0 MiB (4.0 MiB from model.bin, 100 bytes in the C source)",
        "state: 2.0 KiB in 2 arrays (heap)",
        "temporaries: heap peak 4.0 KiB, static 0 bytes, stack 64 bytes",
        "total: 4.0 MiB",
    ]


def test_static_data_above_two_gib_gets_a_note() -> None:
    # A 1.5 GiB pool and 1 GiB of static state: too much for Windows.
    report = MemoryReport(
        weights_file=0,
        weights_source=0,
        state=1024**3,
        state_arrays=1,
        state_on_heap=False,
        temporaries=TemporaryMemory(stack=0, static=3 * 1024**3 // 2, heap_peak=0),
        weight_file_name="model.bin",
    )
    assert report.lines()[-1].startswith(
        "note: 2.50 GiB of static data is more than a Windows executable"
    )
    on_heap = MemoryReport(
        weights_file=0,
        weights_source=0,
        state=1024**3,
        state_arrays=1,
        state_on_heap=True,
        temporaries=TemporaryMemory(stack=0, static=3 * 1024**3 // 2, heap_peak=0),
        weight_file_name="model.bin",
    )
    assert not on_heap.lines()[-1].startswith("note:")


def test_unbounded_runtime_temporaries_have_no_total() -> None:
    report = MemoryReport(
        weights_file=0,
        weights_source=0,
        state=0,
        state_arrays=0,
        state_on_heap=False,
        temporaries=TemporaryMemory(heap_peak=None, runtime_sized=True),
        weight_file_name="model.bin",
    )
    assert report.total is None
    assert report.lines()[1] == "state: none"
    assert report.lines()[-1] == "total: unbounded"


def test_scoped_heap_peak_counts_only_live_temporaries() -> None:
    # single-write: every temporary keeps a variable of its own.
    # a (2 KiB) dies after Neg, b (2 KiB) is created by Neg: both are alive
    # during Neg, so the peak is 4 KiB, not more.
    generated = Compiler(
        CompilerOptions(large_temp_storage="malloc-scoped", tensor_views="single-write")
    ).compile(_chain_model())
    lines = memory_section_lines(generated)
    assert lines[0] == "weights: 0 bytes"
    assert lines[1] == "state: none"
    assert lines[2] == ("temporaries: heap peak 4.0 KiB, static 0 bytes, stack 0 bytes")
    assert lines[3] == "total: 4.0 KiB"


def test_static_and_stack_temporaries() -> None:
    # single-write: every temporary keeps a variable of its own.
    static = Compiler(
        CompilerOptions(large_temp_storage="static", tensor_views="single-write")
    ).compile(_chain_model())
    assert memory_section_lines(static)[2] == (
        "temporaries: heap peak 0 bytes, static 4.0 KiB, stack 0 bytes"
    )
    small = Compiler(CompilerOptions(tensor_views="single-write")).compile(
        _chain_model(width=8)
    )
    assert memory_section_lines(small)[2] == (
        "temporaries: heap peak 0 bytes, static 0 bytes, stack 64 bytes"
    )


def test_weights_and_state_are_reported() -> None:
    weight = numpy_helper.from_array(np.ones((64, 64), dtype=np.float32), "w")
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["h"]),
        helper.make_node("Add", ["h", "acc"], ["acc_next"]),
        helper.make_node("Relu", ["acc_next"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "state",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64]),
            helper.make_tensor_value_info("acc", TensorProto.FLOAT, [1, 64]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64]),
            helper.make_tensor_value_info("acc_next", TensorProto.FLOAT, [1, 64]),
        ],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    options = CompilerOptions(
        state_pairs=(StatePair("acc", "acc_next"),), large_weight_threshold=1024
    )
    generated, _ = Compiler(options).compile_with_weight_data(model)
    lines = memory_section_lines(generated)
    assert lines[0] == "weights: 16.0 KiB (16.0 KiB from model.bin)"
    assert lines[1] == "state: 256 bytes in 1 array (static)"
    heap = Compiler(
        CompilerOptions(
            state_pairs=(StatePair("acc", "acc_next"),), state_storage="malloc"
        )
    ).compile(model)
    assert memory_section_lines(heap)[1] == "state: 256 bytes in 1 array (heap)"


def test_runtime_temporaries_are_sized_at_their_bounds() -> None:
    nodes = [
        helper.make_node("Relu", ["x"], ["a"]),
        helper.make_node("Neg", ["a"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "runtime",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 256])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    unbounded = Compiler(CompilerOptions(large_temp_storage="malloc-scoped")).compile(
        model
    )
    assert memory_section_lines(unbounded)[2].startswith(
        "temporaries: heap peak unbounded"
    )
    bounded = Compiler(
        CompilerOptions(
            large_temp_storage="malloc-scoped", dim_param_upper_bounds={"n": 4}
        )
    ).compile(model)
    lines = memory_section_lines(bounded)
    # One float[4][256] temporary at the bound.
    assert lines[2] == "temporaries: heap peak 4.0 KiB, static 0 bytes, stack 0 bytes"
    assert lines[3] == "total: 4.0 KiB (runtime dims at their upper bounds)"


def test_runtime_sized_stack_temporaries() -> None:
    # Without a threshold the runtime-sized temporary is a VLA on the stack.
    nodes = [
        helper.make_node("Relu", ["x"], ["a"]),
        helper.make_node("Neg", ["a"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "vla",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 256])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    unbounded = Compiler(CompilerOptions(large_temp_threshold_bytes=0)).compile(model)
    assert memory_section_lines(unbounded)[2] == (
        "temporaries: heap peak 0 bytes, static 0 bytes, stack unbounded"
    )
    assert memory_section_lines(unbounded)[3] == "total: unbounded"
    bounded = Compiler(
        CompilerOptions(large_temp_threshold_bytes=0, dim_param_upper_bounds={"n": 2})
    ).compile(model)
    assert memory_section_lines(bounded)[2] == (
        "temporaries: heap peak 0 bytes, static 0 bytes, stack 2.0 KiB"
    )


def test_strings_are_counted_with_their_c_length() -> None:
    nodes = [
        helper.make_node("StringConcat", ["x", "x"], ["a"]),
        helper.make_node("Identity", ["a"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "strings",
        [helper.make_tensor_value_info("x", TensorProto.STRING, [8])],
        [helper.make_tensor_value_info("y", TensorProto.STRING, [8])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    generated = Compiler(CompilerOptions()).compile(model)
    # One char[8][EMX_STRING_MAX_LEN] temporary: 8 x 256 bytes. It stays on
    # the stack: the --large-temp-threshold decision counts 8 bytes per string.
    assert memory_section_lines(generated)[2] == (
        "temporaries: heap peak 0 bytes, static 0 bytes, stack 2.0 KiB"
    )


def _runtime_rows_model(width: int) -> onnx.ModelProto:
    nodes = [
        helper.make_node("Relu", ["x"], ["a"]),
        helper.make_node("Neg", ["a"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "rows",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", width])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", width])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_runtime_temporaries_are_placed_by_their_bound() -> None:
    # float[n][16] is 640 bytes for the placeholder n of 10 but 4 KiB at the
    # bound 64: the bound decides, so it leaves the stack.
    model = _runtime_rows_model(16)
    bounded = Compiler(
        CompilerOptions(
            large_temp_storage="malloc-scoped", dim_param_upper_bounds={"n": 64}
        )
    ).compile(model)
    assert memory_section_lines(bounded)[2] == (
        "temporaries: heap peak 4.0 KiB, static 0 bytes, stack 0 bytes"
    )
    small = Compiler(
        CompilerOptions(
            large_temp_storage="malloc-scoped", dim_param_upper_bounds={"n": 4}
        )
    ).compile(model)
    assert memory_section_lines(small)[2] == (
        "temporaries: heap peak 0 bytes, static 0 bytes, stack 256 bytes"
    )
    # Without a bound the size is unknown: heap, unless the threshold is 0.
    unbounded = Compiler(CompilerOptions(large_temp_storage="malloc-scoped")).compile(
        model
    )
    assert memory_section_lines(unbounded)[2].startswith(
        "temporaries: heap peak unbounded"
    )
    on_stack = Compiler(CompilerOptions(large_temp_threshold_bytes=0)).compile(model)
    assert memory_section_lines(on_stack)[2] == (
        "temporaries: heap peak 0 bytes, static 0 bytes, stack unbounded"
    )


def test_checksum_leaves_out_the_memory_section() -> None:
    generated = Compiler(CompilerOptions()).compile(_chain_model())
    assert memory_section_lines(generated)
    stripped = without_memory_section(generated)
    assert " * Memory:" not in stripped
    assert "weights:" not in stripped
    assert cli._generated_checksum(generated) == cli._generated_checksum(stripped)
    # Everything else is kept.
    assert stripped.count("\n") == generated.count("\n") - 5
