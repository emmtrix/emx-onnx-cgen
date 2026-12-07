"""--state-storage auto: static state, or heap state once the static data reaches 1 GiB."""

from __future__ import annotations

from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper

from emx_onnx_cgen.codegen.c_emitter import AUTO_HEAP_BYTES, CEmitter
from emx_onnx_cgen.codegen.memory_report import memory_section_lines
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.state import StatePair

_PAIR = (StatePair("acc", "acc_next"),)


def _state_model(width: int) -> onnx.ModelProto:
    """acc_next = Relu(acc) + x: a float[1][width] state and one temporary."""

    nodes = [
        helper.make_node("Relu", ["acc"], ["a"]),
        helper.make_node("Add", ["a", "x"], ["acc_next"]),
    ]
    graph = helper.make_graph(
        nodes,
        "state",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, width]),
            helper.make_tensor_value_info("acc", TensorProto.FLOAT, [1, width]),
        ],
        [helper.make_tensor_value_info("acc_next", TensorProto.FLOAT, [1, width])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


# State and temporary of 640 MiB each: 1.25 GiB of static data together,
# although the state alone stays below 1 GiB.
_WIDTH = 160 * 1024**2  # floats


def _state_line(**options: Any) -> str:
    generated = Compiler(CompilerOptions(state_pairs=_PAIR, **options)).compile(
        _state_model(_WIDTH)
    )
    return memory_section_lines(generated)[1]


def test_threshold_is_one_gib() -> None:
    assert AUTO_HEAP_BYTES == 1024**3


def test_auto_is_the_default_and_keeps_small_state_static() -> None:
    generated = Compiler(CompilerOptions(state_pairs=_PAIR)).compile(_state_model(64))
    assert memory_section_lines(generated)[1] == "state: 256 bytes in 1 array (static)"
    assert "malloc" not in generated


def test_auto_moves_state_to_the_heap_when_static_data_reaches_1_gib() -> None:
    assert _state_line() == "state: 640.0 MiB in 1 array (heap)"


def test_explicit_static_keeps_the_state_static() -> None:
    assert _state_line(state_storage="static") == "state: 640.0 MiB in 1 array (static)"


def test_heap_state_from_auto_matches_explicit_malloc() -> None:
    model = _state_model(_WIDTH)
    auto = Compiler(CompilerOptions(state_pairs=_PAIR)).compile(model)
    malloc = Compiler(
        CompilerOptions(state_pairs=_PAIR, state_storage="malloc")
    ).compile(model)
    # The header comment lists non-default settings; auto is the default.
    assert auto == malloc.replace(" *   state_storage: malloc\n", "")


def _emits(monkeypatch, width: int, **options: Any) -> tuple[list[str], str]:
    """The (temporary/state) storages of each emit, and the state line."""
    calls: list[str] = []
    original = CEmitter._emit_model

    def counting(self, *args, **kwargs):
        calls.append(f"{self._large_temp_storage}/{self._state_storage}")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CEmitter, "_emit_model", counting)
    generated = Compiler(CompilerOptions(state_pairs=_PAIR, **options)).compile(
        _state_model(width)
    )
    return calls, memory_section_lines(generated)[1]


def test_heap_pool_and_heap_state_take_three_emits(monkeypatch) -> None:
    # Temporary and state of 1 GiB each: auto-pool moves the pool to the heap
    # (two emits), auto state then emits once more with the pool it chose.
    calls, state = _emits(monkeypatch, 256 * 1024**2)
    assert calls == ["static-pool/static", "malloc-pool/static", "malloc-pool/malloc"]
    assert state == "state: 1.00 GiB in 1 array (heap)"


@pytest.mark.parametrize(
    ("temp_storage", "calls", "state"),
    [
        # Static temporaries count: 640 MiB each reach 1 GiB together.
        ("static", ["static/static", "static/malloc"], "heap"),
        ("static-pool", ["static-pool/static", "static-pool/malloc"], "heap"),
        # Heap temporaries do not: the state alone stays below 1 GiB.
        ("malloc", ["malloc/static"], "static"),
        ("malloc-scoped", ["malloc-scoped/static"], "static"),
        ("malloc-pool", ["malloc-pool/static"], "static"),
    ],
)
def test_auto_state_with_fixed_temporary_storage(
    monkeypatch, temp_storage: str, calls: list[str], state: str
) -> None:
    emitted, line = _emits(monkeypatch, _WIDTH, large_temp_storage=temp_storage)
    assert emitted == calls
    assert line == f"state: 640.0 MiB in 1 array ({state})"


@pytest.mark.parametrize(
    ("state_storage", "state"), [("static", "static"), ("malloc", "heap")]
)
def test_auto_pool_with_fixed_state_storage(
    monkeypatch, state_storage: str, state: str
) -> None:
    # A 1 GiB pool goes to the heap, the configured state storage stays.
    emitted, line = _emits(monkeypatch, 256 * 1024**2, state_storage=state_storage)
    assert emitted == [f"static-pool/{state_storage}", f"malloc-pool/{state_storage}"]
    assert line == f"state: 1.00 GiB in 1 array ({state})"
