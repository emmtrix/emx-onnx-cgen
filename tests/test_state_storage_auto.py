"""--state-storage auto: static state, or heap state once the static data reaches 1 GiB."""

from __future__ import annotations

import onnx
from onnx import TensorProto, helper

from emx_onnx_cgen.codegen.c_emitter import AUTO_STATE_HEAP_BYTES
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


def _state_line(**options: object) -> str:
    generated = Compiler(CompilerOptions(state_pairs=_PAIR, **options)).compile(
        _state_model(_WIDTH)
    )
    return memory_section_lines(generated)[1]


def test_threshold_is_one_gib() -> None:
    assert AUTO_STATE_HEAP_BYTES == 1024**3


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


def test_heap_pool_and_heap_state_take_three_emits(monkeypatch) -> None:
    # Temporary and state of 1 GiB each: auto-pool moves the pool to the heap
    # (two emits), auto state then emits once more with the pool it chose.
    from emx_onnx_cgen.codegen.c_emitter import CEmitter

    calls: list[str] = []
    original = CEmitter._emit_model

    def counting(self, *args, **kwargs):
        calls.append(f"{self._large_temp_storage}/{self._state_storage}")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CEmitter, "_emit_model", counting)
    generated = Compiler(CompilerOptions(state_pairs=_PAIR)).compile(
        _state_model(256 * 1024**2)
    )
    assert calls == ["static-pool/static", "malloc-pool/static", "malloc-pool/malloc"]
    assert memory_section_lines(generated)[1] == "state: 1.00 GiB in 1 array (heap)"
