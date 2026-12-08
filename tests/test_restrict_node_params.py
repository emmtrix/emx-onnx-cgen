"""restrict on node function parameters, per call aliasing (with shared functions)."""

from __future__ import annotations

import re
from pathlib import Path

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen.codegen.binding import split_params
from emx_onnx_cgen.codegen.c_emitter import CEmitter
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.state_aliasing import parse_state_pairs
from test_inline_node_functions import _chain_model
from test_state_aliasing import _make_layered_state_model


def _node_signatures(generated: str) -> list[str]:
    return [line for line in generated.splitlines() if line.startswith("EMX_NODE_FN")]


def test_array_parameters_get_restrict(tmp_path: Path) -> None:
    generated = Compiler().compile(_chain_model(4))
    for signature in _node_signatures(generated):
        match = re.search(r"\((.*)\)", signature)
        assert match is not None
        params = match.group(1)
        assert all("[restrict " in param for param in split_params(params))
    verify_for_dims(_chain_model(4), tmp_path, [{}])


def test_aliased_calls_get_their_own_variant() -> None:
    # Layer 0 adds in place into its state buffer (past = present), layer 1
    # into separate buffers: the same kernel, shared as two variants.
    generated = Compiler(
        CompilerOptions(state_pairs=parse_state_pairs(["past.0.*=present.0.*"]))
    ).compile(_make_layered_state_model())
    in_place, separate = _node_signatures(generated)
    assert "node0_add(const float input0[2][8][3]," in in_place
    assert "const float input1[restrict 2][8][3]" in in_place
    assert "float output[2][8][3])" in in_place
    assert "node2_add(const float input0[restrict 2][8][3]," in separate
    assert "float output[restrict 2][8][3])" in separate
    assert generated.count("    node0_add(model_state_past_0_") == 2
    assert generated.count("    node2_add(past_1_") == 2


def test_no_restrict_arrays_keeps_node_functions_plain() -> None:
    generated = Compiler(CompilerOptions(restrict_arrays=False)).compile(
        _chain_model(4)
    )
    assert all("restrict" not in line for line in _node_signatures(generated))


def test_split_c_params_keeps_pointer_to_array_whole() -> None:
    assert split_params("int N, float (*x)[3], const float y[restrict N][2]") == [
        "int N",
        "float (*x)[3]",
        "const float y[restrict N][2]",
    ]


def test_buffer_passed_to_a_pointer_parameter_stays_plain() -> None:
    emitter = CEmitter(None, restrict_arrays=True)
    text = "EMX_NODE_FN void f(const float x[4], float *y, float z[4]) {\n}"
    assert emitter._with_restrict_params(text, "f", ["a", "a", "b"]) == (
        "EMX_NODE_FN void f(const float x[4], float *y, float z[restrict 4]) {\n}"
    )
