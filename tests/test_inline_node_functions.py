"""--inline-node-functions: static inline, static, or static noinline."""

from __future__ import annotations

from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen import cli
from emx_onnx_cgen.codegen import c_emitter
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from golden_utils import assert_golden, describe

_GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
_INLINE = "#define EMX_NODE_FN static inline"
_STATIC = "#define EMX_NODE_FN static\n"
_NOINLINE = "#define EMX_NODE_FN static EMX_NOINLINE"


def _chain_model(nodes: int) -> onnx.ModelProto:
    """``nodes`` alternating Relu/Neg nodes on a 2x3 tensor."""

    ops = []
    current = "x"
    for index in range(nodes):
        output = "y" if index == nodes - 1 else f"t{index}"
        op_type = "Relu" if index % 2 == 0 else "Neg"
        ops.append(helper.make_node(op_type, [current], [output]))
        current = output
    graph = helper.make_graph(
        ops,
        "chain",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    return model


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("auto", _INLINE),
        ("always", _INLINE),
        ("none", _STATIC),
        ("noinline", _NOINLINE),
    ],
)
def test_small_model_define(mode: str, expected: str) -> None:
    generated = Compiler(CompilerOptions(inline_node_functions=mode)).compile(
        _chain_model(4)
    )
    assert expected in generated


def test_auto_stops_inlining_from_the_node_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(c_emitter, "AUTO_INLINE_MAX_NODES", 4)
    below = Compiler().compile(_chain_model(3))
    at_limit = Compiler().compile(_chain_model(4))
    assert _INLINE in below and _NOINLINE not in below
    assert _NOINLINE in at_limit and _INLINE not in at_limit


def test_cli_lists_a_non_default_setting(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save(_chain_model(4), model_path)
    result = cli.run_cli_command(
        [
            "compile",
            str(model_path),
            str(tmp_path / "model.c"),
            "--inline-node-functions",
            "none",
        ]
    )
    assert result.exit_code == 0, result.result
    assert result.generated is not None
    assert "inline_node_functions: none" in result.generated
    assert _STATIC in result.generated


def test_inline_none_golden(golden_description: str) -> None:
    """Four alternating Relu/Neg nodes without inlined node functions (`--inline-node-
    functions none`).
    """
    generated = Compiler(
        CompilerOptions(model_name="inline_none_model", inline_node_functions="none")
    ).compile(describe(_chain_model(4), golden_description))
    assert_golden(generated, _GOLDEN_DIR / "inline_none_model.c")


@pytest.mark.parametrize("mode", ["none", "noinline"])
def test_mode_compiles_and_matches_onnxruntime(mode: str, tmp_path: Path) -> None:
    verify_for_dims(
        _chain_model(6), tmp_path, [{}], [f"--inline-node-functions={mode}"]
    )


def test_noinline_spelling_comes_from_emx_noinline() -> None:
    generated = Compiler(CompilerOptions(inline_node_functions="noinline")).compile(
        _chain_model(4)
    )
    assert "#ifndef EMX_NOINLINE" in generated
    assert "#define EMX_NOINLINE __attribute__((noinline))" in generated
    assert "#define EMX_NOINLINE __declspec(noinline)" in generated
    # The other levels need no EMX_NOINLINE.
    assert "EMX_NOINLINE" not in Compiler().compile(_chain_model(4))
