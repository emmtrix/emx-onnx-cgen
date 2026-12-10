"""`--tensor-views multi-write`: an op writes its output into the variable of an
input that no later op reads (in_place.py, docs/tensor-views.md)."""

from __future__ import annotations

import re
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.state import StatePair

FLOAT = TensorProto.FLOAT


def _model(
    nodes: list[onnx.NodeProto],
    inputs: dict[str, list[int | str]],
    outputs: dict[str, tuple[int, list[int | str]]],
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes,
        "in_place",
        [
            helper.make_tensor_value_info(name, FLOAT, shape)
            for name, shape in inputs.items()
        ],
        [
            helper.make_tensor_value_info(name, elem_type, shape)
            for name, (elem_type, shape) in outputs.items()
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    model.ir_version = 10
    return model


def _chain_model(dim: int | str = 2) -> onnx.ModelProto:
    """Relu -> Add (broadcast bias) -> Neg -> Mul with the graph input."""
    return _model(
        [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Add", ["r", "b"], ["a"]),
            helper.make_node("Neg", ["a"], ["n"]),
            helper.make_node("Mul", ["n", "x"], ["y"]),
        ],
        {"x": [dim, 3], "b": [3]},
        {"y": (FLOAT, [dim, 3])},
    )


def _model_function(generated: str) -> str:
    start = generated.index("void model(")
    return generated[start : generated.index("\n}\n", start)]


def _compile(model: onnx.ModelProto, **options: object) -> str:
    return Compiler(CompilerOptions(tensor_views="multi-write", **options)).compile(
        model
    )


def test_elementwise_chain_writes_into_one_variable() -> None:
    body = _model_function(_compile(_chain_model()))
    assert re.findall(r"float (tmp\w+)\[", body) == ["tmp0_r"]
    assert "node1_add(tmp0_r, b, tmp0_r);" in body
    assert "node2_neg(tmp0_r, tmp0_r);" in body
    assert "node3_mul(tmp0_r, x, y);" in body


def test_single_write_keeps_one_variable_per_tensor() -> None:
    generated = Compiler(CompilerOptions(tensor_views="single-write")).compile(
        _chain_model()
    )
    body = _model_function(generated)
    assert re.findall(r"float (tmp\w+)\[", body) == ["tmp0_r", "tmp1_a", "tmp2_n"]


def test_aliased_parameters_lose_restrict() -> None:
    generated = _compile(_chain_model())
    signature = re.search(r"void node1_add\(([^)]*)\)", generated)
    assert signature is not None
    assert signature[1] == (
        "const float input0[2][3], const float input1[restrict 3], float output[2][3]"
    )


@pytest.mark.parametrize(
    ("nodes", "outputs"),
    [
        pytest.param(
            [
                helper.make_node("Relu", ["x"], ["r"]),
                helper.make_node("Neg", ["r"], ["n"]),
                helper.make_node("Add", ["n", "r"], ["y"]),
            ],
            {"y": (FLOAT, [2, 3])},
            id="input-read-later",
        ),
        pytest.param(
            [
                helper.make_node("Relu", ["b"], ["r"]),
                helper.make_node("Add", ["x", "r"], ["y0"]),
                helper.make_node("Neg", ["y0"], ["y"]),
            ],
            {"y": (FLOAT, [2, 3])},
            id="broadcast-input",
        ),
        pytest.param(
            [
                helper.make_node("Relu", ["x"], ["r"]),
                helper.make_node("Less", ["r", "x"], ["y"]),
            ],
            {"y": (TensorProto.BOOL, [2, 3])},
            id="other-dtype",
        ),
        pytest.param(
            [
                helper.make_node("Relu", ["x"], ["r"]),
                helper.make_node("Transpose", ["r"], ["t"], perm=[1, 0]),
                helper.make_node("Neg", ["t"], ["n"]),
                helper.make_node("Transpose", ["n"], ["y"], perm=[1, 0]),
            ],
            {"y": (FLOAT, [2, 3])},
            id="input-read-through-a-view",
        ),
    ],
)
def test_no_in_place_write(
    nodes: list[onnx.NodeProto], outputs: dict[str, tuple[int, list[int]]]
) -> None:
    body = _model_function(_compile(_model(nodes, {"x": [2, 3], "b": [3]}, outputs)))
    for call in re.findall(r"node\d+_\w+\(([^)]*)\);", body):
        args = [arg.strip() for arg in call.split(",")]
        assert len(set(args)) == len(args), body


def test_graph_output_is_not_written_in_place() -> None:
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Neg", ["r"], ["y"]),
        ],
        {"x": [2, 3]},
        {"y": (FLOAT, [2, 3])},
    )
    assert "node1_neg(tmp0_r, y);" in _model_function(_compile(model))


def test_binding_names_the_tensors_of_the_in_place_call() -> None:
    compiler = Compiler(CompilerOptions(model_name="m", tensor_views="multi-write"))
    _, _, binding = compiler.compile_with_weight_data_and_binding(_chain_model())
    params = {
        call.op_type: [(param.role, param.tensor) for param in call.params]
        for function in binding.by_kind("node")
        for call in function.calls
    }
    assert params["Add"] == [("input", "r"), ("input", "b"), ("output", "a")]
    assert params["Neg"] == [("input", "a"), ("output", "n")]


@pytest.mark.parametrize("storage", ["static", "static-pool", "malloc-scoped"])
def test_in_place_writes_verify(tmp_path: Path, storage: str) -> None:
    verify_for_dims(
        _chain_model(),
        tmp_path,
        [{}],
        extra_args=[
            "--tensor-views",
            "multi-write",
            "--large-temp-threshold",
            "0",
            "--large-temp-storage",
            storage,
        ],
    )


def test_in_place_writes_verify_with_a_dynamic_dim(tmp_path: Path) -> None:
    model = _chain_model("N")
    body = _model_function(_compile(model))
    assert "node2_neg(" in body
    assert re.search(r"node2_neg\(\w+, (\w+), \1\);", body), body
    verify_for_dims(
        model,
        tmp_path,
        [{"N": 1}, {"N": 4}],
        extra_args=["--tensor-views", "multi-write"],
    )


def test_in_place_writes_next_to_a_state_pair(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Neg", ["r"], ["n"]),
            helper.make_node("Add", ["past", "n"], ["present"]),
        ],
        {"x": [2, 3], "past": [2, 3]},
        {"present": (FLOAT, [2, 3])},
    )
    body = _model_function(_compile(model, state_pairs=(StatePair("past", "present"),)))
    assert "node1_neg(tmp0_r, tmp0_r);" in body
    # Verifies several steps with random inputs (no --test-data-dir with
    # state pairs).
    onnx.save(model, tmp_path / "model.onnx")
    result = cli.run_cli_command(
        [
            "verify",
            "--tensor-views",
            "multi-write",
            "--state-pair",
            "past=present",
            str(tmp_path / "model.onnx"),
        ]
    )
    assert result.exit_code == 0, result.result
