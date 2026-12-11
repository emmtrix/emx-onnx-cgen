"""`--tensor-views multi-write`: the ops that compute the parts of a Concat
write them into its output (docs/tensor-views.md)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dynamic_dim_verify import verify_for_dims
from emx_onnx_cgen import cli
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.ir.op_base import OpBase
from emx_onnx_cgen.ir.ops import ConcatOp, PadOp
from emx_onnx_cgen.ir.tensor_view import output_views
from emx_onnx_cgen.unit_spec import SpecOptions, build_unit_spec
from test_tensor_views import _op_classes

FLOAT = TensorProto.FLOAT
MULTI_WRITE = ("--tensor-views", "multi-write")


def _model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: tuple[onnx.TensorProto, ...] = (),
) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "multi_write", inputs, outputs, initializer=list(initializers)
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return onnx.shape_inference.infer_shapes(model)


def _info(name: str, shape: list[int | str]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, FLOAT, shape)


def _lowered(model: onnx.ModelProto, mode: str = "multi-write"):
    return Compiler(CompilerOptions(tensor_views=mode)).lower(model).lowered


def _compile(model: onnx.ModelProto) -> str:
    return Compiler(CompilerOptions(tensor_views="multi-write")).compile(model)


def _written_through_views(model: onnx.ModelProto) -> dict[str, str]:
    """Op class -> the tensor it writes through a view."""
    lowered = _lowered(model)
    return {
        type(op).__name__: getattr(op, field)
        for op in lowered.ops
        for field in output_views(lowered.op_context, op)
    }


def _weight(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
    rng = np.random.default_rng(len(name) + sum(shape))
    return numpy_helper.from_array(
        rng.uniform(-1.0, 1.0, shape).astype(np.float32), name
    )


@dataclass(frozen=True)
class _WriteCase:
    """Nodes that compute part ``p`` of ``Concat(x, p, axis=1)`` from ``x``
    and ``y`` (both of shape ``shape``); ``out`` is the shape of the Concat."""

    nodes: list[onnx.NodeProto]
    initializers: tuple[onnx.TensorProto, ...] = ()
    shape: tuple[int, ...] = (2, 3)
    out: tuple[int, ...] = (2, 6)


_IMAGE = (1, 2, 4, 4)
_WINDOW = {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}

# Op class -> a model in which it computes a part of a Concat.
_WRITE_CASES: dict[str, _WriteCase] = {
    "BinaryOp": _WriteCase([helper.make_node("Add", ["x", "y"], ["p"])]),
    "PowOp": _WriteCase(
        [helper.make_node("Pow", ["x", "two"], ["p"])],
        (numpy_helper.from_array(np.array([2.0], np.float32), "two"),),
    ),
    "UnaryOp": _WriteCase([helper.make_node("Neg", ["x"], ["p"])]),
    "WhereOp": _WriteCase(
        [
            helper.make_node("Greater", ["x", "y"], ["g"]),
            helper.make_node("Where", ["g", "x", "y"], ["p"]),
        ]
    ),
    "CastOp": _WriteCase(
        [
            helper.make_node("Cast", ["x"], ["i"], to=TensorProto.INT32),
            helper.make_node("Cast", ["i"], ["p"], to=FLOAT),
        ]
    ),
    "SoftmaxOp": _WriteCase([helper.make_node("Softmax", ["x"], ["p"], axis=1)]),
    "MatMulOp": _WriteCase(
        [helper.make_node("MatMul", ["x", "w"], ["p"])], (_weight("w", (3, 3)),)
    ),
    "GemmOp": _WriteCase(
        [helper.make_node("Gemm", ["x", "w", "b"], ["p"], transB=1)],
        (_weight("w", (3, 3)), _weight("b", (3,))),
    ),
    "ConvOp": _WriteCase(
        [helper.make_node("Conv", ["x", "w", "b"], ["p"], **_WINDOW)],
        (_weight("w", (3, 2, 3, 3)), _weight("b", (3,))),
        _IMAGE,
        (1, 5, 4, 4),
    ),
    "AveragePoolOp": _WriteCase(
        [helper.make_node("AveragePool", ["x"], ["p"], **_WINDOW)],
        shape=_IMAGE,
        out=(1, 4, 4, 4),
    ),
    "MaxPoolOp": _WriteCase(
        [helper.make_node("MaxPool", ["x"], ["p"], **_WINDOW)],
        shape=_IMAGE,
        out=(1, 4, 4, 4),
    ),
    "BatchNormOp": _WriteCase(
        [
            helper.make_node(
                "BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["p"]
            )
        ],
        (
            _weight("scale", (2,)),
            _weight("bias", (2,)),
            _weight("mean", (2,)),
            numpy_helper.from_array(np.array([0.5, 2.0], np.float32), "var"),
        ),
        _IMAGE,
        (1, 4, 4, 4),
    ),
    # A Concat that is a part of another one copies its own parts into it.
    "ConcatOp": _WriteCase(
        [helper.make_node("Concat", ["x", "y"], ["p"], axis=1)], out=(2, 9)
    ),
}


def _write_case_model(case: str) -> onnx.ModelProto:
    write_case = _WRITE_CASES[case]
    shape = list(write_case.shape)
    return _model(
        [
            *write_case.nodes,
            helper.make_node("Concat", ["x", "p"], ["c"], axis=1),
            helper.make_node("Relu", ["c"], ["out"]),
        ],
        [_info("x", shape), _info("y", shape)],
        [_info("out", list(write_case.out))],
        write_case.initializers,
    )


@pytest.mark.parametrize("case", sorted(_WRITE_CASES))
def test_producer_writes_its_part_into_the_concat_output(
    case: str, tmp_path: Path
) -> None:
    model = _write_case_model(case)
    assert _written_through_views(model) == {case: "c"}
    generated = _compile(model)
    # The second part starts after x along axis 1 of the Concat output.
    offset = _WRITE_CASES[case].shape[1]
    assert re.search(rf"output\[\w+\]\[{offset} \+ \w+\]", generated), generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def test_every_kernel_that_writes_views_has_a_case() -> None:
    covered = {
        name
        for case in _WRITE_CASES
        for name in _written_through_views(_write_case_model(case))
    }
    writing = {
        cls.__name__
        for cls in _op_classes()
        if cls.view_output_fields is not OpBase.view_output_fields
    }
    assert writing - covered == set()


def test_buffer_of_a_dropped_concat_has_the_concat_shape(tmp_path: Path) -> None:
    # Pooling kernels declare their output with the shape they compute; the
    # buffer that they write into is the whole Concat output.
    model = _model(
        [
            helper.make_node("MaxPool", ["x"], ["a"], **_WINDOW),
            helper.make_node("AveragePool", ["x"], ["b"], **_WINDOW),
            helper.make_node("Concat", ["a", "b"], ["c"], axis=1),
            helper.make_node("Relu", ["c"], ["out"]),
        ],
        [_info("x", list(_IMAGE))],
        [_info("out", [1, 4, 4, 4])],
    )
    assert not any(isinstance(op, ConcatOp) for op in _lowered(model).ops)
    generated = _compile(model)
    assert re.search(r"float tmp\d+_c\[1\]\[4\]\[4\]\[4\];", generated), generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def test_concat_of_parts_that_are_all_written_in_place_disappears(
    tmp_path: Path,
) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Add", ["x", "y"], ["b"]),
            helper.make_node("Concat", ["a", "b"], ["c"], axis=0),
            helper.make_node("Relu", ["c"], ["out"]),
        ],
        [_info("x", [2, 3]), _info("y", [2, 3])],
        [_info("out", [4, 3])],
    )
    lowered = _lowered(model)
    assert not any(isinstance(op, ConcatOp) for op in lowered.ops)
    generated = _compile(model)
    assert "output[i0][i1] = ref_scalar_f32_neg(" in generated
    assert "output[2 + i0][i1] = ref_scalar_f32_add(" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def test_concat_copies_the_parts_that_stay(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Add", ["x", "y"], ["b"]),
            helper.make_node("Concat", ["a", "x", "b"], ["c"], axis=1),
            helper.make_node("Relu", ["c"], ["out"]),
        ],
        [_info("x", [2, 3]), _info("y", [2, 3])],
        [_info("out", [2, 9])],
    )
    concat = next(op for op in _lowered(model).ops if isinstance(op, ConcatOp))
    assert concat.in_place_parts == (0, 2)
    assert concat.call_args()[:-1] == ("x",)
    generated = _compile(model)
    assert "output[i0][i1 + 3] = input_1[i0][i1];" in generated
    assert "Parts written in place by the ops that compute them: 0, 2" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def _single_part_model(
    extra_nodes: list[onnx.NodeProto], outputs: list[onnx.ValueInfoProto]
) -> onnx.ModelProto:
    return _model(
        [
            helper.make_node("Neg", ["x"], ["p"]),
            helper.make_node("Concat", ["x", "p"], ["c"], axis=1),
            *extra_nodes,
        ],
        [_info("x", [2, 3])],
        outputs,
        (numpy_helper.from_array(np.array([6], np.int64), "flat"),),
    )


def test_other_readers_read_the_part_from_the_concat_output(tmp_path: Path) -> None:
    model = _single_part_model(
        [
            helper.make_node("Relu", ["c"], ["out"]),
            helper.make_node("Abs", ["p"], ["q"]),
        ],
        [_info("out", [2, 6]), _info("q", [2, 3])],
    )
    assert _written_through_views(model) == {"UnaryOp": "c"}
    generated = _compile(model)
    assert "output[i0][3 + i1] = ref_scalar_f32_neg(input0[i0][i1]);" in generated
    assert "output[i0][i1] = ref_scalar_f32_abs(input0[i0][3 + i1]);" in generated
    assert "Reads p[i0][i1] = c[i0][3 + i1] (part 1 of the Concat" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def _dense_block() -> onnx.ModelProto:
    """Two layers of a DenseNet block: each Concat appends what a layer
    computes from the previous Concat, which the next Concat and the next
    layer read."""
    return _model(
        [
            helper.make_node("Neg", ["x"], ["a"], name="neg"),
            helper.make_node("Abs", ["a"], ["b"], name="abs"),
            helper.make_node("Concat", ["a", "b"], ["c1"], name="cat1", axis=1),
            helper.make_node("Sigmoid", ["c1"], ["d"], name="sigmoid"),
            helper.make_node("Concat", ["c1", "d"], ["c2"], name="cat2", axis=1),
            helper.make_node("Relu", ["c2"], ["out"], name="relu"),
        ],
        [_info("x", [2, 3])],
        [_info("out", [2, 12])],
    )


def test_nested_concats_share_the_outer_output(tmp_path: Path) -> None:
    model = _dense_block()
    assert not any(isinstance(op, ConcatOp) for op in _lowered(model).ops)
    generated = _compile(model)
    assert "output[i0][i1] = ref_scalar_f32_neg(input0[i0][i1]);" in generated
    assert "output[i0][3 + i1] = ref_scalar_f32_abs(input0[i0][i1]);" in generated
    assert "output[i0][6 + i1] = ref_scalar_f32_sigmoid(input0[i0][i1]);" in generated
    assert re.search(r"float tmp\d+_c2\[2\]\[12\];", generated), generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def test_nested_concat_copies_its_other_parts_into_the_outer_output(
    tmp_path: Path,
) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Concat", ["a", "x"], ["c1"], axis=1),
            helper.make_node("Concat", ["x", "c1"], ["c2"], axis=1),
            helper.make_node("Relu", ["c2"], ["out"]),
        ],
        [_info("x", [2, 3])],
        [_info("out", [2, 9])],
    )
    generated = _compile(model)
    assert "output[i0][3 + i1] = ref_scalar_f32_neg(input0[i0][i1]);" in generated
    # c1 copies x behind a, at 3 + 3 in c2.
    assert "output[i0][3 + (i1 + 3)] = input_1[i0][i1];" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


@pytest.mark.parametrize(
    ("extra_nodes", "outputs"),
    [
        # Reshape reads the part flat, not through a view.
        (
            [
                helper.make_node("Relu", ["c"], ["out"]),
                helper.make_node("Reshape", ["p", "flat"], ["q"]),
            ],
            [_info("out", [2, 6]), _info("q", [6])],
        ),
        # The caller owns the buffer of a graph output.
        ([], [_info("c", [2, 6])]),
        (
            [helper.make_node("Relu", ["c"], ["out"])],
            [_info("out", [2, 6]), _info("p", [2, 3])],
        ),
    ],
    ids=["part_read_flat", "concat_is_output", "part_is_output"],
)
def test_part_that_cannot_be_written_in_place_is_copied(
    extra_nodes: list[onnx.NodeProto], outputs: list[onnx.ValueInfoProto]
) -> None:
    model = _single_part_model(extra_nodes, outputs)
    assert _written_through_views(model) == {}
    concat = next(op for op in _lowered(model).ops if isinstance(op, ConcatOp))
    assert concat.in_place_parts == ()


def test_concat_with_a_runtime_dim_copies() -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["p"]),
            helper.make_node("Concat", ["x", "p"], ["c"], axis=1),
            helper.make_node("Relu", ["c"], ["out"]),
        ],
        [_info("x", ["n", 3])],
        [_info("out", ["n", 6])],
    )
    assert _written_through_views(model) == {}


def test_single_write_keeps_the_copy() -> None:
    model = _write_case_model("UnaryOp")
    lowered = _lowered(model, "single-write")
    assert not any(output_views(lowered.op_context, op) for op in lowered.ops)
    concat = next(op for op in lowered.ops if isinstance(op, ConcatOp))
    assert concat.in_place_parts == ()


def _spec_needs(model: onnx.ModelProto) -> dict[str, object]:
    compiler = Compiler(CompilerOptions(model_name="m", tensor_views="multi-write"))
    _, _, binding = compiler.compile_with_weight_data_and_binding(model)
    spec = build_unit_spec(
        model, binding, SpecOptions(model_name="m", source_model="m.onnx")
    )
    return {need.id: need for need in spec.content.needs}


def test_unit_spec_states_the_part_and_the_copied_inputs() -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"], name="neg"),
            helper.make_node("Concat", ["a", "x"], ["c"], name="cat", axis=1),
            helper.make_node("Relu", ["c"], ["out"], name="relu"),
        ],
        [_info("x", [2, 3])],
        [_info("out", [2, 6])],
    )
    needs = _spec_needs(model)
    neg = needs["REQ-M-NODE0-001"]
    assert neg.fields["onnx_outputs"] == "output"
    assert "output = a (output 0; written into c[i0][i1])" in neg.content
    assert (
        "output holds c, and node0_neg writes output 0 (a) "
        "into its elements c[i0][i1] only" in neg.content
    )
    # The formula names the part by its ONNX name.
    assert '``"a"[i0, i1] = ' in neg.content
    assert "writes every element of its part of the larger tensor once" in (neg.content)
    cat = needs["REQ-M-NODE1-001"]
    assert (
        "No parameter for input 0 (a): the function that computes it writes "
        "it into output 0 before the call" in cat.content
    )
    assert "uses its constant value" not in cat.content
    assert "writes every element of its output that no input written in place" in (
        cat.content
    )


def test_unit_spec_states_the_part_an_input_is_read_from() -> None:
    needs = _spec_needs(_dense_block())
    content = "\n".join(
        need.content for need in needs.values() if "node1_abs" in need.content
    )
    assert "Input 0 (a) is a part of c2: input0 holds it" in content, content
    assert "reads the input from its elements c2[i0][i1] only" in content, content


def test_cli_writes_the_spec_with_multi_write(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    onnx.save(_write_case_model("UnaryOp"), model_path)
    exit_code = cli.main(
        [
            "compile",
            str(model_path),
            str(tmp_path / "model.c"),
            "--spec-out",
            str(tmp_path / "spec"),
            *MULTI_WRITE,
        ]
    )
    assert exit_code == 0
    assert "written into c[i0][3 + i1]" in (tmp_path / "spec.rst").read_text(
        encoding="utf-8"
    )


def test_rotate_half_reads_and_writes_views(tmp_path: Path) -> None:
    """RoPE's rotate_half, Concat(-x2, x1): Neg reads its half of x through a
    Slice view and writes the first half of the Concat output."""
    starts = [
        numpy_helper.from_array(np.array([v], np.int64), f"s{v}") for v in (0, 2, 4)
    ]
    axes = numpy_helper.from_array(np.array([1], np.int64), "axis")
    model = _model(
        [
            helper.make_node("Slice", ["x", "s0", "s2", "axis"], ["x1"]),
            helper.make_node("Slice", ["x", "s2", "s4", "axis"], ["x2"]),
            helper.make_node("Neg", ["x2"], ["n"]),
            helper.make_node("Concat", ["n", "x1"], ["r"], axis=1),
            helper.make_node("Mul", ["r", "y"], ["out"]),
        ],
        [_info("x", [3, 4]), _info("y", [3, 4])],
        [_info("out", [3, 4])],
        (*starts, axes),
    )
    generated = _compile(model)
    assert "output[i0][i1] = ref_scalar_f32_neg(input0[i0][2 + i1]);" in generated
    assert "output[i0][i1 + 2] = input_1[i0][i1];" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def _pad_model(mode: str = "constant") -> onnx.ModelProto:
    """Neg -> Pad -> Relu; another op reads the input of the Pad too."""
    return _model(
        [
            helper.make_node("Neg", ["x"], ["n"]),
            helper.make_node("Pad", ["n", "pads"], ["p"], mode=mode),
            helper.make_node("Relu", ["p"], ["out"]),
            helper.make_node("Abs", ["n"], ["q"]),
        ],
        [_info("x", [2, 3])],
        [_info("out", [3, 6]), _info("q", [2, 3])],
        (numpy_helper.from_array(np.array([0, 1, 1, 2], np.int64), "pads"),),
    )


def test_producer_writes_the_input_of_a_pad_into_its_interior(tmp_path: Path) -> None:
    model = _pad_model()
    assert _written_through_views(model) == {"UnaryOp": "p"}
    pad = next(op for op in _lowered(model).ops if isinstance(op, PadOp))
    assert pad.input_in_place
    assert pad.call_args() == ("p",)
    generated = _compile(model)
    assert "output[i0][1 + i1] = ref_scalar_f32_neg(input0[i0][i1]);" in generated
    assert "output[i0][i1] = ref_scalar_f32_abs(input0[i0][1 + i1]);" in generated
    # The Pad writes only the border: the column before and the two after.
    assert "output[i0][0] = 0.0f;" in generated
    assert "output[i0][i1 + 4] = 0.0f;" in generated
    assert "writes only the padding" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)


def test_pad_that_is_not_constant_copies_its_input() -> None:
    pad = next(
        op for op in _lowered(_pad_model("reflect")).ops if isinstance(op, PadOp)
    )
    assert not pad.input_in_place


def test_explicit_padding_writes_the_conv_input_into_the_padded_buffer(
    tmp_path: Path,
) -> None:
    """Relu -> Conv with pads: --explicit-padding puts a Pad in front of the
    Conv, and Relu writes into its interior."""
    model = _model(
        [
            helper.make_node("Relu", ["x"], ["r"]),
            helper.make_node("Conv", ["r", "w"], ["out"], **_WINDOW),
        ],
        [_info("x", list(_IMAGE))],
        [_info("out", [1, 3, 4, 4])],
        (_weight("w", (3, 2, 3, 3)),),
    )
    generated = Compiler(
        CompilerOptions(tensor_views="multi-write", explicit_padding="internal")
    ).compile(model)
    assert "output[0][i1][1 + i2][1 + i3] = ref_scalar_f32_relu(" in generated
    assert "output[0][i1][0][i3] = 0.0f;" in generated
    verify_for_dims(
        model, tmp_path, [{}], (*MULTI_WRITE, "--explicit-padding", "internal")
    )


def test_concat_writes_its_parts_into_the_interior_of_a_pad(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Abs", ["x"], ["b"]),
            helper.make_node("Concat", ["a", "b"], ["c"], axis=1),
            helper.make_node("Pad", ["c", "pads"], ["p"]),
            helper.make_node("Relu", ["p"], ["out"]),
        ],
        [_info("x", [2, 3])],
        [_info("out", [4, 6])],
        (numpy_helper.from_array(np.array([1, 0, 1, 0], np.int64), "pads"),),
    )
    assert not any(isinstance(op, ConcatOp) for op in _lowered(model).ops)
    generated = _compile(model)
    assert "output[1 + i0][i1] = ref_scalar_f32_neg(" in generated
    assert "output[1 + i0][3 + i1] = ref_scalar_f32_abs(" in generated
    verify_for_dims(model, tmp_path, [{}], MULTI_WRITE)
