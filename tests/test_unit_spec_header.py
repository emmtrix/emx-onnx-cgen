"""The API header of the generated C file (``--header-out``)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto

from emx_onnx_cgen import cli
from emx_onnx_cgen.binding_manifest import FunctionBinding, ParamBinding
from emx_onnx_cgen.compiler import Compiler, CompilerOptions
from emx_onnx_cgen.errors import UnitSpecError
from emx_onnx_cgen.unit_spec import SpecOptions, build_unit_spec
from emx_onnx_cgen.unit_spec.header import (
    HeaderOptions,
    _size_macros,
    build_api_header,
)

from golden_utils import assert_golden
from test_unit_spec import _dim_model, _mlp_model

GOLDEN_DIR = Path(__file__).parent / "golden" / "unit_spec"


def _compile(
    model: onnx.ModelProto, name: str, *, spec: bool = False, **options: object
) -> tuple[str, str]:
    """The C code (which includes ``<name>.h``) and the header."""
    compiler = Compiler(
        CompilerOptions(model_name=name, api_header=f"{name}.h", **options)
    )
    c_code, _, binding = compiler.compile_with_weight_data_and_binding(model)
    needs = ()
    if spec:
        needs = build_unit_spec(
            model, binding, SpecOptions(model_name=name)
        ).content.needs
    header = build_api_header(
        c_code,
        binding,
        model,
        HeaderOptions(file_name=f"{name}.h", c_file_name=f"{name}.c", model_name=name),
        needs,
    )
    return c_code, header


@pytest.mark.parametrize(
    ("case", "model", "options"),
    [
        ("mlp", _mlp_model, {}),
        ("dims", _dim_model, {"dim_param_upper_bounds": {"N": 4}}),
    ],
)
def test_header_golden(case: str, model, options: dict[str, object]) -> None:
    c_code, header = _compile(model(), case, spec=True, **options)
    assert f'#include "{case}.h"' in c_code
    assert_golden(header, GOLDEN_DIR / f"{case}.h")


def test_c_code_without_header_has_no_include() -> None:
    c_code, _, _ = Compiler(
        CompilerOptions(model_name="mlp")
    ).compile_with_weight_data_and_binding(_mlp_model())
    assert '#include "' not in c_code


def _c_compiler() -> str | None:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")


def _cxx_compiler() -> str | None:
    return os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")


def _compile_c(tmp_path: Path, c_code: str, header: str) -> subprocess.CompletedProcess:
    compiler = _c_compiler()
    if compiler is None:
        pytest.skip("no C compiler")
    (tmp_path / "mlp.c").write_text(c_code, encoding="utf-8")
    (tmp_path / "mlp.h").write_text(header, encoding="utf-8")
    return subprocess.run(
        [compiler, "-std=c99", "-c", "mlp.c", "-o", "mlp.o"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )


def test_c_file_compiles_with_its_header(tmp_path: Path) -> None:
    c_code, header = _compile(_mlp_model(), "mlp")
    result = _compile_c(tmp_path, c_code, header)
    assert result.returncode == 0, result.stderr


def test_a_prototype_that_does_not_match_is_a_compile_error(tmp_path: Path) -> None:
    c_code, header = _compile(_mlp_model(), "mlp")
    wrong = header.replace("float probabilities[", "double probabilities[")
    assert wrong != header
    result = _compile_c(tmp_path, c_code, wrong)
    assert result.returncode != 0
    assert "mlp" in result.stderr


def test_header_compiles_as_cpp(tmp_path: Path) -> None:
    compiler = _cxx_compiler()
    if compiler is None:
        pytest.skip("no C++ compiler")
    _, header = _compile(_mlp_model(), "mlp")
    (tmp_path / "mlp.h").write_text(header, encoding="utf-8")
    (tmp_path / "use.cpp").write_text(
        '#include "mlp.h"\n'
        "int main() {\n"
        "    float features[1][MLP_FEATURES_SIZE] = {{0.0f}};\n"
        "    float probabilities[1][MLP_PROBABILITIES_SIZE];\n"
        "    bool loaded = mlp_load(0);\n"
        "    mlp(features, probabilities);\n"
        "    return loaded ? MLP_CLASS_REST : MLP_CLASS_MOTION;\n"
        "}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [compiler, "-std=c++11", "-fsyntax-only", "use.cpp"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_class_macro_prefix_and_malformed_labels() -> None:
    model = _mlp_model()
    compiler = Compiler(CompilerOptions(model_name="mlp"))
    c_code, _, binding = compiler.compile_with_weight_data_and_binding(model)
    options = HeaderOptions(
        file_name="mlp.h",
        c_file_name="mlp.c",
        model_name="mlp",
        class_macro_prefix="LABEL_",
    )
    header = build_api_header(c_code, binding, model, options)
    assert "#define LABEL_REST 0\n#define LABEL_MOTION 1\n" in header
    for labels, message in (
        ("rest, 1=motion", "is no label"),
        ("0=a b, 1=a-b", "same macro"),
    ):
        for entry in model.metadata_props:
            if entry.key.endswith("class_labels"):
                entry.value = labels
        with pytest.raises(UnitSpecError, match=message):
            build_api_header(c_code, binding, model, options)


def test_size_macros_keep_dim_expressions_together() -> None:
    function = FunctionBinding(
        kind="model",
        name="m",
        return_type="void",
        params=(
            ParamBinding("n", "int", (), "in", "dim", dim="n"),
            ParamBinding(
                "x", "const float", ("n + 1", "3"), "in", "tensor", "input", 0, "x"
            ),
            ParamBinding("y", "float", (), "out", "tensor", "output", 0, "y"),
        ),
    )
    assert _size_macros(function, "M", {"n"}) == [
        "#define M_X_SIZE(n) (((n) + 1) * 3)",
        "#define M_Y_SIZE 1",
    ]


def _float8_model() -> onnx.ModelProto:
    """A Cast to float8e4m3fn, so the graph output has an own C type."""
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT8E4M3FN)],
        "cast",
        [onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT8E4M3FN, [2])],
    )
    return onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 21)]
    )


def test_header_declares_own_element_types(tmp_path: Path) -> None:
    c_code, header = _compile(_float8_model(), "mlp")
    assert "typedef uint8_t emx_float8e4m3fn_t;" in header
    assert "#ifndef EMX_FLOAT8E4M3FN_T_DEFINED" in header
    result = _compile_c(tmp_path, c_code, header)
    assert result.returncode == 0, result.stderr


def test_cli_writes_header_and_includes_it(tmp_path: Path) -> None:
    model = _mlp_model()
    model_path = tmp_path / "mlp.onnx"
    onnx.save(model, model_path)
    output = tmp_path / "out" / "mlp.c"
    header = tmp_path / "out" / "api.h"
    assert (
        cli.main(
            [
                "compile",
                str(model_path),
                str(output),
                "--header-out",
                str(header),
                "--spec-out",
                str(tmp_path / "out" / "spec"),
            ]
        )
        == 0
    )
    assert '#include "api.h"' in output.read_text(encoding="utf-8")
    text = header.read_text(encoding="utf-8")
    assert "#ifndef API_H_INCLUDED" in text
    assert "REQ-MLP-API-001" in text


def test_cli_writes_header_and_spec_with_data_file(tmp_path: Path) -> None:
    model_path = tmp_path / "mlp.onnx"
    onnx.save(_mlp_model(), model_path)
    outputs = {}
    for name, extra in (("plain", []), ("data", ["--emit-data-file"])):
        out = tmp_path / name
        assert (
            cli.main(
                [
                    "compile",
                    str(model_path),
                    str(out / "mlp.c"),
                    "--header-out",
                    str(out / "mlp.h"),
                    "--spec-out",
                    str(out / "spec"),
                    *extra,
                ]
            )
            == 0
        )
        outputs[name] = out
    assert (outputs["data"] / "mlp_data.c").exists()
    for file_name in ("mlp.h", "spec.json", "spec.rst"):
        assert (outputs["data"] / file_name).read_text(encoding="utf-8") == (
            outputs["plain"] / file_name
        ).read_text(encoding="utf-8")
    compiler = _c_compiler()
    if compiler is None:
        pytest.skip("no C compiler")
    for source in ("mlp.c", "mlp_data.c"):
        result = subprocess.run(
            [compiler, "-std=c99", "-c", source],
            cwd=outputs["data"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


def _labels_on_outputs(model: onnx.ModelProto, labels: dict[str, str]) -> None:
    """Move the class labels from the model to the graph outputs `labels`."""
    keep = [
        entry
        for entry in model.metadata_props
        if not entry.key.endswith("class_labels")
    ]
    del model.metadata_props[:]
    model.metadata_props.extend(keep)
    for output in model.graph.output:
        if output.name in labels:
            entry = output.metadata_props.add()
            entry.key = "com.emmtrix.spec.class_labels"
            entry.value = labels[output.name]


def test_class_labels_of_a_graph_output() -> None:
    """Labels on the output they describe, as exports also write them: the
    header defines their macros and the model requirement names them."""
    model = _mlp_model()
    _labels_on_outputs(model, {"probabilities": "0=rest, 1=motion"})
    _, header = _compile(model, "mlp", spec=True)
    assert "#define MLP_CLASS_REST 0\n#define MLP_CLASS_MOTION 1\n" in header
    compiler = Compiler(CompilerOptions(model_name="mlp"))
    _, _, binding = compiler.compile_with_weight_data_and_binding(model)
    needs = build_unit_spec(model, binding, SpecOptions(model_name="mlp")).content
    api = next(need for need in needs.needs if need.id.endswith("-API-001"))
    assert "Class labels of probabilities: 0=rest, 1=motion." in api.content


def test_class_labels_that_differ_between_outputs_need_the_model_key() -> None:
    model = _mlp_model()
    model.graph.output.append(
        onnx.helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])
    )
    _labels_on_outputs(model, {"probabilities": "0=rest, 1=motion", "logits": "0=a"})
    with pytest.raises(UnitSpecError, match="differs between the graph outputs"):
        _compile(model, "mlp")
