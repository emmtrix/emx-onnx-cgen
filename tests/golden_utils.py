from __future__ import annotations

import inspect
import os
from pathlib import Path

import onnx
import pytest

# The model header of a C file that was compiled from a model without a description.
_MISSING_DESCRIPTION = " * Description:\n *   n/a\n"


def describe(model: onnx.ModelProto, description: str) -> onnx.ModelProto:
    """A copy of ``model`` with ``description`` as its doc string.

    The generated C header shows it, so every golden C file says what it tests.
    """
    described = onnx.ModelProto()
    described.CopyFrom(model)
    described.doc_string = description
    return described


def running_test_description(request: pytest.FixtureRequest) -> str:
    """The docstring of the running test, followed by its parameters."""
    docstring = inspect.getdoc(request.function)
    if not docstring:
        raise AssertionError(
            f"{request.node.nodeid} writes a golden file and needs a docstring "
            "that describes it."
        )
    callspec = getattr(request.node, "callspec", None)
    if callspec is None:
        return docstring
    params = ", ".join(f"{name}={value}" for name, value in callspec.params.items())
    return f"{docstring}\nParameters: {params}"


def assert_golden(actual: str, golden_path: Path) -> None:
    if golden_path.suffix == ".c" and _MISSING_DESCRIPTION in actual:
        raise AssertionError(
            f"The model of {golden_path.name} has no description: pass it through "
            "golden_utils.describe (e.g. with the golden_description fixture)."
        )
    if os.getenv("UPDATE_REFS"):
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(actual, encoding="utf-8")
        return
    expected = golden_path.read_text(encoding="utf-8")
    if actual != expected:
        message = (
            "Golden mismatch for {path}.\n"
            "--- expected ---\n{expected}\n"
            "--- actual ---\n{actual}\n"
        ).format(path=golden_path, expected=expected, actual=actual)
        raise AssertionError(message)
