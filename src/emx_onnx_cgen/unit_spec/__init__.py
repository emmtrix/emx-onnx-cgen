"""Unit specification of the generated functions (``--spec-out``).

One requirement per generated function and one interface constraint per
input parameter, as Sphinx-Needs RST and ``needs.json``. The semantics come
from the ONNX model (``onnx_spec``), only the binding to C functions and
parameters from the emitter (``binding_manifest``). This package therefore
does not import ``lowering``, ``ir`` or ``codegen``. See
``docs/unit-spec.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import onnx

from ..binding_manifest import BindingManifest
from .builder import SpecBuilder, SpecOptions, UnitSpecContent
from .needs import render_json, render_rst
from .onnx_spec import build_onnx_spec

__all__ = ["SpecOptions", "UnitSpec", "build_unit_spec"]


@dataclass(frozen=True)
class UnitSpec:
    content: UnitSpecContent

    @property
    def warnings(self) -> tuple[str, ...]:
        return self.content.warnings

    def to_json(self) -> str:
        return render_json(self.content.project, self.content.needs)

    def to_rst(self) -> str:
        return render_rst(self.content.title, self.content.intro, self.content.sections)

    def write(self, base: Path) -> tuple[Path, Path]:
        """Write ``<base>.json`` and ``<base>.rst``."""
        json_path = base.with_name(base.name + ".json")
        rst_path = base.with_name(base.name + ".rst")
        base.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(self.to_json(), encoding="utf-8")
        rst_path.write_text(self.to_rst(), encoding="utf-8")
        return json_path, rst_path


def build_unit_spec(
    model: onnx.ModelProto, binding: BindingManifest, options: SpecOptions
) -> UnitSpec:
    """The unit spec of ``model``, compiled with the given binding.

    ``model`` is the model as compiled, after ``--input-dim`` was applied.
    """
    spec = build_onnx_spec(model)
    return UnitSpec(SpecBuilder(spec, binding, options).build())
