"""Emitters share the compiled code of the templates, keyed by their source."""

from __future__ import annotations

from pathlib import Path

from emx_onnx_cgen.codegen.c_emitter import CEmitter


def _template(emitter: CEmitter, name: str):
    return emitter._env.get_template(name)


def test_emitters_share_compiled_template_code() -> None:
    first = _template(CEmitter(None), "binary_op.c.j2")
    second = _template(CEmitter(None), "binary_op.c.j2")
    assert first is not second
    assert first.root_render_func.__code__ is second.root_render_func.__code__


def test_changed_template_source_is_compiled_again(tmp_path: Path) -> None:
    template = tmp_path / "probe.c.j2"
    template.write_text("old {{ value }}", encoding="utf-8")
    assert _template(CEmitter(tmp_path), "probe.c.j2").render(value=1) == "old 1"
    template.write_text("new {{ value }}", encoding="utf-8")
    assert _template(CEmitter(tmp_path), "probe.c.j2").render(value=2) == "new 2"
