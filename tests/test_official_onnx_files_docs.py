from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Callable

import pytest

from emx_onnx_cgen.unit_spec.sound import supported_ops as sound_supported_ops
from emx_onnx_cgen.unit_spec.templates import template_ops
from emx_onnx_cgen.unit_spec.zonotope import supported_ops as zonotope_supported_ops
from test_official_onnx_files import (
    BACKEND_TEST_DATA_ROOT,
    BACKEND_TEST_DATA_VERSION_PATH,
    LOCAL_REPO_ONNX_DATA_ROOT,
    ORT_ARTIFACTS_ONNX_DATA_ROOT,
    OnnxFileExpectation,
    _load_expectation_for_repo_relative,
    _local_repo_onnx_file_paths,
    _official_onnx_file_paths,
    _ort_artifacts_onnx_file_paths,
    _repo_root,
)

OFFICIAL_ONNX_FILE_SUPPORT_PATH = (
    Path(__file__).resolve().parents[1] / "ONNX_SUPPORT.md"
)
OFFICIAL_ONNX_FILE_SUPPORT_HISTOGRAM_PATH = (
    Path(__file__).resolve().parents[1] / "ONNX_ERRORS.md"
)
SUPPORT_OPS_PATH = Path(__file__).resolve().parents[1] / "SUPPORT_OPS.md"
OPERATOR_METADATA_PATH = (
    Path(__file__).resolve().parents[1] / "docs" / "operator-metadata.json"
)
OPERATOR_NOTES_PATH = Path(__file__).resolve().parents[1] / "docs" / "operator-notes.md"
OPERATOR_NOTES_LINK = "docs/operator-notes.md"
ONNX_VERSION_PATH = BACKEND_TEST_DATA_VERSION_PATH
OFFICIAL_TEST_DIRECTORY = BACKEND_TEST_DATA_ROOT.name
DOCS_REGEN_COMMAND = "UPDATE_REFS=1 pytest -q tests/test_official_onnx_files_docs.py::test_official_onnx_file_support_doc"


def _generated_header() -> list[str]:
    return [
        "<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->",
        f"<!-- Regenerate with: {DOCS_REGEN_COMMAND} -->",
        "",
    ]


def _is_success_message(message: str) -> bool:
    return message == "" or message.startswith("OK")


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _escape_table_cell(text: str) -> str:
    """Escape ``text`` so it renders literally inside a GitHub Markdown table cell.

    Verification error messages can contain content that corrupts the generated
    document:

    * control characters, most importantly the NUL byte that leaks in from
      models such as ``Tokenizer_EmbeddedNullBytes`` -- a single NUL makes Git
      classify the whole file as binary, so GitHub refuses to render it as
      Markdown at all;
    * angle-bracketed placeholders such as ``<omitted>`` that GitHub drops as
      unknown HTML tags;
    * pipe characters that GitHub treats as column separators.

    Neutralize all three so the surrounding table keeps rendering.
    """
    text = _CONTROL_CHAR_RE.sub(lambda match: f"\\x{ord(match.group()):02x}", text)
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _render_onnx_file_support_table(
    expectations: list[OnnxFileExpectation],
    *,
    include_expectation: Callable[[OnnxFileExpectation], bool] | None = None,
) -> list[str]:
    def _file_label(expectation: OnnxFileExpectation) -> str:
        if not expectation.extra_cli_args:
            return expectation.path
        return f"{expectation.path} ({' '.join(expectation.extra_cli_args)})"

    def _verification_mode(expectation: OnnxFileExpectation) -> str:
        return expectation.verification_mode or ""

    predicate = include_expectation or (lambda expectation: True)
    lines = [
        "| File | Opset | Verification | Supported | Error |",
        "| --- | --- | --- | --- | --- |",
    ]
    for expectation in sorted(expectations, key=lambda item: item.path):
        if not predicate(expectation):
            continue
        supported = "✅" if _is_success_message(expectation.error) else "❌"
        opset = (
            str(expectation.opset_version)
            if expectation.opset_version is not None
            else ""
        )
        verification = _verification_mode(expectation)
        message = _escape_table_cell(expectation.error.replace("\n", " ").strip())
        lines.append(
            f"| {_file_label(expectation)} | {opset} | {verification} | {supported} | {message} |"
        )
    return lines


def _render_onnx_file_support_section(
    *,
    title: str,
    test_directory: str,
    expectations: list[OnnxFileExpectation],
) -> list[str]:
    supported_count = sum(
        1 for expectation in expectations if _is_success_message(expectation.error)
    )
    total_count = len(expectations)
    support_percent = (supported_count / total_count) * 100.0 if total_count else 0.0
    return [
        f"## {title}",
        "",
        f"Test directory: `{test_directory}`",
        "",
        f"Coverage {supported_count} / {total_count} ONNX files ({support_percent:.1f}%).",
        "",
        *_render_onnx_file_support_table(expectations),
    ]


def _render_onnx_file_support_markdown(
    official_expectations: list[OnnxFileExpectation],
    ort_artifact_expectations: list[OnnxFileExpectation],
    local_repo_expectations: list[OnnxFileExpectation],
) -> str:
    # The stamp is "<onnx version> rev<generator revision>".
    onnx_version = ONNX_VERSION_PATH.read_text(encoding="utf-8").split()[0]
    official_supported_count = sum(
        1
        for expectation in official_expectations
        if _is_success_message(expectation.error)
    )
    official_total_count = len(official_expectations)
    official_support_percent = (
        (official_supported_count / official_total_count) * 100.0
        if official_total_count
        else 0.0
    )
    ort_artifact_supported_count = sum(
        1
        for expectation in ort_artifact_expectations
        if _is_success_message(expectation.error)
    )
    ort_artifact_total_count = len(ort_artifact_expectations)
    ort_artifact_support_percent = (
        (ort_artifact_supported_count / ort_artifact_total_count) * 100.0
        if ort_artifact_total_count
        else 0.0
    )
    local_repo_supported_count = sum(
        1
        for expectation in local_repo_expectations
        if _is_success_message(expectation.error)
    )
    local_repo_total_count = len(local_repo_expectations)
    local_repo_support_percent = (
        (local_repo_supported_count / local_repo_total_count) * 100.0
        if local_repo_total_count
        else 0.0
    )
    overview_rows = [
        (
            "| [Official ONNX test coverage](#official-onnx-test-coverage) "
            f"| {official_supported_count} / {official_total_count}, "
            f"{official_support_percent:.1f}% | {onnx_version} |"
        ),
    ]
    if ort_artifact_expectations:
        overview_rows.append(
            (
                "| [ONNX Runtime artifact coverage](#onnx-runtime-artifact-coverage) "
                f"| {ort_artifact_supported_count} / {ort_artifact_total_count}, "
                f"{ort_artifact_support_percent:.1f}% | n/a |"
            )
        )
    overview_rows.append(
        (
            "| [Local ONNX test coverage](#local-onnx-test-coverage) "
            f"| {local_repo_supported_count} / {local_repo_total_count}, "
            f"{local_repo_support_percent:.1f}% | n/a |"
        )
    )
    sections = [
        *_render_onnx_file_support_section(
            title="Official ONNX test coverage",
            test_directory=OFFICIAL_TEST_DIRECTORY,
            expectations=official_expectations,
        ),
    ]
    if ort_artifact_expectations:
        sections.extend(
            [
                "",
                *_render_onnx_file_support_section(
                    title="ONNX Runtime artifact coverage",
                    test_directory="emx-ort-test-artifacts-org/artifacts/onnxruntime",
                    expectations=ort_artifact_expectations,
                ),
            ]
        )
    sections.extend(
        [
            "",
            *_render_onnx_file_support_section(
                title="Local ONNX test coverage",
                test_directory="tests/onnx",
                expectations=local_repo_expectations,
            ),
        ]
    )
    lines = [
        *_generated_header(),
        "# ONNX test coverage",
        "",
        "Overview:",
        "",
        "| Test suite | Coverage | Version |",
        "| --- | --- | --- |",
        *overview_rows,
        "",
        "See [`ONNX_ERRORS.md`](ONNX_ERRORS.md) for the error histogram.",
        "",
        (
            "Floating-point verification first ignores very small differences up to "
            "**1.0 × [machine epsilon](https://en.wikipedia.org/wiki/Machine_epsilon) "
            "of the evaluated floating-point type**, treating such values as equal. "
            "For values with a larger absolute difference, the ULP distance is "
            "computed, and the maximum ULP distance is reported."
        ),
        "",
        (
            "The `Verification` column uses `Input/Reference` notation "
            "(for example `Random/ORT`, `Random/ONNXRef`, `Data/Data`): "
            "`Input` can be `Random` (generated from model input metadata) or "
            "`Data` (loaded from ONNX test data files), and `Reference` can be "
            "`ORT` (computed with ONNX Runtime), `ONNXRef` (computed with the "
            "ONNX reference evaluator), or `Data` (expected outputs loaded from "
            "ONNX test data files)."
        ),
        "",
        *sections,
    ]
    return "\n".join(lines)


def _render_error_histogram_markdown(
    expectations: list[OnnxFileExpectation],
    title: str = "# ONNX verification errors",
) -> str:
    def _next_heading(title_text: str, default_level: int = 2) -> str:
        match = re.match(r"(#+)\\s+", title_text)
        if match:
            next_level = len(match.group(1)) + 1
            return f"{'#' * next_level} Error frequency by opset"
        return f"{'#' * default_level} Error frequency by opset"

    def _sanitize_error(error: str) -> str:
        if error.startswith("Out of tolerance"):
            return "Out of tolerance"
        if error.startswith("ONNX Runtime failed to run"):
            return "ONNX Runtime failed to run"
        return re.sub(r"'[^']*'", "'*'", error)

    errors: list[str] = []
    error_opsets: dict[str, set[int]] = {}
    error_opset_pairs: list[tuple[str, int]] = []
    for expectation in expectations:
        if not expectation.error or _is_success_message(expectation.error):
            continue
        sanitized_error = _sanitize_error(expectation.error)
        errors.append(sanitized_error)
        if expectation.opset_version is None:
            continue
        error_opsets.setdefault(sanitized_error, set()).add(expectation.opset_version)
        error_opset_pairs.append((sanitized_error, expectation.opset_version))
    counts = Counter(errors)
    if not counts:
        return ""
    lines = [
        *_generated_header(),
        title,
        "",
        "Aggregates non-success verification outcomes.",
        "",
        "| Error message | Count | Opset versions |",
        "| --- | --- | --- |",
    ]
    for error, count in sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        opset_versions = ", ".join(
            str(opset) for opset in sorted(error_opsets.get(error, set()))
        )
        lines.append(f"| {_escape_table_cell(error)} | {count} | {opset_versions} |")
    if error_opset_pairs:
        pair_counts = Counter(error_opset_pairs)
        lines.extend(
            [
                "",
                _next_heading(title),
                "",
                "| Error message | Opset | Count |",
                "| --- | --- | --- |",
            ]
        )
        for (error, opset), count in sorted(
            pair_counts.items(),
            key=lambda item: (item[0][1], -item[1], item[0][0]),
        ):
            lines.append(f"| {_escape_table_cell(error)} | {opset} | {count} |")
    lines.append("")
    return "\n".join(lines)


def _render_support_histogram_markdown(
    official_expectations: list[OnnxFileExpectation],
    ort_artifact_expectations: list[OnnxFileExpectation],
    local_repo_expectations: list[OnnxFileExpectation],
) -> str:
    merged_expectations = [
        *official_expectations,
        *ort_artifact_expectations,
        *local_repo_expectations,
    ]
    histogram_markdown = _render_error_histogram_markdown(
        merged_expectations,
        title="# ONNX verification errors",
    )
    lines = histogram_markdown.splitlines()
    if lines and lines[0] == "# ONNX verification errors":
        lines.insert(2, "This histogram is test-suite-overarching.")
        lines.insert(3, "")
    lines.extend(
        [
            "",
            "## Failing ONNX files",
            "",
            "Lists every ONNX file with a non-success verification outcome.",
            "",
            *_render_onnx_file_support_table(
                merged_expectations,
                include_expectation=lambda expectation: (
                    bool(expectation.error)
                    and not _is_success_message(expectation.error)
                ),
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _load_operator_metadata() -> dict[str, dict]:
    data = json.loads(OPERATOR_METADATA_PATH.read_text(encoding="utf-8"))
    return data["operators"]


def _markdown_heading_anchors(markdown_path: Path) -> set[str]:
    """Compute GitHub-style anchors for all headings of a markdown file."""
    anchors: set[str] = set()
    for line in markdown_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"#+\s+(.*)", line)
        if not match:
            continue
        heading = match.group(1).strip().lower()
        heading = re.sub(r"[^\w\- ]", "", heading)
        anchors.add(heading.replace(" ", "-"))
    return anchors


def _render_supported_ops_markdown(
    official_expectations: list[OnnxFileExpectation],
    ort_artifact_expectations: list[OnnxFileExpectation],
    local_repo_expectations: list[OnnxFileExpectation],
) -> str:
    supported_ops: set[str] = set()
    all_ops: set[str] = set()
    for expectation in (
        *official_expectations,
        *ort_artifact_expectations,
        *local_repo_expectations,
    ):
        if not expectation.operators:
            continue
        all_ops.update(expectation.operators)
        if _is_success_message(expectation.error):
            supported_ops.update(expectation.operators)
    metadata = _load_operator_metadata()
    unknown_metadata_ops = sorted(set(metadata) - all_ops)
    if unknown_metadata_ops:
        raise ValueError(
            "docs/operator-metadata.json references unknown operators: "
            f"{unknown_metadata_ops}"
        )
    sorted_ops = sorted(all_ops)
    lines = [
        *_generated_header(),
        "# Supported operators",
        "",
        (
            "Operators are marked supported when they appear in an ONNX file "
            "with a successful verify result."
        ),
        "",
        (
            "The `Notes` column links to implementation notes in "
            f"[`{OPERATOR_NOTES_LINK}`]({OPERATOR_NOTES_LINK}); the "
            "`Relevant CLI options` column lists CLI flags that specifically "
            "affect the operator's generated code. Both are maintained in "
            "[`docs/operator-metadata.json`](docs/operator-metadata.json). "
            "The `Range analysis` column says how the unit specification "
            "(`--spec-out`) bounds the values the operator computes from the "
            "specified ranges of the graph inputs (`interval`: an interval per "
            "element, `zonotope`: an affine form of the inputs per element); see "
            "[`docs/unit-spec.md`](docs/unit-spec.md#value-ranges). The "
            "`Requirement template` column marks the operators whose "
            "requirement in the unit specification states their ONNX semantics "
            "for the concrete shapes and attributes; the others get the generic "
            "requirement (see "
            "[`docs/unit-spec.md`](docs/unit-spec.md#output-needs))."
        ),
        "",
        f"Supported operators: {len(supported_ops)} / {len(sorted_ops)}",
        "",
        "| Operator | Supported | Notes | Relevant CLI options | Range analysis "
        "| Requirement template |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    analyses = {
        "interval": set(sound_supported_ops()),
        "zonotope": set(zonotope_supported_ops()),
    }
    templates = set(template_ops())
    for op in sorted_ops:
        marker = "✅" if op in supported_ops else "❌"
        op_metadata = metadata.get(op, {})
        notes_anchor = op_metadata.get("notes_anchor")
        notes = f"[Notes]({OPERATOR_NOTES_LINK}#{notes_anchor})" if notes_anchor else ""
        cli_options = ", ".join(
            f"`{option}`" for option in op_metadata.get("cli_options", [])
        )
        analysis = ", ".join(name for name, ops in analyses.items() if op in ops)
        template = "✅" if op in templates else ""
        lines.append(
            f"| {op} | {marker} | {notes} | {cli_options} | {analysis} | {template} |"
        )
    lines.append("")
    return "\n".join(lines)


@pytest.mark.order(
    after="tests/test_official_onnx_files.py::test_local_repo_onnx_expected_errors"
)
def test_official_onnx_file_support_doc() -> None:
    if not ONNX_VERSION_PATH.exists():
        pytest.skip(
            "ONNX backend test data is unavailable. pytest generates it on "
            "startup from the installed onnx package, which must match the onnx "
            "pin in requirements-ci.txt."
        )
    official_prefix = f"{OFFICIAL_TEST_DIRECTORY}/"
    official_expectations: list[OnnxFileExpectation] = []
    for path in _official_onnx_file_paths():
        expectation = _load_expectation_for_repo_relative(path)
        relative_path = (
            path[len(official_prefix) :] if path.startswith(official_prefix) else path
        )
        official_expectations.append(
            OnnxFileExpectation(
                path=relative_path,
                error=expectation.error,
                command_line=expectation.command_line,
                extra_cli_args=expectation.extra_cli_args,
                verification_mode=expectation.verification_mode,
                operators=expectation.operators,
                opset_version=expectation.opset_version,
            )
        )

    repo_root = _repo_root()
    ort_artifact_prefix = ORT_ARTIFACTS_ONNX_DATA_ROOT.relative_to(repo_root).as_posix()
    ort_artifact_expectations: list[OnnxFileExpectation] = []
    for local_path in _ort_artifacts_onnx_file_paths():
        repo_relative = f"{ort_artifact_prefix}/{local_path}"
        expectation = _load_expectation_for_repo_relative(repo_relative)
        ort_artifact_expectations.append(
            OnnxFileExpectation(
                path=local_path,
                error=expectation.error,
                command_line=expectation.command_line,
                extra_cli_args=expectation.extra_cli_args,
                verification_mode=expectation.verification_mode,
                operators=expectation.operators,
                opset_version=expectation.opset_version,
            )
        )

    local_repo_prefix = LOCAL_REPO_ONNX_DATA_ROOT.relative_to(repo_root).as_posix()
    local_repo_expectations: list[OnnxFileExpectation] = []
    for local_path in _local_repo_onnx_file_paths():
        repo_relative = f"{local_repo_prefix}/{local_path}"
        expectation = _load_expectation_for_repo_relative(repo_relative)
        local_repo_expectations.append(
            OnnxFileExpectation(
                path=local_path,
                error=expectation.error,
                command_line=expectation.command_line,
                extra_cli_args=expectation.extra_cli_args,
                verification_mode=expectation.verification_mode,
                operators=expectation.operators,
                opset_version=expectation.opset_version,
            )
        )
    expected_markdown = _render_onnx_file_support_markdown(
        official_expectations,
        ort_artifact_expectations,
        local_repo_expectations,
    )
    expected_histogram = _render_support_histogram_markdown(
        official_expectations,
        ort_artifact_expectations,
        local_repo_expectations,
    )
    expected_support_ops = _render_supported_ops_markdown(
        official_expectations,
        ort_artifact_expectations,
        local_repo_expectations,
    )
    if os.getenv("UPDATE_REFS"):
        OFFICIAL_ONNX_FILE_SUPPORT_PATH.write_text(
            expected_markdown,
            encoding="utf-8",
        )
        OFFICIAL_ONNX_FILE_SUPPORT_HISTOGRAM_PATH.write_text(
            expected_histogram,
            encoding="utf-8",
        )
        SUPPORT_OPS_PATH.write_text(
            expected_support_ops,
            encoding="utf-8",
        )
        return
    actual_markdown = OFFICIAL_ONNX_FILE_SUPPORT_PATH.read_text(encoding="utf-8")
    actual_histogram = OFFICIAL_ONNX_FILE_SUPPORT_HISTOGRAM_PATH.read_text(
        encoding="utf-8"
    )
    actual_support_ops = SUPPORT_OPS_PATH.read_text(encoding="utf-8")
    assert actual_markdown == expected_markdown
    assert actual_histogram == expected_histogram
    assert actual_support_ops == expected_support_ops


def test_operator_metadata_is_consistent() -> None:
    metadata = _load_operator_metadata()
    anchors = _markdown_heading_anchors(OPERATOR_NOTES_PATH)
    allowed_keys = {"notes_anchor", "cli_options"}
    for op, op_metadata in metadata.items():
        assert op_metadata, f"{op}: empty metadata entry"
        unknown_keys = set(op_metadata) - allowed_keys
        assert not unknown_keys, f"{op}: unknown metadata keys {sorted(unknown_keys)}"
        notes_anchor = op_metadata.get("notes_anchor")
        if notes_anchor is not None:
            assert notes_anchor in anchors, (
                f"{op}: notes_anchor '{notes_anchor}' not found in "
                f"{OPERATOR_NOTES_PATH.name}"
            )
        cli_options = op_metadata.get("cli_options")
        if cli_options is not None:
            assert cli_options, f"{op}: cli_options must not be empty"
            for option in cli_options:
                assert re.fullmatch(r"--[a-z0-9-]+", option), (
                    f"{op}: invalid CLI option '{option}'"
                )


def test_render_onnx_file_support_table_includes_extra_cli_args_in_file_column() -> (
    None
):
    lines = _render_onnx_file_support_table(
        [
            OnnxFileExpectation(
                path="node/test_example/model.onnx",
                error="OK (max ULP 0)",
                extra_cli_args=["--runtime", "onnx-reference"],
                verification_mode="Data",
                opset_version=13,
            )
        ]
    )

    assert (
        "| node/test_example/model.onnx (--runtime onnx-reference) | 13 | Data | ✅ | OK (max ULP 0) |"
        in lines
    )


def test_render_onnx_file_support_table_escapes_html_in_error_message() -> None:
    lines = _render_onnx_file_support_table(
        [
            OnnxFileExpectation(
                path="node/test_gqa/model.onnx",
                error="Unsupported op GroupQueryAttention (inputs=[<omitted>, <omitted>])",
                verification_mode="Data/Data",
                opset_version=None,
            )
        ]
    )

    row = lines[-1]
    assert "<omitted>" not in row
    assert "&lt;omitted&gt;" in row


def test_escape_table_cell_neutralizes_pipes_and_angle_brackets() -> None:
    assert _escape_table_cell("a | b <tag>") == "a \\| b &lt;tag&gt;"


def test_escape_table_cell_escapes_control_characters() -> None:
    # A NUL byte would otherwise make Git treat the whole doc as binary.
    assert _escape_table_cell("hello\x00world") == "hello\\x00world"
    assert "\x00" not in _escape_table_cell("hello\x00world")


def test_render_onnx_file_support_markdown_includes_ort_artifact_section(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    version_path = tmp_path / "VERSION_NUMBER"
    version_path.write_text("test-version\n", encoding="utf-8")
    monkeypatch.setattr("test_official_onnx_files_docs.ONNX_VERSION_PATH", version_path)

    markdown = _render_onnx_file_support_markdown(
        official_expectations=[],
        ort_artifact_expectations=[
            OnnxFileExpectation(
                path="test/model.onnx",
                error="OK",
                opset_version=21,
            )
        ],
        local_repo_expectations=[],
    )

    assert "ONNX Runtime artifact coverage" in markdown
    assert "emx-ort-test-artifacts-org/artifacts/onnxruntime" in markdown
