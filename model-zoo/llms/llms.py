"""Download and compile the LLMs listed in ``models.json``.

    python model-zoo/llms/llms.py list
    python model-zoo/llms/llms.py run smollm2-360m
    python model-zoo/llms/llms.py run all
    python model-zoo/llms/llms.py run qwen3-0.6b --context 8192
    python model-zoo/llms/llms.py run all --context max
    python model-zoo/llms/llms.py run tinyllama-1.1b -- --inline-node-functions always
    python model-zoo/llms/llms.py download all --verify
    python model-zoo/llms/llms.py markdown

``run`` downloads the ONNX files of a model from Hugging Face unless they are
already in the download directory (pinned revision; downloads are checked
against size and SHA-256, present files against their size, or also their
SHA-256 with ``--verify``) and compiles them with emx-onnx-cgen. Arguments
after ``--`` go to ``emx-onnx-cgen compile``. ``markdown`` regenerates
``README.md`` from ``models.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODELS_JSON = HERE / "models.json"
README_PATH = HERE / "README.md"
DEFAULT_DOWNLOAD_DIR = HERE / "downloads"
DEFAULT_OUT_DIR = HERE / "out"
DEFAULT_CONTEXT = 2048
# Static data above 2 GB does not link on Windows. The weights are static
# arrays, so when weights and KV cache together exceed this budget, the KV
# cache goes to the heap (--state-storage malloc); the rest leaves room for
# the static temporary pool.
STATIC_DATA_BUDGET = 3 << 29
HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
_CHUNK = 1 << 20

Log = Callable[[str], None]


class ModelZooError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class LlmModel:
    name: str
    title: str
    repo: str
    revision: str
    files: tuple[ModelFile, ...]
    onnx_file: str
    params: str
    architecture: str
    license: str
    max_context: int
    # Tokens per call: 1 for decode-only exports, the prefill bound otherwise
    max_tokens_per_call: int
    kv_cache_bytes_per_token: int
    compile_args: tuple[str, ...]
    checked: str

    @classmethod
    def from_json(cls, entry: dict) -> LlmModel:
        return cls(
            name=entry["name"],
            title=entry["title"],
            repo=entry["repo"],
            revision=entry["revision"],
            files=tuple(ModelFile(**file) for file in entry["files"]),
            onnx_file=entry["onnx_file"],
            params=entry["params"],
            architecture=entry["architecture"],
            license=entry["license"],
            max_context=entry["max_context"],
            max_tokens_per_call=entry["max_tokens_per_call"],
            kv_cache_bytes_per_token=entry["kv_cache_bytes_per_token"],
            compile_args=tuple(entry["compile_args"]),
            checked=entry["checked"],
        )

    @property
    def download_size(self) -> int:
        return sum(file.size for file in self.files)

    def past_bound(self, context: int) -> int:
        """Upper bound of ``past_sequence_length`` for a total `context`."""
        if not self.max_tokens_per_call < context <= self.max_context:
            raise ModelZooError(
                f"context {context} must be in "
                f"{self.max_tokens_per_call + 1}..{self.max_context}"
            )
        return context - self.max_tokens_per_call

    def resolve_context(self, context: int | str) -> int:
        """`context` as a token count; ``"max"`` is the model's context."""
        return self.max_context if context == "max" else int(context)

    def kv_cache_bytes(self, context: int) -> int:
        """The KV cache for `context` tokens (fixed-size states not counted)."""
        return self.kv_cache_bytes_per_token * context

    def kv_cache_on_heap(self, context: int) -> bool:
        """Whether weights (about their download size) and KV cache together
        exceed the static data budget."""
        return self.download_size + self.kv_cache_bytes(context) > STATIC_DATA_BUDGET

    def compile_arguments(self, context: int | str) -> list[str]:
        context = self.resolve_context(context)
        past_max = self.past_bound(context)
        args = [arg.format(past_max=past_max) for arg in self.compile_args]
        if self.kv_cache_on_heap(context):
            args += ["--state-storage", "malloc"]
        return args


def load_models(path: Path = MODELS_JSON) -> list[LlmModel]:
    entries = json.loads(path.read_text(encoding="utf-8"))["models"]
    return [LlmModel.from_json(entry) for entry in entries]


def select_models(models: Sequence[LlmModel], names: Sequence[str]) -> list[LlmModel]:
    if "all" in names:
        if len(names) > 1:
            raise ModelZooError("'all' cannot be combined with model names")
        return list(models)
    by_name = {model.name: model for model in models}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ModelZooError(
            f"Unknown model(s) {', '.join(unknown)}; known: {', '.join(by_name)} or all"
        )
    return [by_name[name] for name in names]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, file: ModelFile, log: Log) -> None:
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    received = 0
    reported = 0
    request = urllib.request.Request(url, headers={"User-Agent": "emx-onnx-cgen"})
    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            partial.open("wb") as out,
        ):
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                if received - reported >= file.size // 10 and file.size >= 100 * _CHUNK:
                    reported = received
                    log(f"  {received * 100 // file.size}% of {file.path}")
    except (OSError, http.client.HTTPException) as error:
        raise ModelZooError(f"{url}: download failed: {error}") from error
    if received != file.size or digest.hexdigest() != file.sha256:
        partial.unlink()
        raise ModelZooError(
            f"{url}: got {received} bytes with SHA-256 {digest.hexdigest()}, "
            f"expected {file.size} bytes with SHA-256 {file.sha256}"
        )
    partial.replace(dest)


def ensure_files(
    model: LlmModel,
    download_dir: Path,
    *,
    url_template: str = HF_URL,
    log: Log = print,
    verify: bool = False,
) -> Path:
    """The local path of the model's ONNX file, downloading what is missing.

    A file counts as available when it exists with the expected size (with
    `verify` also the expected SHA-256); downloads are always checked against
    both.
    """
    model_dir = download_dir / model.name
    for file in model.files:
        dest = model_dir / file.path
        if dest.is_file() and dest.stat().st_size == file.size:
            if not verify or _sha256(dest) == file.sha256:
                continue
            log(f"{model.name}: {dest} has a different SHA-256")
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = url_template.format(
            repo=model.repo, revision=model.revision, path=file.path
        )
        log(f"{model.name}: downloading {url} ({file.size / 2**20:.1f} MiB)")
        _download(url, dest, file, log)
    return model_dir / model.onnx_file


def output_path(model: LlmModel, out_dir: Path) -> Path:
    return out_dir / model.name / "model.c"


def compile_command(
    model: LlmModel,
    onnx_path: Path,
    out_dir: Path,
    context: int | str,
    extra_args: Sequence[str] = (),
) -> list[str]:
    args = model.compile_arguments(context)
    if any(arg.split("=", 1)[0] == "--state-storage" for arg in extra_args):
        if "--state-storage" in args:
            index = args.index("--state-storage")
            del args[index : index + 2]
    return [
        sys.executable,
        "-m",
        "emx_onnx_cgen",
        "compile",
        str(onnx_path.resolve()),
        str(output_path(model, out_dir).resolve()),
        *args,
        *extra_args,
    ]


def _compile(
    model: LlmModel, command: list[str], onnx_path: Path, output: Path, log: Log
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    source = REPO_ROOT / "src"
    if source.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(source), env.get("PYTHONPATH")])
        )
    log(" ".join(command[1:]))
    # emx-onnx-cgen resolves external data (*.onnx_data) against the working
    # directory, so it runs next to the model file.
    result = subprocess.run(command, env=env, cwd=onnx_path.parent, check=False)
    if result.returncode != 0:
        raise ModelZooError("emx-onnx-cgen compile failed")


def _format_bytes(size: int) -> str:
    if size >= 1 << 30:
        return f"{size / 2**30:.2f} GiB"
    return f"{size / 2**20:.0f} MiB"


def _shell_quote(arg: str) -> str:
    return f'"{arg}"' if any(char in arg for char in "<>*") else arg


def render_markdown(models: Sequence[LlmModel]) -> str:
    lines = [
        "<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->",
        "<!-- Generated from models.json by: python model-zoo/llms/llms.py markdown -->",
        "",
        "# Model zoo: LLMs",
        "",
        "Small ONNX language models from Hugging Face that emx-onnx-cgen compiles",
        "to C, each with its KV cache (and other recurrent state) kept in",
        "persistent state buffers (`--state-pair`). All are 8-bit quantized",
        "exports from [`onnx-community`](https://huggingface.co/onnx-community).",
        "",
        "## Usage",
        "",
        "```bash",
        "python model-zoo/llms/llms.py list",
        "python model-zoo/llms/llms.py run smollm2-360m",
        "python model-zoo/llms/llms.py run all",
        "python model-zoo/llms/llms.py run qwen3-0.6b --context 8192",
        "python model-zoo/llms/llms.py run all --context max",
        "python model-zoo/llms/llms.py run tinyllama-1.1b -- --inline-node-functions always",
        "```",
        "",
        "`run` downloads the ONNX files of a model into",
        "`model-zoo/llms/downloads/<model>/` unless they are already there, then",
        "runs `emx-onnx-cgen compile` with the arguments below and writes",
        "`model-zoo/llms/out/<model>/model.c` and its weight file `model.bin`.",
        "`--download-dir` and `--out-dir` choose other directories; arguments",
        "after `--` are passed to `emx-onnx-cgen compile`. Downloads come from the",
        "pinned revision and are checked against size and SHA-256; files that are",
        "already there are checked against their size, with `--verify` also",
        "against their SHA-256.",
        "",
        "`--context` sets the number of tokens the KV cache holds: a number up",
        "to the model's context, or `max` for the model's context (default",
        f"{DEFAULT_CONTEXT}). Static data above 2 GB does not link on Windows,",
        "and the weights are static arrays: when weights and KV cache together",
        f"exceed {STATIC_DATA_BUDGET / 2**30:.1f} GiB, `run` puts the KV cache on "
        "the heap",
        "(`--state-storage malloc`); `-- --state-storage static` overrides it.",
        "",
        "## Models",
        "",
        "| Model | Hugging Face | Params | Architecture | License | Context | "
        "KV cache at full context | Tokens per call | Download | "
        "Checked against ONNX Runtime |",
        "|---|---|---|---|---|---:|---:|---|---:|---|",
    ]
    for model in models:
        url = f"https://huggingface.co/{model.repo}"
        per_call = (
            "1 (decode)"
            if model.max_tokens_per_call == 1
            else f"1..{model.max_tokens_per_call} (prefill and decode)"
        )
        lines.append(
            f"| `{model.name}` | [{model.title}]({url}) | {model.params} | "
            f"{model.architecture} | {model.license} | {model.max_context} | "
            f"{_format_bytes(model.kv_cache_bytes(model.max_context))} | "
            f"{per_call} | {model.download_size / 2**20:.0f} MiB | {model.checked} |"
        )
    lines += [
        "",
        "Licenses are those of the original models; read the model card before",
        "using a model.",
        "",
        "The comparisons ran the generated C code (gcc -O2) against ONNX Runtime",
        "on the same inputs, with KV caches of 256 to 2048 tokens.",
        "Exports with int8 activations (`DynamicQuantizeLinear`) round values",
        "that lie within float rounding of a quantization step boundary either",
        "way: a summation order that differs from ONNX Runtime's (and is not",
        "less exact) then changes single int8 values, and the logits differ",
        "from that step on. Greedy decoding can therefore pick a different token",
        "where ONNX Runtime's top two candidates are close.",
        "",
        f"## Compile commands (context {DEFAULT_CONTEXT})",
        "",
        "```bash",
    ]
    for model in models:
        args = " ".join(
            _shell_quote(arg) for arg in model.compile_arguments(DEFAULT_CONTEXT)
        )
        lines.append(f"# {model.name}")
        lines.append(
            f"emx-onnx-cgen compile {Path(model.onnx_file).name} model.c {args}"
        )
    lines += ["```", ""]
    return "\n".join(lines)


def _split_extra_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    argv = list(argv)
    if "--" in argv:
        index = argv.index("--")
        return argv[:index], argv[index + 1 :]
    return argv, []


def _context_argument(value: str) -> int | str:
    if value == "max":
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a token count or max, got {value!r}"
        ) from None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and compile the LLMs of models.json"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the models")
    for name, help_text in (
        ("download", "Download the ONNX files of models"),
        ("run", "Download (if needed) and compile models"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("models", nargs="+", help="Model names or 'all'")
        command.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
        command.add_argument(
            "--verify",
            action="store_true",
            help="Also check the SHA-256 of files that are already there",
        )
        if name == "run":
            command.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
            command.add_argument(
                "--context",
                type=_context_argument,
                default=DEFAULT_CONTEXT,
                help=(
                    "Tokens the KV cache holds, or max for the model's context "
                    f"(default: {DEFAULT_CONTEXT})"
                ),
            )
    markdown = commands.add_parser("markdown", help="Regenerate README.md")
    markdown.add_argument(
        "--check", action="store_true", help="Fail if README.md is out of date"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    own_args, extra_args = _split_extra_args(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(own_args)
    if extra_args and args.command != "run":
        raise SystemExit("Arguments after -- are only accepted by run")
    models = load_models()
    try:
        if args.command == "list":
            for model in models:
                print(
                    f"{model.name:16} {model.title:32} {model.params:>5}  "
                    f"{model.download_size / 2**20:6.0f} MiB  {model.repo}"
                )
        elif args.command == "markdown":
            text = render_markdown(models)
            if args.check:
                if README_PATH.read_text(encoding="utf-8") != text:
                    print("README.md is out of date; run: llms.py markdown")
                    return 1
            else:
                README_PATH.write_text(text, encoding="utf-8")
        else:
            return _download_and_compile(
                select_models(models, args.models), args, extra_args
            )
    except ModelZooError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _download_and_compile(
    models: Sequence[LlmModel], args: argparse.Namespace, extra_args: list[str]
) -> int:
    """Process every model, also after a failure; 1 if any failed."""
    failed: list[str] = []
    for model in models:
        try:
            onnx_path = ensure_files(model, args.download_dir, verify=args.verify)
            if args.command == "run":
                _compile(
                    model,
                    compile_command(
                        model, onnx_path, args.out_dir, args.context, extra_args
                    ),
                    onnx_path,
                    output_path(model, args.out_dir),
                    print,
                )
        except (ModelZooError, OSError) as error:
            print(f"error: {model.name}: {error}", file=sys.stderr)
            failed.append(model.name)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
