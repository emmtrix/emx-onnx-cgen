"""Download and compile the LLMs listed in ``models.json``.

    python model-zoo/llms/llms.py list
    python model-zoo/llms/llms.py run smollm2-360m
    python model-zoo/llms/llms.py run all
    python model-zoo/llms/llms.py run qwen3-0.6b --context 8192
    python model-zoo/llms/llms.py run all --context max
    python model-zoo/llms/llms.py run tinyllama-1.1b -- --inline-node-functions always
    python model-zoo/llms/llms.py download all --verify
    python model-zoo/llms/llms.py chat qwen2.5-0.5b
    python model-zoo/llms/llms.py markdown

``run`` downloads the ONNX files of a model from Hugging Face unless they are
already in the download directory (pinned revision; downloads are checked
against size and SHA-256, present files against their size, or also their
SHA-256 with ``--verify``) and compiles them with emx-onnx-cgen. Arguments
after ``--`` go to ``emx-onnx-cgen compile``. ``chat`` does the same, also
downloads the tokenizer files, generates the model's ``tokenizer.c`` and
``model_api.h`` (``chatgen.py``) and builds the console chat of ``chat/``.
``markdown`` regenerates ``README.md`` from ``README.md.in`` and
``models.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shlex
import shutil
import string
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import chatgen

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MODELS_JSON = HERE / "models.json"
README_PATH = HERE / "README.md"
# The text of README.md; render_markdown fills in the models.
README_TEMPLATE = HERE / "README.md.in"
README_HEADER = (
    "<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->\n"
    "<!-- Generated from README.md.in and models.json by: "
    "python model-zoo/llms/llms.py markdown -->\n\n"
)
DEFAULT_DOWNLOAD_DIR = HERE / "downloads"
DEFAULT_OUT_DIR = HERE / "out"
DEFAULT_CONTEXT = 2048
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
    # Tokenizer and generation config, downloaded only for the chat
    chat_files: tuple[ModelFile, ...]
    params: str
    architecture: str
    license: str
    max_context: int
    # Tokens per call: 1 for decode-only exports, the prefill bound otherwise
    max_tokens_per_call: int
    kv_cache_bytes_per_token: int
    compile_args: tuple[str, ...]
    # How the model was checked against ONNX Runtime (not in the README)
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
            chat_files=tuple(ModelFile(**file) for file in entry["chat_files"]),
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

    @property
    def state_truncates(self) -> bool:
        """Whether all states are KV caches, which a shorter past drops the
        tail of; recurrent states (conv, SSM) hold every token fed."""
        args = list(self.compile_args)
        patterns = [
            pair.split("=")[0]
            for index, arg in enumerate(args[:-1])
            if arg == "--state-pair"
            for pair in args[index + 1].split(",")
        ]
        return all(pattern.startswith("past_key_values.") for pattern in patterns)

    def compile_arguments(self, context: int | str) -> list[str]:
        past_max = self.past_bound(self.resolve_context(context))
        return [arg.format(past_max=past_max) for arg in self.compile_args]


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
    chat: bool = False,
) -> Path:
    """The local path of the model's ONNX file, downloading what is missing
    (with `chat` also the tokenizer files).

    A file counts as available when it exists with the expected size (with
    `verify` also the expected SHA-256); downloads are always checked against
    both.
    """
    model_dir = download_dir / model.name
    for file in (*model.files, *(model.chat_files if chat else ())):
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
    return [
        sys.executable,
        "-m",
        "emx_onnx_cgen",
        "compile",
        str(onnx_path.resolve()),
        str(output_path(model, out_dir).resolve()),
        *model.compile_arguments(context),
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


def write_chat_sources(
    model: LlmModel, model_dir: Path, out_dir: Path, context: int | str
) -> Path:
    """Writes ``tokenizer.c`` and ``model_api.h`` next to the compiled
    ``model.c`` and returns that directory."""
    source_path = output_path(model, out_dir)
    generation_config = json.loads(
        (model_dir / "generation_config.json").read_text(encoding="utf-8")
    )
    try:
        model_api = chatgen.render_model_api(
            title=model.title,
            source=source_path.read_text(encoding="utf-8"),
            # one token per call: the past may be full
            context=model.past_bound(model.resolve_context(context)) + 1,
            state_truncates=model.state_truncates,
            sampling=chatgen.Sampling.from_generation_config(generation_config),
            stop_ids=chatgen.stop_token_ids(generation_config),
        )
        tokenizer = chatgen.render_tokenizer(model_dir)
    except chatgen.ChatGenError as error:
        raise ModelZooError(str(error)) from error
    build_dir = source_path.parent
    (build_dir / "model_api.h").write_text(model_api, encoding="utf-8", newline="\n")
    (build_dir / "tokenizer.c").write_text(tokenizer, encoding="utf-8", newline="\n")
    return build_dir


def find_c_compiler(requested: str | None) -> str:
    """`requested` (``--cc``), else ``$CC``, else gcc, cc or clang."""
    explicit = requested or os.environ.get("CC")
    if explicit:
        if shutil.which(explicit) is None:
            raise ModelZooError(f"C compiler {explicit} not found")
        return explicit
    for candidate in ("gcc", "cc", "clang"):
        if shutil.which(candidate):
            return candidate
    raise ModelZooError(
        "no C compiler (gcc, cc or clang) found; pass --cc or --no-build"
    )


def gcc_bug_warning(version_text: str, full_version: str) -> str | None:
    """A warning if `cc` (its ``--version`` and ``-dumpfullversion`` output)
    is a gcc that miscompiles model.c: GCC bug 113787 (ipa-modref with an
    ipa-cp clone), fixed in 12.5, 13.4 and 14; ipa-modref exists from 11 on."""
    if "clang" in version_text.lower():
        return None
    try:
        major, minor = (int(part) for part in full_version.strip().split(".")[:2])
    except ValueError:
        return None
    fixed_minor = {11: 99, 12: 5, 13: 4}.get(major)
    if fixed_minor is None or minor >= fixed_minor:
        return None
    return (
        f"gcc {full_version.strip()} may miscompile model.c at -O2 and above "
        "(GCC bug 113787, fixed in 12.5, 13.4 and 14); if the chat gives "
        "wrong answers, build it with gcc 14 or clang (--cc)"
    )


def _gcc_bug_warning(cc: str) -> str | None:
    def output(*args: str) -> str:
        result = subprocess.run(
            [cc, *args], capture_output=True, text=True, check=False
        )
        return result.stdout

    return gcc_bug_warning(output("--version"), output("-dumpfullversion"))


def chat_cflags(environ: Mapping[str, str]) -> list[str]:
    """The flags of ``$CFLAGS``, split like the shell does (a backslash
    escapes: write paths with forward slashes)."""
    try:
        return shlex.split(environ.get("CFLAGS", ""))
    except ValueError as error:
        raise ModelZooError(f"cannot split $CFLAGS: {error}") from error


def chat_build_command(
    cc: str, build_dir: Path, cflags: Sequence[str] = ()
) -> list[str]:
    """Builds ``chat`` in `build_dir` (run there: model.c is relative).

    `cflags` come after the defaults, so that ``-O2`` or ``-march=...`` there
    replaces them.
    """
    return [
        cc,
        "-O3",
        "-march=native",
        "-std=gnu11",
        *cflags,
        # forward slashes: Cygwin's gcc takes them in Windows paths
        f"-I{build_dir.resolve().as_posix()}",
        f"-I{chatgen.CHAT_DIR.as_posix()}",
        *((chatgen.CHAT_DIR / name).as_posix() for name in chatgen.CHAT_SOURCES),
        "model.c",
        "-o",
        "chat",
        "-lm",
    ]


def _build_chat(command: list[str], build_dir: Path, log: Log) -> None:
    log(shlex.join(command))
    result = subprocess.run(command, cwd=build_dir, check=False)
    if result.returncode != 0:
        raise ModelZooError(f"{command[0]} failed to build the chat")


def _format_bytes(size: int) -> str:
    if size >= 1 << 30:
        return f"{size / 2**30:.2f} GiB"
    return f"{size / 2**20:.0f} MiB"


def _shell_quote(arg: str) -> str:
    return f'"{arg}"' if any(char in arg for char in "<>*") else arg


def render_markdown(
    models: Sequence[LlmModel], template_path: Path = README_TEMPLATE
) -> str:
    """``README.md``: the text of `template_path` with the model table from
    `models` filled in. A literal ``$`` in the template is written ``$$``."""
    template = string.Template(template_path.read_text(encoding="utf-8"))
    try:
        body = template.substitute(
            default_context=DEFAULT_CONTEXT,
            model_table="\n".join(_model_table(models)),
        )
    except (KeyError, ValueError) as error:
        raise ModelZooError(
            f"{template_path.name}: bad placeholder {error}; write a literal $ as $$"
        ) from error
    return README_HEADER + body


def _model_table(models: Sequence[LlmModel]) -> list[str]:
    lines = [
        "| Model | Hugging Face | Params | Architecture | License | Context | "
        "KV cache at full context | Tokens per call | Download | "
        "emx-onnx-cgen arguments (full context) |",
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
            f"{per_call} | {model.download_size / 2**20:.0f} MiB<br>"
            f"`{model.onnx_file}` | {_arguments_cell(model)} |"
        )
    return lines


def _arguments_cell(model: LlmModel) -> str:
    """The compile arguments at the model's full context, one option with its
    value per line, quoted for a shell."""
    options: list[list[str]] = []
    for arg in model.compile_arguments("max"):
        if arg.startswith("--") or not options:
            options.append([arg])
        else:
            options[-1].append(_shell_quote(arg))
    return "<br>".join(f"`{' '.join(option)}`" for option in options)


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
        (
            "chat",
            "Download (if needed) and compile models and build their console chat",
        ),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("models", nargs="+", help="Model names or 'all'")
        command.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
        command.add_argument(
            "--verify",
            action="store_true",
            help="Also check the SHA-256 of files that are already there",
        )
        if name in ("run", "chat"):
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
        if name == "chat":
            command.add_argument(
                "--cc",
                help=(
                    "C compiler (default: $CC, else gcc, cc or clang); "
                    "$CFLAGS adds flags"
                ),
            )
            command.add_argument(
                "--no-build",
                action="store_true",
                help="Only write the sources, do not run the C compiler",
            )
    markdown = commands.add_parser("markdown", help="Regenerate README.md")
    markdown.add_argument(
        "--check", action="store_true", help="Fail if README.md is out of date"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    own_args, extra_args = _split_extra_args(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(own_args)
    if extra_args and args.command not in ("run", "chat"):
        raise SystemExit("Arguments after -- are only accepted by run and chat")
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
            chat = args.command == "chat"
            onnx_path = ensure_files(
                model, args.download_dir, verify=args.verify, chat=chat
            )
            if args.command in ("run", "chat"):
                _compile(
                    model,
                    compile_command(
                        model, onnx_path, args.out_dir, args.context, extra_args
                    ),
                    onnx_path,
                    output_path(model, args.out_dir),
                    print,
                )
            if chat:
                _make_chat(model, args)
        except (ModelZooError, OSError) as error:
            print(f"error: {model.name}: {error}", file=sys.stderr)
            failed.append(model.name)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _make_chat(model: LlmModel, args: argparse.Namespace) -> None:
    build_dir = write_chat_sources(
        model, args.download_dir / model.name, args.out_dir, args.context
    )
    if args.no_build:
        print(f"{model.name}: chat sources in {build_dir}")
        return
    cc = find_c_compiler(args.cc)
    warning = _gcc_bug_warning(cc)
    if warning:
        print(f"warning: {warning}", file=sys.stderr)
    command = chat_build_command(cc, build_dir, chat_cflags(os.environ))
    _build_chat(command, build_dir, print)
    print(f"{model.name}: start the chat with: cd {build_dir} && ./chat")


if __name__ == "__main__":
    sys.exit(main())
