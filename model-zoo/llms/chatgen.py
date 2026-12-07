"""The model-specific sources of the console chat (``chat/chat.c``).

``tokenizer.c`` comes from emx-tokenizer-cgen (encoder, streaming decoder and
chat template of the model's ``tokenizer.json`` / ``tokenizer_config.json``).
``model_api.h`` holds the model's settings and calls the decode step of the
generated ``model.c``: which arguments that takes depends on the export, so
they are read from its prototype.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

CHAT_DIR = Path(__file__).resolve().parent / "chat"
CHAT_SOURCES = ("chat.c", "console.c")

# Hugging Face's defaults for keys that generation_config.json leaves out.
# top-k stays bounded: the chat's top-k selection is quadratic in k.
_HF_DEFAULTS = {
    "temperature": 1.0,
    "top_k": 50,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
}

# How the chat fills the dimension arguments of the decode step (one token
# at position ``pos``, after ``pos`` cached tokens).
_DIM_ARGUMENTS = {
    "past_sequence_length": "(int)pos",
    "sequence_length": "1",
    "total_sequence_length": "(int)pos + 1",
}


class ChatGenError(RuntimeError):
    pass


@dataclass(frozen=True)
class Parameter:
    """A parameter of the generated ``model()`` function."""

    declaration: str
    name: str
    # None for a dimension argument (``int past_sequence_length``)
    element_type: str | None
    is_output: bool


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float

    @classmethod
    def from_generation_config(cls, config: dict) -> Sampling:
        """The defaults Hugging Face's ``generate()`` uses: greedy unless
        ``do_sample``, missing values as in ``GenerationConfig``."""
        values = {key: config.get(key) for key in _HF_DEFAULTS}
        values = {
            key: default if values[key] is None else values[key]
            for key, default in _HF_DEFAULTS.items()
        }
        return cls(
            temperature=float(values["temperature"])
            if config.get("do_sample")
            else 0.0,
            top_k=int(values["top_k"]) or _HF_DEFAULTS["top_k"],
            top_p=float(values["top_p"]),
            repetition_penalty=float(values["repetition_penalty"]),
        )


def stop_token_ids(generation_config: dict) -> list[int]:
    eos = generation_config.get("eos_token_id")
    if eos is None:
        return []
    return [int(eos)] if isinstance(eos, int) else [int(token) for token in eos]


def _split_parameters(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


_ARRAY = re.compile(r"^(const )?(\w+) (\w+)\[")
_DIM = re.compile(r"^int (\w+)$")


def parse_prototype(source: str) -> list[Parameter]:
    """The parameters of ``void model(...)`` in a generated model.c."""
    match = re.search(r"^void model\((.*)\) \{$", source, re.MULTILINE)
    if match is None:
        raise ChatGenError("no definition of model() in the generated code")
    parameters = []
    for declaration in _split_parameters(match.group(1)):
        if dim := _DIM.match(declaration):
            parameters.append(Parameter(declaration, dim.group(1), None, False))
        elif array := _ARRAY.match(declaration):
            parameters.append(
                Parameter(
                    declaration,
                    array.group(3),
                    array.group(2),
                    is_output=array.group(1) is None,
                )
            )
        else:
            raise ChatGenError(f"model(): cannot read parameter {declaration!r}")
    return parameters


def _vocabulary_size(logits: Parameter) -> int:
    match = re.search(r"\[(\d+)\]$", logits.declaration)
    if match is None:
        raise ChatGenError(
            f"the vocabulary size of {logits.declaration!r} is not static"
        )
    return int(match.group(1))


def _call_arguments(parameters: Sequence[Parameter]) -> tuple[list[str], list[str]]:
    """The arguments of the call in ``model_step`` and the locals it needs."""
    locals_: list[str] = []
    arguments: list[str] = []
    for parameter in parameters:
        if parameter.element_type is None:
            value = _DIM_ARGUMENTS.get(parameter.name)
        elif parameter.is_output:
            value = "(void *)out_logits" if parameter.name == "logits" else None
        elif parameter.name in ("input_ids", "position_ids"):
            source = "token" if parameter.name == "input_ids" else "pos"
            locals_.append(
                f"    const {parameter.element_type} {parameter.name}[1][1] = "
                f"{{{{({parameter.element_type}){source}}}}};"
            )
            value = parameter.name
        elif parameter.name == "attention_mask":
            value = "(const void *)model_attention_mask"
        else:
            value = None
        if value is None:
            raise ChatGenError(
                f"model() takes {parameter.declaration!r}, which the chat cannot "
                "fill (it feeds input_ids, attention_mask and position_ids, reads logits "
                "and keeps everything else in state pairs)"
            )
        arguments.append(value)
    return locals_, arguments


# Weight formats of the ONNX file names on the Hugging Face hub
# (onnx-community exports name the format in the file name).
_WEIGHT_FORMATS = {
    "model": "32-bit float",
    "model_fp16": "16-bit float",
    "model_int8": "8-bit",
    "model_uint8": "8-bit",
    "model_quantized": "8-bit",
    "model_q4": "4-bit",
    "model_q4f16": "4-bit",
}


def system_prompt(
    *, title: str, architecture: str, params: str, onnx_file: str, context: int
) -> str:
    """The default system prompt: what the model is and how it runs.

    Short on purpose: the chat feeds it at the speed of the decode step
    (one token per call) before the first answer."""
    facts = [architecture.split(" (")[0], f"{params} parameters"]
    weights = _WEIGHT_FORMATS.get(PurePosixPath(onnx_file).stem)
    if weights:
        facts.append(f"{weights} weights")
    return (
        f"You are {title} ({', '.join(facts)}), running locally as plain C code: "
        "emx-onnx-cgen by emmtrix generated the model, emx-tokenizer-cgen the "
        f"tokenizer. Context: {context} tokens. Answer helpfully and concisely."
    )


def render_model_api(
    *,
    title: str,
    source: str,
    context: int,
    state_truncates: bool,
    sampling: Sampling,
    stop_ids: Sequence[int],
    system: str,
) -> str:
    """``model_api.h`` for the generated `source` (the text of model.c)."""
    parameters = parse_prototype(source)
    outputs = [parameter for parameter in parameters if parameter.is_output]
    if [parameter.name for parameter in outputs] != ["logits"]:
        raise ChatGenError(
            "model() must have the single output logits, not "
            f"{', '.join(parameter.name for parameter in outputs)}; pass the KV cache "
            "with --state-pair"
        )
    for helper in ("model_load", "model_unload", "model_state_reset"):
        if not re.search(rf"^\w+ {helper}\(", source, re.MULTILINE):
            raise ChatGenError(f"the generated code has no {helper}()")
    mask = next((p for p in parameters if p.name == "attention_mask"), None)
    locals_, arguments = _call_arguments(parameters)
    stops = ", ".join(f"{token}u" for token in stop_ids) or "0xffffffffu"
    prototype = ", ".join(parameter.declaration for parameter in parameters)
    lines = [
        f"/* AUTO-GENERATED by model-zoo/llms/llms.py chat: {title}. */",
        "#ifndef MODEL_API_H",
        "#define MODEL_API_H",
        "",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"#define MODEL_NAME {json.dumps(title)}",
        f"#define MODEL_CONTEXT {context}",
        f"#define MODEL_VOCAB {_vocabulary_size(outputs[0])}",
        "/* 1: the state holds only KV caches, a shorter past_sequence_length",
        " * drops the tokens after it. 0: recurrent states hold every token fed. */",
        f"#define MODEL_STATE_TRUNCATES {int(state_truncates)}",
        f"#define MODEL_SYSTEM_PROMPT {json.dumps(system)}",
        "",
        "/* generation_config.json */",
        f"#define MODEL_TEMPERATURE {sampling.temperature!r}f",
        f"#define MODEL_TOP_K {sampling.top_k}",
        f"#define MODEL_TOP_P {sampling.top_p!r}f",
        f"#define MODEL_REPETITION_PENALTY {sampling.repetition_penalty!r}f",
        f"static const uint32_t model_stop_ids[] = {{{stops}}};",
        "",
        "_Bool model_load(const char *path);",
        "void model_unload(void);",
        "void model_state_reset(void);",
        f"void model({prototype});",
        "",
    ]
    if mask is not None:
        lines += [
            f"static {mask.element_type} model_attention_mask[MODEL_CONTEXT];",
            "",
        ]
    lines += [
        "static bool model_open(const char *weights)",
        "{",
    ]
    if mask is not None:
        lines += [
            "    for (size_t i = 0; i < MODEL_CONTEXT; i++)",
            "        model_attention_mask[i] = 1;",
        ]
    lines += [
        "    return model_load(weights);",
        "}",
        "",
        "static void model_close(void)",
        "{",
        "    model_unload();",
        "}",
        "",
        "/* Feeds token at position pos (the cache holds positions [0, pos)) and",
        " * writes the logits of the next token. */",
        "static void model_step(size_t pos, uint32_t token, float *out_logits)",
        "{",
        *locals_,
        f"    model({', '.join(arguments)});",
        "}",
        "",
        "#endif",
        "",
    ]
    return "\n".join(lines)


def render_tokenizer(model_dir: Path) -> str:
    """``tokenizer.c`` for the tokenizer files in `model_dir`."""
    try:
        from emx_tokenizer_cgen import UnsupportedError, generate
        from emx_tokenizer_cgen.chat import select_template
    except ImportError as error:
        raise ChatGenError(
            "the chat needs emx-tokenizer-cgen: pip install emx-tokenizer-cgen"
        ) from error
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    config = json.loads(
        (model_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    template = select_template(config, None)
    if template is None:
        raise ChatGenError(
            f"{model_dir / 'tokenizer_config.json'} has no chat template"
        )
    try:
        return generate(tokenizer, prefix="tok", config=config, chat_template=template)
    except UnsupportedError as error:
        raise ChatGenError(
            f"emx-tokenizer-cgen does not support this tokenizer: {error}"
        ) from error
