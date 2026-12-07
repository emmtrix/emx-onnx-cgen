<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->
<!-- Generated from README.md.in and models.json by: python model-zoo/llms/llms.py markdown -->

# Model zoo: LLMs

Small ONNX language models from Hugging Face that emx-onnx-cgen compiles
to C, each with its KV cache (and other recurrent state) kept in
persistent state buffers (`--state-pair`). All are 8-bit quantized
exports from [`onnx-community`](https://huggingface.co/onnx-community).

## Usage

```bash
python model-zoo/llms/llms.py list
python model-zoo/llms/llms.py run smollm2-360m
python model-zoo/llms/llms.py run all
python model-zoo/llms/llms.py run qwen3-0.6b --context 8192
python model-zoo/llms/llms.py run all --context max
python model-zoo/llms/llms.py run tinyllama-1.1b -- --inline-node-functions always
```

`run` downloads the ONNX files of a model into
`model-zoo/llms/downloads/<model>/` unless they are already there, then
runs `emx-onnx-cgen compile` with the arguments below and writes
`model-zoo/llms/out/<model>/model.c` and its weight file `model.bin`.
`--download-dir` and `--out-dir` choose other directories; arguments
after `--` are passed to `emx-onnx-cgen compile`. Downloads come from the
pinned revision and are checked against size and SHA-256; files that are
already there are checked against their size, with `--verify` also
against their SHA-256.

`--context` sets the number of tokens the KV cache holds: a number up
to the model's context, or `max` for the model's context (default
2048). Once weights, static temporaries and state reach
1 GiB, emx-onnx-cgen puts the weights and the state (KV cache and
recurrent states) on the heap by itself (`--weight-storage auto` and
`--state-storage auto`, the defaults), allocated by `<model>_load()`,
since static data above 2 GB does not link on Windows.

## Chat

![A conversation with Qwen2.5-0.5B-Instruct in plain C](chat/demo/demo.gif)

```bash
python model-zoo/llms/llms.py chat qwen2.5-0.5b
cd model-zoo/llms/out/qwen2.5-0.5b && ./chat
```

`chat` builds a console chat for a model: everything it runs is C, from
two generators and a little hand-written glue code, linked into one
executable without libraries.

```mermaid
flowchart LR
    subgraph hf["Hugging Face (pinned revision)"]
        onnx["ONNX file (int8)"]
        tokjson["tokenizer.json"]
        tokcfg["tokenizer_config.json<br>(chat template)"]
        gencfg["generation_config.json"]
    end
    subgraph generated["generated C"]
        modelc["model.c + model.bin<br>decode step, KV cache"]
        tokc["tokenizer.c<br>encode, decode, chat template"]
        api["model_api.h<br>sampling defaults, stop tokens,<br>call of model()"]
    end
    subgraph glue["hand-written glue code (chat/)"]
        chatc["chat.c<br>chat loop, sampling"]
        consolec["console.c<br>line editor, Markdown"]
    end
    onnx --> onnxcgen(["emx-onnx-cgen"]) --> modelc
    tokjson --> tokcgen(["emx-tokenizer-cgen"])
    tokcfg --> tokcgen
    tokcgen --> tokc
    gencfg --> chatgen(["chatgen.py"])
    modelc -. "prototype of model()" .-> chatgen
    chatgen --> api
    modelc --> cc(["C compiler"])
    tokc --> cc
    api --> cc
    chatc --> cc
    consolec --> cc
    cc --> chat["chat"]
```

[`chat/README.md`](chat/README.md) describes the build, the keys and
commands, and the models it was tested with.

## Models

| Model | Hugging Face | Params | Architecture | License | Context | KV cache at full context | Tokens per call | Download | emx-onnx-cgen arguments (full context) |
|---|---|---|---|---|---:|---:|---|---:|---|
| `qwen2.5-0.5b` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct) | 0.5B | Qwen2 | Apache-2.0 | 32768 | 768 MiB | 1 (decode) | 488 MiB<br>`onnx/model_int8.onnx` | `--input-dim batch_size=1`<br>`--input-dim sequence_length=1`<br>`--input-dim "past_sequence_length<=32767"`<br>`--state-pair "past_key_values.*=present.*"` |
| `qwen3-0.6b` | [Qwen3-0.6B](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) | 0.6B | Qwen3 (QK norm, GroupQueryAttention) | Apache-2.0 | 40960 | 8.75 GiB | 1..64 (prefill and decode) | 589 MiB<br>`onnx/model_int8.onnx` | `--input-dim batch_size=1`<br>`--input-dim "sequence_length<=64"`<br>`--input-dim "past_sequence_length<=40896"`<br>`--input-dim total_sequence_length=past_sequence_length+sequence_length`<br>`--state-pair "past_key_values.*=present.*"` |
| `smollm2-360m` | [SmolLM2-360M-Instruct](https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX) | 360M | Llama | Apache-2.0 | 8192 | 640 MiB | 1 (decode) | 346 MiB<br>`onnx/model_int8.onnx` | `--input-dim batch_size=1`<br>`--input-dim sequence_length=1`<br>`--input-dim "past_sequence_length<=8191"`<br>`--state-pair "past_key_values.*=present.*"` |
| `gemma3-270m` | [Gemma 3 270M IT](https://huggingface.co/onnx-community/gemma-3-270m-it-ONNX) | 270M | Gemma 3 (sliding window 512) | Gemma Terms of Use | 32768 | 1.12 GiB | 1..64 (prefill and decode) | 520 MiB<br>`onnx/model_quantized.onnx` | `--input-dim batch_size=1`<br>`--input-dim "sequence_length<=64"`<br>`--input-dim "past_sequence_length<=32704"`<br>`--input-dim total_sequence_length=past_sequence_length+sequence_length`<br>`--state-pair "past_key_values.*=present.*"` |
| `ernie45-0.3b` | [ERNIE-4.5-0.3B](https://huggingface.co/onnx-community/ERNIE-4.5-0.3B-ONNX) | 0.36B | ERNIE 4.5 (GroupQueryAttention) | Apache-2.0 | 131072 | 4.50 GiB | 1..64 (prefill and decode) | 408 MiB<br>`onnx/model_int8.onnx` | `--input-dim batch_size=1`<br>`--input-dim "sequence_length<=64"`<br>`--input-dim "past_sequence_length<=131008"`<br>`--input-dim total_sequence_length=past_sequence_length+sequence_length`<br>`--state-pair "past_key_values.*=present.*"` |
| `lfm2-350m` | [LFM2-350M](https://huggingface.co/onnx-community/LFM2-350M-ONNX) | 350M | LFM2 (short convolutions + GroupQueryAttention) | LFM Open License v1.0 | 128000 | 2.93 GiB | 1..64 (prefill and decode) | 486 MiB<br>`onnx/model_quantized.onnx` | `--input-dim batch_size=1`<br>`--input-dim "1<=sequence_length<=64"`<br>`--input-dim "past_sequence_length<=127936"`<br>`--input-dim total_sequence_length=past_sequence_length+sequence_length`<br>`--input-value num_logits_to_keep=1`<br>`--state-pair "past_conv.*=present_conv.*,past_key_values.*=present.*"` |
| `granite4-h-350m` | [Granite 4.0 H 350M](https://huggingface.co/onnx-community/granite-4.0-h-350m-ONNX) | 350M | Granite 4.0 H (Mamba2 + attention) | Apache-2.0 | 32768 | 256 MiB | 1 (decode) | 453 MiB<br>`onnx/model_quantized.onnx` | `--input-dim batch_size=1`<br>`--input-dim sequence_length=1`<br>`--input-dim "past_sequence_length<=32767"`<br>`--input-dim total_sequence_length=past_sequence_length+1`<br>`--input-value num_logits_to_keep=1`<br>`--state-pair "past_conv.*=present_conv.*,past_ssm.*=present_ssm.*,past_key_values.*=present.*"` |
| `lfm2-700m` | [LFM2-700M](https://huggingface.co/onnx-community/LFM2-700M-ONNX) | 700M | LFM2 (short convolutions + GroupQueryAttention) | LFM Open License v1.0 | 128000 | 2.93 GiB | 1..64 (prefill and decode) | 946 MiB<br>`onnx/model_quantized.onnx` | `--input-dim batch_size=1`<br>`--input-dim "1<=sequence_length<=64"`<br>`--input-dim "past_sequence_length<=127936"`<br>`--input-dim total_sequence_length=past_sequence_length+sequence_length`<br>`--input-value num_logits_to_keep=1`<br>`--state-pair "past_conv.*=present_conv.*,past_key_values.*=present.*"` |
| `tinyllama-1.1b` | [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/onnx-community/TinyLlama-1.1B-Chat-v1.0-ONNX) | 1.1B | Llama | Apache-2.0 | 2048 | 88 MiB | 1 (decode) | 1050 MiB<br>`onnx/model_int8.onnx` | `--input-dim batch_size=1`<br>`--input-dim sequence_length=1`<br>`--input-dim "past_sequence_length<=2047"`<br>`--state-pair "past_key_values.*=present.*"` |
| `llama-3.2-1b` | [Llama-3.2-1B-Instruct](https://huggingface.co/onnx-community/Llama-3.2-1B-Instruct-ONNX) | 1.2B | Llama 3.2 | Llama 3.2 Community License | 131072 | 8.00 GiB | 1 (decode) | 1179 MiB<br>`onnx/model_int8.onnx` | `--input-dim batch_size=1`<br>`--input-dim sequence_length=1`<br>`--input-dim "past_sequence_length<=131071"`<br>`--state-pair "past_key_values.*=present.*"` |

The last column holds the arguments that `run --context max` passes to
`emx-onnx-cgen compile <onnx file> model.c`; a smaller context only
lowers the bound on `past_sequence_length`.

Licenses are those of the original models; read the model card before
using a model.

Every model was checked against ONNX Runtime: the generated C code
(gcc -O2) and ONNX Runtime ran on the same inputs, with KV caches of 256
to 2048 tokens, in decode and, where the export supports it, in prefill
chunks. The logits agree within 6e-4 up to the first int8 rounding tie,
and greedy decoding picks the same tokens apart from near ties.

Exports with int8 activations (`DynamicQuantizeLinear`) round values
that lie within float rounding of a quantization step boundary either
way: a summation order that differs from ONNX Runtime's (and is not
less exact) then changes single int8 values, and the logits differ
from that step on. Greedy decoding can therefore pick a different token
where ONNX Runtime's top two candidates are close.
