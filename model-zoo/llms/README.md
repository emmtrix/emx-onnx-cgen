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
1 GiB, emx-onnx-cgen puts the state (KV cache and recurrent states) on
the heap by itself (`--state-storage auto`, the default), allocated by
`<model>_load()`, since static data above 2 GB does not link on Windows.

## Models

| Model | Hugging Face | Params | Architecture | License | Context | KV cache at full context | Tokens per call | Download | Checked against ONNX Runtime |
|---|---|---|---|---|---:|---:|---|---:|---|
| `qwen2.5-0.5b` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct) | 0.5B | Qwen2 | Apache-2.0 | 32768 | 768 MiB | 1 (decode) | 488 MiB | Greedy decode through the state pairs is bit-identical, step by step, to the build without state pairs. |
| `qwen3-0.6b` | [Qwen3-0.6B](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX) | 0.6B | Qwen3 (QK norm, GroupQueryAttention) | Apache-2.0 | 40960 | 8.75 GiB | 1..64 (prefill and decode) | 589 MiB | Decode step: logits within 3.5e-5. 24 greedy steps: 21/24 tokens equal; the others where ONNX Runtime's top two are 0.05 to 0.86 apart (int8 rounding ties). |
| `smollm2-360m` | [SmolLM2-360M-Instruct](https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX) | 360M | Llama | Apache-2.0 | 8192 | 640 MiB | 1 (decode) | 346 MiB | 24 greedy steps: 24/24 tokens equal. |
| `gemma3-270m` | [Gemma 3 270M IT](https://huggingface.co/onnx-community/gemma-3-270m-it-ONNX) | 270M | Gemma 3 (sliding window 512) | Gemma Terms of Use | 32768 | 1.12 GiB | 1..64 (prefill and decode) | 520 MiB | Prefill and decode, 1092 tokens (also past the window): 1092/1092 tokens equal, logits within 5.8e-4. |
| `ernie45-0.3b` | [ERNIE-4.5-0.3B](https://huggingface.co/onnx-community/ERNIE-4.5-0.3B-ONNX) | 0.36B | ERNIE 4.5 (GroupQueryAttention) | Apache-2.0 | 131072 | 4.50 GiB | 1..64 (prefill and decode) | 408 MiB | Prefill chunk: logits within 1.9e-5. Very sensitive to int8 rounding ties in longer runs. |
| `lfm2-350m` | [LFM2-350M](https://huggingface.co/onnx-community/LFM2-350M-ONNX) | 350M | LFM2 (short convolutions + GroupQueryAttention) | LFM Open License v1.0 | 128000 | 2.93 GiB | 1..64 (prefill and decode) | 486 MiB | Prefill and decode in chunks: 6/6 tokens equal, logits within 7.3e-5. |
| `granite4-h-350m` | [Granite 4.0 H 350M](https://huggingface.co/onnx-community/granite-4.0-h-350m-ONNX) | 350M | Granite 4.0 H (Mamba2 + attention) | Apache-2.0 | 32768 | 256 MiB | 1 (decode) | 453 MiB | 8 decode steps: 8/8 tokens equal, logits within 2.5e-4. Compiled for decode; the export's prefill branch only handles a first prompt. |
| `lfm2-700m` | [LFM2-700M](https://huggingface.co/onnx-community/LFM2-700M-ONNX) | 700M | LFM2 (short convolutions + GroupQueryAttention) | LFM Open License v1.0 | 128000 | 2.93 GiB | 1..64 (prefill and decode) | 946 MiB | Prefill and decode in chunks: 6/6 tokens equal, logits within 1.2e-4. |
| `tinyllama-1.1b` | [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/onnx-community/TinyLlama-1.1B-Chat-v1.0-ONNX) | 1.1B | Llama | Apache-2.0 | 2048 | 88 MiB | 1 (decode) | 1050 MiB | 24 greedy steps: 24/24 tokens equal. |
| `llama-3.2-1b` | [Llama-3.2-1B-Instruct](https://huggingface.co/onnx-community/Llama-3.2-1B-Instruct-ONNX) | 1.2B | Llama 3.2 | Llama 3.2 Community License | 131072 | 8.00 GiB | 1 (decode) | 1179 MiB | 24 greedy steps: 23/24 tokens equal; the other is a near tie in ONNX Runtime (0.025 apart). Slow: the tied output layer dequantizes the whole embedding every step. |

Licenses are those of the original models; read the model card before
using a model.

The comparisons ran the generated C code (gcc -O2) against ONNX Runtime
on the same inputs, with KV caches of 256 to 2048 tokens.
Exports with int8 activations (`DynamicQuantizeLinear`) round values
that lie within float rounding of a quantization step boundary either
way: a summation order that differs from ONNX Runtime's (and is not
less exact) then changes single int8 values, and the logits differ
from that step on. Greedy decoding can therefore pick a different token
where ONNX Runtime's top two candidates are close.

## Compile commands (context 2048)

```bash
# qwen2.5-0.5b
emx-onnx-cgen compile model_int8.onnx model.c --input-dim batch_size=1 --input-dim sequence_length=1 --input-dim "past_sequence_length<=2047" --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
# qwen3-0.6b
emx-onnx-cgen compile model_int8.onnx model.c --input-dim batch_size=1 --input-dim "sequence_length<=64" --input-dim "past_sequence_length<=1984" --input-dim total_sequence_length=past_sequence_length+sequence_length --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
# smollm2-360m
emx-onnx-cgen compile model_int8.onnx model.c --input-dim batch_size=1 --input-dim sequence_length=1 --input-dim "past_sequence_length<=2047" --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
# gemma3-270m
emx-onnx-cgen compile model_quantized.onnx model.c --input-dim batch_size=1 --input-dim "sequence_length<=64" --input-dim "past_sequence_length<=1984" --input-dim total_sequence_length=past_sequence_length+sequence_length --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
# ernie45-0.3b
emx-onnx-cgen compile model_int8.onnx model.c --input-dim batch_size=1 --input-dim "sequence_length<=64" --input-dim "past_sequence_length<=1984" --input-dim total_sequence_length=past_sequence_length+sequence_length --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
# lfm2-350m
emx-onnx-cgen compile model_quantized.onnx model.c --input-dim batch_size=1 --input-dim "1<=sequence_length<=64" --input-dim "past_sequence_length<=1984" --input-dim total_sequence_length=past_sequence_length+sequence_length --input-value num_logits_to_keep=1 --state-pair "past_conv.*=present_conv.*,past_key_values.*=present.*" --large-weight-threshold 1024
# granite4-h-350m
emx-onnx-cgen compile model_quantized.onnx model.c --input-dim batch_size=1 --input-dim sequence_length=1 --input-dim "past_sequence_length<=2047" --input-dim total_sequence_length=past_sequence_length+1 --input-value num_logits_to_keep=1 --state-pair "past_conv.*=present_conv.*,past_ssm.*=present_ssm.*,past_key_values.*=present.*" --large-weight-threshold 1024
# lfm2-700m
emx-onnx-cgen compile model_quantized.onnx model.c --input-dim batch_size=1 --input-dim "1<=sequence_length<=64" --input-dim "past_sequence_length<=1984" --input-dim total_sequence_length=past_sequence_length+sequence_length --input-value num_logits_to_keep=1 --state-pair "past_conv.*=present_conv.*,past_key_values.*=present.*" --large-weight-threshold 1024
# tinyllama-1.1b
emx-onnx-cgen compile model_int8.onnx model.c --input-dim batch_size=1 --input-dim sequence_length=1 --input-dim "past_sequence_length<=2047" --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
# llama-3.2-1b
emx-onnx-cgen compile model_int8.onnx model.c --input-dim batch_size=1 --input-dim sequence_length=1 --input-dim "past_sequence_length<=2047" --state-pair "past_key_values.*=present.*" --large-weight-threshold 1024
```
