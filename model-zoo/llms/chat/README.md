# Console chat

A chat in the terminal for an LLM of the model zoo, in plain C without
libraries:

| Part | From | File |
|---|---|---|
| Model: one decode step, KV cache in persistent state | emx-onnx-cgen | `out/<model>/model.c`, `model.bin` |
| Tokenizer (encode, streaming decode) and chat template | emx-tokenizer-cgen | `out/<model>/tokenizer.c` |
| Model settings and the call of the decode step | `llms.py chat` (`chatgen.py`) | `out/<model>/model_api.h` |
| Chat loop, sampling, KV cache reuse across turns, commands | hand-written | `chat.c` |
| Terminal: line editor, Markdown, spinner (termios) | hand-written | `console.c`, `console.h` |

![The line editor and commands](demo/editing.gif)

## Build

```sh
pip install emx-tokenizer-cgen
python model-zoo/llms/llms.py chat qwen2.5-0.5b
cd model-zoo/llms/out/qwen2.5-0.5b && ./chat
```

`llms.py chat` downloads the ONNX file and the tokenizer files, compiles the
model like `llms.py run`, writes `tokenizer.c` and `model_api.h` and builds
`chat` next to `model.bin` with `$CC` (else `gcc`, `cc` or `clang`;
`--cc`, `--no-build`). `--context` sets the tokens the conversation can
hold (default 2048). The chat needs a POSIX terminal; it was tested on
Cygwin (gcc 14) and Linux (gcc 13, clang 18). gcc 13 miscompiles the
generated `model.c` of `qwen2.5-0.5b` at `-O2` and above (ipa-modref with
an ipa-cp clone), so gcc builds get `-fno-ipa-modref`.

`model_api.h` is read from the model: the name and a system prompt from
`models.json`, the sampling defaults and stop tokens of
`generation_config.json` (greedy unless it sets `do_sample`), and the
arguments of the generated `model()` function.
Exports whose state is only a KV cache reuse it across turns; with
recurrent states (conv, SSM) the chat feeds the conversation again after
`/undo`, `/retry` or a dropped turn.

Tested end to end with `qwen2.5-0.5b`. emx-tokenizer-cgen 0.1.0 generates
the tokenizers of all models in `models.json` except LFM2 (ByteLevel
decoder).

## Use

```sh
./chat                          # sampling as in generation_config.json
./chat -t 0                     # greedy
./chat -s "Answer in German."   # system prompt
./chat -p "What is 2+2?"        # answer once and exit (raw text when piped)
./chat --help                   # all options
```

The default system prompt (`MODEL_SYSTEM_PROMPT` in `model_api.h`) tells
the model what it is and how it runs, from `models.json`: "You are
Qwen2.5-0.5B-Instruct (Qwen2, 0.5B parameters, 8-bit weights), running
locally as plain C code: emx-onnx-cgen by emmtrix generated the model,
emx-tokenizer-cgen the tokenizer. Context: 2048 tokens. Answer helpfully
and concisely." It is short because the chat feeds the prompt one token
per decode step. `/system` shows it; `-s ""` leaves the system prompt to
the chat template (Qwen2.5: "You are Qwen, created by Alibaba Cloud. …").

- **Answers stream as rendered Markdown**: headings, **bold**, `code`, code
  blocks, bullet and numbered lists with hanging indent, quotes; word wrap at
  the terminal width (at most 100 columns), CJK breaks per character. Piped
  output stays raw text.
- **Status while working**: spinner with the prompt progress ("Reading 12/38
  tokens"), a speed line after each answer (`/stats` toggles it), a note when
  an answer is cut off, stopped, or the context drops old turns.
- **Ctrl+C stops an answer** (the partial answer is kept) or cancels the
  prompt processing; at the input it clears the line. Keys typed while the
  model writes are not echoed.
- **Line editor** without readline: cursor keys, Home/End, Ctrl+A/E,
  Ctrl+Left/Right and Alt+B/F by word, Ctrl+U/K/W, Ctrl+L; UTF-8 and wide
  characters; multi-line input with Alt+Enter or `\` at the end of the line;
  pasted text keeps its lines (bracketed paste).
- **History** with Up/Down (Ctrl+P/N), kept across sessions in
  `.emx_chat_history` in the working directory; `EMX_CHAT_HISTORY=FILE`
  moves it, `EMX_CHAT_HISTORY=` turns it off. Apart from `/save`, the
  chat writes no other files.
- Colors only on a terminal; `--no-color` or `NO_COLOR=1` turns them off.
  The window title names the model.

| Command | |
|---|---|
| `/help` | commands and keys |
| `/new` (`/reset`) | new conversation |
| `/retry` | answer the last message again |
| `/undo` | remove the last exchange |
| `/system [TEXT]` | show or set the system prompt (starts over) |
| `/temp [T]`, `/max [N]` | temperature, tokens per answer |
| `/stats`, `/info` | speed line on/off; model, settings, context usage |
| `/save FILE` | the conversation as Markdown |
| `/copy` | the last answer to the clipboard (Cygwin `/dev/clipboard`) |
| `/clear`, `/quit` (`/exit`, Ctrl+D) | |

Unique prefixes work (`/r` is `/retry`); `//text` sends `/text`.

## Known limits

- Small models: facts and code in their answers are often wrong.
  Qwen2.5-0.5B switches to Chinese words now and then (ONNX Runtime
  predicts the same tokens); a system prompt such as `-s "Answer in
  English."` avoids it.
- The Qwen2.5 int8 export transposes its 136 MB embedding matrix for the
  LM head in every step, which emx-onnx-cgen does not fold yet: about 2.4
  tokens/s on one core, 9 with the transpose folded in the ONNX file.

## Demo GIFs

`demo/make_gif.sh BUILD_DIR [SCENARIO [GIF]]` runs `./chat` of a build
directory in a pseudo terminal, types a scenario (`wait`, `type`, `key`,
`sleep`; see `demo/scenario.txt`) and renders the recording:

- `demo/record.py` (Python standard library, POSIX pty; on Windows Cygwin's
  `python3`) writes an asciicast v2 file, playable with `asciinema play`.
- `demo/render_gif.py` (Pillow) emulates the terminal and draws the frames
  in a window, with pauses capped at 1.5 s and the spinner phases (reading
  the prompt) at 8× speed (`--status-speed`); the speed lines show the real
  numbers. It needs the DejaVu fonts (`--font-dir`).

```sh
model-zoo/llms/chat/demo/make_gif.sh model-zoo/llms/out/qwen2.5-0.5b
CHAT_ARGS="--seed 7 -n 12" model-zoo/llms/chat/demo/make_gif.sh model-zoo/llms/out/qwen2.5-0.5b \
    model-zoo/llms/chat/demo/scenario_editing.txt model-zoo/llms/chat/demo/editing.gif
```
