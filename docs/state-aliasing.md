# State aliasing: one persistent buffer per input/output pair

## Problem

Step-wise models such as a decoder step with a KV cache take the state as a
graph input (`past_k_i`) and return the updated state as a graph output
(`new_k_i`). Each call copies the whole cache in, copies it into the output and
the caller copies it back for the next call. For the Tiny char-level decoder
(`[4,128,24]` floats per K/V and layer) that is several 100 KiB of memory
traffic per token, and the cache needs two buffers. On the AURIX TC4x PPU the
small vector memory cannot hold either copy.

ONNX has no standard for state between calls:

- [In-place KV Cache for Attention](https://onnx.ai/onnx/technical/kv_cache.html)
  leaves input/output aliasing to the backend. Its pattern is a fixed-size
  cache written with `TensorScatter` (opset 24) and read by `Attention` with
  `nonpad_kv_seqlen`. Its condition: nothing may read the `TensorScatter`
  input after the write.
- onnx/onnx#8370 is an open umbrella issue with a `StateBinding` sketch
  (`input_value_name` / `output_value_name` / initialization).
- OpenVINO `MakeStateful` takes an explicit Parameter→Result name map and
  requires the same shape and type. ORT GenAI `past_present_share_buffer` pairs
  past/present through configured name lists.

## Decision

### Explicit pairs

The user names the pairs: `--state-pair past_k_0=new_k_0` (repeatable or
comma-separated), accepted by `compile` and `verify` alike (compile/verify
parity), or the model metadata key `emx_onnx_cgen.state_pairs` with the same
syntax. The compiler reads the metadata itself (`CompilerOptions.state_pairs`
is `None` by default), so every entry point yields the same ABI for a model;
`--state-pair` replaces the metadata pairs and `--no-state-pairs`
(`state_pairs=()`) ignores them. The ONNX backend always passes `()` because it
runs single calls with explicit inputs and outputs. The compiler never infers
pairs from name patterns: a wrong guess would silently change the ABI.

A pair may be a pattern the user writes, `past_conv.*=present_conv.*`: it
expands to one pair per graph input that matches (each `*` matches one or
more characters; a tensor name with a literal `*` cannot be paired), with the
output that gets the same `*` parts. A pattern that
matches no input, or an input without that output, is an error. The expanded
pairs are sorted by graph input, so the ABI does not depend on how the
patterns are written (three patterns `past_conv.*`, `past_ssm.*`,
`past_key_values.*` and the 64 single pairs of Granite 4.0 H give the same code).

### Pass: `apply_state_aliasing` (`src/emx_onnx_cgen/state_aliasing.py`)

The pass runs on the lowered model (after dead-op pruning, so it sees the final
op order) and is a pure function `LoweredModel -> LoweredModel`:

1. **Type check.** Input and output must be graph tensors (no sequences, not
   optional) with the same static shape and dtype.
2. **Legality check.** Let `W` be the op that writes the output. With one
   buffer, `W` overwrites the input. So:
   - no op after `W` may read the input;
   - `W` itself may read the input only through input fields whose kernel
     slot is in-place safe (`OpBase.in_place_input_fields`); a second slot
     reading the same buffer (e.g. `TensorScatter(past, past, idx)`) is
     rejected. Today the safe slots are every same-index
     elementwise op (input shape equal to the output shape, no broadcast) and
     `TensorScatter` (`past_cache -> output`).

   Ops before `W` may read the input freely, so the current Tiny export
   `past*(1-onehot) + fresh*onehot` is legal, too. A state passed through
   unchanged (`Identity(past) -> present`) becomes a no-op and is dropped
   (`OpBase.elides_in_place`).
3. **Rename.** Every op reference to the output is renamed to the input. The
   emitter then sees one value per state buffer; `LoweredModel.state_bindings`
   records the pairs.

Any failed check raises `StateAliasingError` with the pair, node index, op type,
node name, the offending names and shapes, and a hint. There is no silent
fallback to a copy.

### Storage: one global array per pair

```c
float model_state_past_k_0[4][128][24]; /* state: past_k_0 -> new_k_0 */
...

void model_state_reset(void);                    /* zero-fills */
void model(/* other inputs */, /* other outputs */);
```

The entry point loses the paired inputs/outputs. Each pair becomes a global
array `<model>_state_<input>`: the `<model>_state_` prefix is shared with
`<model>_state_reset()`, marks the array as state and keeps the buffers of
several models in one program apart. The comment names the pair as given to
`--state-pair`. Kernels receive `model_state_past_k_0` like any other array.

The arrays have static storage, so a model with state pairs is **not
reentrant**: one program runs one sequence of that model at a time, and calls
must not overlap (threads, interrupts).

Alternatives considered:

- **A caller-owned state struct** (`model_state *state` as first parameter;
  the first version of this feature). It allows several independent sequences
  and placement through the struct definition. It was dropped because it is
  the only struct in the generated code and the generated code does not aim
  at reentrancy: large fixed-size sequence temporaries and the Tokenizer
  buffers already have static storage.
- **One array parameter per pair.** Flexible for placement, but the
  signature grows with the layer count (2 parameters per layer for Tiny, 48
  for Qwen2.5-0.5B) and `reset` needs all of them again.

The arrays are placed like any other global with the toolchain's own
mechanism: a linker script that selects their sections (with
`-fdata-sections` each array has its own section `.bss.<model>_state_<input>`).
The generated definitions carry no section attribute or pragma; a toolchain
that cannot select single variables in the linker has to place the whole
object file of the model. The arrays require static state shapes, which a
fixed-size cache has anyway.

With `--state-storage malloc`, and with the default `auto` once the static
data (weights, static temporaries and state) reaches 1 GiB, each array is a
`restrict` global pointer to a zeroed heap allocation instead, declared with
the rows of the first axis:
`float (*restrict model_state_past_k_0)[128][24];` is indexed and passed to
the kernels like `float model_state_past_k_0[4][128][24]`. `restrict` says
that the allocation is reached only through its global, so application code
reads and writes the state through the global, keeps no copy of the pointer
across calls, and declares it `extern` with `restrict` too (as the testbench
declarations do; without `restrict_arrays` neither carries it).
`<model>_load()` allocates all of them or none (`calloc`, freed again by
`<model>_state_free()` on a failure), `<model>_unload()` frees them, and the
model function and
`<model>_state_reset()` return early without them. This is for states larger
than static data may be: a Windows (PE/COFF) executable holds at most 2 GB, so
Qwen3-0.6B with the full 40960-token context (9.4 GB of KV cache) does not
link with static arrays, whatever the code model. A heap allocation per pair
was chosen over one block: the arrays keep their own names and types, and
`sizeof(*model_state_x)` is the size of one row block.

`model_state_reset()` zero-fills every array; the caller can also write
initial values into them directly. A state input whose array name is taken
(e.g. an input `reset` against `<model>_state_reset`) gets a numeric suffix;
a state input that has the name of the model is rejected.

### TensorScatter in place

When `past_cache` and `output` are the same buffer (`TensorScatterOp.in_place`),
the kernel drops the `past_cache` parameter and the full-cache copy loop; it
only writes the updated rows (`tests/golden/kv_cache_state_model.c`).

### Verification

The reference run keeps the original model with explicit inputs and outputs.
`verify --state-pair ... --state-steps N` (default 3):

- generates one initial state per pair and N sets of the other inputs.
  Integer inputs that an op uses as an unchecked index declare their valid
  range (`OpBase.index_input_bounds`, e.g. TensorScatter `write_indices` in
  `[0, S - L]` for linear mode) and are drawn from it. The bound follows the
  value back through ops that only copy values (`OpBase.value_source_inputs`:
  Identity, Cast, Reshape incl. Squeeze/Unsqueeze/Flatten, Transpose, Expand),
  e.g. to `pos` in `pos -> Cast -> write_indices`; other integers come
  from `[0, 4)`. The C testbench uses the same bounds when it fills inputs
  randomly (`compile --emit-testbench` without data);
- runs the reference N times, feeding each step's state outputs back as state
  inputs;
- the generated testbench calls `model_state_reset()`, loads the initial state
  into the state arrays and calls the model N times through them;
- compares every output of every step (a leading step axis on both sides).

`verify` lowers the model once (`Compiler.lower`) and reuses that context for
the index bounds and the code generation. The compiler receives these values as
`CompilerOptions.state_testbench`
(`StateTestbenchData`: `steps`, `initial_state`, `step_inputs` with a leading
step axis) instead of `testbench_inputs`. The testbench picks its own
identifiers (step counter, state variable, collected outputs, loop indices)
so that they never clash with the model's value names.

`--test-data-dir` and `--per-node-accuracy` are rejected together with state
pairs (use `--no-state-pairs` for a model whose metadata declares pairs).

### Growing state (a KV cache appended with Concat)

Many decoder exports (Qwen2.5, onnx-community) do not use a fixed-size cache.
They append: `present = Concat(past, new, axis=2)` with `past[1, 2, n, 64]` and
`present[1, 2, n + 1, 64]`, so the two shapes differ and `n` is dynamic. A
plain shared buffer cannot work, because in the dense layout of
`past[1][2][n][64]` head 1 starts at row `n` and would move by one row on
every call.

A pair whose shapes differ only on one dynamic axis, where the output's
`dim_param` is the input's plus a growth `k` (`n -> n + 1`), is a *growing*
pair. `k` is a constant or, for a prefill that appends several tokens per
call, a bounded dim (`n -> n + s` with `--input-dim s<=S`): a polynomial with
non-negative integer coefficients of bounded dims other than `n`, so its
largest value is at the bounds.

- The buffer gets a fixed **capacity** on that axis, the upper bound of `n`
  from `--input-dim n<=N` plus the largest growth; without a bound the pair is
  rejected. The state array is e.g. `float model_state_past_k_0[1][2][N + 1][64]`
  (`[N + S]` for a prefill).
- Both names stay (no renaming): the input is the first `n` rows of the
  buffer, the output the first `n + 1`. Kernels declare the buffer with its
  capacity (`CodegenDim.storage`) and loop to the logical length, which is
  correct because kernels index arrays with one subscript per axis.
- The writer must append to the input (`OpBase.appends_to_state`); its
  variant from `OpBase.with_state_prefix` only writes the new rows. Two ops
  qualify: `Concat(past, new..., axis=growth_axis)` (`ConcatOp.in_place_parts`)
  and `com.microsoft.GroupQueryAttention` (present longer than past)
  for `past_key -> present_key` and `past_value -> present_value`
  (`in_place_key`/`in_place_value`: past_* is no parameter, the kernel keeps
  the rows before `seqlens_k + 1 - new tokens` and writes the rest). The input
  may be read anywhere, since appending never changes its rows; only after a
  GroupQueryAttention writer it may not, because a `seqlens_k` shorter than
  the buffer rewrites rows of it (`OpBase.keeps_state_input`).
- With `--tensor-views multi-write` (the default) the op that computes the
  new rows of a Concat writes them into the buffer behind the valid rows,
  and the Concat is dropped (`docs/tensor-views.md`); the ops that write
  the state output this way are the only other writers it accepts.
- ORT GenAI exports give present its own dim (`total_sequence_length`), so
  the pair does not look like `n -> n + 1`. `--input-dim
  total_sequence_length=past_sequence_length+1` states the relation: every
  axis with that name gets the expression as its `dim_param`, before shape
  inference, for `compile` and `verify` alike. For a prefill,
  `--input-dim total_sequence_length=past_sequence_length+sequence_length`
  with `--input-dim "sequence_length<=S"`.
- Only kernels that index their inputs with one subscript per axis may read
  the buffer: every kernel that reads the input through views
  (`OpBase.view_input_fields`, `docs/tensor-views.md`), and Shape, Transpose
  and a Reshape that only merges or splits axes (`_CAPACITY_VIEW_READERS`,
  `ReshapeLoopNest`). A Reshape that regroups axes on both sides reads
  through a flat view with dense strides and would read the wrong rows, so
  it and other readers are rejected with an error. An op that only moves data (Transpose,
  Unsqueeze, Slice, ...) on the cache folds into the kernels that read it,
  which then read the buffer through a view instead of a copy of the cache.
  The emitter rejects a node function that declares the buffer without its
  capacity on the growing axis (`check_growing_state_params`): C would not
  see the wrong strides, because the length is a runtime extent.
- The caller passes the current length `n` as before and increments it after
  each call; the model function rejects `n` above the bound.

For the Qwen2.5-0.5B int8 decode step, all 48 K/V pairs become global state
arrays (`--input-dim "past_sequence_length<=255"`, capacity 256); greedy
decoding through it is bit-identical, step by step, to the build without state
pairs that copies the cache in and out. Qwen3-0.6B (ORT GenAI export with
GroupQueryAttention) works the same way with all 56 K/V pairs and
`--input-dim total_sequence_length=past_sequence_length+1`, and with a runtime
`sequence_length` (`<=64`, capacity 255 + 64) for a chunked prompt followed by
decode steps.

The multi-step testbench of `verify` does not support growing pairs yet,
because the inputs change their shape from step to step (`attention_mask` has
`n + 1` entries); `tests/test_growing_state.py` drives the generated code with
its own C loop and compares every step with ONNX Runtime.

## Consequences

- The KV cache exists once, in memory the caller chooses, and each step only
  writes the new rows.
- Models whose attention reads `past` instead of the `TensorScatter` output are
  rejected with a hint; they need re-export (read the updated cache), or no
  pair.
- A subgraph (`If`/`Loop` body) that captures the state input counts as a read
  by its node.
- Limitations: static shapes, except the growing axis of a growing pair;
  tensor (non-string) state only; the multi-step testbench supports neither
  dynamic dimensions (so no growing pairs) nor sequence or optional I/O.
