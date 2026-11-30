# Storage of large temporaries

## Problem

Temporaries above `--large-temp-threshold` (default 1024 bytes) must leave the
stack, otherwise large models overflow small embedded stacks. Up to #638 they
were all `static`. #638 added heap allocation for temporaries whose size
depends on a runtime dimension, but its check ran before the `static` branch
and ignored whether the size is fixed, so every large temporary went to the
heap (`malloc`/`free` on every call). #785 removed the then-dead `static`
branch and documented the heap behavior.

## Options

- **Heap for all large temporaries** (#638 to now). Reentrant, memory only
  taken during a call, but every static-shape model needs an allocator and
  pays `malloc`/`free` on every call; a failed allocation silently returns.
- **Static for fixed-size, heap for runtime-sized** (before #638, intended by
  #638). No allocator for static-shape models, the size shows up in the
  linker map; the model is not reentrant.
- **Stack for everything** (`--large-temp-threshold 0` or
  `EMX_LARGE_TEMPS_ON_STACK`). No allocator and no static storage, but the
  stack has to hold all temporaries.
- **Heap, scoped to the uses** (`malloc-scoped`, #814). Each temporary is
  allocated right before its first use and freed right after its last one.
- **One heap pool with planned offsets** (`malloc-pool`). Each fixed-size
  temporary gets an offset planned at generation time. The pool was first
  allocated on every call (#817); it is now allocated once by
  `<model>_load()` and freed by `<model>_unload()`.
- **One static pool with planned offsets** (`static-pool`). The same layout in
  a `static` array: no allocator, and memory shared like in the heap pool,
  but reserved for the program's lifetime.

## Decision

`--large-temp-storage` selects the storage (`CEmitter._temp_buffer_is_static`,
`CEmitter._temp_buffer_uses_heap`, `CEmitter._scoped_heap_call_lines`):

- `malloc-scoped`: every large temporary on the heap, live only across its
  uses.
- `malloc`: every large temporary on the heap for the whole call.
- `malloc-pool`: fixed-size large temporaries at fixed offsets in one global
  heap pool (`temp_pool.plan_temp_pool`) that `<model>_load()` allocates and
  `<model>_unload()` frees. A runtime-sized one whose dims all have an
  `--input-dim` bound gets the room of its largest size (the model entry
  rejects larger dims); without a bound it is handled as in `malloc-scoped`.
  Without a pool (`_load` never called or its allocation failed, or after
  `_unload`) the model function returns without doing anything; a failed
  weight read keeps the pool.
- `static-pool`: the same layout in one `static` `unsigned char` array
  inside the model function. Fixed-size strings stay out of the pool, as with
  `malloc-pool`, and are `static` arrays. C99 has no alignment specifier, so
  the array is aligned to 64 bytes with `EMX_POOL_ALIGN`: `_Alignas` for C11,
  the gcc/clang or MSVC extension otherwise, unless the user defines it. An
  unknown compiler stops with `#error` instead of getting a pool that may
  start at any address. A `double` array would align without extensions, but
  only to 8 bytes.
- `static`: fixed-size large temporaries `static`, runtime-sized ones on the
  heap for the whole call.

The stack variant stays behind `EMX_LARGE_TEMPS_ON_STACK`.

`static` was the default first (#812): embedded systems that run a model in
one task need no allocator then. The default became `malloc-scoped` because
`static` keeps the memory of every large temporary reserved for the program's
lifetime, and the sum of them is far above the peak: for Qwen2.5-0.5B (int8)
that is 656 MiB of `.bss` on top of the heap. Targets without an allocator
select `static` or `static-pool`, or define `EMX_LARGE_TEMPS_ON_STACK`.

The default was `static-pool` next: it needs no allocator, shares memory like
`malloc-scoped` (649.2 MiB of `.bss` for Qwen2.5-0.5B instead of 649 MiB of
heap) and is the fastest storage (Qwen2.5-0.5B: 375 to 394 ms per step
against 566 to 588 ms with `malloc-scoped`, see below). With runtime-sized
temporaries at their bounds in the pool, a prefill with a runtime length
needs no allocator either. Programs that run several models in one process
and want the memory back between them, or whose bounds would make the
static pool too large, select `malloc-pool` or `malloc-scoped`.

The default is `auto-pool` now: `static-pool` while its pool is below
`AUTO_POOL_HEAP_BYTES` (1 GiB), `malloc-pool` from there on. A large model
with long bounds would otherwise need gigabytes of static data (a Windows
executable holds 2 GB). The emitter emits as `static-pool` and, when the pool
reaches the limit, once more as `malloc-pool`; both have the same layout.
A pool of 1 GiB or more therefore costs a second code generation pass for
exactly the largest models (Granite 4.0 H: about 25 s per pass); planning the
pool before emitting would avoid it, but needs the same temporary analysis.
`<model>_unload()` exists with `auto-pool` even when it has nothing to free,
so that the API, which `emit_testbench_declarations` writes without planning
the pool, does not depend on the pool size.

## Consequences

- Runtime-sized temporaries with bounds share the pools too (first only
  fixed-size ones did). Granite 4.0 H's prefill (`4<=sequence_length<=256`)
  with `static-pool` went from 1639 `malloc`/`free` pairs to none: 3405
  temporaries in a 53.6 MiB pool (8.3 GB without sharing), the same total
  memory as before. The pairs also made gcc slow: `-Wfree-nonheap-object`,
  on by default, inspects every `free()`.
- A large bound grows the pool by the room of those temporaries. With
  `static-pool` that is static data: a decode step with
  `past_sequence_length<=32767` can exceed the 2 GB a Windows executable can
  hold, where the scoped heap held only one step's temporaries at a time.
  `malloc-scoped` keeps runtime-sized temporaries on the heap.

- By default every model with large temporaries needs `malloc`/`free` and
  includes `<stdlib.h>`; a failed allocation returns early with incomplete
  outputs and, for stateful models, a partly updated state. `static` and
  `static-pool` avoid both for static-shape models.
- The generated code is not reentrant in any storage
  (`docs/output-format.md`, "Reentrancy"): sequence temporaries, `Tokenizer`
  buffers and state arrays are `static`, `static` and `static-pool` add the
  large temporaries and `malloc-pool` the global pool.
- Static temporaries stay reserved for the program's lifetime, one set per
  model, instead of being taken only during a call.
- With `static` and `malloc`, all heap temporaries are allocated at the start
  of the call and freed at its end, so the peak is the sum of all of them.
  `malloc-scoped` brings it down to the largest set alive at the same time.
  For Qwen2.5-0.5B (int8, 32k context) that is 649 MiB instead of 17.9 GiB.
  The price is more allocator calls in the middle of the computation; a
  failure there aborts the call after part of the work.
- `malloc-pool` plans the pool from the live ranges of the temporaries
  (first to last op call that names them, inclusive, so an op's input and
  output never share memory). Larger temporaries are placed first, each at the
  lowest offset that is free during its live range, offsets aligned to 16
  bytes. This greedy placement can need more than the largest set alive at
  the same time, but it needs one allocator call per model call, and the
  layout is fixed when the code is generated.
- For Qwen2.5-0.5B (int8) the pool holds 990 temporaries in 649.2 MiB instead
  of 655.7 MiB; the two embedding temporaries that are alive for the whole
  call take 649 MiB of it. With the pool allocated on every call (#817) a step
  took 650 to 690 ms; allocated once in `<model>_load()` it takes 550 to
  600 ms, as with `malloc-scoped`, against 415 ms with `static`. Aligning
  offsets and the pool base to 64 bytes made no measurable difference.
- The rest of the gap to `static` is aliasing, not the memory: the ops are
  `static inline`, and with the pool behind a global pointer gcc cannot tell
  that the input and output of an op do not overlap. The same layout in a
  `static` array takes 380 to 410 ms; a `.bss` pool whose address gcc cannot
  see takes 520 to 575 ms. `restrict` on the array parameters of the op
  functions brings the heap pool to 405 to 445 ms; `malloc-scoped` stays at
  600 ms with it, because there the per-call allocations cost the time.
- `static-pool` keeps that layout in a `static` array of 649.2 MiB. With
  `static` the same temporaries take 655.7 MiB of `.bss`. A Qwen2.5-0.5B
  (int8, 256 context) step takes 375 to 394 ms with `static-pool` and 384 to
  417 ms with `static` (three alternating runs of 20 steps each, identical
  logits); `malloc-scoped` takes 566 to 588 ms. A `double` pool, aligned to
  8 bytes only, took 404 to 409 ms in the same runs. gcc sees the pool as
  one known object and can therefore tell the inputs and outputs of the
  inlined op functions apart, which it cannot do for a pool behind a heap
  pointer.
- The pool of `static-pool` is declared as an `unsigned char` array, and its
  slots are accessed as the element types of the temporaries placed in them.
  Strict C99 allows that only for memory without a declared type (6.5p7), as
  with `malloc-pool`. The generated code relies on the C compiler treating
  the pool like heap memory: the array is only used through its address,
  never accessed as `unsigned char`, so all accesses go through pointers, as
  they do in a heap pool, where a store may change the type of the memory. With gcc 14
  both pools give the same results, in the corpus (`-O1`) and for Qwen
  (`-O3`, identical logits).
- The uses of a temporary are the op calls that name it. This holds because
  the model function only passes buffers to op functions, which keep no
  pointer to them after returning.
- `static` is faster when the allocator is slow: Qwen2.5-0.5B at 256
  context takes 413 ms per step with `static`, 598 ms with `malloc-scoped` and
  813 ms with `malloc`.
