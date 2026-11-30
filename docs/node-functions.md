# Node functions: no inlining, one function per distinct kernel

## Problem

Every node becomes its own kernel function (`EMX_NODE_FN void nodeN_...`),
called once from the model function. `EMX_NODE_FN` was `static inline`, so gcc
copied all kernels into the model function. For Granite 4.0 H 350M (prefill,
runtime `sequence_length`, 4398 nodes) that made one huge function, and
`gcc -O1` of the 9.5 MB `model.c` took 940 s. `-ftime-report` showed the time
in "dominator optimization" (864 s), which grows faster than linearly with the
size of a function. The 28 Mamba layers also repeat the same kernels: the
4398 functions have only 338 distinct bodies.

## Options

Measured with gcc 14.4 on the same deduplicated `model.c`, the machine under
load from parallel runs, so the times compare only with each other:

| `EMX_NODE_FN` | functions | gcc -O1 |
|---|---|---|
| `static inline` | 4398 | 940 s |
| `static inline` | 338 (shared) | 640 s |
| `static __attribute__((noinline))` | 4398 | 200 s |
| `static __attribute__((noinline))` | 338 (shared) | 190 s |
| `static` | 338 (shared) | 184 s |

- Sharing alone does not help while the functions are `inline`: gcc copies
  the shared ones into every call site again.
- Plain `static` works for shared functions, but gcc inlines static functions
  that are called only once even at `-O1` (`-finline-functions-called-once`),
  so a model without repeated layers would be one function again.

## Decision

- `EMX_NODE_FN` defaults to `static` with `noinline` (`__attribute__((noinline))`
  for gcc/clang, `__declspec(noinline)` for MSVC, plain `static` otherwise). It
  stays overridable with `-DEMX_NODE_FN=...`.
- `_share_node_functions` (`codegen/c_emitter.py`) emits each distinct kernel
  once. Two kernels are the same when their code is, apart from the node
  comment and their own name (which also prefixes their helpers and tables).
  The first node keeps its function; its comment lists the nodes that share
  it (`Shared by node 40 (/model/layers.1/...)`), and their calls use its
  name.

## Consequences

- Granite 4.0 H decode (`gcc -O2`, 8 steps): 219 ms per token before and after,
  same tokens. The kernels are large loops, so the call overhead does not show.
- Not measured: models whose ops do only a few elements each (small CNNs,
  scalar shape arithmetic) pay one call per op and may get slower; define
  `EMX_NODE_FN` as `static inline` for them.
- Most of the remaining gcc time of Granite's prefill is
  `-Wfree-nonheap-object`, on by default: it inspects each of the 3405
  `free()` calls of the heap temporaries (199 s, 23 s without it). A
  `#pragma GCC diagnostic ignored` does not skip the analysis; fewer heap
  temporaries do (`static-pool` with bounded runtime-sized temporaries).
- Every generated file changes: the `EMX_NODE_FN` block, and models with
  repeated nodes lose the duplicate functions. A few verify results change
  their last ULP, because gcc no longer optimizes across kernels.
