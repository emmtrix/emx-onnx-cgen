# Node functions: one function per distinct kernel

## Problem

Every node becomes its own kernel function (`EMX_NODE_FN void nodeN_...`),
called once from the model function. Models with repeated layers repeat the
same kernels: Granite 4.0 H 350M (prefill, 4398 nodes, 28 Mamba layers) has
only 338 distinct kernel bodies, so 2.6 of its 3.1 MB of kernel code are
copies that the C compiler parses and optimizes again.

## Options

- Keep one function per node (before): simple, but the code grows with the
  number of layers.
- Share a function between nodes with identical code, compared on the
  rendered C text.
- Share by op parameters (op type, shapes, attributes) before rendering:
  needs a key per op class, which every op would have to define and keep
  complete; the rendered text already is that key.

## Decision

`--share-node-functions identical` (default; `off` keeps one function per
node) lets `_share_node_functions` (`codegen/c_emitter.py`) emit each
distinct kernel once. Two kernels are the same when their code is, apart from
the node comment and their own name (which also prefixes their helpers and
tables). The first node keeps its function and all of them call it. The
comment of a shared function describes the kernel (`Shared by nodes 0, 2, 4`,
the node it is named after, the op type and the attributes, marked as the
first node's when the nodes differ in them), and in the model function each
call of it has
a one-line comment that names its node (`/* Node 2: Mul name (in -> out) */`),
so the model function still reads as the graph.

## Consequences

- Granite 4.0 H prefill: 4398 node functions become 338. `gcc -O1` of the file
  takes 640 s instead of 940 s (gcc 14.4, machine under load). Most of the
  rest is gcc inlining the `static inline` kernels into the model function,
  which this change leaves as it is.
- Every generated file of a model with repeated nodes changes: the duplicate
  functions go away and the calls use the shared name. The C code of the
  kernels themselves is unchanged.
- The full node comment (name, inputs, outputs) of a shared function's nodes
  moves to the one-line comments at their calls; functions used by one node
  keep their node comment as before.
- The option takes a level rather than on/off, so that a more aggressive one
  can follow (e.g. kernels that differ only in constants or dims, shared as
  one parameterized function).

## Inlining (`--inline-node-functions`)

`EMX_NODE_FN` was always `static inline`, so gcc copied every kernel into the
model function. For a large model that is one huge function, and passes such
as gcc's dominator optimization grow faster than linearly with it. Granite
4.0 H prefill (4398 nodes, functions shared, static pool of #839, gcc 14.4;
single runs on a shared machine, so a few seconds of noise):

| `EMX_NODE_FN` | gcc -O1 | gcc -O2 |
|---|---|---|
| `static inline` | 42.3 s | |
| `static` | 16.1 to 18.5 s | 255 s |
| `static __attribute__((noinline))` | 10.9 s | 18.5 s |

(Before the static pool, with 3405 heap temporaries, `static inline` took
640 s at `-O1`.)

Plain `static` lets the compiler decide. At `-O1` that is nearly as fast as
forbidding inlining, but at `-O2` gcc inlines most kernels again
(`-finline-functions`, `-finline-small-functions`) and the model function
grows back.

`--inline-node-functions` therefore has four levels: `always`
(`static inline`), `none` (plain `static`, the compiler decides), `noinline`
(`static EMX_NOINLINE`; noinline is no standard C, so the macro holds the
compiler's spelling: `__attribute__((noinline))` for gcc/clang,
`__declspec(noinline)` for MSVC, empty otherwise, and can be defined before
the file for other compilers) and
`auto` (default): `always` below `AUTO_INLINE_MAX_NODES` (1000) nodes, counted
as the ops of the lowered model (after constant folding and inlined
subgraphs, before node functions are shared), and `noinline` from there on.
Small models keep the code they had; for Granite 4.0 H decode the runtime did
not change without inlining (219 ms per token at `-O2`, same tokens), because
its kernels are large loops. Models with many tiny ops below the limit keep
inlining, where the call overhead would show.

Kernels without loops over axes of extent 1 (`docs/output-format.md`, "Loop
Nests and Indexing") make the inlined model function harder for gcc at
`-O2`. qwen2.5-0.5b with `always` (3019 node calls, gcc 14.4, `-march=native`):

| | gcc -O2 | gcc -O3 | `noinline`, -O3 |
|---|---|---|---|
| with the loops over extent 1 | 19 s | 146 s | 5.0 s |
| without them | 95 s | 155 s | 4.8 s |

The time goes into the late dominator optimization and VRP (`dom3`, `vrp2`)
and grows faster than linearly with the number of kernels whose static loops
lost their outer loops of extent 1; the kernels that lost all their loops cost
nothing. `-O3` already took that time before, probably because it unrolls
such loops early. The code that runs is not slower: gcc vectorizes 1233
instead of 359 loops at `-O2`, and the chat built with `always` at `-O2`
decodes at the same 2.8 tokens/s with the same answer (64 greedy tokens). If `always` with `-O2` takes too long, compile with
`-fno-tree-dominator-opts -fno-tree-vrp` (21 s; the effect on the run time
was not measured) or use `noinline`.

## `restrict` on node function parameters

Inlined kernels see the model's buffers directly, so the compiler knows they
are distinct. Once kernels stay real functions (`noinline`), their array
parameters are plain pointers that may overlap, and the compiler has to reload
inputs after every store to the output. TinyLlama 1.1B decode (gcc 14.4,
`-O2`, 24 steps):

| `EMX_NODE_FN` | `restrict` on node params | ms per step |
|---|---|---|
| `static inline` | (inlined) | 270 |
| `static EMX_NOINLINE` | no | 1150 |
| `static EMX_NOINLINE` | yes | 236 |

Granite 4.0 H decode (`noinline` by the node limit) took 219 ms per token
with or without inlining; with `restrict` it takes 172 to 188 ms (same
tokens).

The array parameters of node functions therefore get `restrict` (unless
`--no-restrict-arrays`), decided per call before functions are shared
(`_with_restrict_params`, `codegen/c_emitter.py`): a parameter stays plain
when its buffer is passed to another array parameter of the same call too
(in-place state updates, `Add(x, x)`), and a call with an argument that is no
plain buffer name (a pointer expression) gets no `restrict` at all. Read-only
duplicates stay plain as well, because gcc's `-Wrestrict` warns about them.
Nodes with the same kernel but different aliasing thus get different code and
are shared as separate variants, e.g. the in-place layers of a state model
and the layers that write a separate output.

[The restrict Keyword](https://www.emmtrix.com/wiki/The_restrict_Keyword) (emmtrix Wiki) puts these
measurements in context: why gcc needs the qualifier here (no run-time alias
check for an outer loop, and type-based alias analysis is no help for int8
kernels), which compilers act on it, and why a code generator can keep the
promise that hand-written code has to check call by call.
