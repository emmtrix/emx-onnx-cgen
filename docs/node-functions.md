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
