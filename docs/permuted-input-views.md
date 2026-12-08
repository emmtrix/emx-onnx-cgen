# Permuted input views: reading a Transpose in place

## Problem

`Transpose` is lowered to a kernel that copies its input into a new buffer,
and the consumer reads that copy. The copy does no arithmetic. It costs
memory traffic and a temporary buffer the size of the tensor, on every call,
even when the input is a constant.

The case that triggered this is Qwen2.5-0.5B with tied embeddings: the LM head
computes `MatMul(x, DequantizeLinear(Transpose(W_q)))` with the embedding
matrix `W_q` (`[151936, 896]` int8), and the per-token transpose took about
390 ms. The same pattern appears in attention as `MatMul(Q, Transpose(K))` or
`Mul(Transpose(K), scale)` on runtime tensors, and in layout changes between
NCHW and NHWC around elementwise ops.

## Decision

### The view is part of the consumer's input

The pass `fold_transposes` (`permuted_views.py`) runs on the lowered ops after
dead-op pruning and before state aliasing. It drops a `TransposeOp` when every
op that reads its output can read a permuted view of the transpose's source
instead. Such a consumer then refers to the source tensor, and the input field
carries the permutation as a `PermutedView` (`ir/tensor_view.py`), stored as
the derived value `input_views` of the op:

```
TransposeOp(src -> t, perm)           MatMulOp(input0=x, input1=src)
MatMulOp(input0=x, input1=t)    ==>   input_views = {"input1": PermutedView(perm)}
```

The consumer reads the source, so liveness, buffer planning and the call
arguments follow without special cases. Its kernel parameter is declared with
the source shape (`const float input1[151936][896]`), and every access to it
is subscripted in the source's axis order. For `t = Transpose(src, perm)`,
`t.shape[i] == src.shape[perm[i]]`, so the access `t[v0]...[vn]` becomes
`src[s0]...[sn]` with `s[perm[i]] = v[i]`: a MatMul access `b[k][j]` turns
into `b[j][k]`. Kernels keep indexing a multi-dimensional array with one
subscript per axis (AGENTS.md, "Generated kernels: index arrays directly").

General strides, as `emx-pytorch-cgen` keeps per tensor, cannot be written as
one subscript per axis; a permutation can. `Reshape` that merges or splits
axes does not qualify (its mapping needs `/` and `%`).

### Ops opt in, and decide on cost

`OpBase.view_input_fields` returns the input fields whose kernel can read a
view. A field qualifies only if the kernel renders every access to it through
a view-aware helper (`TensorParam.ref_at`, `CEmitterCompat.matmul_index_exprs`)
and takes its shape from the view (`input_views`). Today these are the binary
elementwise ops (not PRelu), `Where`, `MatMul` and `MatMulInteger`.

The op also decides whether a permuted read is worth it:

- Ops that read each input element a bounded number of times (the
  elementwise ops, `Where`) gain from every view: the copy disappears, and the
  consumer touches the same elements as before.
- A MatMul reads `input1` once per row of `input0` and `input0` once per
  column of `input1` (and once per batch it is broadcast over). A permuted
  read can turn the contiguous inner loop over `k` into a strided one: in the
  Qwen LM head it cost about 26 ms more per row than the contiguous read,
  against about 390 ms for the copy. MatMul therefore offers an input only
  while it is read at most 8 times (`_MATMUL_VIEW_MAX_READS`, `ir/ops/nn.py`),
  and never when a count depends on a runtime dimension.

### Constraints

- A transpose whose output is a graph output stays: the caller owns that
  buffer. So does a transpose with one consumer that does not take the view.
- A transpose of a state input stays: a growing state is declared with its
  capacity and read up to its length (`docs/state-aliasing.md`), which a view
  would have to follow.
- Chains fold: `Transpose(Transpose(x, p), q)` becomes one transpose with the
  composed permutation, which may fold in turn.
- Node function sharing needs no change: functions are shared by their
  rendered text, so consumers with different views get different functions.
- A consumer that takes a view computes the transpose as well, so it no longer
  implements its ONNX node alone. Its node info loses the origin, as a rewrite
  that changes what a node computes does (`clear_node_path`), and the unit
  specification (`--spec-out`) does not describe it as that ONNX node. Its
  kernel comment says which tensor it reads in place of the transpose output
  (`Reads t as x with the axes permuted [1, 0] (Transpose folded into this
  node)`).
- Local and segmented verification are not affected: they expose every node
  output as a graph output, and a transpose whose output is a graph output
  stays.

## Alternatives considered

- **ONNX-level rewrite per pattern** (emmtrix/emx-onnx-cgen#867, closed): it
  rewrote the LM-head MatMul into `com.microsoft.FusedMatMul` with `transB`.
  Every consumer and permutation would need its own rewrite, and it depends on
  contrib ops that happen to have transpose flags.
- **Strides per tensor, as in emx-pytorch-cgen.** More general (slices,
  expands), but it requires flat strided accesses, which AGENTS.md forbids.
- **Constant folding of every constant transpose.** It removes the per-call
  copy, but duplicates weights when the constant has other users (the tied
  embedding: 617 MiB instead of 487 MiB). It remains the right choice for a
  constant with a single consumer; see the plan
  (`docs/plans/permuted-input-views.md`).

## Consequences

- No copy and no temporary buffer for a folded transpose.
- Kernel code of the consumers changes, so golden files change whenever a test
  model contains a foldable transpose.
- Converting further templates to the view-aware helpers lets more ops take
  views; it is the same refactoring the "index arrays directly" rule asks for.

Design discussion: emmtrix/emx-onnx-cgen#868.
