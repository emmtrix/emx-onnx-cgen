# Tensor views: reading the source of a copy in place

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

### A view maps each source axis to one subscript

A `TensorView` (`ir/tensor_view.py`) describes how the tensor an op sees is
read from a source tensor. Every source axis gets one subscript: `start + step
* v` with the loop variable `v` of a view axis, or a fixed subscript. Every
view axis has an extent, or follows a source axis that it reads whole. This
covers the ops that only move data without merging or splitting axes:

| Op | Subscript of the source | Example |
|---|---|---|
| Transpose | permuted axes | `x[i1][i0]` |
| Slice, Split | offset and step | `x[2 + i0][7 - i1]` |
| Squeeze, Unsqueeze | fixed `0`, view axis without source axis | `x[0][i0]` |
| Expand (broadcast) | view axis without source axis | `x[i1]` |
| Gather with a constant scalar index | fixed subscript | `x[i0][3]` |

Views compose (`TensorView.then`): a view of a view is a view of the first
source. Today only Transpose folds (`TensorView.permutation`); the other ops
are steps of the plan (`docs/plans/tensor-views.md`).

### The view is part of the consumer's input

The pass `fold_transposes` (`view_folding.py`) runs on the lowered ops after
dead-op pruning and before state aliasing. It drops a `TransposeOp` when every
op that reads its output can read a view of the transpose's source instead.
Such a consumer then refers to the source tensor, and the input field carries
the view, stored as the derived value `input_views` of the op:

```
TransposeOp(src -> t, perm)           MatMulOp(input0=x, input1=src)
MatMulOp(input0=x, input1=t)    ==>   input_views = {"input1": TensorView.permutation(perm)}
```

`--tensor-views off` (`CompilerOptions.tensor_views`) turns the fold off, for
`compile` and `verify` alike; every Transpose then copies.

The consumer reads the source, so liveness, buffer planning and the call
arguments follow without special cases. Its kernel parameter is declared with
the source shape (`const float input1[151936][896]`), and every access to it
is subscripted in the source's axis order. For `t = Transpose(src, perm)`,
`t.shape[i] == src.shape[perm[i]]`, so the access `t[v0]...[vn]` becomes
`src[s0]...[sn]` with `s[perm[i]] = v[i]`: a MatMul access `b[k][j]` turns
into `b[j][k]`. Kernels keep indexing a multi-dimensional array with one
subscript per axis (AGENTS.md, "Generated kernels: index arrays directly").

General strides, as `emx-pytorch-cgen` keeps per tensor, cannot be written as
one subscript per axis; a view can. `Reshape` that merges or splits axes does
not qualify (its mapping needs `/` and `%`), nor do `DepthToSpace`,
`SpaceToDepth` and `Pad`.

### Ops opt in

`OpBase.view_input_fields` returns the input fields whose kernel can read a
view. A field qualifies only if the kernel renders every access to it through
a view-aware helper (`TensorParam.ref_at`, `CEmitterCompat.matmul_index_exprs`)
and takes its shape from the view (`input_views`, `seen_shape`). Today these
are the elementwise ops (unary, binary including PRelu, `Clip`, `Cast`, the
variadic ops `Sum`/`Max`/`Min`/`Mean`, `SwiGLU`, `Where`, `StringConcat`),
`QuantizeLinear` and `DequantizeLinear` (the data, and a per-axis or
blockwise scale and zero point), `DynamicQuantizeLinear`, `BitCast`,
`Shape` and `Size` (they read no element: the input keeps its declaration,
`Shape` reports the dims of the view), `QLinearAdd`, `QLinearMul`, `QLinearWhere`,
`QLinearSigmoid`/`QLinearLeakyRelu`, the ops that reduce over an axis range
and write every element (`Softmax`, `LogSoftmax`, `Hardmax`,
`QLinearSoftmax`, `LpNormalization`), the normalizations (`BatchNormalization`,
`InstanceNormalization`, `GroupNormalization`, `LayerNormalization` and
`RMSNormalization` also with their scale and bias, `SkipLayerNormalization`
also with its skip, `MeanVarianceNormalization`, `LRN`,
`EmbedLayerNormalization` and `QEmbedLayerNormalization` with their ids,
mask and tables), the reductions (`ReduceSum` and the
other `Reduce*`, also with an `axes` input, `ArgMax`, `ArgMin`), the copy
kernels (`Expand`, `Tile`, `Gather`, `GatherElements` and `GatherND` with
data and indices, `ScatterND` and `ScatterElements` with data, indices and
updates, `Concat`, `QLinearConcat`, `Split`, `Slice`, `Pad`) and the MatMul
family (`MatMul`, `MatMulInteger`,
`MatMulInteger16`, `QLinearMatMul`, `FusedMatMul`, `Gemm` with A, B and C,
`QGemm` with A and B, the A input of `MatMulNBits` and `MatMulBnb4`,
`Einsum`),
the Conv family with input and weights (`Conv`, `FusedConv`, `ConvInteger`,
`QLinearConv`, `ConvTranspose`, `ConvTransposeWithDynamicPads`, `DeformConv`
with offset and mask, `CausalConvWithState`), `Col2Im` and the pools
(`AveragePool`, `MaxPool`, `LpPool`, `QLinearAveragePool`, `NhwcMaxPool`,
`QLinearGlobalAveragePool`). The pool templates take the reference as a
callable (`input_at`), because they spell out one access per layout.
A kernel with runtime parameters
(`Slice` with a `starts` input, a reduction with an `axes` input) passes
its runtime subscripts (`start_indices[0] + (i0 * step_values[0])`) to
`ref_at` like any other.

`AxisLoopNest` gives the subscripts of the current and of the first reduced
element as tuples (`subscripts`, `first_subscripts`), `ConcatPart` those of
a part and of the whole tensor (`part_subscripts`, `whole_subscripts`), so
such a kernel reads its input with `ref_at` and the template gets the
finished reference. A subscript may be an expression of the kernel
(`i0 % 3` in Tile); a view with an offset or step treats it as one operand.

A kernel that sees a shape other than its input's (stored in the op, or
computed from `ctx_shape(input)`) takes it from the output or from
`seen_shape(ctx_shape(input), view)` (and its runtime dim names from
`seen_dim_names`), and declares the parameter with the
shape of the tensor it is passed. A tuple field such as `inputs` of `Sum`
has one view per element (`view_key("inputs", 1)`): `Sum(x, Transpose(x))`
reads `x` twice, once through the view. The emitter derives the runtime dim
names of an op's output from those of its inputs by matching axes of equal
size; for an input read through a view it matches the axes the op sees.

The fold is a rule on the graph, not a runtime estimate: a Transpose folds
whenever all of its consumers can read the view, whatever the shapes. A
permuted read can be slower than the read of a copy, e.g. when a MatMul reads
the same input once per row of the other input and the permutation moves the
axis its inner loop runs over; the compiler does not weigh that.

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
  embedding: 617 MiB instead of 487 MiB). Whether a constant should be
  stored in the layout of one of its readers is an open question of the plan
  (`docs/plans/tensor-views.md`).

## Consequences

- No copy and no temporary buffer for a folded transpose.
- Kernel code of the consumers changes, so golden files change whenever a test
  model contains a foldable transpose.
- Converting further templates to the view-aware helpers lets more ops take
  views; it is the same refactoring the "index arrays directly" rule asks for.

Design discussion: emmtrix/emx-onnx-cgen#868.
