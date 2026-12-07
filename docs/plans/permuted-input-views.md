# Permuted input views: reading a Transpose in place

**Status**: planned; nothing is implemented yet.

## Problem

`Transpose` is lowered to a kernel that copies its input into a new buffer,
and the consumer reads that copy. The copy does no arithmetic. It costs
memory traffic and a temporary buffer the size of the tensor, on every call,
even when the input is a constant.

The case that triggered this is Qwen2.5-0.5B with tied embeddings. The LM head
computes `MatMul(x, DequantizeLinear(Transpose(W_q)))` with the embedding
matrix `W_q` (`[151936, 896]` int8), which the embedding `Gather` also reads.
The per-token transpose took about 390 ms, and the model ran at 2.4 tok/s.
The same pattern appears in attention as `MatMul(Q, Transpose(K))` on runtime
tensors, and in layout changes between NCHW and NHWC around elementwise ops.

PR #867 handled the LM-head case only, on the ONNX level: it rewrote the
MatMul into `com.microsoft.FusedMatMul` with `transB`. That covers one
consumer, one permutation (the last two axes), and adds a contrib op to a
standard model. This note proposes a general mechanism instead.

## How emx-pytorch-cgen does it

`emx-pytorch-cgen` (`src/codegen_backend/indexing.py`,
`emitters/base.py`, `emitters/matmul.py`) keeps a stride tuple per tensor next
to its shape. When a consumer's input is not contiguous, its emitter renders
the access as a flat strided expression,
`((float*)a)[i0 * s0 + i1 * s1]`, instead of `a[i0][i1]`. Elementwise ops and
the MatMul family support this. View ops such as `select` or `as_strided`
become small copy kernels that evaluate a strided offset.

The idea carries over: the consumer, not a copy kernel, resolves the
indirection when it renders its accesses. The rendering does not: this
repository forbids flat pointers and computed linear offsets in kernels
(AGENTS.md, "Generated kernels: index arrays directly"). General strides
cannot be written as multi-dimensional subscripts. A permutation can.

## Scope

Only ops whose output is a pure axis permutation of the input qualify:

- `Transpose` with any `perm`.
- Later, `Squeeze`/`Unsqueeze`: they insert or drop axes of extent 1, so the
  mapping is "drop a subscript" or "use `[0]`".

`Reshape` that merges or splits axes does not qualify. Its mapping needs `/`
and `%` on the indices, which AGENTS.md forbids. Slices with a step or an
offset could be expressed as affine subscripts (`src[2 * i + 1]`), but they
are left for later.

## Decision

### The view is part of the consumer's input

A new lowered-IR pass, after shape inference and dead-op pruning and before
state aliasing, folds a `TransposeOp` into a consumer field. The field then
refers to the transpose's source tensor and carries the permutation:

```
TransposeOp(src -> t, perm)           MatMulOp(a=x, b=src, b_view=perm)
MatMulOp(a=x, b=t)              ==>
```

The consumer's kernel parameter is declared with the source shape
(`const float b[151936][896]`), and every access to it is rendered with the
subscripts reordered. For `t = Transpose(src, perm)`, `t.shape[i] =
src.shape[perm[i]]`, so the access `t[v0]...[vn]` becomes `src[s0]...[sn]`
with `s[perm[i]] = v[i]`. The MatMul access `b[k][j]` turns into
`b[j][k]`. Kernels keep indexing a multi-dimensional array with one
subscript per axis, as AGENTS.md requires.

### Ops opt in, and decide on cost

A consumer field can take a view only if its kernel renders all accesses to
that field through the shared index helpers (`broadcast_index_expr`,
`matmul_index_exprs` in `ir/op_base.py`). Today these are the binary and
variadic elementwise ops, `Clip`, `Where`, `QLinearAdd`/`QLinearMul`/
`QLinearWhere`, `StringConcat` and the MatMul family (`MatMul`,
`MatMulInteger`, `QLinearMatMul`, `FusedMatMul`). Other templates, among them
the unary elementwise ops, `DequantizeLinear`, `Gather`, the reductions and
`Softmax`, spell the subscripts out and stay excluded until they are
converted.

A new hook, modeled on `OpBase.in_place_input_fields`, makes the choice
explicit:

```python
def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
    """Input fields whose kernel can read a permuted view of its source."""
    return ()
```

The op also decides whether a permuted read is worth it. That depends on its
access pattern, and only the op knows it:

- Ops that read each input element a bounded number of times (elementwise,
  `Where`, and once converted `Gather`, reductions, `Softmax`) gain from every
  fused view: the copy disappears, and the consumer touches the same elements
  as before.
- Ops that reuse an input (`MatMul`, `Gemm`, `Conv`) read it once per row of
  the other operand. A permuted read can turn a vectorizable inner loop into
  a strided dot product. In the Qwen LM head, the `b[j][k]` form cost about
  26 ms more per row than `b[k][j]`, compared with a copy of about 390 ms.
  `MatMul` therefore offers `b` only while the other operand has few static
  rows (≤ 8, as in #867). The threshold belongs to the op, not to the pass.

### Views pass through elementwise ops

A permuted read in an elementwise op has the same cache behavior as the
transpose copy it replaces. It saves the temporary buffer and one pass over
the data, but it does not make the strided reads cheaper. In the Qwen LM head
the transpose sits in front of a `DequantizeLinear`. If the view stopped
there, the dequantization would read `W_q` permuted and cost about as much as
the copy did.

So a view moves through an elementwise op whose output has a single consumer:
the op runs over the source layout, and its output carries the view on to the
next consumer. This is transpose sinking, expressed on views. It applies to
unary elementwise ops, and to `DequantizeLinear` with per-tensor or per-axis
parameters (the axis is mapped through the permutation; blocked quantization
is left alone). Binary ops would need the other operand in the same layout;
they are left for later, except for scalar operands. The view thus lands at
the consumer that reuses the data, where the cost rule decides.

### Constraints of the pass

- The transpose output stays materialized if any of its users does not take
  the view, or if it is a graph output. The same holds for every output a
  view passes through: an elementwise op runs in the source layout, so its
  output carries the view only if it is no graph output and all of its users
  take the view; otherwise the view stops at that op.
- Chains fold: `Transpose(Transpose(x, p), q)` composes into one permutation.
- State buffers are excluded at first. A growing state is declared with its
  capacity and read up to its length (`docs/state-aliasing.md`); a permuted
  read would need the same capacity rules.
- Node function sharing needs no change: functions are shared by rendered
  text, so two consumers with different views get different variants.

### Constants: choosing the stored layout

A transposed constant is still read with the slower pattern if its only
consumer is a `MatMul` that does not vectorize on the permuted form.
Constants can do better than a view: the compiler may store them in the
layout the hottest consumer wants. With one consumer, that means storing the
transposed constant (no view, no copy). With several consumers and
conflicting layouts, such as the tied embedding (`Gather` wants
`[vocab, hidden]`, the LM head wants `[hidden, vocab]`), the compiler stores
the layout of the consumer that reuses the data and gives the others a view:
the `Gather` then reads one column of `W^T` per token, 896 strided loads.

This is a second step. It builds on the same view field, so step 1 must not
bake in "the view source is the stored layout".

## Alternatives considered

- **ONNX-level rewrite per pattern (PR #867).** It works, but every consumer
  and permutation needs its own rewrite, and it depends on contrib ops that
  happen to have transpose flags. Rejected in favor of a single mechanism.
- **Strides per tensor, as in emx-pytorch-cgen.** It is more general (slices,
  expands), but it requires flat strided accesses, which AGENTS.md forbids.
  Rejected.
- **Constant folding of every constant transpose.** It removes the per-call
  copy, but duplicates weights when the constant has other users (the tied
  embedding: 617 MiB instead of 487 MiB). It remains the right choice for a
  constant with a single consumer; see "Constants".

## Consequences

- No copy and no temporary buffer for a folded transpose. For the Qwen LM
  head that is about 390 ms per token and a 136 MB int8 buffer. The
  dequantized float copy of the matrix (544 MB, about 42 ms) remains; reading
  the int8 weights directly in the MatMul is a separate step.
- The intermediate tensor no longer exists. Local and segmented verification
  need to report the folded `Transpose` (and every op a view passed through)
  as not checked, with the reason "folded into its consumer", instead of
  looking for a buffer.
- Kernel code for fused consumers changes, so their golden files change
  whenever a test model contains a foldable transpose.
- Converting further templates to the shared index helpers becomes useful in
  its own right. It is the same refactoring the "index arrays directly"
  rule already asks for.

## Steps

Each step is one PR:

1. Pass, `view_input_fields` hook and permuted index helpers; opt in the
   ops that already use the helpers, with the row threshold for the MatMul
   family; convert the unary elementwise and `DequantizeLinear` templates to
   the helpers and let views pass through them; report folded ops in local
   and segmented verification.
2. Layout choice for constants. Benchmark with the Qwen chatbot against the
   `pretranspose.py` workaround (9.9 tok/s, 617 MiB).
3. `Squeeze`/`Unsqueeze`, and further consumers as their templates move to
   the shared index helpers.

## Open questions

- Should the threshold for reusing ops be a fixed number of rows, or should
  it compare estimated copy and read costs, e.g. from the extents?
- Does any downstream tool (TESSY, source-level optimizers) mind a parameter
  that is read in a different axis order than it is declared?

## References

- Design discussion: emmtrix/emx-onnx-cgen#868.
- Superseded ONNX-level rewrite: emmtrix/emx-onnx-cgen#867 (closed); its
  `dim_args` fix for `fused_matmul_op.c.j2` landed in
  emmtrix/emx-onnx-cgen#870.
