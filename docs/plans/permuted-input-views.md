# Permuted input views: the remaining steps

**Status**: in progress. A Transpose folds into binary elementwise ops,
`Where`, `MatMul` and `MatMulInteger` (`permuted_views.py`); the design is in
[`docs/permuted-input-views.md`](../permuted-input-views.md). Left: the steps
below.

## Problem

In Qwen2.5-0.5B the transposes that matter do not reach a consumer that takes
a view yet. The LM head computes `MatMul(x, DequantizeLinear(Transpose(W_q)))`
(about 390 ms per token for the copy of `W_q`, `[151936, 896]` int8), and the
attention transposes feed `Slice`, `Concat` and `Reshape`. Only the 24
`Transpose(K)` in front of a `Mul` fold today.

## Views pass through elementwise ops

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
the consumer that reuses the data, where the cost rule of the MatMul decides.

An elementwise op runs in the source layout, so its output carries the view
only if it is no graph output and all of its users take the view; otherwise
the view stops at that op.

## Constants: choosing the stored layout

A transposed constant is still read with the slower pattern if its only
consumer is a `MatMul` that does not vectorize on the permuted form.
Constants can do better than a view: the compiler may store them in the
layout the hottest consumer wants. With one consumer, that means storing the
transposed constant (no view, no copy). With several consumers and
conflicting layouts, such as the tied embedding (`Gather` wants
`[vocab, hidden]`, the LM head wants `[hidden, vocab]`), the compiler stores
the layout of the consumer that reuses the data and gives the others a view:
the `Gather` then reads one column of `W^T` per token, 896 strided loads.
This builds on the view field, so it must not assume that the view source is
the stored layout.

## Steps

Each step is one PR:

1. Views through unary elementwise ops and `DequantizeLinear`: convert their
   templates to the view-aware helpers and let views pass through them.
   Measure the Qwen LM head.
2. Layout choice for constants. Benchmark with the Qwen chatbot against the
   `pretranspose.py` workaround (9.9 tok/s, 617 MiB).
3. Unit specification of a folded consumer. It has no origin today, so
   `--spec-out` describes it as a node emx created, without the ONNX
   semantics and without a binding for the viewed parameter. Instead, the
   binding manifest could record the view of a parameter (source tensor and
   permutation), the consumer keep its origin, and the spec state that the
   parameter holds the ONNX input with its axes permuted.
4. Further consumers as their templates move to the view-aware helpers: the
   ops that already use `broadcast_index_expr` or `matmul_index_exprs`
   (`Clip`, the variadic elementwise ops, `QLinearAdd`/`QLinearMul`/
   `QLinearWhere`, `StringConcat`, `QLinearMatMul`, `FusedMatMul`), `Shape`
   (reads no element), `Squeeze`/`Unsqueeze`.

## Open questions

- Should the threshold for reusing ops be a fixed number of reads, or should
  it compare estimated copy and read costs, e.g. from the extents?
- Does any downstream tool (TESSY, source-level optimizers) mind a parameter
  that is read in a different axis order than it is declared?

## References

- Design: [`docs/permuted-input-views.md`](../permuted-input-views.md);
  discussion: emmtrix/emx-onnx-cgen#868.
- Superseded ONNX-level rewrite: emmtrix/emx-onnx-cgen#867 (closed).
