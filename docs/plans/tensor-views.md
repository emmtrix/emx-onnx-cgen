# Tensor views: the remaining steps

**Status**: in progress. A `TensorView` maps every source axis to one
subscript (permutation, offset and step, fixed subscript), and every kernel
reads its inputs through views unless it opts out (`--tensor-views`,
`view_folding.py`; the design and the exceptions are in
[`docs/tensor-views.md`](../tensor-views.md)). Transpose is the only op that
folds. Left: the steps below.

## Problem

Every op that only moves data other than Transpose (Slice, Split, Squeeze,
Unsqueeze, Expand, Identity, Gather with a constant index) still copies. In
Qwen2.5-0.5B the attention transposes stay because they feed `Reshape` or a
state.

## Steps

Each step is one PR or a series of PRs, one per group of ops:

1. **More ops that produce a view**, one PR per group, each with tests
   that compose with Transpose:
   - `Slice` and `Split` with constant starts (offset and step per axis);
   - `Squeeze`, `Unsqueeze`, and `Reshape` that only inserts or removes axes
     of extent 1;
   - `Expand` (broadcast view axes);
   - `Identity`, `Gather` with a constant scalar index.
   A start known only at runtime (`Slice` with a runtime `starts` input)
   needs a subscript with a runtime term; it is a later extension of
   `ViewAxis`.
2. **Unit specification of a folded consumer.** It has no origin today, so
   `--spec-out` describes it as a node emx created, without the ONNX
   semantics and without a binding for the viewed parameter. Instead, the
   binding manifest could record the view of a parameter (source tensor and
   subscripts), the consumer keep its origin, and the spec state how the
   parameter relates to the ONNX input.
3. **Views on the write side.** `Concat` copies its parts into one buffer;
   if the ops that compute the parts write into views of the output instead
   (offsets along the concat axis), the copy disappears. This needs buffer
   planning to place the parts in the output's buffer and is a design of its
   own; the growing state of `docs/state-aliasing.md` is a special case of it.

## Open questions

- Should a view move through an elementwise op, so that the op runs in the
  layout of the source and its output carries the view on (transpose
  sinking)? It changes the order in which the op reads and writes, not the
  results.
- Should a constant be stored in the layout of one of its readers instead
  of being read through a view? With several readers in conflicting layouts
  (the tied embedding of Qwen: `Gather` and the LM head), one of them still
  reads a view.
- Does any downstream tool (TESSY, source-level optimizers) mind a parameter
  that is read in a different axis order than it is declared?

## References

- Design: [`docs/tensor-views.md`](../tensor-views.md); discussion:
  emmtrix/emx-onnx-cgen#868.
- Superseded ONNX-level rewrite: emmtrix/emx-onnx-cgen#867 (closed).
