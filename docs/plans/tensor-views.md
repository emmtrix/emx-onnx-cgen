# Tensor views: the remaining steps

**Status**: in progress. A `TensorView` maps every source axis to one
subscript (permutation, offset and step, fixed subscript); a Transpose folds
into the elementwise ops, the quantization ops, the Softmax family, the
reductions with constant axes, the copy kernels, `MatMul` and `MatMulInteger`
(`view_folding.py`, `--tensor-views`; the list is in
[`docs/tensor-views.md`](../tensor-views.md)). Left: the steps below.

## Problem

Most kernels cannot read a view yet, and Transpose is the only op that folds.
Every other op that only moves data (Slice, Split, Squeeze, Unsqueeze,
Expand, Identity, Gather with a constant index) still copies, and a Transpose
stays whenever one of its readers builds its subscripts itself. In
Qwen2.5-0.5B the attention transposes stay because they feed `Reshape`
or a state.

## Steps

Each step is one PR or a series of PRs, one per group of ops:

1. **Views in every kernel.** Kernels read an input through a view by
   default: they declare it with `Emitter.tensor_param` and subscript it with
   `TensorParam.ref_at`, so `view_input_fields` turns from an opt-in into an
   opt-out for the exceptions (inputs that ONNX reads flat, such as the input
   of Reshape or Compress/Unique without `axis`; sequences and strings;
   arrays passed on to another function or library; state buffers). Groups
   left:
   - `DynamicQuantizeLinear`, `BitCast`;
   - the kernels with runtime parameters that build their own subscripts:
     the reductions with an `axes` input that is no constant, `Slice` with
     runtime starts or steps;
   - the other copy kernels (`GatherElements`, `GatherND`, `ScatterND`,
     `ScatterElements`, `Pad`, `QLinearConcat`);
   - the rest of the MatMul family (`QLinearMatMul`, `FusedMatMul`),
     `Gemm`;
   - Conv, ConvTranspose and the pools;
   - `Shape` (reads no element).
   Legacy kernels with flat pointers are converted to one subscript per axis
   in the same step.
2. **More ops that produce a view**, one PR per group, each with tests
   that compose with Transpose:
   - `Slice` and `Split` with constant starts (offset and step per axis);
   - `Squeeze`, `Unsqueeze`, and `Reshape` that only inserts or removes axes
     of extent 1;
   - `Expand` (broadcast view axes);
   - `Identity`, `Gather` with a constant scalar index.
   A start known only at runtime (`Slice` with a runtime `starts` input)
   needs a subscript with a runtime term; it is a later extension of
   `ViewAxis`.
3. **Unit specification of a folded consumer.** It has no origin today, so
   `--spec-out` describes it as a node emx created, without the ONNX
   semantics and without a binding for the viewed parameter. Instead, the
   binding manifest could record the view of a parameter (source tensor and
   subscripts), the consumer keep its origin, and the spec state how the
   parameter relates to the ONNX input.
4. **Views on the write side.** `Concat` copies its parts into one buffer;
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
