# Tensor views: the remaining steps

**Status**: in progress. A `TensorView` maps every source axis to one
subscript (permutation, offset and step, fixed subscript). Transpose, Slice
with constant starts, Split, Squeeze, Unsqueeze, Reshape of axes of extent 1,
Expand, Identity and Gather with a constant scalar index fold into the kernels
that read them, and every kernel reads its inputs through views unless it opts
out (`--tensor-views`, `view_folding.py`; design and exceptions in
[`docs/tensor-views.md`](../tensor-views.md)). `multi-write` (the default)
also lets an elementwise op write in place of an input, and the op that
computes a part of a Concat write it into the Concat output if its kernel
writes through a view (elementwise ops, Cast, Softmax, MatMul, Gemm, Conv,
AveragePool, MaxPool, BatchNormalization). Left: the steps below.

## Problem

A Reshape that merges or splits axes still copies (its mapping needs `/` and
`%`), and so does `Concat` for parts that other kernels compute, and `Pad`.
In Qwen2.5-0.5B the attention transposes stay because they feed such a
`Reshape` or a state.

## Steps

1. **More Concat parts in place.** A nested Concat: its parts then write
   into the outer Concat output, the views compose (DenseNet's dense blocks
   chain Concats, but each one is also read by the next BatchNormalization,
   so this needs the next point too). A part that other ops read too could
   be placed if they read it through a view of the Concat output, and a
   Concat that is a graph output if the parts are not. Further kernels that
   compute parts in real models can opt in the same way
   (`OpBase.view_output_fields`).
2. **Pad on the write side.** A `Pad` with constant pads (as
   `--explicit-padding` inserts them in front of Conv): the op that computes
   its input writes into the interior of the padded buffer, and the Pad
   kernel only writes the border. Folding a Pad on the read side instead
   would bring back the bounds checks that explicit padding removes. It uses
   the same mechanism as the Concat parts (`place_concat_parts`).

## Deferred

- **Slice with runtime starts.** A start known only at runtime needs a
  subscript with a runtime term (an extension of `ViewAxis`), and every kernel
  that reads such a view gets the start (with the clamping of `Slice`) as an
  extra parameter. No model outside the ONNX backend tests has such a Slice
  (Qwen2.5-0.5B, `tests/onnx` and the ORT artifacts have constant starts);
  take it up when a model needs it.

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
- Should a node that reads and writes a state buffer (state aliasing) also
  get one parameter for both, as `multi-write` does for temporaries? Today
  its call passes the buffer twice, the two parameters lose `restrict`, and
  the unit tests of the function pass separate arrays.

## References

- Design: [`docs/tensor-views.md`](../tensor-views.md); discussion:
  emmtrix/emx-onnx-cgen#868.
- Superseded ONNX-level rewrite: emmtrix/emx-onnx-cgen#867 (closed).
