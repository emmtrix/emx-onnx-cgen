# Tensor views: the remaining steps

**Status**: in progress. A `TensorView` maps every source axis to one
subscript (permutation, offset and step, fixed subscript). Transpose, Slice
with constant starts, Split, Squeeze, Unsqueeze, Reshape of axes of extent 1,
Expand, Identity and Gather with a constant scalar index fold into the kernels
that read them, and every kernel reads its inputs through views unless it opts
out (`--tensor-views single-write`, `view_folding.py`; design and exceptions in
[`docs/tensor-views.md`](../tensor-views.md)). Left: the steps below.

## Problem

A Reshape that merges or splits axes still copies (its mapping needs `/` and
`%`), and so does `Concat`, which copies its parts into one buffer. In
Qwen2.5-0.5B the attention transposes stay because they feed such a `Reshape`
or a state.

## Steps

1. **Views on the write side (`--tensor-views multi-write`, opt-in).** If the
   ops that compute the parts of a `Concat` write into views of its output
   (offsets along the concat axis), the copy disappears. The same holds for a
   `Pad` with constant pads (as `--explicit-padding` inserts them in front of
   Conv): the op that computes its input writes into the interior of the
   padded buffer, and the Pad kernel only writes the border. Folding a Pad on
   the read side instead would bring back the bounds checks that explicit
   padding removes. An elementwise op whose input is a temporary that is not
   read after it can write its output into the input's variable (in place,
   for the inputs that `OpBase.in_place_input_fields` accepts): that saves no
   copy but the memory of the output, which a pool cannot share with the
   input because both are alive while the op runs. This needs buffer planning
   to place the parts in the output's buffer and is a design of its own; the
   growing state of `docs/state-aliasing.md` is a special case of it.
   It stays opt-in: several kernels then write one variable, and a tool that
   reorders or parallelizes them (TESSY, source-level optimizers) has to prove
   that their writes are disjoint or, in place, that the overwrite follows the
   last read, where with `single-write` the data flow shows it.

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

## References

- Design: [`docs/tensor-views.md`](../tensor-views.md); discussion:
  emmtrix/emx-onnx-cgen#868.
- Superseded ONNX-level rewrite: emmtrix/emx-onnx-cgen#867 (closed).
