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
AveragePool, MaxPool, BatchNormalization, Concat) and the other readers of
the part read it through a view; nested Concats share the outermost output.
Left: the steps below.

## Problem

A Reshape that merges or splits axes still copies (its mapping needs `/` and
`%`), and so does `Pad`. In Qwen2.5-0.5B the attention transposes stay
because they feed such a `Reshape` or a state.

The KV cache (a growing state, `docs/state-aliasing.md`) has optimizations
of its own that do the same as the tensor views, with separate code:

- Only the kernels in `_CAPACITY_VIEW_READERS` (`state_aliasing.py`: Shape,
  Transpose, Expand, MatMul, Reshape of axes of extent 1) may read a buffer
  that is declared with its capacity and read up to its length, and
  `fold_views` keeps every op whose source is a state or a graph output.
  So a Transpose of the cache copies the whole cache on every call.
- `Concat(past, new)` skips the valid prefix with `with_state_prefix`, the
  same `ConcatOp.in_place_parts` as `place_concat_parts`, but still copies
  the new rows, because their offset in the buffer is the runtime length.

## Steps

1. **Pad on the write side.** A `Pad` with constant pads (as
   `--explicit-padding` inserts them in front of Conv): the op that computes
   its input writes into the interior of the padded buffer, and the Pad
   kernel only writes the border. Folding a Pad on the read side instead
   would bring back the bounds checks that explicit padding removes. It uses
   the same mechanism as the Concat parts (`place_concat_parts`).
2. **Growing states read through views.** A kernel that reads its inputs
   through views indexes them with one subscript per axis and takes the
   extents from the view, so it can read a buffer declared with its
   capacity: state aliasing accepts every reader whose field is in
   `OpBase.view_input_fields` instead of `_CAPACITY_VIEW_READERS`, and
   `fold_views` folds an op whose source is a growing state (a view of the
   cache keeps its runtime length as the extent, `TensorView.dim_names`).
   Then a Transpose of the cache folds into the kernel that reads it; where
   a Reshape that merges axes reads it (the head repeat of grouped-query
   attention), that Reshape still copies.
   Check first that `fold_views` keeps nothing else it no longer needs to
   (a source that is a graph output only).
3. **New rows of a growing state in place.** The op that computes the new
   rows of `Concat(past, new)` writes them into the state at the runtime
   offset `n`: a `ViewAxis` start with a runtime term, which the deferred
   Slice with runtime starts needs as well. `place_concat_parts` then
   places the new part like any other, and the state prefix of a Concat is
   a part that is in place from the start, not a case of its own.

## Deferred

- **Concat as a graph output.** The producers of its parts could write into
  the caller's buffer. No model in `tests/onnx`, the ONNX backend tests
  (without `node/`) and the ORT artifacts (4706 models) has a graph output
  Concat with a computed part, except the KV caches of step 3.
- **Further kernels that write Concat parts** (LogSoftmax,
  LayerNormalization, InstanceNormalization, the quantized kernels): opt in
  with `OpBase.view_output_fields` when a model has such a part.
- **Slice with runtime starts.** A start known only at runtime needs a
  subscript with a runtime term (an extension of `ViewAxis`), and every kernel
  that reads such a view gets the start (with the clamping of `Slice`) as an
  extra parameter. No model outside the ONNX backend tests has such a Slice
  (Qwen2.5-0.5B, `tests/onnx` and the ORT artifacts have constant starts);
  take it up when a model needs it, or with step 3, which brings the
  runtime term.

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
  the unit tests of the function pass separate arrays. Both decide with
  `OpBase.in_place_input_fields` whether an op may write over its input,
  but with separate checks (`_writer_reads_in_place` in
  `state_aliasing.py`, `in_place.py`); one check could serve both.

## References

- Design: [`docs/tensor-views.md`](../tensor-views.md); discussion:
  emmtrix/emx-onnx-cgen#868.
- Superseded ONNX-level rewrite: emmtrix/emx-onnx-cgen#867 (closed).
