# Tensor views: the remaining steps

**Status**: `idea`. The steps are implemented
([`docs/tensor-views.md`](../tensor-views.md)); left are the deferred items
and the open questions below.

## Problem

A Reshape that merges or splits axes still copies (its mapping needs `/` and
`%`). In Qwen2.5-0.5B the attention transposes stay
because they feed such a `Reshape` or a state.

## Deferred

- **Further readers of a dequantizing view.** Only MatMul reads a view
  that computes its elements (`OpBase.reads_value_view`), the LM head of
  Qwen2.5-0.5B in decode. Elementwise kernels, Gemm and the other MatMul
  kernels can opt in when a model reads a constant DequantizeLinear output
  with them. The decode speed of Qwen2.5-0.5B (about 2.6 tokens/s before,
  at most about 14.8 without the DequantizeLinear call) is not measured
  again yet.
- **Per-axis scales and Cast as value maps.** A scale vector indexed by the
  subscript of the quantized axis, and a Cast, fit the same value map; they
  can follow when a model needs them.
- **Concat as a graph output.** The producers of its parts could write into
  the caller's buffer. No model in `tests/onnx`, the ONNX backend tests
  (without `node/`) and the ORT artifacts (4706 models) has a graph output
  Concat with a computed part, except KV caches, whose new rows are written
  into the state.
- **Further kernels that write Concat parts** (LogSoftmax,
  LayerNormalization, InstanceNormalization, the quantized kernels): opt in
  with `OpBase.view_output_fields` when a model has such a part.
- **Slice with runtime starts.** A start known only at runtime is a
  `ViewAxis` start with a runtime term (`DimOf`, the length of a growing
  state today); every kernel that reads such a view gets the start (with the
  clamping of `Slice`) as an extra parameter. No model outside the ONNX
  backend tests has such a Slice (Qwen2.5-0.5B, `tests/onnx` and the ORT
  artifacts have constant starts); take it up when a model needs it.
- **New rows of a runtime extent.** The `s` rows of a prefill that a Concat
  appends are copied: the parts behind them would start at a second runtime
  term, and the view of the part would need a runtime extent.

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
