# Tensor views: the remaining steps

**Status**: `planned`. The earlier steps are implemented
([`docs/tensor-views.md`](../tensor-views.md)); left are the step, the
deferred items and the open questions below.

## Problem

A Reshape that merges or splits axes still copies (its mapping needs `/` and
`%`). In Qwen2.5-0.5B the attention transposes stay
because they feed such a `Reshape` or a state.

A view ends at an op that computes. The LM head of Qwen2.5-0.5B is
`MatMul(x, DequantizeLinear(Transpose(W_q)))` with the tied embedding `W_q`
(`[151936, 896]` uint8, scalar constant scale and zero point). The Transpose
folds into the DequantizeLinear kernel, which reads `W_q[i1][i0]` with a
stride of 896 bytes and writes the dequantized matrix as a float temporary
`[896][151936]` (545 MB) in every decode step; the MatMul then reads it. With
gcc 14 (`-O3 -march=native`) the chat runs at about 2.6 tokens/s: about 385 ms
per token, of which the DequantizeLinear kernel takes about 317 ms, the LM head
MatMul about 42 ms and the 24 layers together about 26 ms (measured after
emmtrix/emx-onnx-cgen#935 by leaving out the calls).

## Steps

1. **Fold DequantizeLinear into its readers (a value map on views).** A
   `TensorView` gets an optional value map besides the subscripts: how the
   element the op sees is computed from the source element. DequantizeLinear
   with a constant scalar scale and zero point states such a view of its
   output (`OpBase.output_views`): `((float)src[...] - zp) * scale`. Views
   compose as before, so `DequantizeLinear(Transpose(W_q))` becomes one view
   on `W_q`, and the LM head kernel reads the weight itself:

   ```c
   void node_lm_head_matmul(const float input0[1][1][896],
                            const uint8_t input1[restrict 151936][896], ...) {
       for (idx_t i2 = 0; i2 < 151936; ++i2) {
           float acc = 0.0f;
           for (idx_t k = 0; k < 896; ++k)
               acc += input0[0][0][k] * (((float)input1[i2][k] - zp) * scale);
           output[0][0][i2] = acc;
       }
   }
   ```

   The float temporary and the DequantizeLinear kernel disappear, the inner
   loop reads `W_q` contiguously, and every element and the order of the sum
   are the same as today, so the output does not change. Without the
   DequantizeLinear call the chat ran at about 14.8 tokens/s, an upper bound
   for this step (the MatMul then converts the uint8 values itself).

   What changes:
   - `TensorView` carries the value map and the dtype of the source, so that
     the parameter is declared with the source's type (`uint8_t`), and
     `TensorView.then` composes value maps.
   - `TensorParam.ref_at` and the MatMul index helpers
     (`CEmitterCompat.matmul_index_exprs`, `_fused_matmul_index_exprs`) wrap
     the element access in the value map. Scale and zero point are constant
     scalars and are rendered as literals, so the reader gets no extra
     parameter that the binding would have to describe
     (`ParamBinding.folded` follows one input chain per parameter).
   - A kernel opts in to views with a value map separately from
     `view_input_fields` (a hook that gets the view), because a reader that
     renders subscripts on its own or declares the parameter with the type of
     the ONNX input would silently compute with the raw codes. `fold_views`
     folds a DequantizeLinear only if every reader opts in.
   - The reader recomputes the value map at every read. That is free for an
     elementwise reader and for a MatMul with few rows (decode), but a MatMul
     with many rows (prefill) dequantizes every element once per row: there
     the opt-in hook declines the view and the temporary stays. A Transpose
     view stays accepted at any row count.
   - `fold_views` and the unit specification (`NodeInfo.folded_inputs`)
     already record the folded ONNX nodes; the spec states the input as
     `DequantizeLinear` of the parameter.
   - Per-axis scales (a scale vector indexed by the subscript of the quantized
     axis) and Cast fit the same value map; they can follow when a model
     needs them.

   Alternatives considered:
   - Moving only the Transpose view through DequantizeLinear (transpose
     sinking, see the open questions): the kernel then writes `[151936][896]`
     contiguously and the MatMul reads a transposed view of it. The strided
     read goes away, the 545 MB temporary written and read per step stays.
   - Rewriting to `scale * (x · W_q - zp * sum(x))`: one multiply less per
     element, but the rounding changes, so the output is no longer the same
     as the reference's.
   - Constant folding the dequantized weight: 545 MB of float weights in
     place of 136 MB.

## Deferred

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
