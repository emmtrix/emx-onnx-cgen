# Tensor views: the remaining steps

**Status**: in progress. A `TensorView` maps every source axis to one
subscript (permutation, offset and step, fixed subscript). Transpose, Slice
with constant starts, Split, Squeeze, Unsqueeze, Reshape of axes of extent 1,
Expand, Identity and Gather with a constant scalar index fold into the kernels
that read them, and every kernel reads its inputs through views unless it opts
out (`--tensor-views`, `view_folding.py`; design and exceptions in
[`docs/tensor-views.md`](../tensor-views.md)). Left: the steps below.

## Problem

A Reshape that merges or splits axes still copies (its mapping needs `/` and
`%`), and so does `Concat`, which copies its parts into one buffer. In
Qwen2.5-0.5B the attention transposes stay because they feed such a `Reshape`
or a state.

A view ends at an op that computes. The LM head of Qwen2.5-0.5B is
`MatMul(x, DequantizeLinear(Transpose(W_q)))` with the tied embedding `W_q`
(`[151936, 896]` uint8, scalar constant scale and zero point). The Transpose
folds into the DequantizeLinear kernel, which reads `W_q[i1][i0]` with a
stride of 896 bytes and writes the dequantized matrix as a float temporary
`[896][151936]` (545 MB) in every decode step; the MatMul then reads it. With
gcc 14 (`-O3 -march=native`) the chat runs at about 2.6 tokens/s: about 385 ms
per token, of which the DequantizeLinear kernel takes about 317 ms, the LM head
MatMul about 42 ms and the 24 layers together about 26 ms (measured by leaving
out the calls).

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
   - `TensorParam.ref_at` and `CEmitterCompat.matmul_index_exprs` wrap the
     element access in the value map. Scale and zero point are rendered as
     literals or passed as extra scalar parameters of the reader.
   - The reader recomputes the value map at every read. That is free for an
     elementwise reader and for a MatMul with few rows (decode), but a MatMul
     with many rows (prefill) dequantizes every element once per row: there
     the reader declines the view (a row limit in `view_input_fields`) and
     the temporary stays.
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

2. **Views on the write side (`--tensor-views multi-write`).** If the
   ops that compute the parts of a `Concat` write into views of its output
   (offsets along the concat axis), the copy disappears. The same holds for a
   `Pad` with constant pads (as `--explicit-padding` inserts them in front of
   Conv): the op that computes its input writes into the interior of the
   padded buffer, and the Pad kernel only writes the border. Folding a Pad on
   the read side instead would bring back the bounds checks that explicit
   padding removes. This needs buffer planning to place the parts in the
   output's buffer and is a design of its own; the growing state of
   `docs/state-aliasing.md` is a special case of it. So far `multi-write`
   only lets an elementwise op write its output in place of an input
   (`docs/tensor-views.md`); writes into views of an output extend it.
   A tool that reorders or parallelizes the kernels (TESSY, source-level
   optimizers) then has to prove that their writes are disjoint.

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
