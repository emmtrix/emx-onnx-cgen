# Unit specification: remaining steps

**Status**: in progress. Implemented (see `docs/unit-spec.md`): stage 1,
node origins, binding manifest, `--spec-out` with specified, initializer,
sound (interval and zonotope propagation) and derived ranges, equivalence
classes, the API header (`--header-out`), requirement templates for the
first ops, emx's guarantees per function, and the scalar helpers.

## Problem

Ops without a range rule stop the propagation, and most ops still have
only the generic requirement.

## Decision

### Not planned now

- Constraints as Doxygen `@param` comments in the C file: a second copy that
  has to stay in sync with the spec; only if users ask for it.
- Reference vectors (inputs with expected outputs, per model function and
  per node function, chosen to detect faults): needs its own design note
  once the spec exists.

## Consequences

- Golden `.json`/`.rst` in `tests/golden/unit_spec/` grow with every
  template and every range source.

## Steps

Each step is one PR and usable on its own; 7 remain. Ops that are not
listed (strings, sequences, random numbers, training, tokenizers and hashes,
ImageDecoder, MoE, DFT and STFT, Det and Inverse, the loss functions, and
QLinearConv and QLinearReduceMean of `com.microsoft`, which emx does not
lower yet) get a rule only when a model needs one, as a new step.

1. Range rules for the simple and the fused ops: Affine, Scale,
   ImageScaler, Crop, CenterCropPad, ReverseSequence, EyeLike, OneHot,
   IsInf, IsNaN, the bitwise ops and BitShift, Compress, TopK, Scatter,
   TensorScatter, SwiGLU, and of `com.microsoft` Trilu, ExpandDims,
   FusedConv, FusedMatMul, MatMulInteger16, MaxpoolWithMask, NhwcMaxPool,
   Attention, EmbedLayerNormalization, QEmbedLayerNormalization and
   GroupQueryAttention with a quantized KV cache.
2. Range rules for sampling: Resize with cubic interpolation, GridSample
   (both domains), RoiAlign, AffineGrid, CropAndResize, Col2Im, DeformConv.
3. Range rules for the subgraphs of If, Loop and Scan.
4. Zonotope rules for LayerNormalization and Attention, and for a MatMul
   behind Softmax, that the weights add up to 1 (the decomposed attention
   stays at the interval bound of `weights @ V`).
5. Requirement templates for Conv, pooling and the reductions, with the
   derivation rules for the helper arguments of pooling and the reductions
   once their kernels are checked, and the coverage of the templates in
   `SUPPORT_OPS.md` from the template registry.
6. Requirement templates for Reshape, Transpose, Concat and the
   quantization ops, the class rules for the saturation of Sigmoid and Tanh
   and the domain limits of Log and Sqrt, and the helper arguments of Clip.
7. Smaller gaps: `--spec-out` and `--header-out` with `--emit-data-file`,
   and the hashes of external data files in `source_model`; graph inputs
   and outputs of the float8/float4 types in the header (the C file
   declares the types itself); the definitions of the scalar helpers of the
   other types (float16, integers, bool); values of constant tensors inside
   subgraphs (only the main graph is evaluated).

## Open questions

- Key prefix `com.emmtrix.spec.`: final?
- Should the spec list the measured per-node deviation from
  `verify --per-node-accuracy` as an extra field, next to the tolerance?
- Models with runtime dims: the range of a dim parameter is
  `[1..<bound>]` from `--input-dim NAME<=N`; without a bound it has no
  constraint. Good enough?
- Branches whose condition is fixed at generation time (e.g. padding checks
  in pooling kernels) leave uncovered code in unit tests. Should the
  emitter drop them? That changes the C code and is a separate topic.

## References

- Design discussion: emmtrix/emx-onnx-cgen#871.
- `docs/unit-spec.md` (implemented part), `docs/node-functions.md` (shared
  node functions), `docs/verification.md` (per-node accuracy).
