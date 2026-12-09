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

Each step is one PR and usable on its own:

1. Range rules for more ops, added by need: the contrib ops
   (GroupQueryAttention, SkipLayerNormalization, RotaryEmbedding, the Gelu
   variants, MatMulNBits, …; interval propagation skips every node outside
   the default domain so far, so it needs rules keyed by domain; onnx has
   no schema of them, so `coverage.py` needs another source for the version
   check, e.g. the contrib schemas of onnxruntime, and a declared number of
   inputs, since contrib ops gain inputs without a new version), the
   default-domain ops without a rule (Gelu, RMSNormalization,
   RotaryEmbedding, the comparisons, …), the QLinear contrib ops (QLinearAdd,
   QLinearMul, …), zonotope rules for
   LayerNormalization and Attention, and for a MatMul behind Softmax, that
   the weights add up to 1 (the decomposed attention stays at the interval
   bound of `weights @ V`).
2. More requirement templates, added by need (Conv, pooling, reductions,
   Reshape/Transpose/Concat, quantization ops), and their coverage in
   `SUPPORT_OPS.md` from the template registry, and derivation rules for
   the helper arguments of more ops (pooling, reductions, Clip) once their
   kernels are checked. Class rules for more ops along with them (e.g. the
   saturation of Sigmoid and Tanh, the domain limits of Log and Sqrt).
3. Smaller gaps: `--spec-out` and `--header-out` with `--emit-data-file`;
   graph inputs and outputs of the float8/float4 types in the header
   (the C file declares the types itself); the hashes of
   external data files in `source_model`; values of constant tensors inside
   subgraphs (only the main graph is evaluated); definitions of the scalar
   helpers of the other types (float16, integers, bool).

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
