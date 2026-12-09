# Unit specification: remaining steps

**Status**: in progress. Implemented (see `docs/unit-spec.md`): stage 1,
node origins, binding manifest, `--spec-out` with specified, initializer,
sound (interval and zonotope propagation) and derived ranges, requirement
templates for the first ops, emx's guarantees per function, and the scalar
helpers.

## Problem

Zonotopes narrowed the interval bounds (at the last layer of a 4-layer
ReLU MLP from 166 to 46 times the sampled width, α-CROWN: 31), but ops
without a rule stop the propagation. There are no classes at
the boundaries where an op changes its behavior, no header for the caller,
and most ops still have only the generic requirement.

## Decision

### Equivalence classes

A registry of class rules, keyed by the op that **reads** the tensor and
the input: Relu `input0` splits at 0 (`[lo..-step]`, `[0..hi]`), the `exp`
helper at the flush-to-zero and subnormal limits of float32, Clip at its
min/max. Classes outside the range are dropped; if one class remains, the
constraint has no `Classes:`. Adjacent classes are one step apart, so test
values land on both sides of every boundary. (Graph inputs already take
`com.emmtrix.spec.classes`.)

### Header file

`--header-out <file.h>` writes the prototypes of the model function,
`_load` and `_unload` from the binding, macros for the graph I/O sizes and
the class labels (`--class-macro-prefix`), and an API comment for the
caller with the need IDs (not the constraint strings, which live only in
the spec). It compiles as C99 and C++ (`restrict` and `_Bool` mapped under
`__cplusplus`). With `--header-out` the C file includes the header, so a
mismatch between prototype and definition is a compile error.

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

1. Interval rules for more ops: Pow with a constant exponent, Sin/Cos,
   LayerNormalization, the quantization ops, Attention; zonotope rules for
   Softmax and for the products of two zonotopes in MatMul.
2. Equivalence classes.
3. Header file.
4. More requirement templates, added by need (Conv, pooling, reductions,
   Reshape/Transpose/Concat, quantization ops), and their coverage in
   `SUPPORT_OPS.md` from the template registry, and derivation rules for
   the helper arguments of more ops (pooling, reductions, Clip) once their
   kernels are checked.
5. Smaller gaps: `--spec-out` with `--emit-data-file`; the hashes of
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
