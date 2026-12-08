# Unit specification: remaining steps

**Status**: in progress. Implemented (see `docs/unit-spec.md`): stage 1,
node origins, binding manifest, `--spec-out` with specified/initializer
ranges, requirement templates for the first ops, emx's guarantees per
function, and the scalar helpers.

## Problem

Intermediate tensors and the arguments of the scalar helpers have no value
range, so a test tool has no test data for most node functions. There are
no classes at the boundaries where an op changes its behavior, no header for
the caller, and most ops still have only the generic requirement.

## Options

**Range of intermediate tensors**

- Interval arithmetic from the specified input range: sound, but far too
  wide for test data (60x the observed range in a 3-layer MLP).
- Type limits: meaningless as test data.
- Observed on calibration inputs, widened by a margin. Chosen, with the
  interval bound as extra information (`range_sound`) where it can be
  computed.

## Decision

### Calibrated and derived ranges

- `calibrated`: min/max of the tensor over the calibration inputs, widened
  by 5 % of the span and rounded outward, one decimal for activations (more
  if the span has fewer than 10 steps). Relu outputs keep the exact lower
  bound 0.
- `derived`: from the callers' ranges and the op, e.g. the `exp` argument of
  Softmax is `x - max(x)`, so `[-(hi - lo)..0]`; helpers get the union over
  all callers.
- `range_sound` (interval arithmetic from the specified inputs) is added
  where every op on the path supports it; it is never used as `Range`.

**Calibration data:** `--calibration-data <dir>`. The directory holds
`test_data_set_*` subdirectories, each with `input_*.pb` files like a
`--test-data-dir` directory; a directory with `input_*.pb` files directly is
one set. The loader of `--test-data-dir` is reused per set. The ONNX model
is run with every intermediate tensor as an output, through the same
runtime selection as `verify --per-node-accuracy`. Calibration data only
changes the spec, never the C code (Key Invariants in `AGENTS.md`).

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

1. Calibration (`--calibration-data`), derived ranges (also for the
   arguments of the scalar helpers) and `range_sound`.
2. Equivalence classes.
3. Header file.
4. More requirement templates, added by need (Conv, pooling, reductions,
   Reshape/Transpose/Concat, quantization ops), and their coverage in
   `SUPPORT_OPS.md` from the template registry.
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
