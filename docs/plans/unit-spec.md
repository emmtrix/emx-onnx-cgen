# Unit specification: remaining steps

**Status**: in progress. Step 1 (stage 1, node origins, binding manifest,
`--spec-out` with generic requirements and specified/initializer ranges) is
implemented; the design and usage are in `docs/unit-spec.md`.

## Problem

`--spec-out` writes one generic requirement per node function ("computes
ONNX `<Op>`-<opset>"), and constraints only for graph inputs with a
specified range and for constants. A test tool needs more: the formula of
each op for the concrete shapes and attributes, the ranges of the
intermediate tensors, the classes at the boundaries where an op changes its
behavior, the scalar helpers as their own units, and a header for the
caller.

## Options

**Where the per-op requirement templates and class rules live**

- `docs/operator-metadata.json`: already one entry per op, but it is
  documentation input for `SUPPORT_OPS.md`, not part of the wheel, and a
  text template cannot express the formulas (they depend on attributes such
  as `transB`, on the rank and on optional inputs).
- Code in the package: one template class per op type in a registry, like
  the lowering registry. Chosen. `operator-metadata.json` gets a flag per op
  that has a template, so `SUPPORT_OPS.md` can show the coverage.

**Range of intermediate tensors**

- Interval arithmetic from the specified input range: sound, but far too
  wide for test data (60x the observed range in a 3-layer MLP).
- Type limits: meaningless as test data.
- Observed on calibration inputs, widened by a margin. Chosen, with the
  interval bound as extra information (`range_sound`) where it can be
  computed.

## Decision

### Requirement templates per op

A registry `register_requirement_template(op_type)` in `unit_spec`. A
template gets the stage 1 data of the node (shapes, types, attributes,
input ranges) and the C parameter names from the binding, and returns title,
text and postcondition. Rules:

- The text states the ONNX semantics for the concrete shapes and
  attributes, "for every element" rather than an index pattern that only
  fits one rank. It does not describe what the kernel does.
- Values that ONNX defines but the schema has no default for (`pads`,
  `strides`, `dilations`, `kernel_shape` from the weight) are completed from
  the operator definition by the template, not taken from the lowering.
- Where stage 1 has no shape (many contrib ops, some dynamic models), the
  template uses the dims of the bound C parameters; a wrong dim still fails
  the test, because the test tool derives the output shape from the input
  dims with ONNX semantics.
- emx's own guarantees follow in a separate paragraph ("Generated code: …"),
  so a reviewer sees which statements come from ONNX and which from emx.
  The binding gets them per function: accumulation type and order
  (`--fp32-accumulation-strategy`), whether it may allocate (the model
  function when it holds heap temporaries, a kernel whose template calls
  `malloc` such as ImageDecoder; kernels declare this, like
  `in_place_input_fields`), outputs written once.
- Accidental behavior does not go in: where the generated code differs
  from ONNX on special values, the requirement states a precondition
  instead.
- Ops without a template keep the generic requirement and the tag
  `generic-template`.

First templates: Gemm, MatMul, Relu, Softmax and the elementwise ops; the
rest is added by need. The operator checklist in `AGENTS.md` gets the step
once the registry exists.

**Scalar helpers** (`ref_scalar_*`) have no ONNX node. The binding lists
them (kind `helper`, subject `REF_<…>`), and their requirement comes from a
template per scalar function that states its mathematical definition (e.g.
`expf` of C99 with float32 rounding), with `semantics_source: helper`; their
input ranges are `derived` from the callers through the binding.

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

- A new op needs a requirement template to get more than the generic
  requirement.
- Golden `.json`/`.rst` in `tests/golden/unit_spec/` grow with every
  template.

## Steps

Each step is one PR and usable on its own:

1. Requirement templates for the first ops, emx's guarantees in the
   binding, the scalar helpers.
2. Calibration (`--calibration-data`), derived ranges and `range_sound`.
3. Equivalence classes.
4. Header file.
5. Smaller gaps of step 1: `--spec-out` with `--emit-data-file`; the hashes
   of external data files in `source_model`; values of constant tensors
   inside subgraphs (only the main graph is evaluated).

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
