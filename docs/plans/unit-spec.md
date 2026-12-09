# Unit specification: remaining steps

**Status**: in progress. Implemented (see `docs/unit-spec.md`): stage 1,
node origins, binding manifest, `--spec-out` with specified, initializer,
sound (interval propagation) and derived ranges, requirement templates for
the first ops, emx's guarantees per function, and the scalar helpers.

## Problem

Interval propagation loses the dependencies between the elements of a
tensor, so its ranges widen with every layer that mixes them: on small ReLU
networks they were 2 to 90 times as wide as the values reachable from the
input box. Ops without a rule stop the propagation. There are no classes at
the boundaries where an op changes its behavior, no header for the caller,
and most ops still have only the generic requirement.

## Options

**Tighter bounds than interval propagation**

- Zonotopes (affine arithmetic, DeepZ): exact for linear ops, a relaxation
  per nonlinear op. Chosen.
- Linear bound propagation (DeepPoly, CROWN, α-CROWN with optimized
  relaxations): somewhat tighter, more complex (a backward pass per layer).
- Exact bounds by MILP: only for small ReLU networks.

A comparison on five small models (auto_LiRPA 0.8; the reachable values
from sampling, gradient search and, for the first two layers of one MLP,
MILP): at the last layer, interval propagation was 1.3 to 93 times as wide
as the reachable values. In a 3-layer ReLU MLP with input box `[-1..1]` it
was 93, CROWN 26, a numpy zonotope prototype 25 and α-CROWN 17. MILP took
minutes per neuron from the second layer on.

## Decision

### Zonotope bounds

An affine form per element, `c + G·ε` with one `ε ∈ [-1..1]` per element of
the graph inputs. Linear ops are exact (MatMul, Gemm, Conv, Add, Sub,
BatchNormalization, the data movement ops); Relu gets the minimal-area
relaxation with a new `ε` per unstable element; the monotone unary ops a
tangent/secant relaxation. The result is intersected with the interval
bound, and ops without a zonotope rule fall back to it (a box with new
`ε`). Inputs with many elements (images) need order reduction: the
smallest generators are merged into a box. The `Range analysis` column of
`SUPPORT_OPS.md` lists `zonotope` for the ops with a rule.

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

1. Zonotope bounds, checked against auto_LiRPA with
   `tools/compare_range_bounds.py`.
2. Interval rules for more ops: Pow with a constant exponent, Sin/Cos,
   LayerNormalization, the quantization ops, Attention.
3. Equivalence classes.
4. Header file.
5. More requirement templates, added by need (Conv, pooling, reductions,
   Reshape/Transpose/Concat, quantization ops), and their coverage in
   `SUPPORT_OPS.md` from the template registry, and derivation rules for
   the helper arguments of more ops (pooling, reductions, Clip) once their
   kernels are checked.
6. Smaller gaps: `--spec-out` with `--emit-data-file`; the hashes of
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
