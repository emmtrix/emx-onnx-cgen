# Unit specification for the generated functions

Status: design note, nothing of it is implemented yet.

## Problem

Requirements-based unit testing (e.g. TESSY for ISO 26262 projects) tests
every function of a translation unit against a requirement and a value
domain per input parameter. For generated code nobody writes these by hand:
the model has thousands of node functions, and they change with every
export. Everything they need is known to the compiler when it emits the
code: which C function implements which node, which tensor is bound to
which parameter, the op type, the effective attributes, the dims, the
weights and the codegen decisions (accumulation order, temporary storage).

The goal is a machine-readable unit specification next to the C file:

- one requirement (`req`) per generated function: what it computes, with the
  op and its attributes as fields, so that a test tool can compute expected
  outputs with its own model of the op instead of trusting the C code;
- one interface constraint (`spec`) per input parameter: value range,
  equivalence classes and units, in the notation test tools read
  (`Range: [lo..hi]; Classes: [a..b], [c..d] Units: …`);
- in the Sphinx-Needs format, so the same file feeds a documentation
  project, traceability to system requirements and the test tool.

The model owner adds what the compiler cannot know (operating range of the
inputs, class labels, preconditions, tolerance, links to system
requirements) as ONNX metadata. Optionally, calibration inputs give the
ranges of the intermediate tensors.

## Options

**Where the spec comes from**

- A separate tool that parses the generated C code and the ONNX model and
  rebuilds the binding of tensors to parameters. Works without changing the
  compiler, but has to re-derive what the emitter already decided (function
  names, shared functions, parameters replaced by constants, dim
  parameters) and breaks whenever that changes.
- The compiler writes it while emitting. The emitter is the only place
  that knows the binding for sure. Chosen.

**Output format**

- Sphinx-Needs RST only: needs a Sphinx build to get the JSON that tools
  import, so Sphinx would become a dependency of every user.
- `needs.json` only: no readable document, no way to include it in a
  Sphinx project.
- Both, written directly: `needs.json` (the format of Sphinx-Needs' `needs`
  builder, including `needs_schema`) for tools, RST for the document. Both
  hold the same needs; a test checks that they agree. Chosen.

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

### Input: spec metadata in the ONNX model

Keys with the prefix `com.emmtrix.spec.`:

- model (`ModelProto.metadata_props`): `id_prefix`, `title`,
  `class_labels`, `reference_tolerance_abs`, `satisfies`;
- graph input/output (`ValueInfoProto.metadata_props`, IR >= 10):
  `range`, `classes`, `class_names`, `units`, `precondition`,
  `range_rationale`, `layout`, and on outputs `invariant`; the value's
  `doc_string` is its description.

Units of tensors without the key: `weight` for initializers, `logit` for an
input of Softmax or LogSoftmax, `activation` for other intermediate
tensors; a graph input without `units` gets none.

Values are already in the constraint notation and are passed through
unchanged after a syntax check (`[lo..hi]`, classes ordered, disjoint and
inside the range; a malformed value raises an error naming the key and the
tensor). Models below IR 10 cannot carry per-tensor metadata; for them
`--spec-out` uses the model-level keys only and warns that the input ranges
are missing, with a hint to raise the IR version.

The metadata never changes the C code. Only the file header comment, which
already lists `metadata_props`, shows the model-level keys.

### Function manifest from the emitter

The emitter returns, next to the C text, a manifest of every function it
emitted:

- kind: model function, node function, `_load`, `_unload`, scalar helper
  (`ref_scalar_*`);
- C name and parameters in signature order, each with direction, C type,
  dims, and the tensor bound to it (or `-` for an ONNX input that was
  replaced by a constant, e.g. the shape input of Reshape); dim parameters
  are listed as such;
- for node functions: node index, node name, op type, the effective
  attributes (schema defaults filled in, values the kernel was generated
  with), and all nodes that share the function
  (`--share-node-functions identical`);
- whether the function may allocate: the model function when it holds
  heap temporaries (`--large-temp-storage`), a kernel whose template calls
  `malloc` (e.g. ImageDecoder). Kernels declare this, like
  `in_place_input_fields`, so the spec never infers it from the model's
  memory report.

The manifest is data, not text: the spec module never parses C. This also
gives the header generation (below) and later tools one source.

### Output: `--spec-out <base>`

New package `emx_onnx_cgen.unit_spec`, independent of `codegen`:

1. `SpecMetadata`: reads and checks the keys above.
2. `RangeAnalysis`: ranges per tensor (next section).
3. `SpecBuilder`: manifest + metadata + ranges → list of needs, using the
   template and class registries.
4. `NeedsJsonWriter` and `RstWriter`: write `<base>.json` and `<base>.rst`.

`compile` and `verify` accept `--spec-out`. The ID prefix is, in this
order: `--spec-id-prefix`, `com.emmtrix.spec.id_prefix`, the model name in
upper case. The files are
deterministic: no timestamps, needs sorted by ID, stable float formatting.
`creator.version` is the emx-onnx-cgen version; golden tests normalize it.

**IDs:** `REQ-<P>-<SUBJECT>-<NNN>` and `IF-<P>-<SUBJECT>-<PARAM>` with the
subject `API` (model function), `LOAD`, `UNLOAD`, `NODE<i>` (node index,
the same as in the function name) and `REF_<…>` (scalar helpers). The node
index changes when the graph changes; the node name stays in `onnx_node`
for traceability, so two specs can be compared by node name.

**Shared node functions:** one `req` and one set of `spec`s per C function,
not per node, because the test tool tests functions. The subject is the
node the function is named after. The `req` lists every node that calls the
function, and an input's range is the union of the ranges of all callers.
Its `range_source` is the weakest of theirs (`specified` > `initializer` >
`calibrated` > `derived`), and if one caller has no range, the parameter
gets no `constraint`.
`onnx_attributes` is the same for all callers (functions are only shared
when their code is), apart from attributes that do not reach the code; the
`req` then states the named node's values.

**Fields** (declared in `needs_schema`): `function`, `element`,
`constraint`, `onnx_node`, `onnx_op`, `onnx_attributes` (JSON object),
`onnx_inputs`, `onnx_outputs`, `onnx_tensor`, `source_model`
(`<file> sha256:<hash>`: the SHA-256 of the `.onnx` file bytes, as in the
C header comment; external data files are hashed too and listed after it),
`range_source`,
`range_sound`, `class_names`, `postcondition`, the link field `satisfies`,
and `tags: generated, emx-onnx-cgen`. Free text from the model is escaped
for RST.

**Outputs get no `constraint`**, only a `postcondition` on the function's
`req`: a constraint describes test data, and on an output it would make
the tool feed it values.

### Requirement templates per op

A registry `register_requirement_template(op_type)`, like the lowering
registry. A template gets the node's manifest entry (shapes, attributes,
parameter names) and the input ranges and returns title, text and
postcondition. Rules:

- The text describes the semantics for the concrete shapes and attributes,
  "for every element" rather than an index pattern that only fits one rank.
- Codegen decisions that emx guarantees go in: accumulation type and order
  (`--fp32-accumulation-strategy`), no dynamic memory when the manifest
  says the function does not allocate, outputs written once (except the
  documented exceptions such as ScatterND).
- Accidental behavior does not: where the generated code differs from ONNX
  on special values, the requirement states a precondition instead.
- Ops without a template get a generic requirement (op type, attributes,
  inputs/outputs, "computes ONNX `<Op>`-<opset>") and the tag
  `generic-template`, so the spec covers every model and the gaps are
  visible.

First templates: Gemm, MatMul, Relu, Softmax and the elementwise ops; the
rest is added by need.

### Value ranges

`range_source` in order of precedence:

- `specified`: from `com.emmtrix.spec.range` of a graph input, unchanged.
- `calibrated`: min/max of the tensor over the calibration inputs, widened
  by 5 % of the span and rounded outward. Relu outputs keep the exact lower
  bound 0.
- `initializer`: exact min/max of the weight, rounded outward.
- `derived`: from the callers' ranges and the op, e.g. the `exp` argument of
  Softmax is `x - max(x)`, so `[-(hi - lo)..0]`; helpers get the union over
  all callers.

Rounding: all numbers of one constraint get the same number of decimals,
because a test tool steps by the last printed digit: one for activations,
two for weights. Only a span that would have fewer than 10 steps gets more
decimals, until it has 10 (a bias in `[0.001..0.004]` becomes
`[0.0010..0.0040]`, while `[0.00..0.40]` keeps two). Integer tensors use integer bounds (`[-128..127]`); scales
and zero points of quantized ops are fixed values, not ranges.

`range_sound` (interval arithmetic from the specified inputs) is added
where every op on the path supports it; it is never used as `Range`.
Without calibration data, intermediate tensors get no `constraint` and the
need says so in its text, instead of falling back to type limits silently.

**Calibration data:** `--calibration-data <dir>`. The directory holds
`test_data_set_*` subdirectories, each with `input_*.pb` files like a
`--test-data-dir` directory; a directory with `input_*.pb` files directly is
one set. The loader of `--test-data-dir` is reused per set. The model
is run with every intermediate tensor as an output, through the same
runtime selection as `verify --per-node-accuracy`. Calibration data only
changes the spec, never the C code (Key Invariants in `AGENTS.md`).

### Equivalence classes

A registry of class rules, keyed by the op that **reads** the tensor and
the input: Relu `input0` splits at 0 (`[lo..-step]`, `[0..hi]`), the `exp`
helper at the flush-to-zero and subnormal limits of float32, Clip at its
min/max. Graph inputs take `com.emmtrix.spec.classes`. Classes outside the
range are dropped; if one class remains, the constraint has no `Classes:`.
Adjacent classes are one step apart, so test values land on both sides of
every boundary.

### Header file (later, separate PR)

`--header-out <file.h>` writes the prototypes of the model function,
`_load` and `_unload` from the manifest, macros for the graph I/O sizes and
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

- No change to the C code of any model; `--spec-out` is opt-in. The emitter
  gains the function manifest, which is internal.
- New package `emx_onnx_cgen.unit_spec` with its own tests: golden `.json` and
  `.rst` for small hand-built models (an MLP with Gemm, Relu and Softmax,
  a model with shared node functions, one with a dim parameter), checks that
  every `function` and `element` exists in the generated C and is an input,
  and that the JSON and the RST hold the same needs. No Sphinx in CI.
- A new op needs a requirement template to get more than the generic
  requirement; the operator checklist in `AGENTS.md` gets that step once the
  registry exists.
- Planned PRs, each usable on its own:
  1. metadata import, function manifest, `--spec-out` with the API, LOAD,
     UNLOAD and generic node requirements, specified and initializer ranges;
  2. requirement templates for the first ops and the scalar helpers;
  3. calibration (`--calibration-data`), derived ranges and `range_sound`;
  4. equivalence classes;
  5. header file.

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
