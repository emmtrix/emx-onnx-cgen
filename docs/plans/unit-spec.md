# Unit specification for the generated functions

**Status**: planned; nothing is implemented yet.

## Problem

Requirements-based unit testing (e.g. TESSY for ISO 26262 projects) tests
every function of a translation unit against a requirement and a value
domain per input parameter. For generated code nobody writes these by hand:
the model has thousands of node functions, and they change with every
export.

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

The spec is only worth something if it is **independent of the code**. If
emx derived the semantics from its own lowering (e.g. the attribute values
the kernel was generated with) and the lowering read an attribute wrong,
spec and code would agree and every test would pass.

## Options

**Where the spec comes from**

- A separate tool that parses the generated C code and the ONNX model and
  rebuilds the binding of tensors to parameters. Independent of the
  lowering, but it has to re-derive what the emitter decided (function
  names, shared functions, parameters replaced by constants, dim
  parameters) and breaks whenever that changes.
- The emitter writes the whole spec from the lowered model. It knows the
  binding for sure, but the semantics would come from the same lowering as
  the code.
- Two stages: the semantics from the ONNX model, before and independent of
  the lowering; only the binding to C functions and parameters from the
  emitter. Chosen.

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

New package `emx_onnx_cgen.unit_spec`, enabled with `--spec-out <base>`.

```text
ONNX model ──> stage 1: ONNX spec (per node, per tensor) ──┐
     │                                                     ├─> SpecBuilder ─> <base>.json, <base>.rst
     └──> import ─> lowering ─> emitter ─> C code          │
                                   └─> stage 2: binding ───┘
```

The package depends on the `ModelProto`, the onnx package and the binding
data only. It does not import `lowering`, `ir` or `codegen`; a test checks
that.

### Stage 1: ONNX spec, from the model

Built from the `ModelProto` alone, for every node of the graph, including
the nodes of subgraphs (If, Loop, Scan) and of model-local functions,
addressed by a path through the node that holds them
(`/<If node>/then_branch/<node>`, `/<call node>/<body node>`, so that every
call site of a function is its own node):

- op type, domain and opset version;
- attributes from the `NodeProto`, completed with the defaults of the onnx
  schema (`onnx.defs.get_schema`); values that ONNX defines but the schema
  has no default for (`pads`, `strides`, `dilations`, `kernel_shape` from
  the weight) are completed from the operator definition by the template of
  the op, not taken from the lowering;
- input and output tensor names, shapes and types from ONNX shape inference
  (with the `--input-dim` values applied to the graph inputs first, as they
  are a property of the model the user compiles). Where it has no shape
  (many contrib ops, some dynamic models), the template uses the dims of the
  bound C parameters; a wrong dim still fails the test, because the test
  tool derives the output shape from the input dims with ONNX semantics;
- the value of constant tensors that are no initializer (outputs of nodes
  whose inputs are all constant, e.g. a Transpose or DequantizeLinear of a
  weight), evaluated with `onnx.reference.ReferenceEvaluator`, not taken
  from emx's constant folding;
- per tensor: spec metadata, value range and equivalence classes (below).

The requirement templates and class rules work on this data only.

### Stage 2: binding, from the emitter

The emitter returns, next to the C text, a manifest of every function it
emitted:

- kind: model function, node function, `_load`, `_unload`, scalar helper
  (`ref_scalar_*`);
- C name and parameters in signature order, each with direction, C type,
  dims, and what it carries: an ONNX tensor (node path and input/output
  index), a dim parameter, or nothing for an ONNX input that was replaced
  by a constant (`-` in `onnx_inputs`, e.g. the shape input of Reshape);
- for node functions: the ONNX node it implements (its origin, see below)
  and all nodes that share the function (`--share-node-functions
  identical`);
- emx's own guarantees for the function: accumulation type and order
  (`--fp32-accumulation-strategy`), whether it may allocate (the model
  function when it holds heap temporaries, a kernel whose template calls
  `malloc` such as ImageDecoder; kernels declare this, like
  `in_place_input_fields`), outputs written once.

The binding claims only "parameter `input_b` carries input 1 of node
`/fc1/Gemm`". If that is wrong, the test tool computes the ONNX result for
that binding, the kernel computes something else, and the test fails. A
wrong binding cannot make a wrong kernel pass.

**Origin of lowered nodes.** The lowered model is not 1:1 the ONNX graph:
constant folding and dead-code elimination remove nodes (the index in
`node<i>_…` counts lowered nodes), and subgraphs and functions are inlined.
The import therefore records the path of the ONNX node each lowered node
comes from, and the lowering passes it on. A removed node has no function
and gets no need. A function whose node has no ONNX origin (one the
lowering created) gets its requirement from the lowering instead and
`semantics_source: lowering`, so it is visible that this one is not
independent.

**Scalar helpers** (`ref_scalar_*`) have no ONNX node. Their requirement
comes from a template per scalar function that states its mathematical
definition (e.g. `expf` of C99 with float32 rounding), with
`semantics_source: helper`; their input ranges are `derived` from the
callers through the binding.

**Consistency check.** The `SpecBuilder` checks that every bound node
exists in stage 1, that the op types match, and that the parameters cover
the node's inputs and outputs. A mismatch is a bug in emx and raises an
error naming the function and the node, instead of writing a wrong spec.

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

### Output: needs

`compile` and `verify` accept `--spec-out`. The ID prefix is, in this
order: `--spec-id-prefix`, `com.emmtrix.spec.id_prefix`, the model name in
upper case. The files are deterministic: no timestamps, needs sorted by ID,
stable float formatting. `creator.version` is the emx-onnx-cgen version;
golden tests normalize it.

**IDs:** `REQ-<P>-<SUBJECT>-<NNN>` and `IF-<P>-<SUBJECT>-<PARAM>` with the
subject `API` (model function), `LOAD`, `UNLOAD`, `NODE<i>` (the index in
the function name) and `REF_<…>` (scalar helpers). The index changes when
the graph changes; the ONNX node path stays in `onnx_node`, so two specs
can be compared by node.

**Shared node functions:** one `req` and one set of `spec`s per C function,
not per node, because the test tool tests functions. The subject is the
node the function is named after. The `req` lists every node that calls the
function, and an input's range is the union of the ranges of all callers.
Its `range_source` is the weakest of theirs (`specified` > `initializer` >
`calibrated` > `derived`), and if one caller has no range, the parameter
gets no `constraint`. Callers can differ in attributes that do not change
the code; `onnx_attributes` then holds the named node's values and the
`req` lists the others.

**Fields** (declared in `needs_schema`): `function`, `element`,
`constraint`, `onnx_node`, `onnx_op`, `onnx_attributes` (JSON object),
`onnx_inputs`, `onnx_outputs`, `onnx_tensor`, `semantics_source` (`onnx`,
`helper` or `lowering`), `source_model` (`<file> sha256:<hash>`: the SHA-256 of the
`.onnx` file bytes, as in the C header comment; external data files are
hashed too and listed after it), `range_source`, `range_sound`,
`class_names`, `postcondition`, the link field `satisfies`, and
`tags: generated, emx-onnx-cgen`. Free text from the model is escaped for
RST.

**Outputs get no `constraint`**, only a `postcondition` on the function's
`req`: a constraint describes test data, and on an output it would make
the tool feed it values.

### Requirement templates per op

A registry `register_requirement_template(op_type)`, like the lowering
registry. A template gets the stage 1 data of the node (shapes, types,
attributes, input ranges) and the C parameter names from the binding, and
returns title, text and postcondition. Rules:

- The text states the ONNX semantics for the concrete shapes and
  attributes, "for every element" rather than an index pattern that only
  fits one rank. It does not describe what the kernel does.
- emx's own guarantees from the binding follow in a separate paragraph
  ("Generated code: …"), so a reviewer sees which statements come from
  ONNX and which from emx.
- Accidental behavior does not go in: where the generated code differs
  from ONNX on special values, the requirement states a precondition
  instead.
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
- `initializer`: exact min/max of the weight or of a constant tensor
  (stage 1), rounded outward.
- `derived`: from the callers' ranges and the op, e.g. the `exp` argument of
  Softmax is `x - max(x)`, so `[-(hi - lo)..0]`; helpers get the union over
  all callers.

Rounding: all numbers of one constraint get the same number of decimals,
because a test tool steps by the last printed digit: one for activations,
two for weights. Only a span that would have fewer than 10 steps gets more
decimals, until it has 10 (a bias in `[0.001..0.004]` becomes
`[0.0010..0.0040]`, while `[0.00..0.40]` keeps two). Integer tensors use
integer bounds (`[-128..127]`); scales and zero points of quantized ops are
fixed values, not ranges.

`range_sound` (interval arithmetic from the specified inputs) is added
where every op on the path supports it; it is never used as `Range`.
Without calibration data, intermediate tensors get no `constraint` and the
need says so in its text, instead of falling back to type limits silently.

Ranges belong to ONNX tensors (stage 1) and reach a parameter through the
binding.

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
min/max. Graph inputs take `com.emmtrix.spec.classes`. Classes outside the
range are dropped; if one class remains, the constraint has no `Classes:`.
Adjacent classes are one step apart, so test values land on both sides of
every boundary.

### Header file (later, separate PR)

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

- No change to the C code of any model; `--spec-out` is opt-in. The emitter
  gains the binding manifest, and the import and lowering carry the ONNX
  origin of each node; both are internal.
- The semantics in the spec are independent of the lowering, so a lowering
  bug shows up as a failing unit test instead of a matching spec. The
  price: the templates complete attribute values from the ONNX operator
  definition a second time, apart from the lowering.
- New package `emx_onnx_cgen.unit_spec` with its own tests: golden `.json`
  and `.rst` for small hand-built models (an MLP with Gemm, Relu and
  Softmax, a model with shared node functions, one with a dim parameter,
  one with an If subgraph), checks that every `function` and `element`
  exists in the generated C and is an input, that the JSON and the RST hold
  the same needs, and that the package does not import `lowering`, `ir` or
  `codegen`. No Sphinx in CI.
- A new op needs a requirement template to get more than the generic
  requirement; the operator checklist in `AGENTS.md` gets that step once the
  registry exists.

## Steps

Each step is one PR and usable on its own:

1. Stage 1 (metadata, attributes with defaults, shapes), node origin
   through import and lowering, the binding manifest, `--spec-out` with
   the API, LOAD, UNLOAD and generic node requirements, specified and
   initializer ranges.
2. Requirement templates for the first ops and the scalar helpers.
3. Calibration (`--calibration-data`), derived ranges and `range_sound`.
4. Equivalence classes.
5. Header file.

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
- Related: `docs/node-functions.md` (shared node functions),
  `docs/verification.md` (per-node accuracy).
