# Unit specification (`--spec-out`)

Requirements-based unit testing (e.g. for ISO 26262 projects) tests every
function of a translation unit against a requirement and a value domain per
input parameter. For generated code nobody writes these by hand: a model has
thousands of node functions, and they change with every export.

`compile --spec-out <base>` (and `verify --spec-out <base>`) therefore writes
a unit specification next to the C file:

- one requirement (`req`) per generated function: what it computes, with the
  ONNX node, op and attributes as fields, so that a test tool can compute
  expected outputs with its own model of the op instead of trusting the C
  code;
- one interface constraint (`spec`) per input parameter: value range,
  classes and units in the notation test tools read
  (`Range: [lo..hi]; Classes: [a..b], [c..d] Units: …`);
- as `<base>.json` (the `needs.json` of the Sphinx-Needs `needs` builder,
  with `needs_schema`, which tools import without a Sphinx build) and
  `<base>.rst` (Sphinx-Needs directives for a documentation project). Both
  hold the same needs.

The C code is the same with and without `--spec-out`. Not supported yet:
`--emit-data-file`, scalar helpers (`ref_scalar_*`), requirement templates
per op, calibrated and derived ranges, equivalence classes beyond the
specified ones (see `docs/plans/unit-spec.md`). `verify --spec-out` rejects
`--per-node-accuracy` and `--verification segmented|local`, which compile the
model with its intermediate tensors as extra outputs.

## Independence from the code

The spec is only worth something if it is independent of the code. If emx
derived the semantics from its own lowering (e.g. the attribute values the
kernel was generated with) and the lowering read an attribute wrong, spec
and code would agree and every test would pass. Hence two stages:

```text
ONNX model ──> stage 1: ONNX spec (per node, per tensor) ──┐
     │                                                     ├─> SpecBuilder ─> <base>.json, <base>.rst
     └──> import ─> lowering ─> emitter ─> C code          │
                                   └─> stage 2: binding ───┘
```

- **Stage 1** (`unit_spec/onnx_spec.py`) is built from the `ModelProto`
  alone (after `--input-dim`): every node of the graph, its subgraphs and the
  bodies of model-local functions per call site, with op type, domain,
  opset and the attributes completed with the defaults of the onnx schema;
  types and shapes from ONNX shape inference; the values of initializers and
  of tensors computed from constants only (evaluated with
  `onnx.reference`); the spec metadata.
- **Stage 2** (`binding_manifest.py`, filled by `codegen/binding.py`) only
  states which C function and parameter carries which ONNX node and tensor:
  "parameter `input_b` of `node0_fc1_gemm` carries input 1 of node
  `/fc1/Gemm`". The parameters are read back from the emitted signatures.
  If the binding were wrong, the test tool would compute the ONNX result
  for that binding, the kernel something else, and the test would fail: a
  wrong binding cannot make a wrong kernel pass.

The package `emx_onnx_cgen.unit_spec` does not import `lowering`, `ir` or
`codegen` (`tests/test_unit_spec.py` checks that).

**Consistency check.** The builder checks that every bound node exists in
stage 1, that the op types match, that every bound input or output exists,
and that a node function writes an output of its node. A mismatch is a bug
in emx and raises `UnitSpecError` instead of writing a wrong spec.

## Origin of lowered nodes

The lowered model is not 1:1 the ONNX graph: the import inlines If
branches, unrolls Scan, and creates nodes (e.g. the `Where` that
selects an If result, the `Pad` of `--explicit-padding`); dead-code
elimination removes others. `prepare_onnx_model` therefore stamps every node
with its path (`node_paths.py`, metadata key `emx_onnx_cgen.node_path`)
before it rewrites the model, the import passes the path on as
`Node.origin`, and the compiler as `NodeInfo.origin`. Paths:

- `<node>` for a node of the main graph, `<node>/<attribute>/<node>` for a
  node of a subgraph (`choose/then_branch/double`), `<call>/<node>` for a
  node of a model-local function at one call site;
- `<node>` is the node name if it is set and unique among its siblings,
  else `<name or op type>#<index>`.

Nodes the import or lowering creates have no path. So has a node whose
semantics a rewrite changes in place (a Conv whose padding moved into a
Pad). Their requirement comes from the lowering, with
`semantics_source: lowering`, so it is visible that it is not independent.
The stamps are removed after the import, so the header checksum (the hash of
the prepared model when no checksum is given) is unchanged.

## Input: spec metadata in the ONNX model

The model owner adds what the compiler cannot know as `metadata_props` with
the prefix `com.emmtrix.spec.`. An unknown key under the prefix is an error,
so that a typo does not silently drop a range.

- Model (`ModelProto.metadata_props`): `id_prefix`, `title`, `class_labels`,
  `reference_tolerance_abs` (adds the requirement `REQ-<P>-API-002` on
  numerical equivalence), `satisfies` (comma-separated IDs of system
  requirements, the link field of `REQ-<P>-API-001`).
- Graph input/output (`ValueInfoProto.metadata_props`, IR >= 10): `range`
  (`[lo..hi]`), `classes` (`[a..b], [c..d]`: ordered, disjoint, inside the
  range), `class_names`, `units`, `precondition`, `range_rationale`,
  `layout`, and on outputs `invariant` (the `postcondition` of the model
  function). The value's `doc_string` is its description.

Values in the constraint notation are passed through unchanged after the
syntax check; a malformed value raises an error naming the key and the
tensor. Below IR 10 graph inputs cannot carry metadata: the spec then has no
specified ranges, and `--spec-out` warns.

## Output: needs

**IDs:** `REQ-<P>-<SUBJECT>-<NNN>` and `IF-<P>-<SUBJECT>-<PARAM>`. `<P>` is
`--spec-id-prefix`, else `com.emmtrix.spec.id_prefix`, else the model name,
in upper case. Subjects: `API` (model function), `LOAD`, `UNLOAD`,
`NODE<i>` (the index in the node function's name). The index changes when
the graph changes; the ONNX node path stays in `onnx_node`, so two specs
can be compared by node.

**Fields** (declared in `needs_schema`, unset fields are `null` in the
JSON): `function`, `element` (the parameter of a `spec`), `constraint`,
`onnx_node`, `onnx_op`, `onnx_attributes` (JSON object), `onnx_inputs` and
`onnx_outputs` (the C parameters in ONNX order, `-` for an input that is
no parameter because the code uses its constant value), `onnx_tensor`,
`semantics_source` (`onnx`; `lowering` for a node without ONNX origin;
`emx` for `_load`/`_unload`, which ONNX does not define), `source_model`
(`<file> sha256:<hash>` of the ONNX file), `range_source`, `range_sound`
(reserved), `class_names`, `postcondition`, the link fields `links` (a
`spec` to the `req` of its function) and `satisfies`, and the tags
`generated, emx-onnx-cgen` (plus `generic-template` on node requirements).
Free text from the model is escaped for RST.

**Requirements.** Every node function gets a generic requirement: it shall
compute the ONNX operator `<Op>-<opset>` as the named node does, with its
attributes, inputs and outputs as fields. `_load` and `_unload` state what
the generated functions do (weight file, heap buffers).

**Outputs get no constraint**, only a `postcondition` on the function's
`req`: a constraint describes test data, and on an output it would make the
tool feed it values. Parameters without an ONNX tensor (flags, counts) get a
`spec` without constraint; dim parameters get `Range: [lo..hi]` from the
bounds of `--input-dim NAME<=N` (lower bound 1 by default).

**Shared node functions** (`--share-node-functions identical`): one `req`
and one set of `spec`s per C function, not per node, because the test tool
tests functions. The subject is the node the function is named after; the
`req` lists the other nodes, with their attributes where these differ. An
input's range is the union of the ranges of all calls, its `range_source`
the weakest of theirs (`specified` > `initializer` > `calibrated` >
`derived`); if one call has no range, the parameter gets no constraint.

The files are deterministic: no timestamps, needs sorted by ID in the JSON,
stable number formatting. `creator.version` is the emx-onnx-cgen version.

## Value ranges

- `specified`: `com.emmtrix.spec.range` of a graph input, unchanged, with
  its `classes`.
- `initializer`: exact min/max of an initializer or a tensor computed from
  constants, rounded outward: two decimals, more if the span would have
  fewer than 10 steps (a test tool steps by the last printed digit), from
  the shortest float32 spelling of the values. Integer tensors get integer
  bounds; a tensor with one value (a scale, a zero point) gets that value
  exactly. Units: `weight`.
- Intermediate tensors get no constraint yet; the `spec` says so instead of
  falling back to type limits. Units: `logit` for an input of Softmax or
  LogSoftmax, `activation` otherwise.

Ranges belong to ONNX tensors (stage 1) and reach a parameter through the
binding.
