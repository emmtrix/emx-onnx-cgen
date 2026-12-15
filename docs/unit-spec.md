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

The C code is the same with and without `--spec-out`, also with
`--emit-data-file` (the spec does not depend on which file defines the
constants). `verify --spec-out` rejects
`--per-node-accuracy` and `--verification segmented|local`, which compile the
model with its intermediate tensors as extra outputs.

For a test tool that derives the direction of a parameter from the code
(TESSY), compile with `--tensor-views single-write`: `multi-write` (the
default) lets an elementwise kernel write its output into the variable of
its input, so that one parameter is read and written (in/out), and the tool
then wants input values for the output. With the default storage of large
temporaries (`--large-temp-storage auto-pool`, a `static` pool for static
shapes) the generated code allocates nothing; `static-pool` makes that
explicit.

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
  `onnx.reference`), in the graph and its subgraphs (a subgraph sees the
  constants of the graphs around it; of two branches that use one name,
  the first keeps it); the spec metadata.
- **Stage 2** (`binding_manifest.py`, filled by `codegen/binding.py`) only
  states which C function and parameter carries which ONNX node and tensor:
  "parameter `input_b` of `node0_fc1_gemm` carries input 1 of node
  `/fc1/Gemm`". The parameters are read back from the emitted signatures.
  If the binding were wrong, the test tool would compute the ONNX result
  for that binding, the kernel something else, and the test would fail: a
  wrong binding cannot make a wrong kernel pass. The binding also lists the
  scalar helpers (`ref_scalar_*`), which helpers each function calls, and
  what emx guarantees about each function beyond ONNX (see "Requirements").

The package `emx_onnx_cgen.unit_spec` does not import `lowering`, `ir` or
`codegen` (`tests/test_unit_spec.py` checks that).

**What a rule covers.** For the same reason the rules of the spec (interval
and zonotope rules, requirement templates, class rules) live in
`unit_spec`, not with the kernels. So that a new attribute or input of an
op does not go unnoticed there, every rule declares what it was written
for (`unit_spec/coverage.py`):

- the attributes it handles, for any value (`attributes=` at its
  registration; `EVERY_ATTRIBUTE` for a rule that evaluates the node with
  `onnx.reference`). Any other attribute it covers only at its schema
  default;
- for an op of onnx, the schema version it follows (`REVIEWED_VERSIONS`,
  one per op for all its rules);
- for an op of ONNX Runtime that onnx has no schema of (the contrib ops of
  `com.microsoft`, `SimplifiedLayerNormalization`), its schema as the
  rules were written for it (`RUNTIME_SCHEMAS`): the attributes with their
  defaults and the number of inputs. These ops all have version 1 and gain
  inputs and attributes without a new one, so a node that sets an input
  beyond the reviewed ones is not covered either.

A node outside of this gets nothing from the rule: no bound (the spec names
the reason, e.g. "the interval rule does not cover Gemm fc: the rule does
not handle the attribute …" or "… the node is Relu-14, the rule follows
Relu-6"), the generic
requirement, no classes. `tests/test_unit_spec_coverage.py` fails when the
installed onnx defines a newer version of an op with a rule and lists its
new attributes and inputs: when the `onnx==` pin is raised, review the
rules of the op, then raise its version in `REVIEWED_VERSIONS`. It also
compares `RUNTIME_SCHEMAS` with the schemas of the installed onnxruntime
(the `onnxruntime==` pin of `requirements-ci.txt`).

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

A kernel that reads an input through ops folded into it
(`docs/tensor-views.md`, e.g. an Add that reads `x` where its ONNX node
reads `Transpose(x)`) keeps the path of its node. The binding states, for
the parameter, the tensor it carries (`x`) and the ONNX nodes, by path,
that compute the node input from it (`ParamBinding.folded`). The
requirement names that input by its quoted ONNX name and says how it
follows from the parameter (`Input 0 (t) is no parameter: input0 carries
x, and node0_add computes the input from it as the ONNX node Transpose tr
does`), with the field `onnx_folded_inputs`; the parameter gets the range
of `x`. The semantics of the folded nodes come from the model, as those of
the node: a binding that names the wrong nodes makes the test tool compute
the input from the wrong nodes, so it cannot make a wrong kernel pass
either. The builder checks that the nodes lead from one to the next and to
the input. If a folded op has no path (the import created it), the kernel
loses the path of its node, unless the op only renames (Identity).
The stamps are removed after the import, so the header checksum (the hash of
the prepared model when no checksum is given) is unchanged.

## Input: spec metadata in the ONNX model

The model owner adds what the compiler cannot know as `metadata_props` with
the prefix `com.emmtrix.spec.`. An unknown key under the prefix is an error,
so that a typo does not silently drop a range.

- Model (`ModelProto.metadata_props`): `id_prefix`, `title`, `class_labels`,
  `reference_tolerance_abs` (adds the requirement `REQ-<P>-API-002` on
  numerical equivalence; `--reference-vectors PATH` names the file of
  [reference vectors](reference-vectors.md) to test it with), `satisfies`
  (comma-separated IDs of system requirements, the link field of
  `REQ-<P>-API-001`).
- Graph input/output (`ValueInfoProto.metadata_props`, IR >= 10): `range`
  (`[lo..hi]`), `classes` (`[a..b], [c..d]`: ordered, disjoint, inside the
  range), `class_names`, `units`, `precondition`, `range_rationale`,
  `layout`, and on outputs `invariant` (the `postcondition` of the model
  function) and `class_labels` (the labels of the output's indices, as the
  model key; the model requirement names them if they differ from the
  model's). The value's `doc_string` is its description.

Values in the constraint notation are passed through unchanged after the
syntax check; a malformed value raises an error naming the key and the
tensor. Below IR 10 graph inputs cannot carry metadata: the spec then has no
specified ranges, and `--spec-out` warns.

## Output: needs

**IDs:** `REQ-<P>-<SUBJECT>-<NNN>` and `IF-<P>-<SUBJECT>-<PARAM>`. `<P>` is
`--spec-id-prefix`, else `com.emmtrix.spec.id_prefix`, else the model name,
in upper case. Subjects: `API` (model function), `LOAD`, `UNLOAD`,
`NODE<i>` (the index in the node function's name), `REF_<TYPE>_<FUNCTION>`
(the scalar helper `ref_scalar_<type>_<function>`). The index changes when
the graph changes; the ONNX node path stays in `onnx_node`, so two specs
can be compared by node.

**Fields** (declared in `needs_schema`, unset fields are `null` in the
JSON): `function`, `element` (the parameter of a `spec`; only together
with a `constraint`, since test tools read an element without one as a
parameter they cannot fill), `constraint`,
`onnx_node`, `onnx_op`, `onnx_attributes` (JSON object), `onnx_inputs` and
`onnx_outputs` (the C parameters in ONNX order, `-` for an input that is
no parameter because the code uses its constant value),
`onnx_folded_inputs` (JSON object: per input index read through folded
nodes, their paths from the parameter to the input), `onnx_tensor`,
`semantics_source` (`onnx`; `lowering` for a node without ONNX origin;
`emx` for `_load`/`_unload`, which ONNX does not define; `helper` for the
scalar helpers), `source_model` (`<file> sha256:<hash>` of the ONNX file,
then of each external data file, as the model names it; the import reads
external data relative to the working directory),
`range_source`, `class_names`, `precondition` and
`postcondition` (of a function's `req`), `reference_vectors` (on
`REQ-<P>-API-002`, the path given with `--reference-vectors`), the link
fields `links` (a `spec` to the `req` of its function) and `satisfies`, and
the tags
`generated, emx-onnx-cgen` (plus `generic-template` on requirements without
a template).
Free text from the model is escaped for RST.

**Requirements.** Every node function shall compute the ONNX operator
`<Op>-<opset>` as the named node does, with its attributes, inputs and
outputs as fields. `_load` and `_unload` state what the generated functions
do (weight file, heap buffers).

- **Templates per op** (`unit_spec/templates.py`, registered with
  `register_requirement_template` in `unit_spec/op_templates.py`,
  `pooling_templates.py`, `reduction_templates.py`, `layout_templates.py`
  and `quantize_templates.py`) add the
  ONNX semantics for the concrete shapes and attributes: a formula for every
  output element (`output[i, j] = sum(k = 0 .. 2) input_a[i, k] *
  input_b[j, k] + input_c[j]`), the shapes, and the attributes that matter.
  Tensors are named by the C parameter that carries them, or by their quoted
  ONNX name if the code uses their constant value. Shapes come from ONNX
  shape inference, else from the dims of the C parameter. A template
  describes ONNX, not the kernel; where the generated code may differ from
  ONNX on special values, it states a `precondition` instead (Softmax:
  every input element finite). The column `Requirement template` of
  `SUPPORT_OPS.md` lists the ops with a template, read from the template
  registry. A node a template does not cover (an integer type, an unknown
  shape) keeps the generic requirement with the tag `generic-template`;
  so do Conv and the pooling ops with a dynamic spatial extent or with
  `auto_pad = SAME_*` and a dilation other than 1 (whether the padding
  counts the dilation is not specified, and ONNX Runtime and
  `onnx.reference` leave it out), MaxPool with its Indices output, and the
  reductions whose axes are not constant or that reduce an empty axis.
  Conv and pooling state the input index each window position reads
  (`o0 * 2 + k0 - 1`), with the pads from `auto_pad` worked out; the
  reductions name the reduced axes and how keepdims shapes the output.
  Reshape, Flatten, Squeeze and Unsqueeze read the element at the same
  row-major position (`x[p / 12, p / 4 % 3, p % 4]` with
  `p = i0 * 6 + i1`; static shapes only), Transpose names the input axis of
  every output axis, and Concat states one formula per input with its
  offset on the axis. QuantizeLinear and DequantizeLinear (of onnx and of
  `com.microsoft`) state the scale and zero point an element uses
  (per-tensor, per-axis or blocked), the rounding (to nearest, halfway
  cases to even) and the saturation range of the integer type; float8 and
  float4 types and the `precision` attribute keep the generic requirement.
  The tests evaluate the formulas of these templates and of the pooling
  window and compare them with ONNX Runtime.
- **Generated code.** A separate paragraph states what emx guarantees beyond
  ONNX, so that a reviewer sees which statements come from where: the C
  types a kernel declares its accumulators as (taken from
  `--fp32-accumulation-strategy` and `--fp16-accumulation-strategy`,
  recorded when the kernel is emitted; a kernel may keep other sums in the
  element type), the order of its sums where the op declares one
  (`OpBase.accumulation_order`), whether it writes every output element
  once and does not read it (`OpBase.writes_outputs_once`; false for
  Scatter, ScatterElements, ScatterND and GroupQueryAttention), and whether
  the function or a function it calls allocates heap memory (read from the
  function bodies, without comments and literals). Only the helpers that
  the generated functions call are listed.
- **Scalar helpers** (`ref_scalar_*`) have no ONNX node. Each gets a
  requirement with its mathematical definition, with
  `semantics_source: helper` and the functions that call it
  (`unit_spec/helper_templates.py`): the C99 `<math.h>` function for the
  float or double type (`ref_scalar_f32_exp(a)` returns `expf(a)`), the IEEE
  754 operation for `add`, `sub`, `mul` and `div`, and the definitions of
  `neg`, `relu`, `reciprocal`, `sigmoid` and of `max_or_nan`/`min_or_nan`
  (NaN if an argument is NaN, else the larger or smaller; ReduceMax and
  ReduceMin). The float16 and bfloat16 helpers compute the same in double
  and round the result to their type. The integer helpers of int8 to int64
  and uint8 to uint64 define `maximum`, `minimum`, `add`, `sub`, `mul`,
  `neg`, `abs` and `relu`: unsigned results wrap modulo 2^n; int8 and int16
  compute in int and wrap on conversion (C99 leaves that
  implementation-defined); int32 and int64 `add`, `sub` and `mul` have the
  precondition that the result is in range, since a signed overflow is
  undefined. The bool helpers define the logical operations. The
  definitions are written independently of the code that generates the
  helpers (`shared/scalar_functions.py`); a test runs the integer and bool
  helpers against them. Other helpers (int2/int4, float8, conversions,
  division) keep a generic requirement. Their parameters get derived
  ranges (see below).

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
the weakest of theirs (`specified` > `initializer` > `sound` >
`derived`); if one call has no range, the parameter gets no constraint.

The files are deterministic: no timestamps, needs sorted by ID in the JSON,
stable number formatting. `creator.version` is the emx-onnx-cgen version.

## API header (`--header-out`)

`compile --header-out <file.h>` writes the header a caller includes:

- the prototypes of the functions of the C file with external linkage
  (`<model>`, `<model>_load`, `<model>_unload`, the state reset function),
  copied from their definitions; `restrict` and `_Bool` are spelled as
  `EMX_API_RESTRICT` and `EMX_API_BOOL`, which C++ reads as nothing and
  `bool`;
- the number of elements of each graph input and output,
  `<MODEL>_<PARAM>_SIZE`; with runtime dimensions a macro of them
  (`<MODEL>_X_SIZE(N)`);
- the class labels of `com.emmtrix.spec.class_labels` (`0=rest, 1=motion`)
  as `<PREFIX><LABEL>`, prefix `--class-macro-prefix` (default
  `<MODEL>_CLASS_`); without the model key, those of the graph outputs if
  they agree;
- a comment per function with what each parameter carries and, with
  `--spec-out`, the IDs of its `req` and `spec` needs. The constraints stay
  in the spec, so that there is one copy of them.

The C file includes the header by its file name after its macros, so a
prototype that does not match its definition is a compile error. The header
compiles as C99 and as C++ (`extern "C"`); a model with runtime dimensions
needs C99 variable-length array parameters, so the header stops a C++
compiler with `#error`. Graph inputs and outputs of the float8 and float4
types use types the C file declares itself (`uint8_t` that holds the bits);
the header declares those it uses, with the guard macro of the C file
(`EMX_FLOAT8E4M3FN_T_DEFINED`), so that the type is declared once.

## Value ranges

- `specified`: `com.emmtrix.spec.range` of a graph input, unchanged, with
  its `classes`.
- `initializer`: exact min/max of an initializer or a tensor computed from
  constants, rounded outward: two decimals, more if the span would have
  fewer than 10 steps (a test tool steps by the last printed digit), from
  the shortest float32 spelling of the values. Integer tensors get integer
  bounds; a tensor with one value (a scale, a zero point) gets that value
  exactly. Units: `weight`.
- `sound`: for a computed tensor (intermediate tensors and graph outputs),
  the bound of its values for all graph inputs within their specified
  ranges, by interval and zonotope propagation (`unit_spec/sound.py`,
  `unit_spec/zonotope.py`), rounded outward to
  one decimal (more if the span has fewer than 10 steps); integer tensors
  get integer bounds. Units: `logit` for an input of Softmax or LogSoftmax,
  `activation` otherwise. See below.
- `derived`: the arguments of a scalar helper, from the ranges of the
  inputs of its callers. Each op declares what its kernel passes to the
  helpers it calls (`OpBase.helper_calls`, `ir/helper_calls.py`), and the
  binding manifest keeps it per node function: the input element for the
  elementwise unary and binary ops (`ref_scalar_f32_relu(input0[i0][i1])`),
  the inputs and the running result for Max/Min, and for Softmax/LogSoftmax
  the input and the running maximum (`maximum`), `x - max(x)` in
  `[lo - hi..0]` (`exp`) and the sum of the exponentials over `n` elements
  in `[1..n]` (`log`). The reductions pass an element to `abs` (ReduceL1),
  the sum over the `n` reduced elements to `sqrt` (ReduceL2, the squares)
  and `log` (ReduceLogSum), the running value and an element to
  `max_or_nan`/`min_or_nan` (ReduceMax, ReduceMin), and as Softmax the
  running maximum, `x - max(x)` and the sum of the exponentials to
  `maximum`, `exp` and `log` (ReduceLogSumExp); the running value starts at
  the first reduced element, at -inf (the smallest integer) only if the
  reduction is empty or its axes or their extents are known only at
  runtime. MaxPool passes the
  running maximum and an element to `maximum`; it starts at the first
  window position inside the input, at -inf only with the Indices output;
  LpPool passes an element to `abs`, `|x|` and p to `pow`, and the sum of
  `|x|^p` over at most the window size of elements (fewer at the border,
  so from 0) and `1 / p` to `pow`. A sum that can exceed the largest
  finite value of the type the kernel adds in gets no range: the argument
  is then inf. A constant argument (p) is stated as its exact value in the
  element type. Clip passes the element and its min to `maximum` and that
  maximum and its max to `minimum`; without a min or max, a float Clip
  passes an infinite limit, and that parameter gets no range (an integer
  Clip passes the limits of its type). The tests check the declarations against the
  generated code. An argument is the union over all calls of all callers;
  if one call has no declaration, passes an infinite value, has an input
  without range or a sum over a dynamic extent, it gets none.

Ranges belong to ONNX tensors (stage 1) and reach a parameter through the
binding.

**Interval propagation.** The range of a computed tensor follows from the
model and the specified ranges of its graph inputs alone, so it holds for
every input the specification allows; ranges observed on sample inputs
would not (an input within its range could produce a value outside), and
would make the specification depend on a data set. The propagation keeps
an interval per element (a tensor of unknown shape keeps one interval for
all of them) and has a rule per op; `SUPPORT_OPS.md` lists the ops with a
rule (column `Range analysis`):

- ops that are monotone in their data inputs while their other inputs
  (indices, shapes, axes, Clip limits, the condition of Where) are
  constants: the op applied to the lower bounds gives the lower bound of
  every output element, the op applied to the upper bounds the upper one
  (Neg and the subtrahend of Sub swap them). The op is evaluated with
  `onnx.reference`, so the data movement ops (Reshape, Transpose, Gather,
  Slice, Concat, Pad, …), the reductions and pools, Relu, Clip and the
  monotone unary ops (Exp, Tanh, Sigmoid, Erf, Sqrt, Log, Asin, Acos,
  Sign, …) share one rule; an input interval beyond the domain of the
  function (Sqrt, Log, Asin, Acos, Atanh, Acosh) gives no bound. For the elementwise ops of one scalar function, the direction in
  each input comes from the scalar function library
  (`ScalarFunction.monotonicity` in `shared/scalar_functions.py`). With
  non-constant indices, the ops that select values (Gather, Slice,
  ReduceMax, ReverseSequence, Compress, OneHot, …) still give the hull of
  their data inputs. QuantizeLinear
  and DequantizeLinear are monotone for a constant positive scale;
  LeakyRelu, Elu, Celu, HardSigmoid, Selu and ThresholdedRelu for
  non-negative attributes, Shrink for a bias up to lambd;
- Mul, Div (not for integers, and not for a divisor interval that contains
  0), Reciprocal and Abs per element;
- Pow with a constant exponent (the extremes lie at the bounds or at 0; a
  fractional power of a negative base has no bound), Sin and Cos (the
  values at the bounds, or ±1 where a maximum or minimum lies between
  them);
- MatMul, Gemm, Conv and ConvTranspose in midpoint-radius form, exact per
  element where the weights are constants (padding adds zeros);
  BatchNormalization in inference form. Behind a Softmax over the last
  axis of its first input, MatMul mixes the rows of its second input with
  weights that add up to 1: each output element also lies within its
  column of the second input (as in attention, `weights @ V`);
- MatMulInteger and ConvInteger as the product of `x - zero_point` (the
  zero point may be computed, as by DynamicQuantizeLinear); QLinearMatMul
  and QLinearConv dequantize with constant positive scales (per row of `a`,
  per column of `b`, per output channel of the Conv weights), multiply and
  quantize again, one step wider as QuantizeLinear (Conv weights constant).
  DynamicQuantizeLinear: `y` and its zero point within uint8 (the zero
  point exactly 0 or 255 where `x` has one sign), the scale from the bounds
  of the largest and the smallest element;
- Softmax and LogSoftmax exact per element: `x_i` at its bound, every
  other `x_j` at the opposite one;
- LayerNormalization: `d = x_i - mean` exactly from the bounds; since the
  variance of `n` elements is at least `d² / (n - 1)`, the normalized
  value is at most `|d| / sqrt(d² / (n - 1) + epsilon)` in magnitude (below
  `sqrt(n - 1)`), then scale and bias. Mean from the bounds, InvStdDev from
  the largest variance (a quarter of the squared range);
- Attention: the softmax weights are a convex combination, so each output
  element lies within the values of V of its head and column over all
  keys (and 0, where a mask can hide every key of a query row); the
  present key and value are concatenations.

The activations that are not monotone (`unit_spec/sound_activations.py`):
HardSwish, Mish and Swish (and Gelu) fall to one minimum and rise after
it, so the values at the bounds give the upper bound and the lower one
too, unless the minimum lies between them; SwiGLU is the interval product
of Swish of the gate and the value half; PRelu is linear on either side
of 0, Cosh has its minimum at 0, and Tan rises between its poles (no bound
across one). InstanceNormalization and GroupNormalization
(`unit_spec/sound_normalization.py`) are LayerNormalization over the
spatial elements of a channel or of a group of channels, then scaled and
shifted per channel. LpNormalization: `x_i / (|x_i|^p + s)^(1/p)` rises
with `x_i` and falls in magnitude with the sum `s` over the other
elements, so each bound lies at the bound of `x_i` and of `s`.
MeanVarianceNormalization divides `d = x_i - mean` by the standard
deviation plus 1e-9, which is at least `|d| / sqrt(n - 1)`: at most
`|d| / (|d| / sqrt(n - 1) + 1e-9)` in magnitude. The bound is that of the
exact variance; the function body computes it as `E[x²] - E[x]²`, which
can round below 0 (NaN) for nearly constant inputs, emx subtracts the mean
first. LRN: with the sum `o` of the other squares in the window fixed,
`t / (b + k·t²)^beta` (`t = |x|`, `b = bias + k·o`, `k = alpha / size`)
rises up to `sqrt(b / (k·(2·beta - 1)))` and falls behind it, and it falls
with `o`.

ReduceL1, ReduceL2 and ReduceSumSquare (`unit_spec/sound_reductions.py`)
are the reduction of the smallest and of the largest magnitudes (no rule
for `noop_with_empty_axes` without axes); ReduceLogSum and ReduceLogSumExp
are monotone. ReduceProd and CumProd multiply the intervals of the
elements one after the other, exact per element. Hardmax is 1 where the
lower bound of the element is above the upper bounds of all others, 0
where its upper bound is below the lower bound of another, else `[0..1]`.

Resize and Upsample with nearest or linear interpolation
(`unit_spec/sound_spatial.py`) are monotone (non-negative weights that add
up to 1): per element for constant scales or sizes, else the hull of the
input and the `extrapolation_value` of `tf_crop_and_resize`. Cubic
interpolation has negative weights that add up to 1: with `n` the largest
sum of the negative weights of an output element, it lies within
`[l - n·(h - l), h + n·(h - l)]` for inputs within `[l, h]`, the hull over
the resized axes. Per axis, `n` is the largest negative sum over the
positions between two input elements (0.1875 for the default
`cubic_coeff_a` -0.75; with `exclude_outside` after the weights outside the
input are dropped, with `antialias` for the wider kernel); the magnitudes
`1 + 2n` of the axes multiply. GridSample, RoiAlign and CropAndResize
sample within the values of a batch element and channel (RoiAlign and
CropAndResize of any batch element), and 0 or the extrapolation value
outside the input; cubic GridSample widens them as Resize does. AffineGrid
is the last column of theta plus the others times coordinates within
`[-1, 1]`. DeformConv: per batch and output channel the bias plus the
weights times such samples (and 0), times the mask. Col2Im sums its
blocks and is monotone. LpPool is the pool of the
smallest and of the largest magnitudes.

LSTM, GRU and RNN with constant weights, biases and peepholes
(`unit_spec/sound_recurrent.py`) run their recurrence on boxes, step by
step:
- the gates are exact products with the weights;
- the activations are monotone: Sigmoid, Tanh, Relu, Softsign and
  Softplus. Activations with `activation_alpha` or `activation_beta`
  have no rule;
- the gates times the states are interval products. GRU's update is a
  convex combination for a gate within [0, 1].

`clip` widens each activation input by its clipped value, and
`input_forget` takes the input gate as `1 - f`. With `sequence_lens`
below the sequence length (or not constant), a batch element stops
early, and a reverse direction starts late. Every step then takes the
hull of the input over time. `Y` and the last states are the union of
the states after any number of steps and 0.

If, Loop and Scan (`unit_spec/sound_control.py`) run their subgraphs on
boxes (intervals only, no zonotopes), with the boxes of the enclosing
graphs in scope:
- If joins the outputs of the branches that the interval of its condition
  allows. Unless the condition is a constant it runs both branches: the
  lowered code computes both and selects, so the tensors of both get
  bounds.
- Scan runs its body once per slice, as the lowering unrolls it, with the
  states of the iteration before; a scan output stacks the outputs of the
  iterations. Scan 8 (with `sequence_lens` and a batch axis) has no rule.
- Loop runs its body while the trip count and the condition allow another
  iteration. Its states are the join of those after every number of
  iterations at which it may stop, a scan output the join of the outputs
  of all iterations (one interval along the iteration axis). A Loop that
  may run more than 1024 iterations has no bound.

The tensors of the subgraphs get the join of their boxes over all runs
(over both branches, and over all iterations), and the spec lists them with
their ranges; a loop whose rule gives up bounds none of them.

Comparisons, logic and the ops that build masks and indices have rules in
`unit_spec/sound_logic.py`. A bool tensor gets `[0..1]` per element, or
`[1..1]` and `[0..0]` where its value is the same for every input:

- the comparisons decide where the intervals of their operands do not
  overlap (Equal where both are one and the same value); Not, And, Or and
  Xor combine these bounds, Cast to bool decides where the interval does
  not contain 0, and Where with a computed condition takes the bound of
  the input the condition picks, or of both where it is not decided;
- Mod: the remainder has the sign of the divisor (`fmod` 0) or of the
  dividend (`fmod` 1) and is smaller than the divisor in magnitude; exact
  where the quotient is the same for the whole interval of the dividend;
- Trilu, ScatterND and ScatterElements (without a sum or product
  reduction): the values of the data and 0 or the updates; Range the
  values between start and limit (no bound for 16-bit floats, whose sum
  can round beyond them); ConstantOfShape its value; ArgMax and ArgMin the
  indices of the reduced axis; Shape and Size the dims they read, where
  they are known; CastLike as Cast;
- Scatter as ScatterElements, TensorScatter the cache and the update rows;
  TopK the values of its input (per element for a constant K) and the
  indices of the axis; IsInf and IsNaN 0 for the finite bounds; EyeLike 0
  and 1, or exactly 0 where the diagonal lies outside the shape;
- BitwiseAnd, BitwiseOr and BitwiseXor from the sign and the bit length
  of the operands (And of a non-negative operand is between 0 and it, Or
  of negative operands negative, Xor of operands of the same sign
  non-negative); BitwiseNot is `-1 - x` (`max - x` unsigned); BitShift
  the corners of `x * 2^s` and `floor(x / 2^s)`, no bound for a shift
  beyond the bits of the type.

The experimental ops that ONNX Runtime still runs (Affine, Scale,
ImageScaler, Crop; `unit_spec/sound_experimental.py`) are affine per
channel, or the hull for Crop.

The ops of ONNX Runtime exports have rules of their own
(`unit_spec/sound_contrib.py`):

- Gelu, FastGelu (with bias) and BiasGelu fall to one minimum and rise
  after it: the values at the bounds, or the minimum where it lies
  between them;
- SkipLayerNormalization as LayerNormalization of input + skip + bias;
  RMSNormalization, SimplifiedLayerNormalization and
  SkipSimplifiedLayerNormalization: the mean of the squares is at least
  `(x_i² + s) / n` with `s` the smallest squares of the other elements, so
  the normalized value is at most `|x_i| / sqrt((x_i² + s) / n + epsilon)`
  in magnitude (below `sqrt(n)`), with the sign of `x_i`;
- RotaryEmbedding (both domains): one interval for all elements, the input
  and `x1 cos ± x2 sin` from the hulls of the input and the caches;
- GroupQueryAttention: one interval per output; the output within the
  values over the past and new keys and 0 (smooth softmax and a head sink
  make the weights add up to less than 1), the present key (rotated with
  `do_rotary`) and value within the past and the new rows and 0 (the rows
  beyond them). A quantized KV cache (8 or 4 bits, the same type for keys
  and values) holds `round(v / scale)` clamped to the integers, the 4-bit
  values plus 8 packed two per byte; the output lies within these
  integers times the scale;
- Attention: Q, K and V from the input times the weights plus the bias,
  then as QAttention below; the present gets no bound with
  `do_rotary` or `past_present_share_buffer`;
- MultiHeadAttention: each output element within the values of its batch
  and column over the past and the new keys, with their part of the bias
  (over all batches with `cache_indirection`, and 0 with a key padding
  mask or an attention bias). The present key and value are the past
  followed by the new rows, per element. Keys and values given per head
  may come without the bias: the bound includes both. Packed inputs are
  not covered; a shared buffer (`past_sequence_length`) gives no bound of
  the present;
- MatMulNBits with constant weights, scales and zero points of 2, 4 or 8
  bits: dequantized, then as MatMul;
- FusedMatMul as MatMul with transposes and `alpha`; MatMulInteger16 as
  MatMulInteger; FusedConv as Conv plus `Z`, then its activation (Relu,
  Tanh, Sigmoid, LeakyRelu, HardSigmoid, Clip); MaxpoolWithMask as
  MaxPool where the mask is non-zero everywhere; NhwcMaxPool and
  ExpandDims the hull; Trilu as the onnx op;
- EmbedLayerNormalization: LayerNormalization of the sum of the selected
  rows of the word, position and segment tables; the mask index counts
  the ones of the mask, the embedding sum is the sum itself.

The quantized ops of ONNX Runtime have their rules in
`unit_spec/sound_quantized.py`. They need constant scales, positive
except where noted:

- QLinearAdd, QLinearMul, QLinearSigmoid, QLinearLeakyRelu,
  QLinearAveragePool, QLinearGlobalAveragePool, QLinearSoftmax (the
  Softmax of the opset the node names), QLinearConcat and QLinearWhere
  dequantize their inputs (`(x - zero_point) * scale`) and apply the rule
  of the float op. The result is quantized again, one step wider, as
  QuantizeLinear. Channels-last pooling is not covered.
- QGemm: `alpha * a_scale * b_scale * ((A - a_zp) @ (B - b_zp) + C)`, with
  scale and zero point of `B` per column. ORT scales the int32 `C` with
  `alpha` too. The result is quantized with `y_scale`; without it, it
  stays float.
- MatMulIntegerToFloat: the product of the dequantized factors plus
  `bias`; one scale for `A`, scales of either sign.
- DynamicQuantizeMatMul quantizes `A` to uint8 over the range of its
  values and 0. Each element moves by at most one step of that scale
  (rounding, and saturation after the rounded zero point); the bound
  widens `A` by the largest step. The scale of `B` may be negative.
- QAttention: Q, K and V are the product of the dequantized input and
  weight (scales of either sign, the weight's per column) plus `bias`.
  The output lies within the values of its batch, head and column over
  the past and the new keys, and 0 with `mask_index`. The present is the
  past key and value followed by the new rows; it gets no bound with
  `do_rotary` or `past_present_share_buffer`.
- QEmbedLayerNormalization as EmbedLayerNormalization of the dequantized
  tables, gamma and beta.
- GatherBlockQuantized with constant data, scales and zero points: a
  Gather of the dequantized table (packed 2- and 4-bit values in uint8
  unpacked, lowest bits first, the default zero point in the middle of an
  unsigned type). Constant indices give the exact values; otherwise the
  bound is the hull of the rows the indices can select, after the
  clamping of the kernel.
- The contrib QuantizeLinear and DequantizeLinear follow the onnx ops.

A tensor behind an op without a rule, or behind a graph input without
`range`, gets no range; the `spec` names the op where the propagation
stops. Integer bounds beyond the limits of the type are dropped, because
integer arithmetic wraps around. The bounds hold in exact arithmetic; the
float rounding of the code can exceed them by a few ulp, which the outward
rounding usually covers.

**Zonotope propagation.** Interval propagation loses the dependencies
between the elements, so its bounds widen with every layer that mixes
them: in a comparison on small ReLU networks they were 2 to 90 times as
wide as the values reachable from the input box after 2 to 4 layers. A
zonotope (affine arithmetic, DeepZ) keeps each element as an affine form
`c + Σ g_i·ε_i` of noise symbols `ε_i ∈ [-1..1]`, one per element of the
graph inputs, so `2x - (x + 1)` is `x - 1` and not the difference of two
intervals. The propagation runs next to the interval one, and every tensor
gets the intersection of both bounds (column `Range analysis`, value
`zonotope`):

- affine ops are exact: the data movement ops (evaluated on the centers and
  on the element numbers of their data inputs, so an output element takes
  the generators of the element it copies), Cast to a float type at least
  as wide, Add, Sub, Sum, Mean, Neg, BatchNormalization, Mul and Div by a
  constant, and MatMul, Gemm, Conv, AveragePool, GlobalAveragePool,
  ReduceSum and ReduceMean with constant weights; Pow with exponent 1;
- Relu gets the minimal-area band of DeepZ, with a new symbol per element
  whose sign is not fixed; LeakyRelu, Clip, Max and Min are built from it
  (`max(x, y) = y + relu(x - y)`);
- the monotone smooth ops (Sigmoid, Tanh, Erf, Atan, Asinh, Softsign, Exp,
  Softplus, Sinh, Log, Sqrt, and Pow with a constant exponent where it is
  monotone) take as slope their smallest derivative over the input bounds
  (the largest for a decreasing one), so the rest `f(x) - slope·x` is
  monotone and lies between its values at the bounds; that band becomes a
  new symbol;
- Mul of two zonotopes keeps the affine part; in the product of the noise
  parts `Σ a_p·b_r·ε_p·ε_r`, the terms of one symbol (`ε_p² ∈ [0..1]`) lie
  between 0 and their coefficient, the others within ± their magnitude
  (`[0..r²]` for `x * x`, also Pow with exponent 2). MatMul and Gemm of two
  zonotopes (`Q @ Kᵀ` in attention) do the same per output element with
  the coefficients summed over the inner axis, for up to 4 million
  coefficients (symbols² × elements; beyond, per element of the inner
  axis);
- Softmax and LogSoftmax as `1 / s_i` and `-log(s_i)` with
  `s_i = Σ_j exp(x_j - x_i)`: the differences are affine, exp gets its
  band, whose errors add up to one new symbol per `s_i`, and `1/s` and
  `-log(s)` the band of their largest slope over the bounds of `s`;
- LayerNormalization with a constant scale and bias: `d = x - mean` is
  exact, the variance (the mean of `d²`) gets the relaxation of the square
  and at most a quarter of the squared range of x, `1/√(variance + ε)` the
  band of its largest slope, and Y the product of `d` with it. Where the
  variance can be close to 0 this band is wide: if the normalized values
  are not narrower in total than their interval bound, the rule gives no
  zonotope, since a wide one would widen the bounds behind it.

An op without a zonotope rule (MaxPool, Div by a non-constant, Attention, …)
continues from its interval bound with a new symbol per element. For
Attention and `weights @ V` the interval bound is the hull of the values:
the affine form of a convex combination (the mean of the values over the
keys plus their spread around it) was wider in the measurements, since
values of different keys depend on different inputs. The
relaxations take the tighter of the zonotope and the interval bound of
their input. The generators of a tensor are limited to 4 million entries
(symbols × elements): beyond, the smallest generators are merged into one
symbol per element (order reduction); where even that does not fit (more
than 2000 elements, e.g. an image input), the tensor keeps the interval
bound alone.

Linear bound propagation (DeepPoly, CROWN, α-CROWN) is somewhat tighter
but needs a backward pass per layer; exact bounds by MILP took minutes per
neuron from the second layer of a small MLP on. Compared with auto_LiRPA
0.8 at the last layer, as multiples of the width of the sampled values:

| model | interval (IBP) | spec | CROWN | α-CROWN |
|---|---|---|---|---|
| 4-layer ReLU MLP, input `[-1..1]` | 166 | 46 | 47 | 31 |
| 2 Conv + Relu, Gemm | 12.5 | 5.7 | 5.3 | 4.5 |
| Gemm, Relu, MatMul, Softmax | 1.27 | 1.11 | 1.19 | 1.06 |
| self-attention (`Q @ Kᵀ`, Softmax, `@ V`, `@ W`) | 16.6 | 4.2 | – | – |

For the self-attention block (4×8 inputs in `[-1..1]`), the scores
`Q @ Kᵀ` are 3.2 times the sampled width with zonotopes and 7.2 with
intervals; auto_LiRPA gave no CROWN bound for it (a shape error in the
product of two variables). The softmax weights add up to 1, so
`weights @ V` is 2.0 times the sampled width (8.0 by the interval
product). For LayerNormalization of inputs shifted by constants from -4
to 4 (4×8, then MatMul, Relu, MatMul), the zonotope rule narrows the
output from 7.1 times the sampled width (5.1 with zonotopes behind it) to
2.8.

## Equivalence classes

A range becomes classes where the function that reads the value changes
its behavior, so that a test covers both sides of every boundary. A class
rule (`unit_spec/classes.py`) belongs to the op that reads a tensor and the
input it reads it as, or to a scalar helper and its parameter:

- Relu, LeakyRelu, PRelu and Abs input 0 at 0 (`[lo..-step]`, `[0..hi]`);
  ThresholdedRelu at `alpha` (which belongs to the lower class); Clip at a
  constant `min` (in the upper class) and `max` (in the lower class), from
  the inputs or, before opset 11, the attributes; Log input 0 below 0
  (NaN) and at 0 (-inf, a class `[0..0]`); Sqrt input 0 below 0 (NaN);
  Sigmoid input 0 where the result rounds to 0 and to 1, and Tanh input 0
  where it rounds to -1 and 1, in float or double (the exact function
  rounded once: Sigmoid is 1 from `ln(2^25 - 1)` = 17.3287 on in float);
- the `relu` and `abs` helpers at 0 (also of float16, bfloat16 and the
  signed integers), `log` and `sqrt` as the ops (also of float16 and
  bfloat16), `tanh` as the op;
  the `sigmoid` helper as it is defined, `1 / (1 + exp(-a))` in its type:
  1 from `24 ln 2` = 16.6356 on, 0 where `exp(-a)` overflows (float); the
  `exp` helper where its result rounds to 0, becomes
  subnormal and overflows in float or double. The boundaries of exp,
  sigmoid and tanh are four places from the limit on either side
  (`[..-103.9721]`, `[-103.9720..]` around `ln(2^-150)` for float), so
  that the class bounds stay on their side when the test tool rounds them
  to the parameter type.

The classes of a boundary are one step of the class grid apart (the last
printed digit of the range, or of the boundary if that has more; the range
and the classes are then spelled with as many places). A boundary splits
the class that contains it, so specified classes of a graph input that a
node reads directly are split further, and lose their `class_names`. A
boundary at or outside the range leaves it whole, and a range with one
class has no `Classes:`. The `spec` says which rule split it. The model
function keeps the specified classes of its inputs; a shared function gets
the boundaries of all its calls.

`tools/compare_range_bounds.py` checks the bounds of a model with
`com.emmtrix.spec.range` on its graph inputs: per tensor it prints the
spec's bound, the bounds of auto_LiRPA (IBP, CROWN, α-CROWN) and the
min/max over sampled inputs (with every corner of the input box for up to
12 input elements), and fails if a bound excludes a sampled value. It
shows the interval bound alone next to the spec's: IBP is interval
propagation per element, so it equals the interval bound, except behind
a Softmax, where the interval rule of MatMul uses that the weights add
up to 1. The tool
needs torch, onnx2torch and auto_LiRPA (Python 3.11) in an environment of
its own (see its docstring); they are no dependencies of emx-onnx-cgen.

## Not covered

Ops without a requirement template keep the generic requirement, and ops
without a range rule stop the propagation. Strings, sequences, random
numbers, training, tokenizers and hashes, ImageDecoder, MoE, DFT and STFT,
Det and Inverse, the loss functions, and QLinearConv and QLinearReduceMean
of `com.microsoft` (which emx does not lower yet) get a rule only when a
model needs one.

Not planned:

- Constraints as Doxygen `@param` comments in the C file: a second copy
  that has to stay in sync with the spec; only if users ask for it.

Open questions:

- Key prefix `com.emmtrix.spec.`: final?
- Should the spec list the measured per-node deviation from
  `verify --per-node-accuracy` as an extra field, next to the tolerance?
- Models with runtime dims: the range of a dim parameter is `[1..<bound>]`
  from `--input-dim NAME<=N`; without a bound it has no constraint. Good
  enough?
- Branches whose condition is fixed at generation time (e.g. padding checks
  in pooling kernels) leave uncovered code in unit tests. Should the
  emitter drop them? That changes the C code and is a separate topic.

Design discussion: emmtrix/emx-onnx-cgen#871.
