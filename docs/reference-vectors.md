# Reference vectors

A reference vector file lists inputs of the model function with the
outputs that the ONNX reference evaluation of the model gives for them. A
unit test tool makes one test of the model function per vector and checks
each output element within the tolerance of the file. The file belongs to
the ONNX model, not to the C code: the same file tests every C file
generated from the model.

The unit specification names the file: `--spec-out BASE --reference-vectors
PATH` writes `PATH`, as given, into the field `reference_vectors` of the
requirement on numerical equivalence (`REQ-<P>-API-002`,
[`unit-spec.md`](unit-spec.md)) and mentions it in its text. The
requirement exists only if the model has the metadata
`com.emmtrix.spec.reference_tolerance_abs`; without it the option is an
error. Without the option the spec has no such field (`null` in the JSON).
Give `PATH` as the test tool resolves it, usually relative to the spec.

## Writing the file: `vectors`

```bash
emx-onnx-cgen vectors model.onnx --model-name mlp --count 64 --seed 0
```

writes `model_vectors.json` (`-o` for another path) from the ONNX model
alone:

1. It reads the spec metadata: the `range` and `classes` of each graph input
   and the model's `reference_tolerance_abs`. A model without them needs
   `--range [LOW..HIGH]` (the range of every input that states none) and
   `--tolerance`; an option that contradicts the metadata is an error.
   Without both, an input takes a range of its own (below, "Input
   ranges") if it has one.
2. It compiles the model in-process for the C names of the function and its
   parameters (`--model-name`, as for `compile`); no C compiler runs.
3. Edge vectors, every element of an input the same value: every input at
   0 (or the midpoint of a range without 0), at the lower and at the upper
   bound of its range; then one input at each class bound, the others as
   in the first edge vector. Each vector once; a value is the nearest
   `float32` inside the range, for an integer input the nearest integer
   (a lower bound rounds up, an upper one down).
4. `--count` random candidates, seeded with `--seed`: per input in turn
   uniform over the range, uniform over each class and per element over a
   random class; with `--real FILE` also real inputs (below).
5. The expected outputs come from the reference runtime of `verify`
   (`--runtime`, default `auto`).
6. For a classifier (below) it drops the saturated random candidates and
   adds a candidate on the boundary of each pair of classes.
7. It selects the vectors from the candidates by seeded faults (below);
   `--max-faults 0` writes every candidate instead.

For now the model needs `float32` or integer inputs (`int8` to `int64`,
`uint8` to `uint64`) with static shapes and `float32` or integer outputs,
and the model function no parameters besides them (no dimension
parameters, no state). A dynamic input dimension is pinned with
`--input-dim`, as for `compile` (`--input-dim batch=1`, `--input-dim
images:0=1`): the C function and the shapes of the file come from the
pinned model, the expected outputs from the model as it is (as in
`verify`). Every input dimension must end up fixed; a bound
(`batch<=4`) keeps it dynamic and is an error. The vectors hold for the C
code compiled with the same `--input-dim` options.

### Input ranges

The range of an input, in the order the first one applies
(`range_source` in the file):

- `specified`: its `com.emmtrix.spec.range`;
- `option`: `--range`;
- `type`: for an 8- or 16-bit integer input, every value of its type
  (`[0..255]` for `uint8`). Wider integer inputs (indices, token IDs) rarely
  take every value of their type and need a stated range;
- `quantization`: for a `float32` input that only QuantizeLinear nodes
  read, with a constant positive scale and zero point per tensor, the
  values they represent: `scale * (qmin - zero_point)` to
  `scale * (qmax - zero_point)` (the float32 nearest to each, the hull over
  all of them), with `qmin` and `qmax` the limits of the quantized type.
  Beyond, they saturate.

Else the input needs one of the first two. The range of an integer input
lies within its type, and it and each of its classes holds an integer.

### Selection by seeded faults

A vector is worth its test if it fails for wrong C code. The selection
stands in for wrong C code with faults in the weights, which is how a
wrong conversion or a wrong kernel shows:

- **Faults.** Every element of every `float32` initializer of the main
  graph, scaled by `1 + DELTA` (`--fault-delta`, default `0.01`), one at a
  time; above `--max-faults` (default 2000) a sample seeded with `--seed`.
  A fault that leaves the element unchanged (a zero weight) is none, and
  one that the runtime cannot run or that changes an output shape is left
  out (`failed`). Weights in `Constant` nodes and in subgraphs are not
  faulted.
- **Detection.** A candidate finds a fault if an output element of the
  faulty model differs from the fault-free one by more than twice the
  tolerance: the C code may deviate from the reference by the tolerance in
  either direction, so only then does the test fail for the faulty C code
  whatever the compiler rounds. A fault that no candidate finds is not
  detectable within the tolerance.
- **Relu states.** Both signs of every element at the input of a Relu are
  further goals (at most `--max-faults` of them, the same way sampled):
  a candidate reaches `h[0, 3] > 0` if that element is positive.
- **Selection.** The edge vectors are always selected. Then the
  candidate that finds most of the goals that are still open is taken,
  until every goal that the candidates reach is reached by `--min-hits`
  (default 1) selected vectors, or by all candidates that reach it if
  fewer do. Finally every random vector is dropped whose goals the others
  still cover, the last taken first; no selected random vector can be
  removed then.
- **Hold-out.** Faults of kinds that the selection did not use, the same
  elements scaled by `1 + DELTA / 10` and negated, show how well the
  selected vectors find other faults (`selection.hold_out`).

The runtime loads the model once, with the initializers as graph inputs,
and runs it once per fault on all candidates in one batch if every input
has a leading dimension of 1 and the batch gives the outputs of the single
runs (else once per candidate). A small MLP takes about a second, a
small CNN with 20 000 weights a few seconds with `onnx.reference`.

### Real inputs

`--real FILE` adds real inputs as candidates. The file holds the samples
of each graph input along the first axis: the shape `(S, *input shape)`,
or without a leading batch dimension of 1 (`(S, 3)` for an input
`[1, 3]`), the same `S` for every input. It is

- a NumPy `.npz` archive (`numpy.savez(FILE, features=samples)`) with one
  array per graph input, named after it (for one input also the only
  array of the file, or a `.npy` file with the array);
- for one input, an ONNX `TensorProto`, binary (`.pb`) or in the protobuf
  text format (`.pbtxt`), as `onnx.numpy_helper.from_array(samples,
  "features")` writes it;
- or a directory of ONNX test data sets, one sample per set, as the ONNX
  backend tests and `verify --test-data-dir` have them:
  `test_data_set_<n>/input_<k>.pb` (or `.pbtxt`), the sets in the order of
  `<n>`. The tensor of a graph input is the one named after it, else the
  only one of the set (for one input), else `input_<k>` for the `k`-th
  graph input. A directory that holds the input files itself is one set.

The values are read as `float32`, for an integer input as integers (a
value with a fraction is an error). A sample with an element of some input
outside the range of that input (or not finite) is dropped; of the others at most `--real-count`
(default 64) are used, a sample seeded with `--seed`, in the order of the
file. `REAL-<n>` is the `n`-th sample of the file (or set of the
directory), counted from 1. The SHA-256 in the report is that of the file;
for a directory, over the relative paths and contents of the files read.

NumPy arrays and ONNX tensors are what other converters take as well; one
file holds any number of samples, and a data pipeline writes it with one
call. A tensor keeps its values in the file, not in an external one.
Images need a preprocessing that depends on the model (size, layout,
normalization) and are not read directly: write the preprocessed tensors
into one of these files.

For a classifier, per class the first `--real-per-class` (default 1) real
inputs with a clear decision are always selected, as the edge vectors: the
tests then hold a real case of every class the data covers. Otherwise the
real inputs are candidates like the random ones.

### Classifiers

A model is a classifier if a graph output is computed by a `Softmax` over
its last axis, holds one sample (`[1, K]` or `[K]`) and the output or the
model names its classes (`com.emmtrix.spec.class_labels`, `0=rest,
1=motion`). The first such output is the classifier output; for it:

- **Clear decisions.** A vector decides clearly if its largest probability
  exceeds the second one by more than twice the tolerance (the `margin`):
  only then does the C code pick the same class whatever it rounds.
- **Saturated candidates.** A random candidate whose probabilities are all
  exactly 0 or 1 is dropped: it shows a fault only if the fault changes
  the class. The edge vectors stay.
- **Boundaries.** For each pair of classes that the candidates decide
  clearly, the first candidates of the two classes span a segment inside
  the range; bisection (30 steps) finds the point where the decision leaves
  the first class; at most `--count` pairs, in the order of the classes.
  These candidates (`BOUNDARY-<n>`) are near ties, where a wrong kernel or
  a wrong conversion most easily flips the class.
- **Goals.** Every class that a candidate decides clearly, and the numeric
  edges of the probabilities (a subnormal probability, a zero probability,
  a near tie, a margin of at most twice the tolerance), are further goals
  of the selection, as the faults and the Relu states. The candidates do
  not search for the numeric edges; the report says which ones they reach.

## Checking the C code: `verify --vectors`

```bash
emx-onnx-cgen verify model.onnx --vectors model_vectors.json
```

checks the C code that `verify` generates (with its code generation
options) against the file, before the file is shipped:

1. The file must belong to the model: its `model.sha256` is the SHA-256 of
   the ONNX file.
2. The testbench is built once and reads its inputs from its input file;
   it runs once per vector, without a reference runtime.
3. Every output element is compared with its expected value: it passes if
   the absolute difference is at most the tolerance of the file. NaN
   matches NaN, an infinity only the same infinity.

The result names the number of vectors, the tolerance, the largest absolute
difference and how many values are bit-identical, e.g. `OK (vectors: 23,
tolerance 1e-5, max abs diff 5.96e-08, bit-identical 34/46)`; on failure
the values outside the tolerance, the worst first in the result. The check
holds for the C compiler that `verify` uses (`--cc`), not for the one of
the test tool.

`--vectors` cannot be combined with `--test-data-dir`, state pairs,
`--per-node-accuracy` or `--verification` other than `global`; each graph
input must be a tensor of the type and the static shape the file gives
for it, so `verify` takes the `--input-dim` options of the file
(`generator.input_dim`). Integer outputs are compared as integers.

## Format

One JSON object (UTF-8):

```json
{
  "format": "emx-onnx-cgen-reference-vectors",
  "format_version": 1,
  "model": {"file": "mlp.onnx", "sha256": "3f9c…"},
  "function": "mlp",
  "parameters": [
    {"name": "features", "direction": "in", "onnx_tensor": "features",
     "dtype": "float32", "shape": [1, 3],
     "range": "[-4.0..4.0]", "range_source": "specified",
     "classes": "[-4.0..-3.1], [-3.0..3.0], [3.1..4.0]"},
    {"name": "probabilities", "direction": "out",
     "onnx_tensor": "probabilities", "dtype": "float32", "shape": [1, 2]}
  ],
  "reference": {"runtime": "onnx-reference", "version": "1.23.2"},
  "tolerance": {"abs": "1e-5", "requirement": "REQ-MLP-API-002"},
  "generator": {"program": "emx-onnx-cgen", "version": "…", "seed": 0,
                "count": 64, "max_faults": 2000, "min_hits": 1,
                "fault_delta": 0.01, "input_dim": [], "real": null},
  "selection": {
    "candidates": 71, "selected": 8, "min_hits": 1,
    "detection": "an output element differs from the fault-free output by more than twice the tolerance",
    "faults": {"kind": "scaled by (1 + 0.01)", "positions": 26,
               "seeded": 26, "unchanged": 0, "failed": 0,
               "detectable": 22, "found": 22},
    "relu_states": {"states": 8, "goals": 8, "reachable": 8, "reached": 8},
    "hold_out": [
      {"kind": "scaled by (1 + 0.001)", "positions": 26, "seeded": 26,
       "unchanged": 0, "failed": 0, "detectable": 19, "found": 17},
      {"kind": "negated", "positions": 26, "seeded": 26,
       "unchanged": 0, "failed": 0, "detectable": 26, "found": 26}
    ]
  },
  "vectors": [
    {
      "id": "EDGE-001",
      "selected_for": "edge: every element 0; finds 2 seeded faults and 4 Relu states, 0 of them no other vector finds",
      "finds": {"faults": 2, "relu_states": 4, "classifier_goals": null,
                "only": []},
      "classification": null,
      "inputs": {
        "features": {"hex": ["0x0p+0", "0x0p+0", "0x0p+0"],
                     "decimal": ["0", "0", "0"]}
      },
      "outputs": {
        "probabilities": {"hex": ["0x1.2e8ba2p-2", "0x1.68ba2ep-1"],
                          "decimal": ["0.295454532", "0.704545438"]}
      }
    }
  ]
}
```

- `format`, `format_version`: an incompatible change of the format raises
  the version. Readers ignore keys they do not know, so that later versions
  can add keys (e.g. the intermediate tensors per node function).
- `model`: the ONNX file the vectors were computed from, with the SHA-256
  of its bytes (the first hash in the field `source_model` of the spec). A
  file for another model is not valid for it.
- `function`: the C name of the model function.
- `parameters`: its tensor parameters in the order of the C signature,
  under their C names (as the API header names them), with the ONNX tensor
  each one carries, the element type (`float32`, `int8`, …, `uint64`) and
  the shape. An input lists its `range` (in the constraint notation of the
  spec), where it comes from (`range_source`, see "Input ranges") and the
  `classes` of its spec metadata (`null` without them); the vectors stay
  inside the range.
- `reference`: the runtime that computed the expected outputs, as
  `--runtime` names it: the one that `verify` uses (`onnx-reference`;
  `onnxruntime` only for models with custom operators), and the version of
  its package.
- `tolerance`: the absolute tolerance (`reference_tolerance_abs`, as the
  model metadata writes it) and the ID of the requirement that states it.
- `generator`: the program, its version, the seed, the number of the
  random candidates, the options of the selection, the `--input-dim`
  options (`input_dim`, as given) and the options of the real inputs
  (`real`: their file with its SHA-256, `--real-count` and
  `--real-per-class`; `null` without `--real`); the same program, model,
  options, real inputs and seed give the same file.
- `selection`: the report of the selection (`null` with `--max-faults
  0`): the number of candidates and of selected vectors, `min_hits`, when a
  vector finds a fault (`detection`), and per kind of fault (`faults` for
  the kind the selection uses, `hold_out` for the others) the initializer
  elements (`positions`), the faults run (`seeded`, the sample), those
  left out (`unchanged`, `failed`), those that a candidate finds
  (`detectable`) and those that a selected vector finds (`found`).
  `relu_states` counts the states, the sampled ones (`goals`), those that
  a candidate reaches and those that a selected vector reaches. With
  `--real`, `real` counts the samples of the file, those outside the range,
  those used and those always selected. For a
  classifier, `classifier` names the classifier output (its C name), the
  number of classes, the saturated candidates dropped, the boundary
  candidates added and per goal (`class rest`, `a near tie`) whether a
  candidate reaches it and whether a selected vector does.
- `vectors`: in a fixed order. `id` is unique in the file: `EDGE-<n>`
  (edges of the specified range), `GEN-<n>` (generated in the range),
  `BOUNDARY-<n>` (on a class boundary of a classifier), `REAL-<n>` (real
  inputs). `selected_for` is a sentence why the vector is in the file; for
  a selected vector it ends with what the vector finds. `finds` (`null`
  without a selection) counts the faults it finds, the Relu states and the
  classifier goals it reaches (`null` for a model that is no classifier),
  and names in `only` those that no other vector of the file finds
  (`w1[0, 2] scaled by (1 + 0.01)`, `h[0, 3] > 0`, `class motion`).
  `classification` (`null` for a model that is no classifier) gives the
  classifier output, the index of the largest probability (`argmax`, the
  first of equal ones), its `label`, the `margin` to the second largest
  (a decimal string as the values) and whether the decision is `clear`;
  a test checks the class only if it is.
  `inputs` holds every input parameter, `outputs` every output parameter.

**Values.** Every tensor is a flat list of its elements in row-major
(C) order, as the parameter's array holds them, as strings. An integer
tensor has only `decimal`, its values as integers (`-128`, `255`). A
`float32` value comes twice:

- `hex`: the exact value as a hexadecimal floating constant
  (`0x1.2e8ba2p-2`, `-0x1p+0`, `0x0p+0`); a C file reads it exactly, with
  the suffix `f` as a `float` constant.
- `decimal`: the value with 9 significant digits (`%.9g`), which reads back
  to the same `float32`.

Both lists write infinities and NaN as `inf`, `-inf` and `nan`. For now
the file holds `float32` and integer tensors with static shapes only;
other element types and dynamic dimensions come with later format
versions. A reader checks `dtype` before it reads the values.

## Design

**Problem.** The unit specification states that the model function
computes the ONNX model within `reference_tolerance_abs`
(`REQ-<P>-API-002`), but names no inputs to test that with. A unit test
tool would have to make up inputs and expected outputs itself, and could
not tell whether its tests notice a wrong result. Reference vectors close
that gap: inputs in the specified range with the expected outputs, chosen
so that together they detect every fault of a given kind that the
tolerance lets them detect, and checked against the generated C before
they are shipped.

**Decision.**

- A command of its own, `vectors`, writes the file from the ONNX model
  alone. It is not part of `compile`, which depends on no runtime;
  `--spec-out` only gets the path (`--reference-vectors`), so the C code
  and the spec stay independent of the vectors (compile/verify parity).
- The expected outputs and the selection come from the runtime of
  `verify` (`onnx.reference`, closer to the ONNX standard; ONNX Runtime
  only for custom operators): one runtime, the same that `verify
  --vectors` compares against.
- The vectors are selected by seeded weight faults: a fault in a weight is
  what a wrong conversion or a wrong kernel shows as, and the selection
  gives a small suite with a reason for each vector.
- `verify --vectors` checks the C code. The file thus depends neither on
  the C code nor on the compiler that checks it; a new C file needs no new
  vectors as long as the model is the same.

**Options considered.**

- Random vectors only: nothing says whether they detect anything, and a
  suite large enough to be safe is too large for a unit test tool (one
  test per vector).
- Coverage of the C code as the goal: most kernels are loops without
  branches on the values; any input reaches full coverage.
- Everything from ONNX Runtime: faster, but the expected outputs would come
  from another runtime than `verify` uses, and the file would ship ORT's
  deviations from the standard.
- ORT for the selection only: fast where `onnx.reference` is slow (large
  convolutions), but two runtimes per run. Only if the selection turns out
  too slow (below).
- `vectors` checks the C code itself: it would need a C compiler, duplicate
  the testbench of `verify`, tie the file to one C file and report a result
  that holds only for its own compiler.

**Open questions.**

- Size limits: how large may a test script of the test tool get? Tests of
  a keyword-spotting CNN have about 2000 values each; a limit would cap the
  number of vectors.
- Speed of `onnx.reference` for the selection of a larger CNN (thousands of
  faults on hundreds of candidates); if too slow, ORT for the selection
  only.
- Tolerance for CNNs: with many summands the deviation of the C code comes
  close to `1e-4`; the model owner justifies the tolerance, `verify
  --vectors` only reports the largest deviation.
- Later extension: the intermediate tensors per node function, so that a
  test tool can test each node function on its own; the format leaves room
  for it.
