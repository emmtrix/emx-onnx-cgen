# Reference vectors for the model function

**Status**: `planned`.

## Problem

The unit specification (`--spec-out`, [`docs/unit-spec.md`](../unit-spec.md))
states that the model function computes the ONNX model within
`reference_tolerance_abs` (`REQ-<P>-API-002`). It names no inputs to test that
with. A unit test tool that imports the spec has to make up the inputs and
the expected outputs itself, and it cannot tell whether its tests would notice
a wrong result.

Reference vectors close that gap: inputs in the specified range with the
expected outputs, chosen so that together they detect every fault of a given
kind that the tolerance lets them detect, and checked against the generated C
before they are shipped. The requirement names the vector file, and the test
tool makes one test of the model function per vector.

A standalone prototype exists outside this repository. It
selects 30 vectors for a small MLP classifier (36 inputs, 4 classes) that
find all 1773 detectable of 1780 seeded weight faults; the tests made from
them pass in a commercial unit test tool. It shows that the procedure works
and which parts are worth the effort; it is not code to copy.

## Decision

A new subcommand `emx-onnx-cgen vectors` writes the vector file from the
ONNX model alone: the expected outputs and the selection come from the
reference runtime that `verify` uses (`--runtime`, default `auto`:
`onnx.reference`, which is closer to the ONNX standard, and ONNX Runtime only
for a model with custom operators), so it neither compiles nor runs C code.
It is not part of `compile`, which depends on neither runtime. `--spec-out` only gets the path of the
file (`--reference-vectors PATH`), so the generated C and the spec stay
independent of the vectors (compile/verify parity).

Checking the C code against the vectors is the job of `verify`: `verify
--vectors FILE` runs the testbench on every vector of the file and compares
with its tolerance. The file thus does not depend on the C code or on the
compiler that checks it, and a new C file needs no new vectors as long as the
model is the same.

`vectors` takes the model, the options that name the C function and its
parameters (`--model-name`), and the vector options. It runs:

1. **Read the spec metadata** of the model input: `range`, `classes`,
   `class_names`; of the model: `reference_tolerance_abs`, `class_labels`
   (`unit_spec/metadata.py`). A model without them needs `--range` and
   `--tolerance`.
2. **Candidates** in the specified range: uniform over the range, uniform
   per input class, per element mixed classes; with `--real FILE` also real
   inputs (those outside the range are dropped). Seeded (`--seed`), so that
   the file is reproducible.
3. **Edge vectors** from the spec: zero or the midpoint, the range bounds,
   the class bounds. They are always selected.
4. **Candidate outputs** from the reference runtime on all candidates, in
   one batch where the model allows a free batch dimension.
5. **Selection** (classifiers and regressors alike): every element of every
   float initializer is scaled by `1 + delta` one at a time (a random sample
   above `--max-faults`); the initializers become graph inputs, so the
   runtime loads the model once and runs it once per fault on the batch of
   all candidates. Greedily take the candidate that finds most of the faults that
   are still open, until every fault the pool finds is found by `--min-hits`
   selected vectors; then drop every vector whose faults the others still
   find (minimality). A hold-out check with fault kinds not used for the
   selection (`× (1 + delta / 10)`, negated) goes into the report.
6. **Write** `<model>_vectors.json`: a header with the sha256 of the model,
   the entry function, the reference runtime and its version, the tolerance
   and the need it comes from, the input range and classes, the seed and
   the selection report; per vector `id` (`EDGE-*`, `GEN-*`, `REAL-*`), the
   input and the expected outputs of step 4 under their C parameter names (from the compiler in-process, as
   `--header-out` names them; no C compiler runs), every value as
   a float32 hex literal and as a decimal with 9 digits, and `selected_for`
   (a deterministic sentence why the vector is in the file, the faults it
   finds and the ones only it finds).

### Options considered

- **Random vectors only, no selection**: simple, but nothing says whether
  they detect anything, and a suite large enough to be safe is too large for
  a unit test tool (one test per vector, a test of a CNN has thousands of
  values).
- **Coverage of the C code as the goal**: most kernels are loops without
  branches on the values, so full coverage is reached by any input and says
  nothing about the numbers.
- **Seeded faults in the weights (chosen)**: a fault in a weight is what a
  wrong conversion or a wrong kernel shows as; the selection gives a small
  suite with a reason for each vector.
- **Everything from ONNX Runtime** (as the prototype does): faster, but the
  expected outputs would come from another runtime than `verify` uses, and
  where ORT deviates from the standard, the file would ship its error.
- **ORT for the selection, the reference runtime for the expected outputs**:
  fast where `onnx.reference` is slow (large convolutions), but two runtimes
  per run and ORT as a dependency for every model. Only if the selection
  with `onnx.reference` turns out too slow (open question).
- **The runtime of `verify` for everything (chosen)**: one runtime, the same
  as `verify --vectors` compares against; ORT only for custom operators.
- **`vectors` checks the C code itself** (as the prototype does): it would
  need a C compiler, duplicate the testbench path of `verify`, tie the file
  to one C file (its hash in the header) and report a result that holds only
  for the compiler it used, not for the one of the test tool.

### Consequences

- `vectors` needs the runtimes of `verify` (onnxruntime only for custom
  operators), but no C compiler.
- The file is as deterministic as the seed and the reference runtime are;
  its header names both.
- Before shipping, a second command checks the C code:
  `verify --vectors FILE`. It reports values outside the tolerance, the
  bit-identical values and the largest deviation for the compiler it runs.
- The test tool needs no knowledge of the model: the spec names the file,
  the file names the C parameters.

## Steps

1. **File format and the spec field.** `docs/reference-vectors.md` with the
   format of the vector file; `--reference-vectors PATH` for `--spec-out`
   writes the field `reference_vectors` on `REQ-<P>-API-002` and declares it
   in the needs schema. Without the option the spec is unchanged. Tests:
   the field and its schema entry, the error without
   `reference_tolerance_abs`.
2. **`vectors` without selection.** Steps 1–4 and 6 above with edge
   vectors and `--count N` random candidates; one float input, float
   outputs. Tests: a small MLP with spec metadata (hand-built in the test),
   the file header, hex and decimal values, reproducibility with the same
   seed.
3. **`verify --vectors FILE`.** Runs the testbench on every vector and
   compares with the tolerance of the file; checks that the file belongs
   to the model (sha256). Tests: the file of step 2 passes, a corrupted
   expected value fails, a file of another model is rejected.
4. **Selection by seeded faults.** Step 5 with `--max-faults`, `--min-hits`,
   minimality and the hold-out report; every Relu state (both signs per
   element, up to a limit) as a further goal; `selected_for` per vector.
   Tests: on the MLP every detectable fault is found by the selection, no
   selected vector is removable, the same seed gives the same file.
5. **Classifiers.** For a model whose output is a Softmax over
   `class_labels`: candidates on class boundaries (bisection between
   candidates of different classes), saturated candidates dropped, numeric
   edges (a subnormal and a zero probability, a near tie), every reachable
   class as a goal; `argmax` and the margin per vector, `argmax` only counted
   where the margin exceeds twice the tolerance.
6. **Real inputs.** `--real FILE` (the format that `--calibration-data`
   will read, see open questions), per predicted class a number of real
   inputs with a clear decision as fixed vectors.
7. **More model shapes.** Several inputs, integer and quantized inputs
   (ranges from scale and zero point), dynamic dims (`--input-dim`).

Per node function (intermediate tensors under their C names, so that a test
tool can test each node function on its own) is a later extension of the
file; the format of step 1 leaves room for it.

## Open questions

- **Format of real data**: the same file as the calibration data of the
  value ranges (`calibrated`, not implemented yet)? `.npz` with one array per
  model input, or the `input_*.pb` sets that `verify --test-data-dir` reads?
- **Size limits**: how large may a test script of the test tool get? The
  prototype estimates 380 000 lines for 89 vectors of a keyword-spotting CNN
  (1970 values per test); a limit would cap `--max-vectors` or the
  intermediates.
- **Speed of `onnx.reference`**: is the selection fast enough with it for
  a CNN (the prototype runs 2000 faults on 300 candidates of a
  keyword-spotting CNN with ORT in 12 minutes)? If not, ORT for the
  selection only (see the options).
- **Tolerance for CNNs**: with many summands the deviation of the C code
  comes close to `1e-4`; the model owner has to justify the tolerance,
  `verify --vectors` only reports the largest deviation.

## References

- [`docs/unit-spec.md`](../unit-spec.md): spec metadata, `REQ-<P>-API-002`.
- `verify` (`src/emx_onnx_cgen/cli.py`) and the testbench
  ([`docs/output-format.md`](../output-format.md)) for `verify --vectors`.
- Design discussion of the unit spec: emmtrix/emx-onnx-cgen#871.
