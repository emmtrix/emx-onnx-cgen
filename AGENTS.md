# AGENTS.md

This repository builds an **ONNX → C compiler** implemented in Python.

This document describes the working conventions for humans and automated agents (e.g., code assistants) contributing to the project.

## Project Goals

- Compile ONNX models into **portable C code** with minimal runtime dependencies.
- Produce **correct-by-comparison** outputs against ONNX Runtime (ORT).
- Keep the compiler architecture **pass-based** (import → normalize → optimize → lower → emit).
- Support reproducible builds and deterministic code generation.
- Maintain high code quality: prioritize clean OO design, avoid code smells, and continuously refactor toward simpler abstractions.

## Related Repositories / References

The directory **`emx-pytorch2c-org/`** serves as a **reference implementation / knowledge base** for ideas, operator coverage, and practical edge cases:

- **`emx-pytorch2c-org/`** is a **Python-based PyTorch → C compiler**.
  *Note:* It may contain **poor design choices / architecture smells**. Use it for concepts, codegen patterns, and testing approaches, but do **not** replicate the design blindly.
- **`emx-ort-test-artifacts-org/`** is an **artifact repository with ONNX Runtime-derived model corpora** used as an additional verification/test source.
  *Note:* Treat it as test data input. Do **not** modify its contents from this repository.

When making architectural decisions, prefer clean and maintainable design even if it diverges from these repositories.

## Repository Structure (expected)

> If folders do not exist yet, create them following these conventions.

- `src/`  
  Python package for the compiler.
- `src/onnx2c/`  
  Main package (or rename to your chosen package name).
- `src/onnx2c/ir/`  
  Internal IR definitions (graph, tensors, types, attributes).
- `src/onnx2c/ir/ops/`  
  IR op dataclasses + validation/inference hooks.
- `src/onnx2c/passes/`  
  Normalization + optimization passes.
- `src/onnx2c/lowering/`  
  Lowering from IR to C-level IR / operator kernels.
- `src/onnx2c/codegen/`  
  C emission (templates + emit logic).
- `src/onnx2c/runtime/`  
  Minimal C runtime support (allocator, tensor struct, operator kernels).
- `templates/`  
  Jinja2 templates for C sources/headers.
- `tests/`  
  Pytest-based tests.
- `tests/models/`  
  Small ONNX models + known-good test artifacts.
- `tools/`  
  Developer scripts (benchmarking, model zoo fetch, etc.).
- `docs/`  
  Design notes, decisions, and architecture docs.
- `docs/plans/`  
  Plans for larger changes that are not done yet (see "Plans").
- `examples/`  
  Example models and compilation pipelines.
- `model-zoo/`  
  Real models from public hubs with a pinned revision, file hashes and the
  compile arguments that work for them (`model-zoo/llms/models.json`); a script
  downloads and compiles them, and the README is generated from the JSON and
  `README.md.in` (edit the text there, not in `README.md`).

## Key Invariants

- **Correctness first:** any optimization must preserve semantics.
- **Deterministic output:** code generation must be stable across runs:
  - stable node ordering
  - stable symbol names
  - stable formatting
- **No hidden state:** passes should be pure functions over IR where possible.
- **Explicit errors:** unsupported ops or ambiguous shapes must raise actionable errors.
- **Compile/verify parity:** `verify` must not feed extra shape information into code
  generation unless the same information is provided explicitly via a CLI option
  that is also available to `compile`.
- **Node origins:** the import stamps every ONNX node with its path
  (`node_paths.py`) before it rewrites the model, and the lowered nodes keep it
  as `origin`. A rewrite that copies a node keeps the path; a rewrite that
  changes what a node computes in place calls `clear_node_path`, because the
  unit specification (`--spec-out`, `docs/unit-spec.md`) states the ONNX
  semantics of the node behind each function. A kernel that computes other
  ONNX nodes as it reads an input (view folding) keeps the path and records
  those nodes (`NodeInfo.folded_inputs`).

## How to Run

### Unit tests

```bash
pytest -q --maxfail=10
```

- If a repository-local virtual environment exists at `.venv/`, always use its
  Python interpreter and tools (for example `.venv/Scripts/python.exe` on
  Windows) instead of a system-wide `python`, `py`, or `pytest`.
- When reporting executed tests, include the test duration (if known) in your feedback.
- Prefer running only targeted tests known to be affected by your changes.
- Skip running tests for documentation-only changes unless explicitly requested.

### Verification (single ONNX model)

To reproduce verification for an ONNX model, use the expectation entry as the
source of truth for CLI arguments:

1. Locate the model's expected error JSON in `tests/expected_errors/` (file
   names are the repo-relative path with `/` replaced by `__`).
2. Read the `command_line` field to capture the exact CLI arguments.
3. Run verification by invoking the CLI with the recorded command line:

```bash
PYTHONPATH=src python -m emx_onnx_cgen <command_line from JSON>
```

The official ONNX backend test models live in the generated, gitignored
`onnx-backend-test-data/` directory (see its `README.md`). pytest assembles it
on startup from the installed onnx package (`onnx-backend-test-data/generate.py`):
the `node/` tests are generated (onnx 1.23 no longer ships them), the other
kinds are copied from the wheel. It requires the installed onnx version to match the `onnx==` pin in
`requirements-ci.txt`. To reproduce an official model's command line outside of
pytest, build it first with `python onnx-backend-test-data/generate.py`.

Do not invoke verification via `python -m emx_onnx_cgen.cli ...`; use
`python -m emx_onnx_cgen ...` or the `emx-onnx-cgen` entry point so the CLI
main function actually runs.

Sanitizers can be controlled via `EMX_ENABLE_SANITIZE` (when set, it overrides `--sanitize`).

Models using the `ImageDecoder` operator decode images in the generated C code.
The backing libraries are selected with `--image-decoder-libs` (default: the
bundled `stb`); JPEG/WebP/TIFF/JPEG2000 test models need
`libjpeg-turbo8-dev`, `libwebp-dev`, `libtiff-dev`, and `libopenjp2-7-dev`
installed (see `.github/workflows/tests.yml`). The per-model library choice is
recorded in `extra_cli_args` of the expectation JSON. The ONNX backend test
suite (`python -m emx_onnx_cgen.onnx_backend`) compares against the ONNX
reference outputs and therefore defaults to the bit-exact library list;
override it with the `EMX_IMAGE_DECODER_LIBS` environment variable.

Do not rely on `--test-data-dir` to change generated code; it is for verification
I/O only. Models that need representative inputs to resolve dynamic shapes must
instead be exported with static shapes.

`verify` takes its reference outputs from `onnx.reference` for models with only
ONNX operators (`--runtime auto`, the default). Where `onnx.reference` is wrong,
the expectation pins `--runtime onnxruntime` in `extra_cli_args` (a test pins
it in its command line, with a comment naming the bug). When you raise the
`onnx==` pin in `requirements-ci.txt`, run these models and tests without the
pin and remove every pin whose bug the new version fixes.

### Golden reference updates

Golden tests compare generated code against reference files. To refresh references
after intentional changes, set `UPDATE_REFS=1` when running tests:

```bash
UPDATE_REFS=1 pytest -q --maxfail=10
```

Every golden C file says in its header what it tests: the model's doc string is
the description. A golden test has a docstring and passes the model through
`describe(model, golden_description)` (`tests/golden_utils.py`, fixture in
`tests/conftest.py`); `assert_golden` rejects a C file without a description.

### Test execution policy

Prefer running targeted single tests while working (e.g., a specific test module or
test case) to keep iteration fast. Run the full test suite with reference updates
enabled when changes impact code generation or test expectations, but it is not
required for every change:

* Run tests only when files under `src/` or `tests/` change.
* Prefer targeted tests over `pytest -q` for routine validation.
* `pytest -q --maxfail=10` alone takes about 2 minutes; rely on the default xdist configuration (`-n auto --dist worksteal`) and avoid disabling it for general runs.

```bash
UPDATE_REFS=1 pytest -q --maxfail=10
```

## Compiler Pipeline (conceptual)

1. **Load ONNX**

   * Validate model
   * Resolve initializers
   * Run ONNX shape inference (best-effort)

2. **Import to IR**

   * Build internal graph representation
   * Normalize attributes and types

3. **Normalize passes**

   * Constant folding
   * Canonicalize patterns
   * Eliminate no-ops / identities
   * Ensure all required shapes/types exist

4. **Optimize passes**

   * Fuse patterns (e.g., Conv+Relu)
   * Layout transforms (optional)
   * Dead code elimination

5. **Lowering**

   * Map IR nodes to C-level kernels or intrinsic ops
   * Produce explicit tensor views / memory model
   * Decide storage (stack/static/global)

6. **Validate/Infer**

   * Validate lowered ops
   * Infer dtypes and shapes

7. **Code generation**

   * Emit `model.c/.h`
   * Emit kernels (or link runtime kernels)
   * Emit weights

8. **Verification**

   * Run ORT and generated code, compare numerically
   * Log max abs/rel error

## Coding Standards

### Python style

* Format: `ruff format` (CI runs it; `black` differs in details)
* Lint: `ruff`
* Prefer type hints (`typing`, `dataclasses`)
* Avoid global mutable state
* Keep functions small and testable

### Design & Architecture (OO)

* Prefer clear, maintainable OO design over cleverness.
* Keep responsibilities small:

  * one module = one concern
  * one class = one responsibility
  * one function = one purpose
* Use composition over inheritance unless inheritance is clearly justified.
* Prefer immutable data structures for IR objects where practical.
* Keep pass interfaces consistent:

  * every pass has a clear input/output contract
  * avoid side effects and implicit global state
* Separate concerns strictly:

  * ONNX parsing/import
  * IR + transformations
  * lowering decisions (memory model, kernels)
  * code generation (pure emission)
  * runtime kernels (C)
* Prefer explicit "context" objects over global configuration:

  * e.g. `CompilerOptions`, `Target`, `DiagnosticContext`

### Code Smells to Avoid

* Long methods/functions (split when complexity grows).
* "God" classes or modules that combine unrelated responsibilities.
* Hidden coupling via globals, singletons, or implicit module-level state.
* Deep inheritance hierarchies.
* Feature envy: methods that operate mostly on other objects’ data.
* Duplicated logic (introduce helpers or shared utilities).
* Unclear naming: prefer descriptive names over abbreviations.
* Tight coupling between passes and codegen or runtime internals.

### Generated kernels: index arrays directly

Kernel parameters are declared as multi-dimensional arrays (`const float input0[N][3][5]`).
Kernels must index them as such, with one loop per axis:

```c
/* do */
for (idx_t i0 = 0; i0 < N; ++i0)
    for (idx_t i1 = 0; i1 < 3; ++i1)
        for (idx_t i2 = 0; i2 < 5; ++i2)
            output[i0][i1][i2] = input0[i0][i1][i2] * scale;

/* don't */
const float *input_flat = (const float *)input0;
float *output_flat = (float *)output;
for (idx_t idx = 0; idx < N * 3 * 5; ++idx)
    output_flat[idx] = input_flat[idx] * scale;
```

* Do not cast tensor parameters to flat pointers, do not address elements through computed
  linear offsets (`base + axis_idx * inner`, `idx += i * stride`), and do not recover axis
  indices from a running linear index with `/` and `%`.
* Why: downstream C compilers and source-level optimizers see the loop structure, the bounds
  and the access pattern only in the nested form; a flat pointer hides them and has to be
  reverse-engineered.
* Dynamic dimensions are no reason to flatten: use their dimension names as loop bounds,
  the parameters are already declared with them.
* Kernels that reduce over a range of axes and then write every element (Softmax, LogSoftmax,
  QLinearSoftmax, Hardmax, LpNormalization) use `AxisLoopNest` (`src/emx_onnx_cgen/ir/axis_loops.py`) and
  the `loops` macro of `templates/axis_loops.c.j2`; reuse them instead of new loop code.
  Kernels that visit every output element once (elementwise ops, Expand, Tile, Transpose,
  Reshape, Gather, the MatMul family, the quantize ops, ConstantOfShape, ScatterND, the
  outer loops of the reductions, the state reset) use `ElementLoopNest` from the same
  module. In both, a static axis of extent 1 gets no loop and the subscript `0`; a dynamic
  axis keeps its loop. Concat and Split copy their parts with `ConcatPart`, which does the
  same. Kernels with their own loop code are legacy: convert one to these helpers when you
  change it.
* A rank-0 tensor is a C scalar: the kernel takes an input by value (`const float scale`)
  and writes an output through a pointer (`*output = ...`). Declare the tensor parameters
  with `Emitter.tensor_param` (`TensorParam`, `src/emx_onnx_cgen/ir/tensor_param.py`), refer
  to elements with `TensorParam.ref`, and set `OpBase.__scalar_rank0__`. Kernels that build
  their declarations with `param_array_suffix` keep rank 0 as `[1]` and are legacy: convert
  one when you change it. Rank-0 temporaries on the stack and inline weights are C
  scalar variables too; the model function passes their value to a scalar parameter and
  their address (`&tmp`) to an array parameter, the type the `[1]` array decays to.
* Exceptions only where ONNX itself defines a flattened view (e.g. Compress/Unique without
  `axis`, or a Reshape that regroups axes on both sides, `[6, 4]` to `[4, 6]`) or for
  sequence/string storage. Keep such a cast local and comment why it is needed. A Reshape
  that merges or splits axes loops over the finer axes and computes the subscript of the
  coarser one (`output[i0][j1 * 4 + j2] = input0[i0][j1][j2]`, `ReshapeLoopNest`).
* Existing kernels with flat pointers are legacy: convert a kernel when you change it, in a
  separate commit with golden reference updates.

### Generated kernels: write outputs only

A kernel writes every element of an output once and does not read it back. Intermediate
values go to locals, e.g. Softmax keeps `exp()` in a local array over the reduced axes and
writes `output[i0][i1] = exp_values[i1] / sum`.

* Why: test tools such as TESSY derive the direction of a parameter from its accesses. An
  output that is read becomes in/out, and every test then needs input values for it.
* Exceptions only where the op itself updates a buffer: ScatterElements/ScatterND start
  from a copy of `data`, and GroupQueryAttention appends the new rows to the KV cache in
  `present_key`/`present_value` and attends over them (a state that is aliased with its
  past input is in/out anyway, and a local copy of the new rows is too large in prefill).
* An elementwise kernel that `--tensor-views multi-write` lets write its output into the
  variable of an input has one in/out parameter for both; it reads each element before
  it overwrites it. The emitter does this (`in_place.py`); a kernel needs no code of its
  own for it.
* With `--tensor-views multi-write` the kernel that computes a part of a Concat writes
  only its part of the Concat output, and the Concat kernel only the other parts
  (`place_concat_parts`); each still writes its elements once and reads none of them.
* Ops that scatter into the output (ConvTranspose, Col2Im) gather instead: per output
  element, loop over the contributing inputs in the original order so the sum is
  bit-identical.

### Error handling

* Prefer explicit custom exceptions:

  * `UnsupportedOpError`
  * `ShapeInferenceError`
  * `LoweringError`
  * `CodegenError`
* Error messages must include:

  * op type
  * node name (if any)
  * input/output shapes (if known)
  * hint to fix (e.g., “run onnxsim” or “export with static shapes”)

### Logging

* Use Python `logging` (no prints in library code).
* Default level: INFO.
* Provide debug dumps behind flags.

## Code comments

- Add comments only where they add durable value: intent/why, invariants/assumptions, non-obvious trade-offs, external constraints/workarounds.
- Do not comment obvious code or restate what the code already shows. Keep comments brief and keep them updated when changing related code.

## Testing Guidelines

### Requirements for new features

* Every new operator/kernel requires:

  * at least one unit test
  * at least one ORT comparison test
  * edge cases (broadcasting, padding, axis, negative indices, etc.)

### Test model sources

* Keep test ONNX models small.
* Prefer:

  * hand-constructed graphs
  * ONNX Model Zoo models only for integration tests (optional)

## Performance Guidelines

* Avoid Python-level tensor computations in hot paths except for:

  * constant folding
  * verification
* In C runtime:

  * prefer contiguous memory layouts
  * avoid dynamic allocations unless explicitly enabled
* Any performance optimization must include a benchmark or profiling note.

## Documentation Expectations

* Any major design change needs a short note in `docs/`:

  * motivation
  * alternatives considered
  * decision
  * consequences
* Public-facing usage should be documented in `README.md`.

### Plans

Plans for larger changes that are worked on later live in `docs/plans/`, one
Markdown file per plan (format in `docs/plans/README.md`). A design note for
work that is not implemented yet is such a plan.

* Before starting larger work, check `docs/plans/` for an existing plan and
  follow it.
* Record a new larger plan or a deferred follow-up there instead of only in a
  chat or a PR description. Open points of a PR are only what that PR still
  lacks before it can be merged.
* A plan lists only the work still to do: delete a finished step instead of
  marking it done, and delete the plan when it is done. What stays valid (the
  design, the usage) moves to `docs/`, `README.md` or code comments in the PR
  that implements it.

## Contribution Workflow

* Keep PRs focused and small.
* Every PR gets an agentic code review (e.g. `/code-review` in Claude Code)
  before it is ready for human review. Until the review has run and its
  findings are fixed or explicitly answered in the PR, the PR stays a draft
  (`gh pr create --draft`); mark it ready with `gh pr ready` afterwards.
* For any change affecting output C code:

  * include golden snapshot updates (if applicable)
  * run ORT comparison tests
* Prefer descriptive commit messages:

  * `passes: fold constants for Add/Mul`
  * `codegen: stable symbol naming`
  * `runtime: add Conv2D kernel (NHWC)`

## Creating a Release

Releases are published on GitHub and use `vMAJOR.MINOR.PATCH` tags (e.g. `v1.3.4`).
Publishing the release triggers two workflows:
* `release` publishes the wheel to PyPI and attaches its SBOM.
* `release-bundles` runs `linux-release` and `windows-release`, then attaches
  * the binary assets `emx-onnx-cgen-linux-amd64.tar.gz` and
    `emx-onnx-cgen-windows-amd64.zip`,
  * the combined `emx-onnx-cgen-bundles.tar.gz`,
  * an SBOM (`*.cdx.json`) for each of them.

Steps:

1. **Pick the version.** Bump from the latest tag (`git tag --sort=-creatordate | head -1`):
   * PATCH for bug fixes / coverage improvements,
   * MINOR for new user-facing features or a default-behavior change,
   * MAJOR for breaking changes.
2. **Determine the change range.** Fetch first, then list commits since the last tag:

   ```bash
   git fetch --tags origin
   git log <last-tag>..origin/main --oneline --no-merges
   ```

   Release from `origin/main`, not a stale local `main`.
3. **Write the notes** (English; see prior releases via `gh release view <tag>`):
   * Lead with the single most important change as a `### 🎯 Highlight` section.
   * Group the rest under `### ✨ New features`, `### 🐛 Correctness fixes`,
     `### 🔧 Import & shape inference`, etc. Reference each PR as `(#NNN)`.
   * Summarize impact (e.g. coverage numbers) rather than restating commit bodies.
   * End with `**Full Changelog**: .../compare/<prev>...<new>`.
4. **Tag and push** (use the resolved `origin/main` SHA so the tag is exact):

   ```bash
   git tag -a vX.Y.Z <origin/main-sha> -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```
5. **Create the release** from the existing tag (do not pass `--target`; the tag
   already pins the commit):

   ```bash
   gh release create vX.Y.Z --title "vX.Y.Z" --notes-file <notes.md>
   ```
6. **Verify the asset builds** were triggered: `gh run list --limit 5` should show
   the `release` and `release-bundles` workflows in progress for the tag.

## Agent Instructions (for automated assistants)

When acting as an agent in this repo:

1. **Do not introduce new dependencies** without a clear need.
2. **Do not change code generation output formatting** unless necessary.
3. Maintain determinism:

   * stable ordering, stable naming
4. If unsure about semantics, prefer correctness and add a TODO + test.
5. Always propose refactorings when they improve:

   * readability
   * testability
   * separation of concerns
   * determinism
6. Detect and call out common code smells (see above) and suggest concrete improvements.
7. Prefer incremental refactorings:

   * keep PRs small and mechanical
   * preserve behavior and determinism
   * add tests before/with refactoring when needed
8. When adding new functionality, keep the design extensible:

   * avoid hardcoding operator names and special cases
   * prefer registries / dispatch tables for op lowering and kernels
9. When adding a new operator, clarify the operator semantics first.
10. If the architecture starts drifting, propose a short design note in `docs/` with:
* problem
* options
* recommendation
11. Do not let verification-only inputs change generated code implicitly. Do not
    make `compile` or `verify` read `input_*.pb` files for code generation.
    Models that require representative inputs to resolve dynamic shapes should
    fail with a clear error and must be re-exported with static shapes.
12. Operator specifications come from the installed onnx package (pinned in
    `requirements-ci.txt`). `<onnx>` below is its directory, printed by
    `python -c "import onnx, pathlib; print(pathlib.Path(onnx.__file__).parent)"`
    (e.g. `.venv/Lib/site-packages/onnx` on Windows). Prefer:
    * `python tools/onnx_op_spec.py <OpName>` for the current operator spec
      (doc, inputs, outputs, attributes, type constraints).
    * `python tools/onnx_op_spec.py <OpName> --all-versions` for versioned
      operator specs (e.g., Slice-13).
    * `<onnx>/defs/**/defs.cc` or `<onnx>/defs/**/old.cc` for the schema source
      and historical documentation strings.
    * `<onnx>/reference/ops/` for the numpy reference implementations.
    * Use ripgrep (`rg -n "<OpName>" <onnx>/defs`) to locate the relevant sections.
13. When implementing min/max selection in templates, use scalar min/max helpers
    from the scalar function registry instead of `if`-based comparisons.
14. Do not modify submodule contents or the installed onnx package.
15. After creating or updating a pull request, re-check the PR title and
    description for accuracy and completeness.
16. Open every pull request as a draft. Run an agentic code review of the
    PR's diff, fix the findings (or explain in the PR why one is not fixed),
    and only then mark it ready for review. Stacked PRs are reviewed one by
    one. A PR that gets substantial new commits after the review is reviewed
    again.

## Adding an operator (checklist)

When adding support for a new operator:

1. **Specification:** read and understand the ONNX operator spec
   (`python tools/onnx_op_spec.py <OpName>`, see Agent Instructions 12).
2. **Lowering:** add a `register_lowering()` handler in `src/onnx2c/lowering/` that validates shapes/dtypes and returns a new op dataclass.
   A contrib op passes its domain (`register_lowering("Foo", domains=(MICROSOFT_DOMAIN,))`);
   add a rule to `contrib_shape_inference.py` so that its output types flow to the
   ops behind it in models without `value_info` (`docs/contrib-ops.md`).
   The rule is needed even when the export declares the op's output:
   `--input-dim` drops intermediate `value_info` with unnamed or `unk__` dims
   for re-inference, and only the rule can type such an output again.
3. **Codegen:** add a new op dataclass + rendering path in `src/onnx2c/codegen/c_emitter.py` and a matching template in `templates/`. The kernel indexes its arrays directly, without flat pointers (see "Generated kernels: index arrays directly").
   If the kernel stays correct when an input field and the output are the
   same buffer (each element is read before it is written), override
   `OpBase.in_place_input_fields`; state aliasing (`docs/state-aliasing.md`)
   only accepts a node that reads and writes a state buffer if it does, and
   for an elementwise op `--tensor-views multi-write` (the default) lets it
   write its output into the variable of such an input (`docs/tensor-views.md`).
   Kernels read their inputs through views by default, so that a Transpose
   in front of them folds into the kernel (`OpBase.view_input_fields`,
   `docs/tensor-views.md`): read every input only through `TensorParam.ref_at`
   or `CEmitterCompat.matmul_index_exprs`, take its shape from `input_views`,
   and add a case to `_VIEW_CASES` in `tests/test_tensor_views.py`. An op
   whose kernel cannot sets `__reads_views__ = False`; one that reads only
   some inputs through views overrides `view_input_fields`. An op that only
   moves data (every output element is one input element, as in Slice or
   Unsqueeze) implements `OpBase.output_views`, so that it folds into the
   kernels that read it. A kernel that can read a dequantizing view
   (`TensorView.value_map`, DequantizeLinear with a constant scalar scale)
   overrides `OpBase.reads_value_view`, declares that parameter with the
   type of the source and wraps every read in `TensorView.read`. A kernel
   that writes its output only through
   `TensorParam.ref_at` of a parameter declared with its output view, and
   loops over the shape of that view (`output_views`), may override
   `OpBase.view_output_fields`, so that `--tensor-views multi-write` places
   its output in a Concat output; add a case to `_WRITE_CASES` in
   `tests/test_tensor_views_multi_write.py`. A
   growing state (a KV cache appended with Concat) is a buffer declared with
   its capacity and read up to its length; a kernel reads it if it reads that
   input through views, or if it is listed in `_CAPACITY_VIEW_READERS`
   (`state_aliasing.py`: kernels that do not read views but index with one
   subscript per axis). An op that
   appends to a growing state (Concat, GroupQueryAttention) implements
   `OpBase.appends_to_state` and `OpBase.with_state_prefix` (and
   `OpBase.keeps_state_input` if it may rewrite rows of the state input). If an
   integer input is used as an index without a bounds check, declare its
   valid range in `OpBase.index_input_bounds` so testbenches stay in bounds;
   ops that only copy values report their data input in
   `OpBase.value_source_inputs` so such bounds reach the graph input.
4. **Runtime evaluator:** implement the op in `src/onnx2c/runtime/evaluator.py` for verification/constant folding.
5. **Tests:** add at least one unit test and one ORT comparison test.
6. **Reference updates:** refresh `tests/expected_errors/**.json` and regenerate `OFFICIAL_ONNX_FILE_SUPPORT*.md` via `UPDATE_REFS=1 pytest -q`.
7. **Golden C file:** every operator marked ✅ in `SUPPORT_OPS.md` needs one;
   `tests/test_golden_operators.py` fails otherwise. Either add a hand-written case
   to `OP_GOLDEN_CASES` in `tests/test_golden_ops.py` (with a description of
   the model for the header of the golden file), or run
   `UPDATE_REFS=1 pytest -q tests/test_golden_operators.py`. That picks a verified
   ONNX file for the operator (`tests/golden/operators/manifest.json`) and writes
   `tests/golden/operators/<operator>.c`.
8. **Unit spec (optional):** a requirement template in
   `src/emx_onnx_cgen/unit_spec/op_templates.py` (Conv and pooling in
   `pooling_templates.py`, the reductions in `reduction_templates.py`,
   Reshape, Transpose and Concat in `layout_templates.py`, the
   quantization ops in `quantize_templates.py`)
   gives the op's ONNX semantics for the concrete shapes in `--spec-out`
   (`docs/unit-spec.md`);
   write it from the ONNX spec, not from the kernel. Every rule of the
   spec (template, interval, zonotope and class rule) declares the
   attributes it handles at its registration, and the op's schema version
   goes into `REVIEWED_VERSIONS` (`unit_spec/coverage.py`; a contrib op's
   schema from onnxruntime into `RUNTIME_SCHEMAS`). If the kernel calls
   scalar helpers (`ref_scalar_*`), declare what it passes to them in
   `OpBase.helper_calls` (`ir/helper_calls.py`) so that their arguments get
   ranges. If the kernel adds a sum in a fixed order, declare it in
   `OpBase.accumulation_order`; if it writes an output element more than
   once or reads it back (the exceptions of "Generated kernels: write
   outputs only"), override `OpBase.writes_outputs_once`. If the op
   changes its behavior at a value of an input (Relu at 0, Clip at its
   limits), register a class rule in `src/emx_onnx_cgen/unit_spec/classes.py`.

## Maintaining this document (AGENTS.md)

This file is part of the project’s contract.

Update `AGENTS.md` when:
- the repository structure changes (new top-level folders, renamed packages)
- the compiler pipeline changes (new major phases or invariants)
- coding standards or tooling decisions change (`ruff`, `black`, test strategy, etc.)
- new supported targets/constraints are added (dynamic shapes, quantization, new runtimes)
- recurring confusion appears in PR reviews (add clarifying rules)
- an agent repeatedly makes the same mistake (add an explicit guardrail)

Rules for updating:
- Keep changes small and specific.
- Include the rationale in the commit/PR description.
- Prefer adding explicit examples over vague guidelines.
- Do not add rules that are not enforced or not useful.
- If a new rule conflicts with existing rules, resolve the conflict in `AGENTS.md` as part of the same change.

Agents:
- If you encounter ambiguity not covered by this document, propose an update to `AGENTS.md`.
- If your change introduces new conventions, update this file in the same PR.
- If you need the operator reference implementation or schema details, use
  `python tools/onnx_op_spec.py <OpName>` or look in `<onnx>/defs/**/defs.cc`,
  `<onnx>/defs/**/old.cc` and `<onnx>/reference/ops/` of the installed onnx
  package (see Agent Instructions 12).

## Security / Safety

* Do not execute untrusted ONNX models from unknown sources.
* Avoid shelling out to external tools in the compilation path.
* Generated C code should not include:

  * filesystem I/O
  * network I/O
  * dynamic loading
  * `memset` or `memcpy`
