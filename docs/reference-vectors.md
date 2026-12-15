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
emx-onnx-cgen vectors model.onnx --model-name mlp --count 16 --seed 0
```

writes `model_vectors.json` (`-o` for another path) from the ONNX model
alone:

1. It reads the spec metadata: the `range` and `classes` of the graph input
   and the model's `reference_tolerance_abs`. A model without them needs
   `--range [LOW..HIGH]` and `--tolerance`; an option that contradicts the
   metadata is an error.
2. It compiles the model in-process for the C names of the function and its
   parameters (`--model-name`, as for `compile`); no C compiler runs.
3. Edge vectors, every element the same value: 0 (or the midpoint of a
   range without 0), the range bounds and the class bounds, each value
   once (the nearest `float32` inside the range).
4. `--count` random vectors, seeded with `--seed`: in turn uniform over the
   range, uniform over each class and per element over a random class.
5. The expected outputs come from the reference runtime of `verify`
   (`--runtime`, default `auto`).

For now the model needs one `float32` input with a static shape and
`float32` outputs, and the vectors are not selected (`selection` is
`null`). The selection and further model shapes are planned in
[`plans/reference-vectors.md`](plans/reference-vectors.md).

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
`--per-node-accuracy` or `--verification` other than `global`; the graph
inputs must be `float32` tensors.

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
     "range": "[-4.0..4.0]",
     "classes": "[-4.0..-3.1], [-3.0..3.0], [3.1..4.0]"},
    {"name": "probabilities", "direction": "out",
     "onnx_tensor": "probabilities", "dtype": "float32", "shape": [1, 2]}
  ],
  "reference": {"runtime": "onnx-reference", "version": "1.23.2"},
  "tolerance": {"abs": "1e-5", "requirement": "REQ-MLP-API-002"},
  "generator": {"program": "emx-onnx-cgen", "version": "…", "seed": 0,
                "count": 16},
  "selection": null,
  "vectors": [
    {
      "id": "EDGE-001",
      "selected_for": "edge: every input element 0",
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
  each one carries, the element type and the shape. An input lists the
  `range` and `classes` of its spec metadata in the constraint notation of
  the spec (`null` without them); the vectors stay inside the range.
- `reference`: the runtime that computed the expected outputs, as
  `--runtime` names it: the one that `verify` uses (`onnx-reference`;
  `onnxruntime` only for models with custom operators), and the version of
  its package.
- `tolerance`: the absolute tolerance (`reference_tolerance_abs`, as the
  model metadata writes it) and the ID of the requirement that states it.
- `generator`: the program, its version, the seed and the number of the
  random vectors; the same program, model, options and seed give the same
  file.
- `selection`: the report of the selection of the vectors; `null` while
  the vectors are not selected.
- `vectors`: in a fixed order. `id` is unique in the file: `EDGE-<n>`
  (edges of the specified range), `GEN-<n>` (generated in the range),
  `REAL-<n>` (real inputs). `selected_for` is a sentence why the vector is
  in the file. `inputs` holds every input parameter, `outputs` every output
  parameter.

**Values.** Every tensor is a flat list of its elements in row-major
(C) order, as the parameter's array holds them. Each value comes twice, as
strings:

- `hex`: the exact value as a hexadecimal floating constant
  (`0x1.2e8ba2p-2`, `-0x1p+0`, `0x0p+0`); a C file reads it exactly, with
  the suffix `f` as a `float` constant.
- `decimal`: the value with 9 significant digits (`%.9g`), which reads back
  to the same `float32`.

Both lists write infinities and NaN as `inf`, `-inf` and `nan`. For now
the file holds `float32` tensors with static shapes only; other element
types and dynamic dimensions come with later format versions.
