# Verification

`emx-onnx-cgen verify` compiles a model together with a testbench, builds and
runs it, and compares what the generated code computes with a reference
runtime (see "Reference runtime" below). The steps are listed in the README
(["How verification works"](../README.md#verify)).

There are three verification modes:

- `--verification global` (default) compares the model outputs.
- `--verification segmented` compares the model outputs, but the reference
  takes the generated code's values behind every rounding-sensitive node.
- `--verification local` checks every node on its own inputs.

## Reference runtime

`--runtime` selects what computes the reference outputs when the test data
provides none:

- `auto` (default) uses the ONNX reference implementation (`onnx.reference`)
  if every operator the model uses belongs to a domain that ONNX defines
  (`ai.onnx`, `ai.onnx.ml`, `ai.onnx.preview.training`), and ONNX Runtime
  otherwise. ONNX defines its own operators, and its backend test outputs
  come from the reference implementation; operators of other domains, such as
  `com.microsoft`, are defined by ONNX Runtime. Operators in subgraphs and in
  the bodies of model-local functions count; an opset that is imported but
  not used does not. If the reference implementation fails on the model (an
  operator or type it does not implement), `auto` runs ONNX Runtime instead
  and says so.
- `onnxruntime` always uses ONNX Runtime.
- `onnx-reference` uses the reference implementation, and ONNX Runtime for
  models with operators outside the ONNX domains. A failure of the reference
  implementation fails the verification.

The expectation records the runtime that ran (`ORT` or `ONNXRef` in
`verification_mode`).

### Models pinned to ONNX Runtime

The reference implementation of the pinned onnx version (`requirements-ci.txt`)
computes some operators wrongly. Models that hit such a bug pin
`--runtime onnxruntime`, in `extra_cli_args` of their expectation or in the
command line of their test:

| Bug in `onnx.reference` (onnx 1.23.2) | Upstream | Models |
| --- | --- | --- |
| `LRN` sums over the batch axis instead of the channels | fixed on main (onnx/onnx#8331) | `light_bvlc_alexnet`, `light_inception_v1`, `light_vgg19`, `light_zfnet512` |
| `BatchNormalization`-9 always uses the batch statistics | onnx/onnx#8442 | `light_densenet121`, `light_resnet50` |
| `Softmax`/`Hardmax` before opset 13 ignore the coercion to 2D and the default `axis=1` | onnx/onnx#8607 | `light_squeezenet`, `hardmax_legacy_axis_dynamic_batch` |
| `StringNormalizer` drops every empty string, not only the stopwords | not reported | `test_runtime_sized_string_heap_temp_holds_whole_strings` (`tests/test_golden.py`) |

Operators the reference implementation lacks need no pin, since `auto` falls
back to ONNX Runtime: `DequantizeLinear` before opset 19 (onnx/onnx#8970) in
`micro_kws_m_qdq` and `micro_kws_m_static_qdq`.

Where the specification leaves the precision open, the generated code follows
ONNX Runtime. `QLinearConv` requantizes in float32 like ONNX Runtime, while
the reference implementation computes the scale product in float64 and can
round a value the other way; the tests in `tests/test_explicit_padding.py`
therefore verify against ONNX Runtime.

`light_resnet50` may stay pinned after the fix: its constant weights make all
1000 logits equal at about 1e19, and the reference's float32 `Gemm` (numpy
with OpenBLAS) rounds some of them differently, which the final `Softmax`
amplifies.

When the onnx pin is raised, run these models without the pin and remove the
pins whose bug is fixed, together with their table rows.

## Comparing values

The same rules apply to model outputs, intermediate tensors and single nodes:

- `float16`, `bfloat16`, `float32` and `float64` values are compared by
  their ULP distance in their own type. Differences up to `--atol-eps` times
  the machine epsilon of the type count as equal (this keeps values near zero
  from producing huge ULP numbers). A tensor fails if its largest ULP distance
  is above `--max-ulp` (default 100). The same limit is much looser for the
  narrow types: 100 ULP are about 10 % relative error in `float16` (11-bit
  significand) and up to about 78 % in `bfloat16` (8 bits). The absolute
  tolerance is coarse there too: with `--atol-eps 1`, values that differ by
  less than about 0.001 (`float16`) or 0.0078 (`bfloat16`) count as equal. The
  result reports the actual maximum; pass a smaller `--max-ulp` or
  `--atol-eps` to check these types more tightly.
- Integers, booleans and the float8/float4 types must match exactly; the
  largest absolute difference is reported.
- Strings and other non-numeric values must match exactly.

## Global verification

The default. The reference runtime runs the whole model on the testbench
inputs, and each model output is compared with what the generated code
computed. On a failure verify prints the worst element (output, producing
node, index, both values).

`--per-node-accuracy` exposes every intermediate tensor as an extra output of
both implementations, compares each one and prints the error per node. It
then ranks suspects: failing nodes none of whose inputs come from a failing
node, ordered by how many failing nodes depend on them. Failing
rounding-sensitive nodes are listed separately (see below), because there a
small input difference can change the result.

A difference early in the graph travels through every node behind it, so a
correct kernel can fail the global comparison (see the design note below).
When the global comparison fails, verify therefore names the
rounding-sensitive nodes the worst output depends on and points to
`--verification segmented` and `local`. The result stays a failure.

## Segmented verification

`--verification segmented` cuts the model at its rounding-sensitive nodes
(see below) and verifies the segments between them:

- it exposes every intermediate tensor of the generated code (as
  `--per-node-accuracy` does) and runs the model once;
- it runs the model without the cut nodes in ONNX Runtime once; the outputs
  of the cut nodes become inputs, fed with the generated code's values. A
  value that a `DynamicQuantizeLinear` rounds the other way therefore does
  not change the nodes behind it;
- it compares the inputs of the cut nodes and the model outputs as described
  above. A difference accumulates within a segment, from one cut node to the
  next, so a kernel that drifts over many nodes still fails;
- it checks each cut node on its own as local verification does, with the
  rounding-tie tolerance;
- a rounding-sensitive node whose outputs the generated code does not compute
  (a folded constant) stays in its segment, and so does a `Cast` from an
  integer. A cut node that ONNX Runtime cannot check on its own is put back
  into its segment and the segments run again, so its value is never passed
  on unchecked; the result names these nodes.

The result names the number of cut nodes and compared tensors and the largest
differences; a failure names the first tensor out of tolerance and the node
that computes it. Without rounding-sensitive nodes the mode compares the
model outputs like the global one.

## Local verification

`--verification local` checks every node of the model on its own:

- it exposes every intermediate tensor of the generated code (as
  `--per-node-accuracy` does) and runs the model once;
- it runs each top-level ONNX node in ONNX Runtime as a model of its own
  (`--runtime` only selects the global reference). Its
  inputs are the generated code's values; inputs the generated code does not
  compute (folded constants such as a `Shape`) come from the local run of
  their producer, initializers stay initializers, and the free variables of
  `If`/`Loop` bodies become inputs;
- it compares each output of the node as described above;
- it tolerates two kinds of differences that are no kernel errors. They are
  reported, not counted as failures:
  - **rounding tie:** an integer output of a rounding-sensitive op off by at
    most its tie tolerance. With the same inputs a kernel may still compute
    `x / scale` in another order than ONNX Runtime and round a value on a .5
    boundary the other way;
  - **accumulation order:** a float `MatMul` whose difference stays within
    `K * eps * (|A| @ |B|)`, the error bound of summing `K` products in any
    order. Near zero such a difference is many ULP (SmolLM2's `lm_head`:
    94848 ULP) although both results are equally good;
- it lists nodes ONNX Runtime cannot run on their own as not checked and
  names their number in the result; it fails if no node could be checked;
- it still prints the global result of the model outputs ("Model outputs (not
  used for the result)"), so the size of a grown difference stays visible.

Like `--per-node-accuracy`, segmented and local verification cannot be
combined with `--state-pair`: verify the model with `--no-state-pairs` and the past state as
an explicit input (`--test-data-dir` with a later step).

## Rounding-sensitive operators

`src/emx_onnx_cgen/sensitive_ops.py` lists the operators whose result jumps
when an input moves by a rounding error, each with a reason and a tie
tolerance:

| Kind | Operators | Tie tolerance |
|---|---|---|
| rounding | `Round`, `Floor`, `Ceil`, `Cast` (from a float only) | 1 |
| quantizing | `QuantizeLinear`, `DynamicQuantizeLinear` | 1 |
| requantizing | `QLinearConv`, `QLinearMatMul`, `com.microsoft` `QGemm`, `QLinearAdd`, `QLinearMul`, `QLinearSoftmax` | 1 |
| selecting | `ArgMax`, `ArgMin`, `TopK`, `Hardmax` | 0 |
| comparing | `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `Equal` | 0 |

Global verification uses the registry for its hints, segmented verification
for its cut points, and segmented and local verification for the rounding-tie
tolerance.

## Design note: local verification

### Problem: differences that grow

The global comparison runs the whole model in both implementations. A small
difference early in the graph travels through every node behind it. In float
models it mostly stays small. In quantized models it does not:
`DynamicQuantizeLinear` rounds `x / scale` to an integer, and a value that lies
on a rounding boundary moves by one when its input differs by one ULP. The
integer matrix multiply behind it then differs by the weights of that row, and
the difference grows through the following layers.

SmolLM2-360M (int8) shows this in a decode step with a KV cache:

- `--per-node-accuracy` finds the first difference above `--max-ulp` in the
  attention `Softmax` of layer 0 (116 ULP, a different `exp` rounding).
- In layer 3, a `DynamicQuantizeLinear` rounds one value the other way (abs
  diff 1); the `MatMulInteger` behind it differs by 29.
- The logits differ by up to 0.8, and greedy decoding still picks the same
  tokens except at near ties.

All kernels are correct; the global comparison fails anyway (max ULP 2.1e9).
The first decode step (one token, so the softmax is exactly 1) matches to
6e-5. Local verification passes: 3825 nodes checked, 10 `MatMul` outputs
tolerated as accumulation order. Segmented verification cuts at 196 nodes and
compares 262 tensors. With the default tolerances 30 of them fail, mostly the
attention outputs in front of the quantization of `o_proj` (up to 10240 ULP:
the different `exp` rounding of the `Softmax` and the summation order of the
`MatMul` behind it, near zero). All 262 stay below about 1.2e-4 absolute and
pass with `--atol-eps 1000`, while the global comparison still fails with
that tolerance.

### Options

1. **Larger tolerances.** Hides real kernel errors of the same size.
2. **Higher-precision reference.** Does not help: both implementations are
   allowed to round differently, and the quantization still flips.
3. **Compare at the output level** (top-1 token, cosine similarity of the
   logits). Useful for language models, but it says nothing about which
   kernel is wrong when one is.
4. **Check every node on its own inputs** (chosen). A difference coming from
   earlier nodes does not count again; a kernel that computes something else
   shows up exactly at its node.
5. **Feed the generated values only behind the rounding-sensitive nodes**
   (chosen as well, `--verification segmented`). The jumps stop there, while
   the float differences between them still add up as in the global
   comparison.

### Decision

`--verification local` and `--verification segmented` as described above,
next to the unchanged global default. Local verification names the node that
computes something else; segmented verification also catches a drift over
many nodes and needs one reference run instead of one per node.

### Consequences

- One ONNX Runtime session per node: slower than the global comparison
  (seconds to a few minutes for models with thousands of nodes).
- Not combinable with `--state-pair`.
- A kernel that stays within the tolerance at every node but drifts over many
  nodes passes locally; the global and the segmented comparison still show
  such a drift.
- A segment ends only at a rounding-sensitive node. Float differences that
  grow without one (a long chain of `exp` and divisions) fail the segmented
  comparison like the global one; use local verification to see whether a
  single kernel causes them.
- Ops whose result depends on the whole input distribution (e.g. a
  `DynamicQuantizeLinear` scale) are checked on the generated code's input,
  so they cannot hide a difference in that input; the producer of the input
  is checked separately.
