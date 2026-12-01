# Local verification

`verify --verification local` checks every node of a model on its own: the
node runs in ONNX Runtime, fed with the values that the generated code
computed for its inputs, and only that node's outputs are compared with what
the generated code computed. The default, `--verification global`, compares
the model outputs with the reference runtime.

## Problem: differences that grow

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

All kernels are correct; the global comparison fails anyway. The first decode
step (one token, so the softmax is exactly 1) matches to 6e-5.

## Options

1. **Larger tolerances.** Hides real kernel errors of the same size.
2. **Higher-precision reference.** Does not help: both implementations are
   allowed to round differently, and the quantization still flips.
3. **Compare at the output level** (top-1 token, cosine similarity of the
   logits). Useful for language models, but it says nothing about which
   kernel is wrong when one is.
4. **Check every node on its own inputs** (chosen). A difference coming from
   earlier nodes does not count again; a kernel that computes something else
   shows up exactly at its node.

## Decision

`--verification local`:

- exposes every intermediate tensor of the generated code (as
  `--per-node-accuracy` does) and runs the model once;
- runs each top-level ONNX node in ONNX Runtime as a model of its own (also
  with `--runtime onnx-reference`, which only selects the global reference). Its
  inputs are the generated code's values; inputs the generated code does not
  compute (folded constants such as a `Shape`) come from the local run of
  their producer, initializers stay initializers, and the free variables of
  `If`/`Loop` bodies become inputs;
- compares each output with `--max-ulp` (floats) or exactly (integers);
- tolerates two kinds of differences that are no kernel errors. They are
  reported, not counted as failures:
  - **rounding tie:** an integer output of a rounding-sensitive op off by at
    most its tie tolerance. With the same inputs a kernel may still compute
    `x / scale` in another order than ONNX Runtime and round a value on a .5
    boundary the other way;
  - **accumulation order:** a float `MatMul` whose difference stays within
    `K * eps * (|A| @ |B|)`, the error bound of summing `K` products in any
    order. Near zero such a difference is many ULP (SmolLM2's `lm_head`:
    94848 ULP) although both results are equally good;
- lists nodes ONNX Runtime cannot run on their own as not checked and names
  their number in the result; it fails if no node could be checked.

The registry of rounding-sensitive ops is `src/emx_onnx_cgen/sensitive_ops.py`
(quantizing, rounding, requantizing, selecting and comparing ops, each with a
reason and a tie tolerance). `--per-node-accuracy` uses it too: it lists the
failing rounding-sensitive nodes, the places where a small difference became a
large one. When the global comparison fails, it names the rounding-sensitive
nodes the worst output depends on and points to `--verification local`; the
result stays a failure.

## Consequences

- One ONNX Runtime session per node: slower than the global comparison
  (seconds to a few minutes for models with thousands of nodes).
- Not combinable with `--state-pair`, like `--per-node-accuracy`: verify the
  model without state pairs, with the past state as an explicit input
  (`--test-data-dir` with a later step).
- The global result is still printed ("Model outputs (not used for the
  result)"), so the size of the grown difference stays visible.
- Ops whose result depends on the whole input distribution (e.g. a
  `DynamicQuantizeLinear` scale) are checked on the generated code's input,
  so they cannot hide a difference in that input; the producer of the input
  is checked separately.
