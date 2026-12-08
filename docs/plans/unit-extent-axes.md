# Scalars and axes of extent 1 in the generated code

**Status**: in progress. The loops over static axes of extent 1 are done:
the kernels of `qwen2.5-0.5b` have none left except Slice (runtime bounds),
Range and Trilu (the loop variable is part of the value); other kernels move
to `ElementLoopNest`/`AxisLoopNest` when they are changed (AGENTS.md). The
scalars are started: the elementwise kernels (Binary, Unary, Where) take
rank-0 tensors as C scalars (`TensorParam`, `ir/tensor_param.py`), opted in
with `OpBase.__scalar_rank0__`; the buffers are still one-element arrays.

## Problem

Two patterns make the generated C code longer and harder to read than the
computation behind it. Both come from tensors with few elements; LLM exports
have many of them (batch and sequence length 1 in decode, broadcast
constants, shape arithmetic).

**Scalars are written as one-element arrays.** A rank-0 tensor is declared
`float x[1]` and read as `x[0]`, the same as a rank-1 tensor of shape `[1]`.
`_codegen_shape` (`codegen/c_emitter.py`) and its copy
`CEmitterCompat.codegen_shape` (`ir/op_base.py`) map the empty shape to
`(1,)`, and `loop_vars`, `_shape_dim_exprs` and `shape_dim_exprs` do the same.

**Loops run over axes of extent 1.** Kernels have one loop per axis, also
for an axis of extent 1:

```c
EMX_NODE_FN void node191__model_layers_0_self_attn_add_3(int past_sequence_length,
    const float input0[restrict 1][14][1][(past_sequence_length + 1)],
    const float input1[restrict 1][1][1][(past_sequence_length + 1)],
    float output[restrict 1][14][1][(past_sequence_length + 1)]) {
    for (idx_t i0 = 0; i0 < 1; ++i0) {
        for (idx_t i1 = 0; i1 < 14; ++i1) {
            for (idx_t i2 = 0; i2 < 1; ++i2) {
                for (idx_t i3 = 0; i3 < (past_sequence_length + 1); ++i3) {
                    output[i0][i1][i2][i3] = ref_scalar_f32_add(input0[0][i1][0][i3], input1[0][0][0][i3]);
```

The inputs already use `[0]` for these axes (`broadcast_index_expr`); the
loops and the output subscripts do not. Each template writes its own loops:
85 templates have a per-axis loop in a Jinja loop
(`for (idx_t {{ var }} = 0; …)`, 148 lines), and 141 templates have
`for (idx_t` lines at all (599). Only the reductions of Softmax and its
relatives share `AxisLoopNest` (`ir/axis_loops.py`).

C compilers remove these loops, so the gain is not speed. It is readability,
and it matters to the tools that read the source: source-level optimizers
and test tools such as TESSY see a loop nest that does nothing, and loop
coverage counts loops that run once.

Numbers for `qwen2.5-0.5b` from the model zoo (`llms.py run`, context 2048):

| | |
|---|---|
| Kernels with at least one loop over extent 1 | 96 of 111 |
| `for` loops with bound `1` | 275 (MatMul 54, Concat 33, Add 30, Mul 21, Unsqueeze 20, Expand 16, …) |
| Weights of one element (`[1]`) | 2030 of 2197 (the ONNX file has 719 rank-0 and 1316 shape-`[1]` initializers) |

## Options

### Loops over extent 1

1. **A shared loop nest helper.** Generalize `AxisLoopNest` into a loop nest
   that the templates render through one macro. A static axis of extent 1
   gets no loop, and its subscript is `[0]` in every access, output included.
   A dynamic axis always keeps its loop, since it may be 1 only at run time.
   The templates have to render all their subscripts through the helper,
   which most already do for inputs (`broadcast_index_expr`,
   `matmul_index_exprs`), but not for outputs.
2. **Drop the axes of extent 1 from the declarations**
   (`const float input0[restrict 14][(past_sequence_length + 1)]`). This
   removes the loops and the subscripts. But every lowering that refers to
   axes (`axis`, `perm`, `axes`, broadcasting) would have to map them to the
   squeezed axes. Graph inputs, outputs and states keep their ONNX shape, so
   the call sites would need casts between array types, which AGENTS.md
   forbids in kernels and which hide the shapes at the call site. Rejected.
3. **A text pass over the rendered C** that removes `for (… < 1; …)` and
   replaces the variable by `0`. Fragile and against the pass-based design.
   Rejected.

### Scalars

1. **Rank 0 as plain C scalars.** A rank-0 input parameter is passed by
   value (`float input1`), a rank-0 output as a pointer (`float *restrict
   output`, written as `*output = …`), a rank-0 temporary or weight as a
   variable (`static float tmp;`). This keeps the ONNX rank: a tensor of
   shape `[1]` stays an array.
2. **Also shape `[1]` as a scalar.** Fewer `[0]`, but the C type no longer
   shows the ONNX rank, and ops that index the tensor by an axis need special
   cases. Not worth it once the loops over extent 1 are gone (`x[0]` then
   reads like what it is).
3. **Constant scalars as literals.** A weight of one element that a kernel
   reads (`ref_scalar_f32_pow(x, weight28[0])` with an exponent of 2) could
   become a literal in the kernel. That changes kernel sharing: nodes that
   differ only in such a constant would get separate kernels, or the literal
   stays a parameter. Separate decision, after 1. (Options 1 and 2 do not
   change the sharing: `_share_node_functions` compares the rendered code,
   and kernels that differ in an axis of extent 1 already differ in their
   signature.)

## Recommendation

Loops: option 1. Scalars: option 1, option 3 later.

## Steps

1. Opt in the other kernels that read rank-0 tensors in `qwen2.5-0.5b`:
   Gather (indices), MatMulInteger (zero points), DequantizeLinear (scale,
   zero point), Range (start, limit, delta).
2. Rank-0 temporaries and weights as C scalar variables (`float tmp;`,
   `static const float weight = 2.0f;`): the call passes `tmp` to a scalar
   input, `&tmp` to a scalar output and to the array parameter of a kernel
   that has not opted in. Check each weight storage mode (static
   initializer, loaded from `model.bin`, on the heap).
3. Extend the rule in AGENTS.md: rank 0 is a scalar.

## Open questions

- How is a rank-0 weight declared in each weight storage mode (static
  initializer, loaded from `model.bin`, on the heap), and is a scalar
  variable worth a special case next to the array there? In `qwen2.5-0.5b`
  all one-element weights are static initializers.

Decided: graph inputs and outputs of rank 0 stay `[1]` in `model.h`, so the
public API does not change; only the kernels and the model's internal
buffers use scalars.

## References

- AGENTS.md, "Generated kernels: index arrays directly".
- `ir/axis_loops.py`, `templates/axis_loops.c.j2`.
- `broadcast_index_expr`, `matmul_index_exprs` in `ir/op_base.py`.
