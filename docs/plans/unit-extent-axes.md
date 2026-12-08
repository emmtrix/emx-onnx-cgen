# Scalars, axes of extent 1 and dead constants in the generated code

**Status**: in progress; step 1 (elementwise kernels, `ElementLoopNest`) and
the copy ops of step 2 are implemented, the other steps and the dead
constant elimination are open.

Two topics with their own steps and PRs: scalars and axes of extent 1
(below), and the dead constants found while counting them
([Dead constant elimination](#dead-constant-elimination)).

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

1. Done: `ElementLoopNest` (`ir/axis_loops.py`) for the elementwise kernels
   (templates `binary_op`, `multi_input_op`, `unary_op`, `where_op`,
   `clip_op`, `cast_op`, `identity_op`, `broadcast_copy_op` for Expand and
   Tile). A static axis of extent 1 has no loop and the subscript `0` in
   every access, output included; the templates render the loops with the
   `loops` macro of `axis_loops.c.j2`.
2. The same for the ops with the most loops over extent 1 in the LLMs.
   Done: the copy ops (Concat, Split, QLinearConcat through `ConcatPart`;
   Reshape, Unsqueeze, Squeeze, Transpose, Gather). Open: MatMul family
   (MatMul, MatMulInteger), DynamicQuantizeLinear, ScatterND, and the
   state reset in `model_state_reset` (one loop nest per KV cache buffer). One PR
   per group, like the conversion of flat pointers (AGENTS.md, "Generated
   kernels: index arrays directly"). Slice keeps its loops: with runtime
   `starts`/`ends` its loop bounds are runtime values even for an output
   axis of extent 1, and its `< 1` loop runs over the `axes` list.
3. Rank-0 parameters and buffers as C scalars: one place that maps a rank-0
   tensor to its declaration, parameter and access (replacing the copies of
   `_codegen_shape`), then the templates that index rank-0 tensors.
4. Add a rule to AGENTS.md: no loops over static axes of extent 1, rank 0 is
   a scalar.

## Open questions

- How is a rank-0 weight declared in each weight storage mode (static
  initializer, loaded from `model.bin`, on the heap), and is a scalar
  variable worth a special case next to the array there? In `qwen2.5-0.5b`
  all one-element weights are static initializers.
- Does a rank-0 output parameter as a pointer change the public API in
  `model.h` (graph outputs of rank 0)? Possibly keep `[1]` for graph inputs
  and outputs and use scalars only inside.

## Dead constant elimination

### Problem

947 of the 2030 one-element weights of `qwen2.5-0.5b` are declared and
defined, but no kernel reads them. `weight30_onnx__unsqueeze_361`, for
example, is the `axes` input of the live Unsqueeze node 58: the lowering
reads `axes` at compile time, and the kernel has no parameter for it. Other
such inputs are probably the `shape` of Reshape and `starts`/`ends`/`axes`
of Slice.

The existing dead code passes do not see this. `_prune_unused_nodes`
(`onnx_import.py`) and `_prune_dead_ops` (`compiler.py`) remove nodes whose
outputs nobody needs, and the consumer of these constants is live. Only the
constant is dead, and only after lowering.

### Proposal

A dead constant elimination on the lowered model: keep the constants that a
kernel call passes, drop the rest. Independent of the topic above.

### Steps

1. One PR: the pass, with a test for a constant that only the lowering reads
   (Unsqueeze `axes`). Smaller C file, and smaller `model.bin` where weights
   are loaded from it.

### Open questions

- Do the testbench, the weight loader or `model.bin` offsets expect the
  dropped names?

## References

- AGENTS.md, "Generated kernels: index arrays directly".
- `ir/axis_loops.py`, `templates/axis_loops.c.j2`.
- `broadcast_index_expr`, `matmul_index_exprs` in `ir/op_base.py`.
