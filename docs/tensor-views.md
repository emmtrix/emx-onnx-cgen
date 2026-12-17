# Tensor views: reading the source of a copy in place

## Problem

`Transpose` is lowered to a kernel that copies its input into a new buffer,
and the consumer reads that copy; so are Slice, Split, Squeeze, Unsqueeze,
Expand, Identity and Gather with a constant index. The copy does no arithmetic. It costs
memory traffic and a temporary buffer the size of the tensor, on every call,
even when the input is a constant.

The case that triggered this is Qwen2.5-0.5B with tied embeddings: the LM head
computes `MatMul(x, DequantizeLinear(Transpose(W_q)))` with the embedding
matrix `W_q` (`[151936, 896]` int8), and the per-token transpose took about
390 ms. The same pattern appears in attention as `MatMul(Q, Transpose(K))` or
`Mul(Transpose(K), scale)` on runtime tensors, and in layout changes between
NCHW and NHWC around elementwise ops.

## Decision

### A view maps each source axis to one subscript

A `TensorView` (`ir/tensor_view.py`) describes how the tensor an op sees is
read from a source tensor. Every source axis gets one subscript: `start + step
* v` with the loop variable `v` of a view axis, or a fixed subscript. Every
view axis has an extent, or follows a source axis that it reads whole. This
covers the ops that only move data without merging or splitting axes:

| Op | Subscript of the source | Example |
|---|---|---|
| Transpose | permuted axes | `x[i1][i0]` |
| Slice with constant starts, Split | offset and step | `x[2 + i0][2 * i1]` |
| Squeeze, Unsqueeze, Reshape of axes of extent 1 | fixed `0`, view axis without source axis | `x[0][i0]` |
| Expand (broadcast) | fixed `0`, view axis without source axis | `x[i1]` |
| Identity | the same subscripts | `x[i0][i1]` |
| Gather with a constant scalar index | fixed subscript | `x[i0][3]` |

Each of these ops states the view of its output on its input
(`OpBase.output_views`; Split one per output). Views compose
(`TensorView.then`): a view of a view is a view of the first source.

### The view is part of the consumer's input

The pass `fold_views` (`view_folding.py`) runs on the lowered ops after
dead-op pruning and before state aliasing. It drops an op that only moves data
when every op that reads one of its outputs can read a view of its source
instead. Such a consumer then refers to the source tensor, and the input field
carries the view, stored as the derived value `input_views` of the op:

```
TransposeOp(src -> t, perm)           MatMulOp(input0=x, input1=src)
MatMulOp(input0=x, input1=t)    ==>   input_views = {"input1": TensorView.permutation(perm)}
```

`--tensor-views off` (`CompilerOptions.tensor_views`) turns the fold off, for
`compile` and `verify` alike; every op that only moves data then copies.
`single-write` names what the fold keeps: views exist only on the read side,
so every variable of the generated code is still written by one kernel, the
one that computes its tensor. A tool that reorders or
parallelizes the kernels sees their dependencies in the data flow, without
proving that the writes of several kernels to one variable are disjoint.
Temporaries in a pool are separate variables too (pointers to their offsets).
The one exception is a state that a kernel updates in place
(`docs/state-aliasing.md`).

### `multi-write` (default): writing into the variable of an input

`--tensor-views multi-write` folds like `single-write` and lets an
elementwise op write its output into the temporary of an input that no other
op reads (`in_place.py`). The kernel then has one parameter for the input and
the output, named after the input:

```c
void node1_add(float input0[restrict 2][3], const float input1[restrict 3]) {
    ...
            input0[i0][i1] = ref_scalar_f32_add(input0[i0][i1], input1[i1]);
}

float tmp0_r[2][3];
node0_relu(x, tmp0_r);
node1_add(tmp0_r, b);
node2_neg(tmp0_r);
node3_mul(tmp0_r, x, y);
```

(`y = -(relu(x) + b) * x`: `a = r + b` goes into the variable of `r`, and so
does `n = -a`.)

That saves the memory of the output: a pool cannot place the two in one
buffer, because both are alive while the op runs. An input qualifies if

- the op is elementwise and declares the field in-place safe
  (`OpBase.in_place_input_fields`: the inputs that are not broadcast and not
  read through a view; each element is read before the output element of the
  same index is written) and reads the input through no other field (not
  `Add(r, r)`),
- the input and the output are temporaries (no graph input, graph output,
  weight or state) with the same dtype, shape and named dims,
- no other op and no subgraph reads the input.

The ops keep their tensor names; `LoweredModel.in_place` lists the pairs.
The emitter gives both tensors one variable, merges the parameters of the
input and the output (`shared_param_map`) and drops the output's argument from
the call, so every parameter keeps its `restrict`. The signature shows that
the function updates its input, and its unit tests exercise that. The binding
manifest binds the parameter to the input and names the output it holds on
return (`ParamBinding.in_place_output`); the unit specification states the
operator with the input under its ONNX name and says that the parameter holds
it on entry and the output on return. (State aliasing still passes one
variable for two parameters, which lose `restrict`.)

The decision follows the data flow, not the order of the ops: the op must be
the only reader of the input. So the variable has two writers, but their
order is the order of the data flow (the op reads what the producer wrote),
and no other reader has to run before the overwrite. A tool that reorders or
parallelizes the kernels keeps every freedom that the data flow gives;
`single-write` keeps one writer per variable for tools that need it.

The pass visits the ops from the last to the first, so a chain folds from its
end: `MatMul(Unsqueeze(Transpose(x)))` first reads the Transpose output
through the Unsqueeze view, then `x` through the composed view. A view that
composes to the identity (Identity, or `Transpose(Transpose(x, p), p⁻¹)`) is no
view: the consumer only reads another name, whatever its kernel. A view with
an explicit extent needs it at compile time; an op whose view would need the
extent of a runtime dim (a Slice of a runtime axis, an Expand of an axis of
extent 1 to a runtime dim) does not fold.

The consumer reads the source, so liveness, buffer planning and the call
arguments follow without special cases. Its kernel parameter is declared with
the source shape (`const float input1[151936][896]`), and every access to it
is subscripted in the source's axis order. For `t = Transpose(src, perm)`,
`t.shape[i] == src.shape[perm[i]]`, so the access `t[v0]...[vn]` becomes
`src[s0]...[sn]` with `s[perm[i]] = v[i]`: a MatMul access `b[k][j]` turns
into `b[j][k]`. Kernels keep indexing a multi-dimensional array with one
subscript per axis (AGENTS.md, "Generated kernels: index arrays directly").

General strides, as `emx-pytorch-cgen` keeps per tensor, cannot be written as
one subscript per axis; a view can. `Reshape` that merges or splits axes does
not qualify (its mapping needs `/` and `%`), nor do `DepthToSpace`,
`SpaceToDepth` and `Pad`.

### Kernels read views by default

`OpBase.view_input_fields` returns the input fields whose kernel can read a
view. A field qualifies only if the kernel renders every access to it through
a view-aware helper (`TensorParam.ref_at`, `CEmitterCompat.matmul_index_exprs`)
and takes its shape from the view (`input_views`, `seen_shape`). By default
every input field qualifies. An op whose kernel reads all of its inputs
directly sets `__reads_views__ = False`; an op that reads only some of them
through views overrides `view_input_fields`.

The exceptions are:
- inputs that ONNX reads flat (`Reshape`, `Compress` and `Unique` without
  `axis`);
- sequences and optionals, and the ops on them;
- strings handed to a helper (`RegexFullMatch`, `StringNormalizer`,
  `StringSplit`, `Tokenizer`) and the encoded bytes of `ImageDecoder`;
- control flow (the `Loop` ops);
- generators that read only scalar parameters or shape values
  (`ConstantOfShape`, `Range`, the window functions, `MelWeightMatrix`);
- `Identity` and `Transpose` themselves: the fold composes Transposes, and
  Identity is an op that produces a view (`docs/plans/tensor-views.md`).

Within an op, a few inputs stay direct, among them inputs that the import
builds and no Transpose can feed (the COO values of `SparseToDenseMatMul`),
the `[E, in, out]` weights of `MoE` (ORT reads that memory as
`[E][out][in]`), and inputs the kernel never reads (`k` of `TopK`, `depth`
of `OneHot`).

`test_every_kernel_that_reads_views_has_a_view_case`
(`tests/test_tensor_views.py`) requires a test case with a view for every op
class that reads views, so a new kernel that ignores its views fails a test.
The pool, LSTM and attention templates take the reference as a callable
(`input_at`), because they spell out one access per layout.
A kernel with runtime parameters
(`Slice` with a `starts` input, a reduction with an `axes` input) passes
its runtime subscripts (`start_indices[0] + (i0 * step_values[0])`) to
`ref_at` like any other.

`AxisLoopNest` gives the subscripts of the current and of the first reduced
element as tuples (`subscripts`, `first_subscripts`), `ConcatPart` those of
a part and of the whole tensor (`part_subscripts`, `whole_subscripts`), so
such a kernel reads its input with `ref_at` and the template gets the
finished reference. A subscript may be an expression of the kernel
(`i0 % 3` in Tile); a view with an offset or step treats it as one operand.

A kernel that sees a shape other than its input's (stored in the op, or
computed from `ctx_shape(input)`) takes it from the output or from
`seen_shape(ctx_shape(input), view)` (and its runtime dim names from
`seen_dim_names`), and declares the parameter with the
shape of the tensor it is passed. A tuple field such as `inputs` of `Sum`
has one view per element (`view_key("inputs", 1)`): `Sum(x, Transpose(x))`
reads `x` twice, once through the view. The emitter derives the runtime dim
names of an op's output from those of its inputs by matching axes of equal
size; for an input read through a view it matches the axes the op sees.

The fold is a rule on the graph, not a runtime estimate: a Transpose folds
whenever all of its consumers can read the view, whatever the shapes. A
permuted read can be slower than the read of a copy, e.g. when a MatMul reads
the same input once per row of the other input and the permutation moves the
axis its inner loop runs over; the compiler does not weigh that.

### A view that dequantizes (DequantizeLinear)

A view may also compute the element the op sees from the source element
(`TensorView.value_map`, `ValueMap`). DequantizeLinear with a constant
scalar scale and zero point, an integer input and a float output states
such a view of its output: `((float)src - zp) * scale`, the arithmetic of
its kernel, with scale and zero point as literals. The value map does not
depend on the subscripts, so it composes with every index map, and
`MatMul(x, DequantizeLinear(Transpose(W_q)))`, the LM head of a model with
a quantized tied embedding, becomes one view on `W_q`:

```c
void node_lm_head(const float input0[1][1][896],
                  const uint8_t input1[restrict 151936][896], ...) {
    for (idx_t i2 = 0; i2 < 151936; ++i2) {
        float acc = 0.0f;
        for (idx_t k = 0; k < 896; ++k)
            acc += input0[0][0][k] * (((float)input1[i2][k] - 128.0f) * 0.0123f);
        output[0][0][i2] = acc;
    }
}
```

The float temporary of the dequantized weight and the DequantizeLinear
kernel disappear, and every element and the order of the sum stay the
same, so the output does not change. In a decode benchmark of an LM head
alone (`[32768, 896]` uint8, gcc 14 `-O3 -march=native`, 50 calls) a call
takes 12.7 ms instead of 92 ms, with bit-identical outputs; Qwen2.5-0.5B
(int8 export) decodes 10.8 instead of 2.9 tokens/s (93 instead of 338 ms
per token, same logits over 64 greedy steps). A kernel reads such a view only if it
opts in (`OpBase.reads_value_view`, which gets the view): it declares the
parameter with the type of the source and wraps every read in
`TensorView.read`. A kernel that takes only `view_input_fields` would
compute with the raw codes. The reader computes the value map at every
read, so the hook may decline where it reads an element more than once:
MatMul takes the view for its right matrix only with one row (decode) and
for its left only with one column, and with more rows (prefill) the
DequantizeLinear kernel stays, with a Transpose folded into it. The scale
and zero point are no parameters of the reader; the unit specification
states the input as the folded DequantizeLinear of the parameter, with the
other inputs of the model.

### Constraints

- An op whose output is a graph output stays: the caller owns that buffer.
  So does an op with one consumer that does not take the view; a Split stays
  unless the readers of all its outputs take them.
- An op that reads a state input stays if the state has one size: its
  writer overwrites the input, and the folded read could move behind it. A
  growing state (`docs/state-aliasing.md`) keeps its rows when it grows, so
  an op that reads either end of it folds (`growing_state_view_sources`),
  except the input of a GroupQueryAttention writer, which may rewrite rows
  of it. The view follows the buffer's capacity: the kernel declares the
  parameter with the capacity and loops to the length, which the view takes
  from the dim names of the state. A Transpose of the KV cache in front of
  the MatMul of the attention no longer copies the cache on every call.
- `Transpose(Transpose(x, p), q)` becomes one transpose with the composed
  permutation when the outer one stays (a graph output).
- A view can leave the loop variable of an axis without subscript (the axis
  Unsqueeze adds). Kernels that name the input subscripts (`id0` in Conv and
  AveragePool) declare only the variables that they use (`mentions`).
- Node function sharing needs no change: functions are shared by their
  rendered text, so consumers with different views get different functions.
- A consumer that takes a view computes the folded op as well. Its node info
  keeps the origin and records per input the tensor the kernel reads and the
  ONNX nodes that compute the input from it (`NodeInfo.folded_inputs`); the
  unit specification (`--spec-out`) states the input in terms of the
  parameter (`docs/unit-spec.md`, "Origin of lowered nodes"). If a folded op
  has no ONNX node (the import created it), the consumer loses its origin, as
  a rewrite that changes what a node computes does (`clear_node_path`),
  unless the op only renames (Identity). Its kernel comment says which tensor
  it reads in place of the folded output (`Reads t as x with the axes
  permuted [1, 0] (Transpose folded into this node)`, `Reads s[i0][i1] =
  x[1 + i0][2 * i1] (Slice folded into this node)`).
- Local and segmented verification are not affected: they expose every node
  output as a graph output, and an op whose output is a graph output stays.

### `multi-write`: writing the parts of a Concat into its output

A Concat copies each of its parts into its output. With `multi-write` the op
that computes a part writes it into the Concat output instead
(`place_concat_parts`, after `fold_views` and before the in-place planning,
which leaves such an op alone):

```
NegOp(x -> a)                       NegOp(x -> c)  output_views = {"output": c[:, 0:3]}
AddOp(x, y -> b)              ==>   AddOp(x, y -> c) output_views = {"output": c[:, 6:9]}
ConcatOp(a, x, b -> c)              ConcatOp(a, x, b -> c, in_place_parts=(0, 2))
```

The producer refers to the Concat output, and its output field carries the
view of the part (`TensorView.part_along`), stored as the derived value
`output_views`. Its kernel declares the parameter with the shape of the
Concat output, loops over the part and writes `output[i0][6 + i1]`. The
Concat copies only the parts that are not in place (it already skipped the
valid prefix of a growing state, `docs/state-aliasing.md`, which is the same
mechanism); a Concat whose parts are all in place is dropped. Liveness and
buffer planning follow from the call arguments: the buffer of the Concat
output lives from the first producer on.

A part is placed if:
- the Concat reads its tensor once and without a view, and one op writes
  it, before the Concat;
- that op can write the output through a view (`OpBase.view_output_fields`;
  no kernel by default; so far the elementwise Binary, Pow, Unary and Where
  kernels, Cast, Softmax, MatMul, Gemm, Conv, AveragePool, MaxPool,
  BatchNormalization and Concat, which write through `TensorParam.ref_at`);
- every other op that reads the tensor can read it through a view
  (`OpBase.view_input_fields`): it reads the part from the Concat output
  then, through the view of the part composed with its own;
- neither the part nor the Concat output is a graph output or a state
  (the caller owns that buffer, and state aliasing finds one writer per
  state), no subgraph reads the part, and the Concat output has no runtime
  dim.

The Concats are placed from the last to the first. A Concat that computes a
part of a later Concat writes into that one's output, and its own parts
then go there too, through the composed views. In DenseNet's dense blocks
every Concat appends the output of a layer to the previous Concat, which
the next layer reads as well: the whole block becomes one buffer, the layers
read their input from its first channels and write their output behind
them, and no Concat is left (58 Concat kernels in `light_densenet121`).

Several kernels then write one variable, each its own elements: a tool that
reorders or parallelizes the kernels (TESSY, source-level optimizers) has to
see that their writes are disjoint, as the views state. An op that reads a
part reads only the elements its producer wrote, after it; the Concat reads
none of them, so the data flow still orders the producers before every
reader of the Concat output. A kernel still writes each of its elements
once; the Concat kernel no longer writes all of its output.

The kernel comments say where a producer writes (`Writes c[i0][6 + i1] =
b[i0][i1] (part 2 of the Concat, in place)`) and which parts the Concat leaves
out. The node info records both (`NodeInfo.written_parts`,
`NodeInfo.inputs_in_place`). The binding manifest binds the producer's output
parameter to its ONNX output and names the elements of the Concat output it
writes (`ParamBinding.part_of`); the Concat's call lists the inputs that have
no parameter because they are in place (`NodeCall.inputs_in_place`). The unit
specification states the producer's operator with its output under its ONNX
name and says where the parameter holds it, and states that the Concat
function writes only the other inputs. A Concat whose parts are all in place
has no function of its own. An op that reads a part from the Concat output
records it like a folded input (`FoldedInput.part`, `ParamBinding.read_part`):
its parameter holds the Concat output, and the unit specification names the
elements that hold the input.

### `multi-write`: writing the input of a Pad into its interior

A `Pad` with constant padding, static non-negative pads and static shapes
(`PadOp.interior_view`; `--explicit-padding` inserts such Pads in front of
Conv) places its input the same way: the op that computes the input writes
it into the interior of the Pad output, through the view of the interior
(`TensorView.inside`), and the Pad kernel writes only the padding
(`PadOp.input_in_place`). It writes the border as disjoint boxes, per axis
the padding before and after the input, within the input's range on the
axes before it and whole on the axes after it, so that every element is
written once and no loop has a bounds check:

```
UnaryOp(x -> r)              ==>   UnaryOp(x -> p) output_views = {"output": p[:, :, 1:5, 1:5]}
PadOp(r -> p, pads 1)              PadOp(r -> p, input_in_place=True)
```

The conditions on the input are those of a Concat part (one writer that
writes through a view, other readers read through a view); a Concat as the
input of a Pad writes into its interior, and its parts follow. A Pad of
another mode (edge, reflect, wrap) or with pads from a runtime input keeps
its copy. The unit specification states that the Pad function writes only
the other elements of its output.

### `multi-write`: the new rows of a growing state

`present = Concat(past, new)` appends to a growing state (a KV cache,
`docs/state-aliasing.md`): `past` is the first rows of the state buffer
already, so the Concat only copies `new`. With `multi-write` the op that
computes `new` writes it behind them, at the runtime length of `past`. A
`ViewAxis` start may have a runtime term for this, `DimOf(past, axis)`,
which kernel comments spell with the dim param of the model and the
kernel with the C name of the dim parameter (the emitter resolves it when
it emits the kernels):

```
UnaryOp(x -> new)            ==>   UnaryOp(x -> present) output_views = {"output": present[:, p:p+1, :]}
ConcatOp(past, new -> present)     (dropped)
```

```c
EMX_NODE_FN void node0_relu(int p_dim, const float input0[restrict 2][1][3], float output[restrict 2][8][3]) {
    ... output[i0][p_dim][i2] = ref_scalar_f32_relu(input0[i0][0][i2]);
}
```

`place_concat_parts` treats part 0 of such a Concat as in place and places
the parts behind it like other parts; other readers of `new` read it from
the state (`input0[i0][p_dim][i2]`). State aliasing accepts an op that
writes the state output through a view that starts at the length of the
state input on the growth axis (`_writes_new_rows`), and drops the Concat
once all its parts are in place (`ConcatOp.elides_in_place`). A part of a
runtime extent (the `s` new rows of a prefill) is copied, together with the
parts behind it, whose start would need a second runtime term. Without
`multi-write` the Concat copies the new rows.

## Alternatives considered

- **ONNX-level rewrite per pattern** (emmtrix/emx-onnx-cgen#867, closed): it
  rewrote the LM-head MatMul into `com.microsoft.FusedMatMul` with `transB`.
  Every consumer and permutation would need its own rewrite, and it depends on
  contrib ops that happen to have transpose flags.
- **Strides per tensor, as in emx-pytorch-cgen.** More general (slices,
  expands), but it requires flat strided accesses, which AGENTS.md forbids.
- **Constant folding of every constant transpose.** It removes the per-call
  copy, but duplicates weights when the constant has other users (the tied
  embedding: 617 MiB instead of 487 MiB). Whether a constant should be
  stored in the layout of one of its readers is an open question of the plan
  (`docs/plans/tensor-views.md`).

## Consequences

- No copy and no temporary buffer for a folded op. In the unrolled Scan of
  `tests/golden/operators/Scan.c` the Slice, Squeeze and Identity kernels
  disappear and the temporaries shrink from 100 to 20 bytes.
- Kernel code of the consumers changes, so golden files change whenever a test
  model contains a foldable op.
- An op that only moves data and is added later implements
  `OpBase.output_views`, so that it folds like the others.
- A new kernel reads its inputs through views unless it opts out, so it is
  written with the view-aware helpers from the start, as the "index arrays
  directly" rule asks anyway.

Design discussion: emmtrix/emx-onnx-cgen#868.
