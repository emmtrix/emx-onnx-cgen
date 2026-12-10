"""Let an elementwise op write its output into the variable of an input that
only it reads.

With `--tensor-views multi-write`, an elementwise op writes its output into
the temporary of an input that is not broadcast and that no other op reads
(`OpBase.in_place_input_fields`). The decision follows the data flow, not the
order of the ops: with a second reader, writing in place would force that
reader to run first, a dependency that a tool reordering the kernels could not
see in the data flow. That saves the memory of the output: a pool
cannot place the two in one buffer, because both are alive while the op runs.
The variable then has two writers, the op that computes the input and the op
that overwrites it (docs/tensor-views.md).

The ops keep their names; the plan only says which temporary takes over the
variable of which other one. The emitter declares one variable for both, and
the kernel gets one parameter for the input and the output.
"""

from __future__ import annotations

from collections.abc import Sequence

from .codegen.c_emitter import NodeInfo
from .ir.op_base import ElementwiseOpBase, OpBase
from .ir.op_context import OpContext
from .ir.tensor_view import output_views
from .state_aliasing import subgraph_references


def plan_in_place(
    ops: Sequence[OpBase],
    node_infos: Sequence[NodeInfo],
    op_ctx: OpContext,
    *,
    kept_names: frozenset[str],
) -> tuple[tuple[str, str], ...]:
    """The pairs `(output, input)` of ops that write `output` into the variable
    of `input`.

    Both must be temporaries: outputs of `ops` that are not in `kept_names`
    (graph outputs, state inputs). No other op and no subgraph may read the
    input, and the op must read it through one field, which it declares
    in-place safe.
    """
    temporaries = {
        name
        for op in ops
        for name in op.output_names
        if name and name not in kept_names
    }
    readers: dict[str, set[int]] = {}
    for index, op in enumerate(ops):
        for name in op.input_names:
            readers.setdefault(name, set()).add(index)
    subgraph_reads = subgraph_references(
        value for info in node_infos for value in info.attrs.values()
    )
    pairs: list[tuple[str, str]] = []
    taken: set[str] = set()
    for index, op in enumerate(ops):
        # Elementwise kernels name all parameters through `shared_param_map`,
        # which merges the input with the output.
        if not isinstance(op, ElementwiseOpBase) or output_views(op_ctx, op):
            # An op that writes a part of a Concat output has the variable
            # of the Concat output.
            continue
        for output in op.output_names:
            if output not in temporaries:
                continue
            source = _in_place_source(
                op, index, output, op_ctx, temporaries, readers, subgraph_reads
            )
            if source is None or source in taken:
                continue
            taken.add(source)
            pairs.append((output, source))
    return tuple(pairs)


def _in_place_source(
    op: OpBase,
    index: int,
    output: str,
    op_ctx: OpContext,
    temporaries: set[str],
    readers: dict[str, set[int]],
    subgraph_reads: set[str],
) -> str | None:
    safe_fields = op.in_place_input_fields(op_ctx, output)
    for field in safe_fields:
        name = getattr(op, field)
        if (
            name in temporaries
            and readers.get(name) == {index}
            and name not in subgraph_reads
            # One field: the kernel gets one parameter for it and the output.
            and op.input_fields_reading(name) == (field,)
            and _same_variable_type(op_ctx, name, output)
        ):
            return name
    return None


def _same_variable_type(op_ctx: OpContext, name: str, other: str) -> bool:
    """Whether `other` fits the variable of `name`: same dtype, shape and
    named dims."""
    if op_ctx.dtype(name) != op_ctx.dtype(other):
        return False
    shape = op_ctx.shape(name)
    if shape != op_ctx.shape(other):
        return False
    params = _dim_params(op_ctx, name, len(shape))
    if params != _dim_params(op_ctx, other, len(shape)):
        return False
    return all(dim >= 0 or param for dim, param in zip(shape, params))


def _dim_params(op_ctx: OpContext, name: str, rank: int) -> tuple[str | None, ...]:
    try:
        value_type = op_ctx.graph.find_value(name).type
    except KeyError:
        return (None,) * rank
    params = tuple(getattr(value_type, "dim_params", ()) or ())
    return params if len(params) == rank else (None,) * rank
