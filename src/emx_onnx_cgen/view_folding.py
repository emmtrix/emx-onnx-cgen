"""Fold ops that only move data into the kernels that read their output.

A Transpose copies its input into a new buffer and does no arithmetic. If every
kernel that reads its output can index a view of the source instead
(`OpBase.view_input_fields`), the Transpose and its buffer are dropped: the
consumers read the source directly, through a `TensorView` per input field
(`OpContext` derived value `INPUT_VIEWS_KEY`). See docs/tensor-views.md.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from .codegen.c_emitter import NodeInfo
from .ir.op_base import OpBase
from .ir.op_context import OpContext
from .ir.ops import TransposeOp
from .ir.tensor_view import INPUT_VIEWS_KEY, TensorView, input_views, view_key

# `--tensor-views`: `on` folds, `off` keeps every op that only moves data.
TENSOR_VIEWS_CHOICES = ("on", "off")
DEFAULT_TENSOR_VIEWS = "on"


def fold_transposes(
    ops: Sequence[OpBase],
    node_infos: Sequence[NodeInfo],
    op_ctx: OpContext,
    *,
    kept_names: frozenset[str],
) -> tuple[list[OpBase], list[NodeInfo]]:
    """Drop every Transpose whose consumers all read its source through a view.

    A Transpose stays if its output is in `kept_names` (graph outputs, whose
    buffer the caller owns) or its input is (state inputs, read up to a length
    that the view would have to follow; docs/state-aliasing.md). A Transpose
    that reads another Transpose's output becomes one Transpose with the
    composed permutation and may fold in turn.

    A consumer that takes a view computes the Transpose too, so it no longer
    implements its ONNX node alone: its node info loses the origin (as
    `clear_node_path` does for rewrites in the import) and gets a note for the
    kernel comment.
    """
    ops = list(ops)
    node_infos = list(node_infos)
    folded: set[int] = set()
    for index, op in enumerate(ops):
        if not isinstance(op, TransposeOp):
            continue
        if op.output in kept_names or op.input0 in kept_names:
            continue
        consumers = _view_consumers(ops, folded, op, op_ctx)
        if consumers is None:
            continue
        view = TensorView.permutation(op.perm)
        for consumer_index, keys in consumers:
            consumer = ops[consumer_index]
            ops[consumer_index] = _read_through_view(
                consumer, keys, op.input0, op.output, op.perm, view, op_ctx
            )
            info = node_infos[consumer_index]
            node_infos[consumer_index] = dataclasses.replace(
                info,
                origin=None,
                notes=(
                    *info.notes,
                    f"Reads {op.output} as {op.input0} with the axes permuted "
                    f"{list(op.perm)} (Transpose folded into this node)",
                ),
            )
        folded.add(index)
    return (
        [op for index, op in enumerate(ops) if index not in folded],
        [info for index, info in enumerate(node_infos) if index not in folded],
    )


def _view_consumers(
    ops: Sequence[OpBase],
    folded: set[int],
    transpose: TransposeOp,
    op_ctx: OpContext,
) -> list[tuple[int, tuple[str, ...]]] | None:
    """`(op index, view keys)` of every reader of the Transpose output, or
    `None` if one of them cannot read it through a view."""
    consumers: list[tuple[int, tuple[str, ...]]] = []
    for index, op in enumerate(ops):
        if index in folded or transpose.output not in op.input_names:
            continue
        fields = op.input_fields_reading(transpose.output)
        if not fields:
            return None
        if not isinstance(op, TransposeOp) and not set(fields) <= set(
            op.view_input_fields(op_ctx)
        ):
            return None
        consumers.append((index, _view_keys(op, fields, transpose.output)))
    return consumers or None


def _view_keys(op: OpBase, fields: tuple[str, ...], name: str) -> tuple[str, ...]:
    """The `view_key` of every input slot of `op` in `fields` that reads `name`:
    the field, or each element of a tuple field."""
    keys: list[str] = []
    for field in fields:
        value = getattr(op, field)
        if isinstance(value, tuple):
            keys.extend(
                view_key(field, index)
                for index, element in enumerate(value)
                if element == name
            )
        else:
            keys.append(view_key(field))
    return tuple(keys)


def _read_through_view(
    consumer: OpBase,
    keys: tuple[str, ...],
    source: str,
    transposed: str,
    transposed_perm: tuple[int, ...],
    view: TensorView,
    op_ctx: OpContext,
) -> OpBase:
    """`consumer` reading `source` through `view` where it read `transposed`."""
    if isinstance(consumer, TransposeOp):
        # Transpose(Transpose(x, p), q) is Transpose(x, r) with r[i] = p[q[i]].
        composed = dataclasses.replace(
            consumer,
            input0=source,
            perm=tuple(transposed_perm[axis] for axis in consumer.perm),
        )
        op_ctx.copy_derived(consumer, composed)
        return composed
    rewritten = consumer.remap_names({transposed: source})
    views = dict(input_views(op_ctx, consumer))
    views.update(dict.fromkeys(keys, view))
    op_ctx.copy_derived(consumer, rewritten)
    op_ctx.set_derived(rewritten, INPUT_VIEWS_KEY, views)
    return rewritten
