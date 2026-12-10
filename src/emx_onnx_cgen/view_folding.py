"""Fold ops that only move data into the kernels that read their output.

Transpose, Slice, Split, Squeeze/Unsqueeze, Expand, Identity and Gather with a
constant index copy their input into a new buffer and do no arithmetic. Each
states the view of its output on its input (`OpBase.output_views`). If every
kernel that reads an output can index a view of the source instead
(`OpBase.view_input_fields`), the op and its buffers are dropped: the consumers
read the source directly, through a `TensorView` per input field (`OpContext`
derived value `INPUT_VIEWS_KEY`). See docs/tensor-views.md.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from .binding_manifest import FoldedNode
from .codegen.c_emitter import FoldedInput, NodeInfo
from .ir.op_base import OpBase
from .ir.op_context import OpContext
from .ir.ops import TransposeOp
from .ir.tensor_view import INPUT_VIEWS_KEY, TensorView, input_views, view_keys

# `--tensor-views`: `single-write` folds the ops that only move data into the
# kernels that read them, so that every variable keeps one writer;
# `multi-write` also lets an elementwise op write its output into the variable
# of an input that only it reads (in_place.py); `off` keeps every op that only
# moves data as a copy.
TENSOR_VIEWS_CHOICES = ("single-write", "multi-write", "off")
DEFAULT_TENSOR_VIEWS = "multi-write"


@dataclasses.dataclass(frozen=True)
class _Fold:
    """A consumer that reads `source` in place of `name` (an output of the
    folded op), with the view of each of its input slots that read `name`."""

    index: int
    name: str
    source: str
    views: Mapping[str, TensorView]
    note: str
    # Set when a Transpose reads a Transpose: the permutation of the folded one.
    transpose_perm: tuple[int, ...] | None = None


def fold_views(
    ops: Sequence[OpBase],
    node_infos: Sequence[NodeInfo],
    op_ctx: OpContext,
    *,
    kept_names: frozenset[str],
) -> tuple[list[OpBase], list[NodeInfo]]:
    """Drop every op that only moves data whose consumers all read its source
    through a view.

    An op stays if one of its outputs is in `kept_names` (graph outputs, whose
    buffer the caller owns) or its input is (state inputs, read up to a length
    that the view would have to follow; docs/state-aliasing.md).

    The ops are visited from the last to the first, so a chain folds from its
    end: when `Unsqueeze(Transpose(x))` folds, its consumers read the Transpose
    output through the Unsqueeze view, and when the Transpose folds after it,
    they read `x` through the composed view. A Transpose that reads another
    Transpose's output becomes one Transpose with the composed permutation.

    A consumer that takes a view computes the folded op too. Its node info
    keeps the origin and records, per input, the tensor the kernel reads and
    the ONNX nodes that compute the input from it (`NodeInfo.folded_inputs`),
    so that the unit specification can state the input in terms of the
    parameter; it gets a note for the kernel comment. If a folded op has no
    ONNX node (the import created it), the consumer loses the origin, as
    `clear_node_path` does for rewrites in the import, unless the op only
    renames (Identity).
    """
    ops = list(ops)
    node_infos = list(node_infos)
    folded: set[int] = set()
    readers: dict[str, list[int]] = {}
    for index, op in enumerate(ops):
        for name in dict.fromkeys(op.input_names):
            readers.setdefault(name, []).append(index)
    for index in reversed(range(len(ops))):
        op = ops[index]
        views = op.output_views(op_ctx)
        if not views or any(
            name in kept_names or getattr(op, field) in kept_names
            for name, (field, _) in views.items()
        ):
            continue
        folds = _folds(
            ops, readers, folded, op, node_infos[index].op_type, views, op_ctx
        )
        if folds is None:
            continue
        for fold in folds:
            ops[fold.index] = _read_through_views(ops[fold.index], fold, op_ctx)
            source_readers = readers.setdefault(fold.source, [])
            if fold.index not in source_readers:
                source_readers.append(fold.index)
            node_infos[fold.index] = _folded_info(
                node_infos[fold.index],
                node_infos[index],
                fold,
                renames=views[fold.name][1].is_identity,
            )
        folded.add(index)
    return (
        [op for index, op in enumerate(ops) if index not in folded],
        [info for index, info in enumerate(node_infos) if index not in folded],
    )


def _folds(
    ops: Sequence[OpBase],
    readers: Mapping[str, list[int]],
    folded: set[int],
    producer: OpBase,
    op_type: str,
    views: Mapping[str, tuple[str, TensorView]],
    op_ctx: OpContext,
) -> list[_Fold] | None:
    """The rewrite of every reader of `producer`'s outputs, or `None` if one of
    them cannot read its source through a view."""
    folds: list[_Fold] = []
    for name, (field, view) in views.items():
        source = getattr(producer, field)
        for index in sorted(readers.get(name, ())):
            op = ops[index]
            if index in folded or op is producer or name not in op.input_names:
                continue
            fold = _fold(index, op, producer, op_type, name, source, view, op_ctx)
            if fold is None:
                return None
            folds.append(fold)
    return folds or None


def _fold(
    index: int,
    consumer: OpBase,
    producer: OpBase,
    op_type: str,
    name: str,
    source: str,
    view: TensorView,
    op_ctx: OpContext,
) -> _Fold | None:
    fields = consumer.input_fields_reading(name)
    if not fields:
        return None
    if isinstance(consumer, TransposeOp) and isinstance(producer, TransposeOp):
        return _Fold(index, name, source, {}, "", producer.perm)
    existing = input_views(op_ctx, consumer)
    keys = view_keys(consumer, fields, name)
    composed = {
        key: view.then(existing[key]) if key in existing else view for key in keys
    }
    viewed = {key: value for key, value in composed.items() if not value.is_identity}
    if viewed and not set(fields) <= set(consumer.view_input_fields(op_ctx)):
        return None
    if not viewed and not any(key in existing for key in keys):
        return _Fold(index, name, source, composed, "")
    return _Fold(
        index, name, source, composed, _note(producer, op_type, name, source, view)
    )


def _note(
    producer: OpBase, op_type: str, name: str, source: str, view: TensorView
) -> str:
    if isinstance(producer, TransposeOp):
        return (
            f"Reads {name} as {source} with the axes permuted "
            f"{list(producer.perm)} (Transpose folded into this node)"
        )
    return f"Reads {view.describe(source, name)} ({op_type} folded into this node)"


def _read_through_views(consumer: OpBase, fold: _Fold, op_ctx: OpContext) -> OpBase:
    """`consumer` reading `fold.source` where it read `fold.name`."""
    if fold.transpose_perm is not None:
        # Transpose(Transpose(x, p), q) is Transpose(x, r) with r[i] = p[q[i]].
        assert isinstance(consumer, TransposeOp)
        composed = dataclasses.replace(
            consumer,
            input0=fold.source,
            perm=tuple(fold.transpose_perm[axis] for axis in consumer.perm),
        )
        op_ctx.copy_derived(consumer, composed)
        return composed
    rewritten = consumer.remap_names({fold.name: fold.source})
    views = dict(input_views(op_ctx, consumer))
    for key, view in fold.views.items():
        if view.is_identity:
            views.pop(key, None)
        else:
            views[key] = view
    op_ctx.copy_derived(consumer, rewritten)
    op_ctx.set_derived(rewritten, INPUT_VIEWS_KEY, views)
    return rewritten


def _folded_info(
    consumer: NodeInfo, producer: NodeInfo, fold: _Fold, *, renames: bool
) -> NodeInfo:
    """The node info of `consumer` once it reads `fold.source` where it read
    `fold.name`, the output of `producer`."""
    notes = (*consumer.notes, fold.note) if fold.note else consumer.notes
    step = _folded_node(producer, fold)
    prefix: tuple[FoldedNode, ...] = ()
    if step is not None:
        prefix = (*producer.folded_nodes(step.input_index), step)
    reads = consumer.read_inputs()
    folded = {item.index: item for item in consumer.folded_inputs}
    for index, name in enumerate(reads):
        if name != fold.name:
            continue
        nodes = folded[index].nodes if index in folded else ()
        folded[index] = FoldedInput(index, fold.source, (*prefix, *nodes))
    return dataclasses.replace(
        consumer,
        origin=consumer.origin if step is not None or renames else None,
        notes=notes,
        folded_inputs=tuple(folded[index] for index in sorted(folded)),
    )


def _folded_node(producer: NodeInfo, fold: _Fold) -> FoldedNode | None:
    """The ONNX node of `producer` as a step from `fold.source` to
    `fold.name`, or None if the import created the op."""
    reads = producer.read_inputs()
    if (
        producer.origin is None
        or fold.source not in reads
        or fold.name not in producer.outputs
    ):
        return None
    return FoldedNode(
        producer.origin, reads.index(fold.source), producer.outputs.index(fold.name)
    )
