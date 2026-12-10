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
from .codegen.c_emitter import FoldedInput, NodeInfo, WrittenPart
from .ir.op_base import OpBase
from .ir.op_context import OpContext
from .ir.ops import ConcatOp, TransposeOp
from .ir.tensor_view import (
    INPUT_VIEWS_KEY,
    OUTPUT_VIEWS_KEY,
    TensorView,
    input_views,
    output_views,
    view_key,
    view_keys,
)

# `--tensor-views`: `single-write` folds the ops that only move data into the
# kernels that read them, so that every variable keeps one writer;
# `multi-write` also lets an elementwise op write its output into the variable
# of an input that only it reads (in_place.py) and the op that computes a
# part of a Concat write it into the Concat output (`place_concat_parts`);
# `off` keeps every op that only moves data as a copy.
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


def place_concat_parts(
    ops: Sequence[OpBase],
    node_infos: Sequence[NodeInfo],
    op_ctx: OpContext,
    *,
    kept_names: frozenset[str],
) -> tuple[list[OpBase], list[NodeInfo]]:
    """Let the op that computes a part of a Concat write it into the Concat
    output (`--tensor-views multi-write`, the default; docs/tensor-views.md).

    A part qualifies if the Concat is the only reader of its tensor (and reads
    it once, without a view), one op writes it and that op's kernel can write
    its output through a view (`OpBase.view_output_fields`). The producer then
    writes the Concat output through the view of the part, and the Concat
    copies only the other parts; one whose parts are all in place is dropped.
    A Concat whose output is in `kept_names` (graph outputs, states) keeps its
    copies, and so does one with a runtime dim.
    """
    ops = list(ops)
    node_infos = list(node_infos)
    writers: dict[str, list[int]] = {}
    readers: dict[str, list[int]] = {}
    for index, op in enumerate(ops):
        for name in dict.fromkeys(op.output_names):
            writers.setdefault(name, []).append(index)
        for name in dict.fromkeys(op.input_names):
            readers.setdefault(name, []).append(index)
    dropped: set[int] = set()
    for index, op in enumerate(ops):
        if not isinstance(op, ConcatOp) or op.output in kept_names:
            continue
        shape = op_ctx.shape(op.output)
        if any(dim < 0 for dim in shape):
            continue
        axis = op.axis % len(shape)
        views = input_views(op_ctx, op)
        placed: list[int] = []
        offset = 0
        for part, name in enumerate(op.inputs):
            view = views.get(view_key("inputs", part))
            extent = (
                op_ctx.shape(name) if view is None else view.shape(op_ctx.shape(name))
            )[axis]
            writer = _part_writer(
                ops, op, part, name, view, index, writers, readers, op_ctx, kept_names
            )
            if writer is not None:
                field = _view_output_field(ops[writer], name, op_ctx)
                assert field is not None
                part_view = TensorView.part_along(len(shape), axis, offset, extent)
                ops[writer] = _write_through_view(
                    ops[writer], field, name, op.output, part_view, op_ctx
                )
                # The producer writes the Concat output now, not the part.
                writers[name].remove(writer)
                writers.setdefault(op.output, []).insert(0, writer)
                info = node_infos[writer]
                node_infos[writer] = dataclasses.replace(
                    info,
                    notes=(
                        *info.notes,
                        f"Writes {part_view.describe_write(op.output, name)} "
                        f"(part {part} of the Concat, in place)",
                    ),
                    written_parts=(
                        *info.written_parts,
                        WrittenPart(
                            info.outputs.index(name),
                            op.output,
                            part_view.written_elements(op.output),
                        ),
                    ),
                )
                placed.append(part)
            offset += extent
        if not placed:
            continue
        concat = op.with_parts_in_place(tuple(placed))
        op_ctx.copy_derived(op, concat)
        ops[index] = concat
        copied = [
            part for part in range(len(op.inputs)) if part not in concat.in_place_parts
        ]
        if not copied:
            dropped.add(index)
            continue
        node_infos[index] = dataclasses.replace(
            node_infos[index],
            notes=(
                *node_infos[index].notes,
                "Parts written in place by the ops that compute them: "
                + ", ".join(str(part) for part in placed),
            ),
            inputs_in_place=tuple(placed),
        )
    return (
        [op for index, op in enumerate(ops) if index not in dropped],
        [info for index, info in enumerate(node_infos) if index not in dropped],
    )


def _part_writer(
    ops: Sequence[OpBase],
    concat: ConcatOp,
    part: int,
    name: str,
    view: TensorView | None,
    concat_index: int,
    writers: Mapping[str, list[int]],
    readers: Mapping[str, list[int]],
    op_ctx: OpContext,
    kept_names: frozenset[str],
) -> int | None:
    """The index of the op that can write part `part` of `concat` in place."""
    if (
        view is not None
        or part in concat.in_place_parts
        or name in kept_names
        or concat.inputs.count(name) != 1
        or readers.get(name) != [concat_index]
    ):
        return None
    candidates = writers.get(name, [])
    if len(candidates) != 1 or candidates[0] >= concat_index:
        return None
    writer = ops[candidates[0]]
    field = _view_output_field(writer, name, op_ctx)
    if (
        field is None
        or field in output_views(op_ctx, writer)
        or op_ctx.dtype(name) != op_ctx.dtype(concat.output)
    ):
        return None
    return candidates[0]


def _view_output_field(op: OpBase, name: str, op_ctx: OpContext) -> str | None:
    """The output field of `op` that holds `name`, if its kernel can write it
    through a view."""
    for field in op.view_output_fields(op_ctx):
        if getattr(op, field) == name:
            return field
    return None


def _write_through_view(
    producer: OpBase,
    field: str,
    name: str,
    target: str,
    view: TensorView,
    op_ctx: OpContext,
) -> OpBase:
    """`producer` writing `target` through `view` where it wrote `name`."""
    rewritten = producer.remap_names({name: target})
    op_ctx.copy_derived(producer, rewritten)
    op_ctx.set_derived(
        rewritten, OUTPUT_VIEWS_KEY, {**output_views(op_ctx, producer), field: view}
    )
    return rewritten
