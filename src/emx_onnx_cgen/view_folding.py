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
from .ir.ops import ConcatOp, PadOp, TransposeOp
from .ir.tensor_view import (
    INPUT_VIEWS_KEY,
    OUTPUT_VIEWS_KEY,
    DimOf,
    TensorView,
    input_views,
    output_views,
    view_key,
    view_keys,
)
from .state_aliasing import subgraph_references

# `--tensor-views`: `single-write` folds the ops that only move data into the
# kernels that read them, so that every variable keeps one writer;
# `multi-write` also lets an elementwise op write its output into the variable
# of an input that only it reads (in_place.py) and the op that computes a
# part of a Concat or the input of a Pad write it into their output
# (`place_concat_parts`);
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
    view_sources: frozenset[str] = frozenset(),
) -> tuple[list[OpBase], list[NodeInfo]]:
    """Drop every op that only moves data whose consumers all read its source
    through a view.

    An op stays if one of its outputs is in `kept_names` (graph outputs, whose
    buffer the caller owns) or its input is, unless the input is in
    `view_sources`: the ends of a growing state (a KV cache,
    docs/state-aliasing.md), which keep their rows when the state grows, so
    that a later kernel may read them (`growing_state_view_sources`). The
    input of a state of one size stays a copy: its writer overwrites it.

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
            name in kept_names
            or (
                getattr(op, field) in kept_names
                and getattr(op, field) not in view_sources
            )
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
    if (
        isinstance(consumer, TransposeOp)
        and isinstance(producer, TransposeOp)
        and consumer.input_fields_reading(name)
    ):
        return _Fold(index, name, source, {}, "", producer.perm)
    composed = _views_through(consumer, name, view, op_ctx)
    if composed is None:
        return None
    existing = input_views(op_ctx, consumer)
    if all(value.is_identity for value in composed.values()) and not any(
        key in existing for key in composed
    ):
        return _Fold(index, name, source, composed, "")
    return _Fold(
        index, name, source, composed, _note(producer, op_type, name, source, view)
    )


def _views_through(
    consumer: OpBase, name: str, view: TensorView, op_ctx: OpContext
) -> dict[str, TensorView] | None:
    """The views of the input slots of `consumer` that read `name` once it
    reads `name` as `view` of another tensor, or None if its kernel cannot
    read them through a view."""
    fields = consumer.input_fields_reading(name)
    if not fields:
        return None
    existing = input_views(op_ctx, consumer)
    keys = view_keys(consumer, fields, name)
    if view.value_map is not None and any(
        key in existing and existing[key].value_map is not None for key in keys
    ):
        return None
    composed = {
        key: view.then(existing[key]) if key in existing else view for key in keys
    }
    if any(not value.is_identity for value in composed.values()) and not set(
        fields
    ) <= set(consumer.view_input_fields(op_ctx)):
        return None
    if any(
        value.value_map is not None
        and not consumer.reads_value_view(key.partition("[")[0], value, op_ctx)
        for key, value in composed.items()
    ):
        return None
    return composed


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
    growing_states: Mapping[str, str] | None = None,
) -> tuple[list[OpBase], list[NodeInfo]]:
    """Let the op that computes a part of a Concat write it into the Concat
    output, and the op that computes the input of a Pad write it into the
    interior of the Pad output (`--tensor-views multi-write`, the default;
    docs/tensor-views.md).

    A part qualifies if one op writes it and that op's kernel can write its
    output through a view (`OpBase.view_output_fields`), the Concat reads it
    once and without a view, and every other op that reads it can read it
    through a view (`OpBase.view_input_fields`): they read it from the Concat
    output then. The producer writes the Concat output through the view of
    the part, and the Concat copies only the other parts; one whose parts are
    all in place is dropped. A Concat whose output is in `kept_names` (graph
    outputs, states) keeps its copies, and so does one with a runtime dim.
    The input of a Pad with constant, static padding (`PadOp.interior_view`,
    as `--explicit-padding` inserts it in front of Conv) qualifies the same
    way; the Pad then writes only the padding.

    `growing_states` maps the output of a growing state (a KV cache,
    docs/state-aliasing.md) to its input. The Concat that appends to it,
    `Concat(past, new)`, has the rows of `past` in place already; the op that
    computes `new` writes it behind them, at the runtime length of `past`
    (`DimOf`), and state aliasing drops the Concat.

    The ops are visited from the last to the first: a Concat that computes a
    part of a later Concat, or the input of a Pad, writes into that one's
    output, and its own parts then go there too (the nested Concats of
    DenseNet's dense blocks).
    """
    placer = _PartPlacer(
        list(ops), list(node_infos), op_ctx, kept_names, dict(growing_states or {})
    )
    for index in reversed(range(len(placer.ops))):
        placer.place(index)
    return placer.result()


class _PartPlacer:
    """The state of `place_concat_parts`: the ops and their node infos, and
    which ops write and read each tensor."""

    def __init__(
        self,
        ops: list[OpBase],
        node_infos: list[NodeInfo],
        op_ctx: OpContext,
        kept_names: frozenset[str],
        growing_states: Mapping[str, str],
    ) -> None:
        self.ops = ops
        self.node_infos = node_infos
        self.op_ctx = op_ctx
        self.kept_names = kept_names
        self.growing_states = growing_states
        self.writers: dict[str, list[int]] = {}
        self.readers: dict[str, list[int]] = {}
        for index, op in enumerate(ops):
            for name in dict.fromkeys(op.output_names):
                self.writers.setdefault(name, []).append(index)
            for name in dict.fromkeys(op.input_names):
                self.readers.setdefault(name, []).append(index)
        self.subgraph_reads = subgraph_references(
            value for info in node_infos for value in info.attrs.values()
        )
        self.dropped: set[int] = set()

    def result(self) -> tuple[list[OpBase], list[NodeInfo]]:
        return (
            [op for index, op in enumerate(self.ops) if index not in self.dropped],
            [
                info
                for index, info in enumerate(self.node_infos)
                if index not in self.dropped
            ],
        )

    def place(self, index: int) -> None:
        """Place the parts of the op at `index` that qualify, if it is a
        Concat or a Pad."""
        op = self.ops[index]
        if isinstance(op, ConcatOp):
            self._place_concat_parts(index, op)
        elif isinstance(op, PadOp):
            self._place_pad_input(index, op)

    def _place_concat_parts(self, index: int, op: ConcatOp) -> None:
        target_shape = self.op_ctx.shape(op.output)
        # The valid rows of a growing state: part 0, in place already. The
        # parts behind it start at its runtime length.
        state_rows: DimOf | None = None
        if op.output in self.growing_states:
            state_rows = self._state_rows(op, self.growing_states[op.output])
            if state_rows is None:
                return
        elif op.output in self.kept_names or any(dim < 0 for dim in target_shape):
            return
        # Set if the Concat writes into the output of a later Concat or Pad.
        outer = output_views(self.op_ctx, op).get("output")
        shape = target_shape if outer is None else outer.shape(target_shape)
        axis = op.axis % len(shape)
        views = input_views(self.op_ctx, op)
        placed: list[int] = []
        offset = 0
        for part, name in enumerate(op.inputs):
            if state_rows is not None and part == 0:
                continue
            view = views.get(view_key("inputs", part))
            extent = (
                self.op_ctx.shape(name)
                if view is None
                else view.shape(self.op_ctx.shape(name))
            )[axis]
            if extent < 0:
                # The parts behind it would start at a second runtime term.
                break
            part_view = TensorView.part_along(
                len(shape), axis, offset, extent, state_rows
            )
            offset += extent
            if outer is not None:
                part_view = outer.then(part_view)
            if (
                view is None
                and part not in op.in_place_parts
                and op.inputs.count(name) == 1
                and self._place_part(
                    index, name, part_view, f"part {part} of the Concat"
                )
            ):
                placed.append(part)
        if placed:
            self._copy_only_others(index, placed)

    def _state_rows(self, op: ConcatOp, state_input: str) -> DimOf | None:
        """The runtime length of the growing state `state_input`, if `op`
        appends to it and its other axes are static."""
        shape = self.op_ctx.shape(op.output)
        axis = op.axis % len(shape)
        if not op.appends_to_state(state_input, op.output, axis, len(shape)) or any(
            dim < 0 for index, dim in enumerate(shape) if index != axis
        ):
            return None
        value_type = self.op_ctx.graph.find_value(state_input).type
        dim_params = getattr(value_type, "dim_params", ())
        spelling = (
            dim_params[axis]
            if axis < len(dim_params) and dim_params[axis]
            else f"{state_input}.shape[{axis}]"
        )
        return DimOf(state_input, axis, spelling)

    def _place_pad_input(self, index: int, op: PadOp) -> None:
        interior = op.interior_view(self.op_ctx)
        if (
            interior is None
            or op.input_in_place
            or op.output in self.kept_names
            or "input0" in input_views(self.op_ctx, op)
            or not self._place_part(index, op.input0, interior, "input of the Pad")
        ):
            return
        pad = op.with_input_in_place()
        self.op_ctx.copy_derived(op, pad)
        self.ops[index] = pad
        info = self.node_infos[index]
        self.node_infos[index] = dataclasses.replace(
            info,
            notes=(
                *info.notes,
                "Input written in place by the op that computes it: writes "
                "only the padding",
            ),
            inputs_in_place=(0,),
        )

    def _place_part(
        self, consumer_index: int, name: str, part_view: TensorView, where: str
    ) -> bool:
        """Let the op that computes `name`, which the op at `consumer_index`
        reads as `where`, write it into that op's output through `part_view`,
        if it qualifies."""
        target = self.ops[consumer_index].output
        writer = self._part_writer(consumer_index, name)
        if writer is None:
            return False
        reads = self._other_reads(name, consumer_index, part_view)
        if reads is None:
            return False
        field = _view_output_field(self.ops[writer], name, self.op_ctx)
        assert field is not None
        self.ops[writer] = _write_through_view(
            self.ops[writer], field, name, target, part_view, self.op_ctx
        )
        # The producer writes the output of the consumer now, not `name`.
        self.writers[name].remove(writer)
        self.writers.setdefault(target, []).insert(0, writer)
        info = self.node_infos[writer]
        self.node_infos[writer] = dataclasses.replace(
            info,
            notes=(
                *info.notes,
                f"Writes {part_view.describe_write(target, name)} ({where}, in place)",
            ),
            written_parts=(
                *info.written_parts,
                WrittenPart(
                    info.outputs.index(name),
                    target,
                    part_view.written_elements(target),
                ),
            ),
        )
        for reader, views in reads.items():
            self._read_part(reader, name, target, part_view, views, where)
        return True

    def _part_writer(self, consumer_index: int, name: str) -> int | None:
        """The index of the op that can write `name` into the output of the
        op at `consumer_index`."""
        if name in self.kept_names or name in self.subgraph_reads:
            return None
        candidates = self.writers.get(name, [])
        if len(candidates) != 1 or candidates[0] >= consumer_index:
            return None
        writer = self.ops[candidates[0]]
        field = _view_output_field(writer, name, self.op_ctx)
        target = self.ops[consumer_index].output
        if (
            field is None
            or field in output_views(self.op_ctx, writer)
            or self.op_ctx.dtype(name) != self.op_ctx.dtype(target)
        ):
            return None
        return candidates[0]

    def _other_reads(
        self, name: str, consumer_index: int, part_view: TensorView
    ) -> dict[int, dict[str, TensorView]] | None:
        """The views through which the ops other than the consumer that read
        `name` read it once it is placed through `part_view`, or None if one
        of them cannot."""
        reads: dict[int, dict[str, TensorView]] = {}
        for reader in self.readers.get(name, ()):
            if reader == consumer_index:
                continue
            views = _views_through(self.ops[reader], name, part_view, self.op_ctx)
            if views is None:
                return None
            reads[reader] = views
        return reads

    def _read_part(
        self,
        reader: int,
        name: str,
        target: str,
        part_view: TensorView,
        views: Mapping[str, TensorView],
        where: str,
    ) -> None:
        """Let the op at `reader` read `name` from `target`, which holds it
        (as `where`)."""
        note = f"Reads {part_view.describe(target, name)} ({where}, written in place)"
        self.ops[reader] = _read_through_views(
            self.ops[reader], _Fold(reader, name, target, views, note), self.op_ctx
        )
        self.readers[name].remove(reader)
        target_readers = self.readers.setdefault(target, [])
        if reader not in target_readers:
            target_readers.append(reader)
        info = self.node_infos[reader]
        elements = part_view.written_elements(target)
        folded = {item.index: item for item in info.folded_inputs}
        for slot, read in enumerate(info.read_inputs()):
            if read == name:
                nodes = folded[slot].nodes if slot in folded else ()
                folded[slot] = FoldedInput(slot, target, nodes, elements)
        self.node_infos[reader] = dataclasses.replace(
            info,
            notes=(*info.notes, note),
            folded_inputs=tuple(folded[slot] for slot in sorted(folded)),
        )

    def _copy_only_others(self, index: int, placed: Sequence[int]) -> None:
        """Let the Concat at `index` copy only the parts not in `placed`, or
        drop it if it copies none."""
        op = self.ops[index]
        assert isinstance(op, ConcatOp)
        concat = op.with_parts_in_place(tuple(placed))
        self.op_ctx.copy_derived(op, concat)
        self.ops[index] = concat
        if len(concat.in_place_parts) == len(concat.inputs):
            self.dropped.add(index)
            return
        info = self.node_infos[index]
        self.node_infos[index] = dataclasses.replace(
            info,
            notes=(
                *info.notes,
                "Parts written in place by the ops that compute them: "
                + ", ".join(str(part) for part in placed),
            ),
            inputs_in_place=tuple(placed),
        )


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
