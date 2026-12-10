"""Interval rules for the control flow ops If, Loop and Scan.

They run their subgraphs on boxes (``Subgraphs`` in ``sound.py``). If runs
the branch its condition picks, or both, and joins their outputs. Scan and
Loop run their body once per iteration, as emx unrolls Scan, with the
states the iteration before gave: the bounds are those of the iterations
themselves, not of a fixpoint. A Loop gives up beyond ``_MAX_ITERATIONS``.
The bounds of the subgraphs' tensors join over the runs and are kept only
where the rule gives up on no iteration.
"""

from __future__ import annotations

import numpy as np
import onnx

from .boxes import Box, NodeContext
from .sound import Result, SubgraphRun, _constant_box, _rule, _static, join

_MAX_ITERATIONS = 1024


def _joined_runs(runs: list[dict[str, Box]]) -> dict[str, Box]:
    """Per tensor of every run, the join of its boxes."""
    if not runs:
        return {}
    joined = dict(runs[0])
    for run in runs[1:]:
        joined = {
            name: join(box, run[name]) for name, box in joined.items() if name in run
        }
    return joined


def _joined(boxes: list[Box | None]) -> Box | None:
    if not boxes or any(box is None for box in boxes):
        return None
    result = boxes[0]
    for box in boxes[1:]:
        assert result is not None and box is not None
        result = join(result, box)
    return result


def _graph(ctx: NodeContext, name: str) -> onnx.GraphProto | None:
    graph = ctx.attribute(name, None)
    return graph if isinstance(graph, onnx.GraphProto) else None


@_rule("If", attributes=("else_branch", "then_branch"))
def _if(ctx: NodeContext) -> Result:
    """The branch the condition picks, or the join of both. Both branches
    run where the condition is not a constant: the lowering computes both
    and selects, so the tensors of both get bounds."""
    subgraphs = ctx.subgraphs
    if subgraphs is None:
        return None
    condition = ctx.box(0)
    picked = branches = {"then_branch", "else_branch"}
    if condition is not None:
        low, high = condition.hull()
        if low > 0 or high < 0:
            picked = {"then_branch"}
        elif low == high == 0:
            picked = {"else_branch"}
    run_branches = picked if ctx.constant(0) is not None else branches
    outputs: list[list[Box | None]] = [[] for _ in ctx.node.output]
    for branch in sorted(run_branches, reverse=True):
        graph = _graph(ctx, branch)
        if graph is None or len(graph.output) != len(ctx.node.output):
            return None
        run = subgraphs.run(graph, ctx, {})
        subgraphs.record(run.tensors())
        if branch in picked:
            for index, value in enumerate(graph.output):
                outputs[index].append(run.full(value.name))
    return [_joined(boxes) for boxes in outputs]


def _full_input(ctx: NodeContext, index: int) -> tuple[Box, tuple[int, ...] | None]:
    box = ctx.full(index)
    if box is None:
        raise _NoBound
    return box, ctx.static_shape(index)


class _NoBound(Exception):
    """An input or an iteration without a bound."""


@_rule(
    "Scan",
    attributes=(
        "body",
        "num_scan_inputs",
        "scan_input_axes",
        "scan_input_directions",
        "scan_output_axes",
        "scan_output_directions",
    ),
)
def _scan(ctx: NodeContext) -> Result:
    """The body once per slice, the states passed on; the scan outputs are
    the stacked outputs of the iterations. Scan 8 (with sequence_lens and
    a batch axis) is not covered."""
    subgraphs = ctx.subgraphs
    body = _graph(ctx, "body")
    if subgraphs is None or body is None or ctx.opset < 9:
        return None
    try:
        return _run_scan(ctx, body)
    except _NoBound:
        return None


def _run_scan(ctx: NodeContext, body: onnx.GraphProto) -> Result:
    assert ctx.subgraphs is not None
    scans = int(ctx.attribute("num_scan_inputs", 0))  # type: ignore[call-overload]
    states = len(ctx.node.input) - scans
    sequences = [_full_input(ctx, states + index) for index in range(scans)]
    if any(shape is None for _, shape in sequences) or not sequences:
        return None
    axes = list(ctx.attribute("scan_input_axes", [0] * scans))  # type: ignore[call-overload]
    directions = list(ctx.attribute("scan_input_directions", [0] * scans))  # type: ignore[call-overload]
    axes = [
        int(axis) % len(shape)  # type: ignore[arg-type]
        for axis, (_, shape) in zip(axes, sequences)
    ]
    length = sequences[0][1][axes[0]]  # type: ignore[index]
    if length > _MAX_ITERATIONS:
        return None
    names = [value.name for value in body.input]
    outputs = [value.name for value in body.output]
    carried = [_full_input(ctx, index) for index in range(states)]
    runs: list[dict[str, Box]] = []
    stacked: list[list[Box | None]] = [[] for _ in outputs[states:]]
    for step in range(length):
        feeds = dict(zip(names, carried))
        for index, ((box, shape), axis, direction) in enumerate(
            zip(sequences, axes, directions)
        ):
            position = length - 1 - step if direction else step
            assert shape is not None
            feeds[names[states + index]] = (
                Box(
                    np.take(box.low, position, axis), np.take(box.high, position, axis)
                ),
                shape[:axis] + shape[axis + 1 :],
            )
        run = ctx.subgraphs.run(body, ctx, feeds)
        runs.append(run.tensors())
        carried = [
            _state(run, name, shape) for name, (_, shape) in zip(outputs, carried)
        ]
        for index, name in enumerate(outputs[states:]):
            stacked[index].append(run.full(name))
    ctx.subgraphs.record(_joined_runs(runs))
    output_axes = list(ctx.attribute("scan_output_axes", [0] * len(stacked)))  # type: ignore[call-overload]
    output_directions = list(
        ctx.attribute("scan_output_directions", [0] * len(stacked))  # type: ignore[call-overload]
    )
    results: list[Box | None] = [box for box, _ in carried]
    for index, boxes in enumerate(stacked):
        if output_directions[index]:
            boxes = boxes[::-1]
        results.append(_stack(boxes, int(output_axes[index])))
    return results


def _state(run: SubgraphRun, name: str, shape: tuple[int, ...] | None):
    box = run.full(name)
    if box is None:
        raise _NoBound
    return box, shape


def _stack(boxes: list[Box | None], axis: int) -> Box | None:
    """The outputs of the iterations stacked along ``axis``; one interval
    where their shapes are not known."""
    joined = _joined(boxes)
    if joined is None:
        return None
    shapes = {box.low.shape for box in boxes if box is not None}
    if len(shapes) != 1 or not next(iter(shapes)):
        return Box.interval(*joined.hull())
    rank = len(next(iter(shapes))) + 1
    axis %= rank
    return Box(
        np.stack([box.low for box in boxes if box is not None], axis),
        np.stack([box.high for box in boxes if box is not None], axis),
    )


@_rule("Loop", attributes=("body",))
def _loop(ctx: NodeContext) -> Result:
    """The body once per iteration while the trip count and the condition
    may let it continue; the final states join those after every number
    of iterations at which it may stop, a scan output joins the outputs of
    all iterations. No bound beyond ``_MAX_ITERATIONS``."""
    subgraphs = ctx.subgraphs
    body = _graph(ctx, "body")
    if subgraphs is None or body is None:
        return None
    try:
        return _run_loop(ctx, body)
    except _NoBound:
        return None


def _run_loop(ctx: NodeContext, body: onnx.GraphProto) -> Result:
    assert ctx.subgraphs is not None
    least, most = 0, None
    if ctx.name(0):
        trip = ctx.box(0)
        if trip is None:
            return None
        low, high = trip.hull()
        least, most = max(int(np.ceil(low)), 0), max(int(np.floor(high)), 0)
    may_run = may_skip = True
    if ctx.name(1):
        condition = ctx.box(1)
        if condition is None:
            return None
        low, high = condition.hull()
        may_run, may_skip = not low == high == 0, low <= 0 <= high
    names = [value.name for value in body.input]
    outputs = [value.name for value in body.output]
    count = len(ctx.node.input) - 2
    carried = [_full_input(ctx, 2 + index) for index in range(count)]
    counted = bool(ctx.name(0))
    final: list[Box] | None = None
    if may_skip or (counted and least == 0):
        final = [box for box, _ in carried]
    runs: list[dict[str, Box]] = []
    scanned: list[list[Box | None]] = [[] for _ in outputs[1 + count :]]
    step = 0
    running = may_run and most != 0
    while running:
        if step >= _MAX_ITERATIONS:
            return None
        iteration = np.asarray(step, np.int64)
        constants = {names[0]: iteration} if names[0] else {}
        feeds = {
            names[1]: (_constant_box(np.asarray(True)), ()),
            **dict(zip(names[2:], carried)),
        }
        run = ctx.subgraphs.run(body, ctx, feeds, constants)  # type: ignore[arg-type]
        runs.append(run.tensors())
        condition = run.boxes.get(outputs[0])
        carried = [
            _state(run, name, _static(run.shapes.get(name)))
            for name in outputs[1 : 1 + count]
        ]
        for index, name in enumerate(outputs[1 + count :]):
            scanned[index].append(run.full(name))
        step += 1
        low, high = condition.hull() if condition is not None else (0.0, 1.0)
        stops = low <= 0 <= high or (counted and step >= least)
        if stops:
            states = [box for box, _ in carried]
            final = (
                states if final is None else [join(a, b) for a, b in zip(final, states)]
            )
        running = high > 0 or low < 0
        running = running and (most is None or step < most)
    ctx.subgraphs.record(_joined_runs(runs))
    if final is None:
        return None
    results: list[Box | None] = list(final)
    for boxes in scanned:
        joined = _joined(boxes)
        # (iterations, ...): one leading axis of extent 1 for all of them.
        results.append(
            None if joined is None else Box(joined.low[None], joined.high[None])
        )
    return results
