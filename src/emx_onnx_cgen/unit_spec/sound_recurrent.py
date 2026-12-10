"""Interval rules for the recurrent ops LSTM, GRU and RNN.

The rules run the recurrence on boxes, step by step: the gates from the
constant weights (``_interval_matmul`` is exact for a constant factor), the
activations as monotone functions, the products of gates and states as
interval products. A box per batch element and hidden unit keeps the
bound tight while the activations saturate (Sigmoid and Tanh within
[0, 1] and [-1, 1]).

With ``sequence_lens`` below the sequence length, a batch element stops
early (the reverse direction starts late): the rule then takes the hull of
the input over time for every step and the union of the states after any
number of steps, and 0 for the padded rows of ``Y``.
"""

from __future__ import annotations

import numpy as np

from .boxes import Box, NodeContext
from .sound import Result, _interval_matmul, _product, _rule

# The activations without alpha or beta, all monotone increasing.
_ACTIVATIONS = {
    "Relu": lambda x: np.maximum(x, 0.0),
    "Tanh": np.tanh,
    "Sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "Softsign": lambda x: x / (1.0 + np.abs(x)),
    "Softplus": lambda x: np.logaddexp(0.0, x),
}
_DEFAULT_ACTIVATIONS = {
    "LSTM": ("Sigmoid", "Tanh", "Tanh"),
    "GRU": ("Sigmoid", "Tanh"),
    "RNN": ("Tanh",),
}
_GATES = {"LSTM": 4, "GRU": 3, "RNN": 1}


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


# activation_alpha and activation_beta parameterize the activations the
# rule does not cover (Affine, LeakyRelu, ScaledTanh, ...).
@_rule(
    "LSTM",
    "GRU",
    "RNN",
    attributes=(
        "activations",
        "clip",
        "direction",
        "hidden_size",
        "input_forget",
        "layout",
        "linear_before_reset",
    ),
)
def _recurrent(ctx: NodeContext) -> Result:
    op_type = ctx.node.op_type
    direction = _text(ctx.attribute("direction", "forward"))
    if direction not in ("forward", "reverse", "bidirectional"):
        return None
    directions = 2 if direction == "bidirectional" else 1
    names = [_text(name) for name in ctx.attribute("activations", ())]  # type: ignore[union-attr]
    names = names or list(_DEFAULT_ACTIVATIONS[op_type]) * directions
    per_direction = len(_DEFAULT_ACTIVATIONS[op_type])
    if len(names) != per_direction * directions:
        return None
    if any(name not in _ACTIVATIONS for name in names):
        return None
    layout = int(ctx.attribute("layout", 0))  # type: ignore[call-overload]
    x = ctx.full(0)
    weights, recurrence = ctx.constant(1), ctx.constant(2)
    if x is None or x.low.ndim != 3 or weights is None or recurrence is None:
        return None
    if layout:
        x = Box(x.low.transpose(1, 0, 2), x.high.transpose(1, 0, 2))
    cell = _Cell.of(ctx, names, weights, recurrence, x.low.shape[1])
    if cell is None or cell.weights.shape[0] != directions:
        return None
    steps = x.low.shape[0]
    hull = _stops_early(ctx, steps)
    outputs = [
        cell.run(index, x, hull, reverse=direction == "reverse" or index == 1)
        for index in range(directions)
    ]
    y = Box(*(np.stack([run[0][side] for run in outputs], 1) for side in (0, 1)))
    finals = [
        Box(*(np.stack([run[part][side] for run in outputs]) for side in (0, 1)))
        for part in (1, 2)
    ]
    if layout:
        y = Box(y.low.transpose(2, 0, 1, 3), y.high.transpose(2, 0, 1, 3))
        finals = [
            Box(f.low.transpose(1, 0, 2), f.high.transpose(1, 0, 2)) for f in finals
        ]
    return [y, finals[0], finals[1]] if op_type == "LSTM" else [y, finals[0]]


def _stops_early(ctx: NodeContext, steps: int) -> bool:
    """Whether a batch element can stop before the last step."""
    if not ctx.name(4):
        return False
    lengths = ctx.constant(4)
    if lengths is not None:
        return bool(np.any(np.asarray(lengths) != steps))
    return True


class _Cell:
    """The step of one op with its constant weights, biases and peepholes."""

    def __init__(
        self,
        op_type: str,
        names: list[str],
        weights: np.ndarray,
        recurrence: np.ndarray,
        bias: np.ndarray,
        peepholes: np.ndarray | None,
        initial: tuple[Box, Box],
        clip: float | None,
        input_forget: bool,
        linear_before_reset: bool,
    ) -> None:
        self.op_type = op_type
        self.names = names
        self.weights = weights
        self.recurrence = recurrence
        self.bias = bias
        self.peepholes = peepholes
        self.initial = initial
        self.clip = clip
        self.input_forget = input_forget
        self.linear_before_reset = linear_before_reset
        self.hidden = recurrence.shape[-1]

    @classmethod
    def of(
        cls,
        ctx: NodeContext,
        names: list[str],
        weights: np.ndarray,
        recurrence: np.ndarray,
        batch: int,
    ) -> _Cell | None:
        op_type = ctx.node.op_type
        weights = np.asarray(weights, np.float64)
        recurrence = np.asarray(recurrence, np.float64)
        directions, rows = recurrence.shape[:2]
        hidden = recurrence.shape[-1]
        if rows != _GATES[op_type] * hidden or weights.shape[:2] != (directions, rows):
            return None
        bias = np.zeros((directions, 2 * rows))
        if ctx.name(3):
            constant = ctx.constant(3)
            if constant is None:
                return None
            bias = np.asarray(constant, np.float64)
        peepholes = None
        if op_type == "LSTM" and ctx.name(7):
            peepholes = ctx.constant(7)
            if peepholes is None:
                return None
            peepholes = np.asarray(peepholes, np.float64)
        layout = int(ctx.attribute("layout", 0))  # type: ignore[call-overload]
        states = [
            _initial(ctx, index, layout, (directions, batch, hidden))
            for index in (5, 6)
        ]
        if states[0] is None or states[1] is None:
            return None
        clip = ctx.attribute("clip", None)
        return cls(
            op_type,
            names,
            weights,
            recurrence,
            bias,
            peepholes,
            (states[0], states[1]),
            None if clip is None else float(clip),  # type: ignore[arg-type]
            bool(ctx.attribute("input_forget", 0)),
            bool(ctx.attribute("linear_before_reset", 0)),
        )

    def run(self, index: int, x: Box, hull: bool, *, reverse: bool):
        """Y (steps, batch, hidden), the last hidden and cell state of
        direction ``index``, each as (low, high)."""
        rows = self.weights.shape[1]
        projected = _interval_matmul(x, Box.point(self.weights[index].T))
        bias = self.bias[index, :rows] + self.bias[index, rows:]
        if self._reset_scales_bias():
            # The recurrent bias of h is multiplied by the reset gate.
            bias[2 * self.hidden :] = self.bias[index, 2 * self.hidden : rows]
        projected = Box(projected.low + bias, projected.high + bias)
        steps = projected.low.shape[0]
        if hull:
            projected = Box(
                np.broadcast_to(projected.low.min(axis=0), projected.low.shape),
                np.broadcast_to(projected.high.max(axis=0), projected.high.shape),
            )
        order = range(steps - 1, -1, -1) if reverse else range(steps)
        hidden = Box(self.initial[0].low[index], self.initial[0].high[index])
        cell = Box(self.initial[1].low[index], self.initial[1].high[index])
        ys: list[Box] = [None] * steps  # type: ignore[list-item]
        seen_hidden, seen_cell = hidden, cell
        for step in order:
            inputs = Box(projected.low[step], projected.high[step])
            hidden, cell = self.step(index, inputs, hidden, cell)
            ys[step] = hidden
            seen_hidden, seen_cell = (
                _union(seen_hidden, hidden),
                _union(seen_cell, cell),
            )
        if hull:
            # Any row of Y is the state after some number of steps, or 0.
            every = _union(seen_hidden, Box.point(np.zeros_like(hidden.low)))
            ys = [every] * steps
            hidden, cell = every, _union(seen_cell, Box.point(np.zeros_like(cell.low)))
        y = (np.stack([b.low for b in ys]), np.stack([b.high for b in ys]))
        return y, (hidden.low, hidden.high), (cell.low, cell.high)

    def step(self, index: int, inputs: Box, hidden: Box, cell: Box) -> tuple[Box, Box]:
        if self.op_type == "LSTM":
            return self._lstm(index, inputs, hidden, cell)
        if self.op_type == "GRU":
            return self._gru(index, inputs, hidden), cell
        recurrent = self._recurrent(index, hidden, 0)
        return self._activation(self.names[index], _sum(inputs, recurrent)), cell

    def _lstm(self, index: int, inputs: Box, hidden: Box, cell: Box) -> tuple[Box, Box]:
        gate_f, cell_g, cell_h = self.names[3 * index : 3 * index + 3]
        size = self.hidden

        def pre(gate: int, peephole: int | None, state: Box) -> Box:
            box = _sum(_gate(inputs, gate, size), self._recurrent(index, hidden, gate))
            if peephole is not None and self.peepholes is not None:
                weights = self.peepholes[index, peephole * size : (peephole + 1) * size]
                box = _sum(box, _product(Box.point(weights), state))
            return box

        # Gate order i, o, f, c; peepholes i, o, f.
        forget = self._activation(gate_f, pre(2, 2, cell))
        if self.input_forget:
            entry = Box(1.0 - forget.high, 1.0 - forget.low)
        else:
            entry = self._activation(gate_f, pre(0, 0, cell))
        candidate = self._activation(cell_g, pre(3, None, cell))
        new_cell = _sum(_product(forget, cell), _product(entry, candidate))
        output = self._activation(gate_f, pre(1, 1, new_cell))
        return _product(output, self._activation(cell_h, new_cell)), new_cell

    def _gru(self, index: int, inputs: Box, hidden: Box) -> Box:
        gate_f, gate_g = self.names[2 * index : 2 * index + 2]
        size = self.hidden
        # Gate order z, r, h.
        update = self._activation(
            gate_f, _sum(_gate(inputs, 0, size), self._recurrent(index, hidden, 0))
        )
        reset = self._activation(
            gate_f, _sum(_gate(inputs, 1, size), self._recurrent(index, hidden, 1))
        )
        if self.linear_before_reset:
            recurrent = _product(reset, self._recurrent(index, hidden, 2))
        else:
            recurrent = _interval_matmul(
                _product(reset, hidden),
                Box.point(self.recurrence[index, 2 * size : 3 * size].T),
            )
        candidate = self._activation(gate_g, _sum(_gate(inputs, 2, size), recurrent))
        return _blend(update, candidate, hidden)

    def _reset_scales_bias(self) -> bool:
        return self.op_type == "GRU" and self.linear_before_reset

    def _recurrent(self, index: int, hidden: Box, gate: int) -> Box:
        """``hidden @ R_gate^T``; the biases are in the input projection,
        except the one of h that the reset gate scales."""
        size, rows = self.hidden, self.weights.shape[1]
        product = _interval_matmul(
            hidden,
            Box.point(self.recurrence[index, gate * size : (gate + 1) * size].T),
        )
        if gate == 2 and self._reset_scales_bias():
            bias = self.bias[index, rows + gate * size : rows + (gate + 1) * size]
            return Box(product.low + bias, product.high + bias)
        return product

    def _activation(self, name: str, box: Box) -> Box:
        if self.clip is not None:
            # Whether a kernel clips this input or not: both are covered.
            clipped = Box(
                np.clip(box.low, -self.clip, self.clip),
                np.clip(box.high, -self.clip, self.clip),
            )
            box = _union(box, clipped)
        function = _ACTIVATIONS[name]
        return Box(function(box.low), function(box.high))


def _initial(
    ctx: NodeContext, index: int, layout: int, shape: tuple[int, int, int]
) -> Box | None:
    """initial_h (input 5) or initial_c (6) as (directions, batch, hidden);
    0 without it."""
    if not ctx.name(index) or (index == 6 and ctx.node.op_type != "LSTM"):
        return Box.point(np.zeros(shape))
    box = ctx.full(index)
    if box is None or box.low.ndim != 3:
        return None
    if layout:
        box = Box(box.low.transpose(1, 0, 2), box.high.transpose(1, 0, 2))
    return box if box.low.shape == shape else None


def _gate(box: Box, gate: int, size: int) -> Box:
    part = slice(gate * size, (gate + 1) * size)
    return Box(box.low[..., part], box.high[..., part])


def _sum(a: Box, b: Box) -> Box:
    return Box(a.low + b.low, a.high + b.high)


def _union(a: Box, b: Box) -> Box:
    return Box(np.minimum(a.low, b.low), np.maximum(a.high, b.high))


def _blend(update: Box, candidate: Box, hidden: Box) -> Box:
    """``(1 - z) * candidate + z * hidden``: a convex combination for z in
    [0, 1], extreme at a bound of z; interval products otherwise."""
    lows = [(1 - z) * candidate.low + z * hidden.low for z in (update.low, update.high)]
    highs = [
        (1 - z) * candidate.high + z * hidden.high for z in (update.low, update.high)
    ]
    convex = Box(np.minimum(*lows), np.maximum(*highs))
    general = _sum(
        _product(Box(1.0 - update.high, 1.0 - update.low), candidate),
        _product(update, hidden),
    )
    inside = (update.low >= 0) & (update.high <= 1)
    return Box(
        np.where(inside, convex.low, general.low),
        np.where(inside, convex.high, general.high),
    )
