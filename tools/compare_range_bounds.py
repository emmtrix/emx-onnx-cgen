"""Compare the spec's bounds with auto_LiRPA and with sampling.

For every tensor of the main graph, prints the bounds of the unit spec
(``interval``: interval propagation per element alone; ``spec``: its
intersection with the zonotope bound, as ``--spec-out`` states it), the
bounds of auto_LiRPA (IBP, CROWN, alpha-CROWN) and the min/max over
sampled inputs (uniform samples and, for few input elements, every corner
of the input box). The graph inputs take their box from
``com.emmtrix.spec.range``.

IBP is interval propagation per element, so it must equal ``interval`` up
to float rounding (except behind a Softmax, where the interval rule of
MatMul uses that the weights add up to 1), and ``spec`` is never wider; a bound inside the sampled
values is a bug. The width columns give each bound's width over the
sampled width.

auto_LiRPA needs Python 3.11, torch, onnx2torch and auto_LiRPA, which are
no dependencies of emx-onnx-cgen; install them in a separate environment
(the CPU wheel of torch is enough)::

    py -3.11 -m venv .venv-lirpa
    .venv-lirpa/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-lirpa/Scripts/python -m pip install -e . onnx2torch git+https://github.com/Verified-Intelligence/auto_LiRPA.git
    .venv-lirpa/Scripts/python tools/compare_range_bounds.py model.onnx

Exit code 1 if a bound excludes a sampled value.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

from emx_onnx_cgen.unit_spec.onnx_spec import build_onnx_spec

Bound = tuple[float, float]
_METHODS = ("IBP", "CROWN", "alpha-CROWN")
_MAX_CORNER_DIMS = 12


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    model = onnx.load(args.model)
    spec = build_onnx_spec(model)
    interval = build_onnx_spec(model, zonotopes=False)
    boxes = _input_boxes(model, spec)
    tensors = [name for node in model.graph.node for name in node.output if name]
    sampled = _sampled_bounds(model, boxes, tensors, args.samples, args.seed)
    lirpa = {name: _lirpa_bounds(model, boxes, name) for name in tensors}
    producers = {
        name: node.op_type for node in model.graph.node for name in node.output
    }

    columns = ("interval", "spec", *_METHODS)
    print("| tensor | op | sampled | " + " | ".join(columns) + " | widths |")
    print("|---|---|---|" + "---|" * len(columns) + "---|")
    violations = 0
    for name in tensors:
        tensor, interval_tensor = spec.tensor(name), interval.tensor(name)
        bounds = {
            "interval": interval_tensor.sound_range if interval_tensor else None,
            "spec": tensor.sound_range if tensor else None,
            **lirpa[name],
        }
        inner = sampled.get(name)
        cells, widths = [], []
        for key in columns:
            bound = bounds.get(key)
            if bound is None:
                cells.append("-")
                widths.append("-")
                continue
            cells.append(f"[{bound[0]:.4g}..{bound[1]:.4g}]")
            if inner is not None and _excludes(bound, inner):
                cells[-1] += " VIOLATION"
                violations += 1
            span = inner[1] - inner[0] if inner is not None else 0.0
            widths.append(f"{(bound[1] - bound[0]) / span:.2f}" if span > 0 else "-")
        sample_text = f"[{inner[0]:.4g}..{inner[1]:.4g}]" if inner else "-"
        print(
            f"| {name} | {producers[name]} | {sample_text} | "
            + " | ".join(cells)
            + f" | {' / '.join(widths)} |"
        )
    return 1 if violations else 0


def _input_boxes(model: onnx.ModelProto, spec) -> dict[str, tuple[Bound, tuple]]:
    initializers = {init.name for init in model.graph.initializer}
    boxes = {}
    for value in model.graph.input:
        if value.name in initializers:
            continue
        tensor = spec.tensor(value.name)
        if tensor is None or tensor.value_range is None or tensor.shape is None:
            raise SystemExit(
                f"Graph input {value.name} needs com.emmtrix.spec.range and a "
                "static shape"
            )
        if not all(isinstance(dim, int) for dim in tensor.shape):
            raise SystemExit(f"Graph input {value.name} has a dynamic shape")
        bound = (tensor.value_range.low, tensor.value_range.high)
        boxes[value.name] = (bound, tuple(tensor.shape))
    return boxes


def _sampled_bounds(model, boxes, tensors, count, seed) -> dict[str, Bound]:
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.output[:]
    probe.graph.output.extend(
        helper.make_value_info(name, onnx.TypeProto()) for name in tensors
    )
    evaluator = ReferenceEvaluator(probe)
    rng = np.random.default_rng(seed)
    dims = sum(int(np.prod(shape)) for _, shape in boxes.values())
    feeds_list = [
        {
            name: rng.uniform(low, high, shape).astype(np.float32)
            for name, ((low, high), shape) in boxes.items()
        }
        for _ in range(count)
    ]
    if dims <= _MAX_CORNER_DIMS:
        for corner in itertools.product((0, 1), repeat=dims):
            flat = iter(corner)
            feeds_list.append(
                {
                    name: np.array(
                        [
                            high if next(flat) else low
                            for _ in range(int(np.prod(shape)))
                        ],
                        dtype=np.float32,
                    ).reshape(shape)
                    for name, ((low, high), shape) in boxes.items()
                }
            )
    result: dict[str, list[float]] = {}
    for feeds in feeds_list:
        for name, value in zip(tensors, evaluator.run(None, feeds)):
            value = np.asarray(value)
            if value.size == 0 or not np.issubdtype(value.dtype, np.number):
                continue
            low, high = float(value.min()), float(value.max())
            current = result.setdefault(name, [low, high])
            current[0], current[1] = min(current[0], low), max(current[1], high)
    return {name: (low, high) for name, (low, high) in result.items()}


def _lirpa_bounds(model, boxes, tensor) -> dict[str, Bound | None]:
    import torch
    from auto_LiRPA import BoundedModule, BoundedTensor
    from auto_LiRPA.perturbations import PerturbationLpNorm
    from onnx2torch import convert

    try:
        submodel = _submodel(model, tensor)
        if not submodel.graph.input:
            return {}  # computed from constants only
        net = convert(submodel).eval()
        centers, bounded = [], []
        for value in submodel.graph.input:
            (low, high), shape = boxes[value.name]
            center = torch.full(shape, (low + high) / 2)
            perturbation = PerturbationLpNorm(
                norm=float("inf"),
                x_L=torch.full_like(center, low),
                x_U=torch.full_like(center, high),
            )
            centers.append(center)
            bounded.append(BoundedTensor(center, perturbation))
        module = BoundedModule(net, tuple(centers), verbose=0, device="cpu")
    except Exception as exc:  # noqa: BLE001 - report and go on
        print(f"{tensor}: auto_LiRPA cannot bound it ({exc})", file=sys.stderr)
        return {}
    bounds: dict[str, Bound | None] = {}
    for method in _METHODS:
        try:
            low, high = module.compute_bounds(x=tuple(bounded), method=method)
            bounds[method] = (float(low.detach().min()), float(high.detach().max()))
        except Exception as exc:  # noqa: BLE001
            print(f"{tensor}: {method} failed ({exc})", file=sys.stderr)
            bounds[method] = None
    return bounds


def _submodel(model: onnx.ModelProto, tensor: str) -> onnx.ModelProto:
    """The nodes ``tensor`` depends on, with ``tensor`` as the only output."""
    needed, nodes = {tensor}, []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            nodes.append(node)
            needed.update(name for name in node.input if name)
    nodes.reverse()
    graph = helper.make_graph(
        nodes,
        model.graph.name,
        [value for value in model.graph.input if value.name in needed],
        [helper.make_tensor_value_info(tensor, TensorProto.FLOAT, None)],
        [init for init in model.graph.initializer if init.name in needed],
    )
    return helper.make_model(
        graph, opset_imports=list(model.opset_import), ir_version=model.ir_version
    )


def _excludes(bound: Bound, inner: Bound) -> bool:
    tolerance = 1e-5 * max(1.0, abs(inner[0]), abs(inner[1]))
    return bound[0] > inner[0] + tolerance or bound[1] < inner[1] - tolerance


if __name__ == "__main__":
    sys.exit(main())
