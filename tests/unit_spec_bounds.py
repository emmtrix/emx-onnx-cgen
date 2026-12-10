"""Interval bounds of small models, checked against ONNX Runtime."""

from __future__ import annotations

from typing import Callable

import ml_dtypes
import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from emx_onnx_cgen.unit_spec.sound import sound_bounds


_TYPE_NAMES = {
    ml_dtypes.int4: "int4",
    ml_dtypes.uint4: "uint4",
    np.float32: "float",
    np.int64: "int64",
    np.int32: "int32",
    np.uint8: "uint8",
    np.int8: "int8",
    np.int16: "int16",
    np.uint16: "uint16",
    np.bool_: "bool",
}

Ranges = dict[str, tuple[tuple[int, ...], type, float, float]]


def checked_bounds(
    nodes: list[onnx.NodeProto],
    ranges: Ranges,
    constants: dict[str, np.ndarray] | None = None,
    *,
    types: dict[str, type] | None = None,
    reference: bool = False,
    samples: int = 30,
    opset: int = 21,
    run: Callable[[dict[str, np.ndarray]], list[np.ndarray]] | None = None,
    vertices: int = 0,
) -> dict[str, tuple[float, float]]:
    """The bounds of the outputs of ``nodes``, checked to hold for the
    outputs of ONNX Runtime (or of onnx.reference, or of ``run``) on the
    bounds of the ranges, on random inputs within them and on ``vertices``
    random corners of the ranges (each element at one of its bounds, where
    ops with negative weights reach their extremes). ``types`` gives the
    type of each output (float by default)."""
    constants = constants or {}
    types = types or {}
    outputs = [name for node in nodes for name in node.output if name]
    graph = helper.make_graph(
        nodes,
        "g",
        [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(np.dtype(dtype)), shape
            )
            for name, (shape, dtype, _, _) in ranges.items()
        ],
        [
            helper.make_tensor_value_info(
                name,
                helper.np_dtype_to_tensor_dtype(np.dtype(types.get(name, np.float32))),
                None,
            )
            for name in outputs
        ],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", opset),
            helper.make_operatorsetid("com.microsoft", 1),
        ],
    )
    model.ir_version = 10
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {
        info.name: tuple(dim.dim_value for dim in info.type.tensor_type.shape.dim)
        for info in (*inferred.graph.value_info, *inferred.graph.output)
        if info.type.tensor_type.HasField("shape")
        and all(dim.HasField("dim_value") for dim in info.type.tensor_type.shape.dim)
    }
    bounds = sound_bounds(
        model.graph,
        {name: (low, high) for name, (_, _, low, high) in ranges.items()},
        constants,
        shapes
        | {name: shape for name, (shape, _, _, _) in ranges.items()}
        | {name: value.shape for name, value in constants.items()},
        {name: _TYPE_NAMES[dtype] for name, (_, dtype, _, _) in ranges.items()}
        | {name: _TYPE_NAMES[value.dtype.type] for name, value in constants.items()}
        | {name: _TYPE_NAMES[types.get(name, np.float32)] for name in outputs},
        opset,
    )
    if run is None and reference:
        evaluator = ReferenceEvaluator(model)
        run = lambda feeds: evaluator.run(outputs, feeds)  # noqa: E731
    elif run is None:
        import onnxruntime as ort

        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        run = lambda feeds: session.run(outputs, feeds)  # noqa: E731
    rng = np.random.default_rng(0)

    def sample(shape: tuple[int, ...], dtype: type, low: float, high: float):
        if dtype is np.float32:
            return rng.uniform(low, high, shape).astype(np.float32)
        return rng.integers(int(low), int(high), shape, endpoint=True).astype(dtype)

    feeds_list = [
        {
            name: np.full(shape, low, dtype)
            for name, (shape, dtype, low, _) in ranges.items()
        },
        {
            name: np.full(shape, high, dtype)
            for name, (shape, dtype, _, high) in ranges.items()
        },
    ] + [{name: sample(*spec) for name, spec in ranges.items()} for _ in range(samples)]

    def corner(shape: tuple[int, ...], dtype: type, low: float, high: float):
        return np.where(rng.random(shape) < 0.5, low, high).astype(dtype)

    feeds_list += [
        {name: corner(*spec) for name, spec in ranges.items()} for _ in range(vertices)
    ]
    for feeds in feeds_list:
        for name, value in zip(outputs, run(feeds)):
            value = np.asarray(value, np.float64)
            if name not in bounds or value.size == 0:
                continue
            low, high = bounds[name]
            tolerance = 1e-6 * max(1.0, abs(low), abs(high))
            assert low - tolerance <= value.min(), (name, value.min(), bounds[name])
            assert value.max() <= high + tolerance, (name, value.max(), bounds[name])
    return {name: bounds[name] for name in outputs if name in bounds}
