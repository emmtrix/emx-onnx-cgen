from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from shared.scalar_functions import ScalarFunction
from shared.scalar_types import ScalarType

from ...errors import CodegenError, ShapeInferenceError, UnsupportedOpError
from ..axis_loops import AxisLoopNest, ElementLoopNest
from ..helper_calls import (
    HelperCall,
    InputElement,
    MinusMaximum,
    SumOfExpMinusMaximum,
)
from ..op_base import (
    CEmitterCompat,
    ConvLikeOpBase,
    EmitContext,
    Emitter,
    GemmLikeOpBase,
    MatMulLikeOpBase,
    RenderableOpBase,
    window_bounds_checks,
)
from ..op_context import OpContext
from ..tensor_param import TensorParam
from ..tensor_view import TensorView, input_views, seen_dim_names, view_key


def _shape_product(shape: tuple[int, ...]) -> int:
    product = 1
    for dim in shape:
        if dim < 0:
            raise ShapeInferenceError(
                f"Cannot compute static shape product for dynamic shape {shape}"
            )
        product *= dim
    return product


def _shape_product_expr(
    shape: tuple[int, ...],
    dim_names: dict[int, str] | None = None,
) -> int | str:
    if not shape:
        return 1
    dim_exprs = CEmitterCompat.shape_dim_exprs(shape, dim_names)
    if len(dim_exprs) == 1:
        return dim_exprs[0]
    return " * ".join(str(dim) for dim in dim_exprs)


def _broadcast_batch_shapes(
    left: tuple[int, ...], right: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    max_rank = max(len(left), len(right))
    left_padded = (1,) * (max_rank - len(left)) + left
    right_padded = (1,) * (max_rank - len(right)) + right
    broadcast_shape: list[int] = []
    for left_dim, right_dim in zip(left_padded, right_padded):
        if not (left_dim == right_dim or left_dim == 1 or right_dim == 1):
            raise ShapeInferenceError(
                f"MatMul batch dimensions must be broadcastable, got {left} x {right}"
            )
        broadcast_shape.append(max(left_dim, right_dim))
    return tuple(broadcast_shape), left_padded, right_padded


def _resolve_matmul_spec(ctx: OpContext, input0: str, input1: str) -> dict[str, object]:
    input0_shape = ctx.shape(input0)
    input1_shape = ctx.shape(input1)
    if len(input0_shape) < 1 or len(input1_shape) < 1:
        raise UnsupportedOpError(
            f"MatMul inputs must be at least 1D, got {input0_shape} x {input1_shape}"
        )
    left_vector = len(input0_shape) == 1
    right_vector = len(input1_shape) == 1
    input0_effective = (1, input0_shape[0]) if left_vector else input0_shape
    input1_effective = (input1_shape[0], 1) if right_vector else input1_shape
    m, k_left = input0_effective[-2], input0_effective[-1]
    k_right, n = input1_effective[-2], input1_effective[-1]
    if k_left != k_right:
        raise ShapeInferenceError(
            f"MatMul inner dimensions must match, got {k_left} and {k_right}"
        )
    batch_shape, input0_batch_shape, input1_batch_shape = _broadcast_batch_shapes(
        input0_effective[:-2],
        input1_effective[:-2],
    )
    if left_vector and right_vector:
        output_shape = batch_shape
    elif left_vector:
        output_shape = batch_shape + (n,)
    elif right_vector:
        output_shape = batch_shape + (m,)
    else:
        output_shape = batch_shape + (m, n)
    return {
        "input0_shape": input0_shape,
        "input1_shape": input1_shape,
        "output_shape": output_shape,
        "batch_shape": batch_shape,
        "input0_batch_shape": input0_batch_shape,
        "input1_batch_shape": input1_batch_shape,
        "m": m,
        "n": n,
        "k": k_left,
        "left_vector": left_vector,
        "right_vector": right_vector,
    }


def _view_suffix(
    emitter: Emitter, tensor: str, shape: tuple[int, ...], view: TensorView | None
) -> tuple[tuple[int, ...], str]:
    """The shape the op sees and the declarator of the parameter (source shape)."""
    dim_names = emitter.dim_names_for(tensor)
    if view is None:
        return shape, emitter.param_array_suffix(shape, dim_names)
    source_shape = emitter.ctx_shape(tensor)
    return view.shape(source_shape), emitter.param_array_suffix(source_shape, dim_names)


def _viewed_input(
    emitter: Emitter,
    op: RenderableOpBase,
    field: str,
    name: str,
    c_type: str,
    shape: tuple[int, ...],
) -> TensorParam:
    """Input `field` of `op` as a parameter: declared as `shape` (the shape the op
    sees) or, if `op` reads it through a view, with the shape of its source."""
    view = input_views(emitter, op).get(field)
    _, suffix = _view_suffix(emitter, getattr(op, field), shape, view)
    return TensorParam(name, c_type, suffix, False, view=view)


def _matmul_output_vars(
    loop_nest: ElementLoopNest,
    batch_rank: int,
    left_vector: bool,
    right_vector: bool,
) -> tuple[tuple[str, ...], str | None, str | None]:
    """Subscripts of the batch axes, the row and the column of a MatMul output.

    A vector operand has no row (left) or column (right) axis in the output: `None`.
    """
    index_vars = loop_nest.index_vars
    row_var = None if left_vector else index_vars[-1 if right_vector else -2]
    col_var = None if right_vector else index_vars[-1]
    return index_vars[:batch_rank], row_var, col_var


@dataclass(frozen=True)
class MatMulOp(MatMulLikeOpBase):
    input0: str
    input1: str
    output: str

    def accumulation_order(self) -> str | None:
        return "in ascending order of k"

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def infer_types(self, ctx: OpContext) -> None:
        input0_dtype = ctx.dtype(self.input0)
        input1_dtype = ctx.dtype(self.input1)
        if input0_dtype != input1_dtype:
            raise UnsupportedOpError(
                "MatMul expects matching input dtypes, "
                f"got {input0_dtype.onnx_name} and {input1_dtype.onnx_name}"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input0_dtype)
            output_dtype = input0_dtype
        if output_dtype != input0_dtype:
            raise UnsupportedOpError(
                "MatMul expects output dtype to match inputs, "
                f"got {output_dtype.onnx_name} and {input0_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        spec = _resolve_matmul_spec(ctx, self.input0, self.input1)
        output_shape = spec["output_shape"]
        try:
            expected = ctx.shape(self.output)
        except ShapeInferenceError:
            expected = None
        if expected is not None and expected != output_shape:
            raise ShapeInferenceError(
                f"MatMul output shape must be {output_shape}, got {expected}"
            )
        ctx.set_shape(self.output, output_shape)
        ctx.set_derived(self, "batch_shape", spec["batch_shape"])
        ctx.set_derived(self, "input0_batch_shape", spec["input0_batch_shape"])
        ctx.set_derived(self, "input1_batch_shape", spec["input1_batch_shape"])
        ctx.set_derived(self, "m", spec["m"])
        ctx.set_derived(self, "n", spec["n"])
        ctx.set_derived(self, "k", spec["k"])
        ctx.set_derived(self, "left_vector", spec["left_vector"])
        ctx.set_derived(self, "right_vector", spec["right_vector"])

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dtype = emitter.op_output_dtype(self)
        c_type = dtype.c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_view = views.get("input0")
        input1_view = views.get("input1")
        input0_shape, input0_suffix = _view_suffix(
            emitter, self.input0, emitter.ctx_shape(self.input0), input0_view
        )
        input1_shape, input1_suffix = _view_suffix(
            emitter, self.input1, emitter.ctx_shape(self.input1), input1_view
        )
        input0_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input0_view
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_nest = ElementLoopNest.over(output_shape)
        output_index_expr = f"{params['output']}{loop_nest.index}"
        batch_shape = emitter.derived(self, "batch_shape")
        batch_rank = len(batch_shape)
        left_vector = bool(emitter.derived(self, "left_vector"))
        right_vector = bool(emitter.derived(self, "right_vector"))
        batch_vars, row_var, col_var = _matmul_output_vars(
            loop_nest, batch_rank, left_vector, right_vector
        )
        input0_batch_shape = emitter.derived(self, "input0_batch_shape")
        input1_batch_shape = emitter.derived(self, "input1_batch_shape")
        input0_index_expr, input1_index_expr = CEmitterCompat.matmul_index_exprs(
            batch_vars,
            row_var,
            col_var,
            batch_rank,
            input0=params["input0"],
            input1=params["input1"],
            left_vector=left_vector,
            right_vector=right_vector,
            input0_shape=input0_shape,
            input1_shape=input1_shape,
            input0_batch_shape=input0_batch_shape,
            input1_batch_shape=input1_batch_shape,
            input0_view=input0_view,
            input1_view=input1_view,
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        acc_dtype = emitter.accumulation_dtype(emitter.ctx_dtype(self.output))
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input0_suffix, True),
                (params["input1"], c_type, input1_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        k: int | str = int(emitter.derived(self, "k"))
        if k < 0:
            # A dynamic reduction length (e.g. attention over a growing KV
            # cache) is the runtime dim of input0's last axis.
            k_dim = input0_dim_names.get(len(input0_shape) - 1)
            k = str(k_dim) if k_dim is not None else ""
            if not k:
                raise CodegenError(
                    f"MatMul {self.output}: dynamic reduction dimension has no name"
                )
        rendered = (
            state.templates["matmul"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input1=params["input1"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_dtype.c_type,
                zero_literal=acc_zero_literal,
                input0_suffix=input0_suffix,
                input1_suffix=input1_suffix,
                output_suffix=output_suffix,
                loop_nest=loop_nest,
                output_index_expr=output_index_expr,
                input0_index_expr=input0_index_expr,
                input1_index_expr=input1_index_expr,
                m=m,
                n=n,
                k=k,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class FusedMatMulOp(MatMulLikeOpBase):
    input0: str
    input1: str
    output: str
    alpha: float
    trans_a: bool
    trans_b: bool
    trans_batch_a: bool
    trans_batch_b: bool

    @staticmethod
    def _effective_shape(
        shape: tuple[int, ...], trans: bool, trans_batch: bool
    ) -> tuple[int, ...]:
        """Return the effective shape after batch and matrix transpositions.

        ``trans_batch`` applies a cyclic left rotation to all dims except the
        last (K): ``[d0, d1, ..., d_{n-2}, k] -> [d1, ..., d_{n-2}, d0, k]``.
        ``trans`` then swaps the last two dims (matrix row/col).
        """
        if len(shape) < 2:
            return shape
        if trans_batch:
            shape = shape[1:-1] + (shape[0],) + (shape[-1],)
        if trans:
            shape = shape[:-2] + (shape[-1], shape[-2])
        return shape

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def infer_types(self, ctx: OpContext) -> None:
        input0_dtype = ctx.dtype(self.input0)
        input1_dtype = ctx.dtype(self.input1)
        if input0_dtype != input1_dtype:
            raise UnsupportedOpError(
                "FusedMatMul expects matching input dtypes, "
                f"got {input0_dtype.onnx_name} and {input1_dtype.onnx_name}"
            )
        if not input0_dtype.is_float:
            raise UnsupportedOpError(
                f"FusedMatMul supports float types only, got {input0_dtype.onnx_name}"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input0_dtype)
            output_dtype = input0_dtype
        if output_dtype != input0_dtype:
            raise UnsupportedOpError(
                "FusedMatMul expects output dtype to match inputs, "
                f"got {output_dtype.onnx_name} and {input0_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input0_shape = ctx.shape(self.input0)
        input1_shape = ctx.shape(self.input1)

        eff0 = self._effective_shape(input0_shape, self.trans_a, self.trans_batch_a)
        eff1 = self._effective_shape(input1_shape, self.trans_b, self.trans_batch_b)

        left_vector = len(eff0) == 1
        right_vector = len(eff1) == 1
        eff0_expanded = (1, eff0[0]) if left_vector else eff0
        eff1_expanded = (eff1[0], 1) if right_vector else eff1

        m, k_left = eff0_expanded[-2], eff0_expanded[-1]
        k_right, n = eff1_expanded[-2], eff1_expanded[-1]

        if k_left != k_right:
            raise ShapeInferenceError(
                f"FusedMatMul inner dimensions must match, got {k_left} and {k_right}"
            )

        batch_shape, input0_batch_shape, input1_batch_shape = _broadcast_batch_shapes(
            eff0_expanded[:-2], eff1_expanded[:-2]
        )

        if left_vector and right_vector:
            output_shape = batch_shape
        elif left_vector:
            output_shape = batch_shape + (n,)
        elif right_vector:
            output_shape = batch_shape + (m,)
        else:
            output_shape = batch_shape + (m, n)

        try:
            expected = ctx.shape(self.output)
        except ShapeInferenceError:
            expected = None
        if expected is not None and expected != output_shape:
            raise ShapeInferenceError(
                f"FusedMatMul output shape must be {output_shape}, got {expected}"
            )
        ctx.set_shape(self.output, output_shape)
        ctx.set_derived(self, "batch_shape", batch_shape)
        ctx.set_derived(self, "input0_batch_shape", input0_batch_shape)
        ctx.set_derived(self, "input1_batch_shape", input1_batch_shape)
        ctx.set_derived(self, "m", m)
        ctx.set_derived(self, "n", n)
        ctx.set_derived(self, "k", k_left)
        ctx.set_derived(self, "left_vector", left_vector)
        ctx.set_derived(self, "right_vector", right_vector)

    def _fused_matmul_index_exprs(
        self,
        batch_vars: tuple[str, ...],
        row_var: str | None,
        col_var: str | None,
        batch_rank: int,
        *,
        input0: str,
        input1: str,
        left_vector: bool,
        right_vector: bool,
        input0_shape: tuple[int, ...],
        input1_shape: tuple[int, ...],
        input0_batch_shape: tuple[int, ...],
        input1_batch_shape: tuple[int, ...],
        input0_view: TensorView | None,
        input1_view: TensorView | None,
    ) -> tuple[str, str]:
        def batch_indices(
            batch_shape: tuple[int, ...],
            actual_rank: int,
        ) -> list[str]:
            if actual_rank == 0:
                return []
            offset = batch_rank - actual_rank
            indices: list[str] = []
            for idx in range(actual_rank):
                dim = batch_shape[offset + idx]
                var = batch_vars[offset + idx]
                indices.append("0" if dim == 1 else var)
            return indices

        row = row_var if row_var is not None else "0"
        col = col_var if col_var is not None else "0"

        if left_vector:
            input0_indices: list[str] = ["k"]
        else:
            input0_batch_rank = len(input0_shape) - 2
            input0_bi = batch_indices(input0_batch_shape, input0_batch_rank)
            if self.trans_batch_a:
                # Cyclic rotation: first dim of A becomes the effective row.
                # Access pattern: A[row, batch..., k] (no trans_a)
                #                 A[k,   batch..., row] (with trans_a)
                if self.trans_a:
                    input0_indices = ["k", *input0_bi, row]
                else:
                    input0_indices = [row, *input0_bi, "k"]
            else:
                if self.trans_a:
                    input0_indices = [*input0_bi, "k", row]
                else:
                    input0_indices = [*input0_bi, row, "k"]

        if right_vector:
            input1_indices: list[str] = ["k"]
        else:
            input1_batch_rank = len(input1_shape) - 2
            input1_bi = batch_indices(input1_batch_shape, input1_batch_rank)
            if self.trans_batch_b:
                # Cyclic rotation: first dim of B becomes the effective col.
                # Access pattern: B[k,   batch..., col] (no trans_b)
                #                 B[col, batch..., k]   (with trans_b)
                if self.trans_b:
                    input1_indices = [col, *input1_bi, "k"]
                else:
                    input1_indices = ["k", *input1_bi, col]
            else:
                if self.trans_b:
                    input1_indices = [*input1_bi, col, "k"]
                else:
                    input1_indices = [*input1_bi, "k", col]

        if input0_view is not None:
            input0_indices = list(input0_view.source_subscripts(input0_indices))
        if input1_view is not None:
            input1_indices = list(input1_view.source_subscripts(input1_indices))
        input0_index_expr = f"{input0}" + "".join(f"[{i}]" for i in input0_indices)
        input1_index_expr = f"{input1}" + "".join(f"[{i}]" for i in input1_indices)
        return input0_index_expr, input1_index_expr

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dtype = emitter.op_output_dtype(self)
        c_type = dtype.c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_view = views.get("input0")
        input1_view = views.get("input1")
        input0_shape, input0_suffix = _view_suffix(
            emitter, self.input0, emitter.ctx_shape(self.input0), input0_view
        )
        input1_shape, input1_suffix = _view_suffix(
            emitter, self.input1, emitter.ctx_shape(self.input1), input1_view
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_nest = ElementLoopNest.over(output_shape)
        output_index_expr = f"{params['output']}{loop_nest.index}"
        batch_shape = emitter.derived(self, "batch_shape")
        batch_rank = len(batch_shape)
        left_vector = bool(emitter.derived(self, "left_vector"))
        right_vector = bool(emitter.derived(self, "right_vector"))
        batch_vars, row_var, col_var = _matmul_output_vars(
            loop_nest, batch_rank, left_vector, right_vector
        )
        input0_batch_shape = emitter.derived(self, "input0_batch_shape")
        input1_batch_shape = emitter.derived(self, "input1_batch_shape")
        input0_index_expr, input1_index_expr = self._fused_matmul_index_exprs(
            batch_vars,
            row_var,
            col_var,
            batch_rank,
            input0=params["input0"],
            input1=params["input1"],
            left_vector=left_vector,
            right_vector=right_vector,
            input0_shape=input0_shape,
            input1_shape=input1_shape,
            input0_batch_shape=input0_batch_shape,
            input1_batch_shape=input1_batch_shape,
            input0_view=input0_view,
            input1_view=input1_view,
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        acc_dtype = emitter.accumulation_dtype(emitter.ctx_dtype(self.output))
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        has_alpha = self.alpha != 1.0
        alpha_literal = emitter.format_literal(dtype, self.alpha) if has_alpha else None
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input0_suffix, True),
                (params["input1"], c_type, input1_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        k = int(emitter.derived(self, "k"))
        rendered = (
            state.templates["fused_matmul"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                c_type=c_type,
                acc_type=acc_dtype.c_type,
                zero_literal=acc_zero_literal,
                loop_nest=loop_nest,
                output_index_expr=output_index_expr,
                input0_index_expr=input0_index_expr,
                input1_index_expr=input1_index_expr,
                m=m,
                n=n,
                k=k,
                has_alpha=has_alpha,
                alpha_literal=alpha_literal,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class QLinearMatMulOp(MatMulLikeOpBase):
    __io_inputs__ = (
        "input0",
        "input0_scale",
        "input0_zero_point",
        "input1",
        "input1_scale",
        "input1_zero_point",
        "output_scale",
        "output_zero_point",
    )
    input0: str
    input0_scale: str
    input0_zero_point: str
    input1: str
    input1_scale: str
    input1_zero_point: str
    output_scale: str
    output_zero_point: str
    output: str
    input0_shape: tuple[int, ...]
    input1_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    input0_batch_shape: tuple[int, ...]
    input1_batch_shape: tuple[int, ...]
    m: int
    n: int
    k: int
    left_vector: bool
    right_vector: bool
    input0_dtype: ScalarType
    input1_dtype: ScalarType
    dtype: ScalarType
    input0_scale_dtype: ScalarType
    input1_scale_dtype: ScalarType
    output_scale_dtype: ScalarType
    input0_scale_shape: tuple[int, ...]
    input1_scale_shape: tuple[int, ...]
    output_scale_shape: tuple[int, ...]
    input0_zero_shape: tuple[int, ...]
    input1_zero_shape: tuple[int, ...]
    output_zero_shape: tuple[int, ...]

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <math.h>"}
        if ctx.dtype(self.output).is_integer:
            includes.add("#include <limits.h>")
        return includes

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input0_scale", self.input0_scale),
                ("input0_zero_point", self.input0_zero_point),
                ("input1", self.input1),
                ("input1_scale", self.input1_scale),
                ("input1_zero_point", self.input1_zero_point),
                ("output_scale", self.output_scale),
                ("output_zero_point", self.output_zero_point),
                ("output", self.output),
            ]
        )
        output_shape = CEmitterCompat.codegen_shape(self.output_shape)
        loop_nest = ElementLoopNest.over(output_shape)
        output_index_expr = f"{params['output']}{loop_nest.index}"
        batch_rank = len(self.batch_shape)
        batch_vars, row_var, col_var = _matmul_output_vars(
            loop_nest, batch_rank, self.left_vector, self.right_vector
        )
        views = input_views(emitter, self)
        input0_view = views.get("input0")
        input1_view = views.get("input1")
        input0_index_expr, input1_index_expr = CEmitterCompat.matmul_index_exprs(
            batch_vars,
            row_var,
            col_var,
            batch_rank,
            input0=params["input0"],
            input1=params["input1"],
            left_vector=self.left_vector,
            right_vector=self.right_vector,
            input0_shape=self.input0_shape,
            input1_shape=self.input1_shape,
            input0_batch_shape=self.input0_batch_shape,
            input1_batch_shape=self.input1_batch_shape,
            input0_view=input0_view,
            input1_view=input1_view,
        )
        _, input0_suffix = _view_suffix(
            emitter, self.input0, self.input0_shape, input0_view
        )
        _, input1_suffix = _view_suffix(
            emitter, self.input1, self.input1_shape, input1_view
        )
        input0_scale_suffix = emitter.param_array_suffix(self.input0_scale_shape)
        input1_scale_suffix = emitter.param_array_suffix(self.input1_scale_shape)
        output_scale_suffix = emitter.param_array_suffix(self.output_scale_shape)
        input0_zero_suffix = emitter.param_array_suffix(self.input0_zero_shape)
        input1_zero_suffix = emitter.param_array_suffix(self.input1_zero_shape)
        output_zero_suffix = emitter.param_array_suffix(self.output_zero_shape)
        output_suffix = emitter.param_array_suffix(self.output_shape)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input0"],
                    self.input0_dtype.c_type,
                    input0_suffix,
                    True,
                ),
                (
                    params["input0_scale"],
                    self.input0_scale_dtype.c_type,
                    input0_scale_suffix,
                    True,
                ),
                (
                    params["input0_zero_point"],
                    self.input0_dtype.c_type,
                    input0_zero_suffix,
                    True,
                ),
                (
                    params["input1"],
                    self.input1_dtype.c_type,
                    input1_suffix,
                    True,
                ),
                (
                    params["input1_scale"],
                    self.input1_scale_dtype.c_type,
                    input1_scale_suffix,
                    True,
                ),
                (
                    params["input1_zero_point"],
                    self.input1_dtype.c_type,
                    input1_zero_suffix,
                    True,
                ),
                (
                    params["output_scale"],
                    self.output_scale_dtype.c_type,
                    output_scale_suffix,
                    True,
                ),
                (
                    params["output_zero_point"],
                    self.dtype.c_type,
                    output_zero_suffix,
                    True,
                ),
                (
                    params["output"],
                    self.dtype.c_type,
                    output_suffix,
                    False,
                ),
            ]
        )
        if ScalarType.F64 in {
            self.input0_scale_dtype,
            self.input1_scale_dtype,
            self.output_scale_dtype,
        }:
            scale_dtype = ScalarType.F64
        elif ScalarType.F32 in {
            self.input0_scale_dtype,
            self.input1_scale_dtype,
            self.output_scale_dtype,
        }:
            scale_dtype = ScalarType.F32
        else:
            scale_dtype = ScalarType.F16
        compute_dtype = ScalarType.F64
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"
        scale_index = "0"
        if self.dtype.is_signed:
            min_literal = "-128.0"
            max_literal = "127.0"
        else:
            min_literal = "0.0"
            max_literal = "255.0"
        rendered = (
            state.templates["qlinear_matmul"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input1=params["input1"],
                input0_scale=params["input0_scale"],
                input0_zero_point=params["input0_zero_point"],
                input1_scale=params["input1_scale"],
                input1_zero_point=params["input1_zero_point"],
                output_scale=params["output_scale"],
                output_zero_point=params["output_zero_point"],
                output=params["output"],
                params=param_decls,
                scale_type=scale_dtype.c_type,
                scale_is_float16=scale_dtype == ScalarType.F16,
                compute_type=compute_type,
                output_c_type=self.dtype.c_type,
                input0_index_expr=input0_index_expr,
                input1_index_expr=input1_index_expr,
                input0_scale_expr=f"{params['input0_scale']}[{scale_index}]",
                input1_scale_expr=f"{params['input1_scale']}[{scale_index}]",
                output_scale_expr=f"{params['output_scale']}[{scale_index}]",
                input0_zero_expr=f"{params['input0_zero_point']}[{scale_index}]",
                input1_zero_expr=f"{params['input1_zero_point']}[{scale_index}]",
                output_zero_expr=f"{params['output_zero_point']}[{scale_index}]",
                loop_nest=loop_nest,
                output_index_expr=output_index_expr,
                k=self.k,
                compute_dtype=compute_dtype,
                dtype=self.dtype,
                min_literal=min_literal,
                max_literal=max_literal,
                enable_integer_requant=scale_dtype != ScalarType.F16,
                output_wrap=False,
                output_is_signed=self.dtype.is_signed,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class MatMulIntegerOp(MatMulLikeOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = (
        "input0",
        "input1",
        "input0_zero_point",
        "input1_zero_point",
    )
    input0: str
    input1: str
    input0_zero_point: str | None
    input1_zero_point: str | None
    output: str
    input0_shape: tuple[int, ...]
    input1_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    input0_batch_shape: tuple[int, ...]
    input1_batch_shape: tuple[int, ...]
    m: int
    n: int
    k: int
    left_vector: bool
    right_vector: bool
    input0_dtype: ScalarType
    input1_dtype: ScalarType
    dtype: ScalarType
    input0_zero_shape: tuple[int, ...] | None
    input1_zero_shape: tuple[int, ...] | None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("input0_zero_point", self.input0_zero_point),
                ("input1_zero_point", self.input1_zero_point),
                ("output", self.output),
            ]
        )
        # Batch and row axes may be runtime dims (sequence_length of a prefill).
        output_dims = emitter.dim_names_for(self.output)
        output_shape = tuple(
            str(dim) if not isinstance(dim, int) else max(dim, 1)
            for dim in CEmitterCompat.shape_dim_exprs(self.output_shape, output_dims)
        )
        loop_nest = ElementLoopNest.over(output_shape)
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        output_index_expr = output_param.ref(loop_nest.index)
        batch_rank = len(self.batch_shape)
        batch_vars, row_var, col_var = _matmul_output_vars(
            loop_nest, batch_rank, self.left_vector, self.right_vector
        )
        views = input_views(emitter, self)
        input0_view = views.get("input0")
        input1_view = views.get("input1")
        input0_index_expr, input1_index_expr = CEmitterCompat.matmul_index_exprs(
            batch_vars,
            row_var,
            col_var,
            batch_rank,
            input0=params["input0"],
            input1=params["input1"],
            left_vector=self.left_vector,
            right_vector=self.right_vector,
            input0_shape=self.input0_shape,
            input1_shape=self.input1_shape,
            input0_batch_shape=self.input0_batch_shape,
            input1_batch_shape=self.input1_batch_shape,
            input0_view=input0_view,
            input1_view=input1_view,
        )
        _, input0_suffix = _view_suffix(
            emitter, self.input0, self.input0_shape, input0_view
        )
        _, input1_suffix = _view_suffix(
            emitter, self.input1, self.input1_shape, input1_view
        )
        # The zero points are scalars or of shape [1] (lowering).
        zero_points = [
            emitter.tensor_param(self, tensor, params[field], is_output=False)
            if tensor is not None and params[field]
            else None
            for field, tensor in (
                ("input0_zero_point", self.input0_zero_point),
                ("input1_zero_point", self.input1_zero_point),
            )
        ]
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], self.input0_dtype.c_type, input0_suffix, True),
                (params["input1"], self.input1_dtype.c_type, input1_suffix, True),
                *(
                    param.decl_spec() if param is not None else (None, "", "", True)
                    for param in zero_points
                ),
                output_param.decl_spec(),
            ]
        )
        input0_zero_expr, input1_zero_expr = (
            param.ref("[0]") if param is not None else "0" for param in zero_points
        )
        rendered = (
            state.templates["matmul_integer"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input1=params["input1"],
                output=params["output"],
                params=param_decls,
                input0_c_type=self.input0_dtype.c_type,
                input1_c_type=self.input1_dtype.c_type,
                output_c_type=self.dtype.c_type,
                input0_zero_expr=input0_zero_expr,
                input1_zero_expr=input1_zero_expr,
                loop_nest=loop_nest,
                output_index_expr=output_index_expr,
                input0_index_expr=input0_index_expr,
                input1_index_expr=input1_index_expr,
                k=self.k,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class MatMulInteger16Op(MatMulLikeOpBase):
    """INT16 × INT16 → INT32 matrix multiplication (com.microsoft contrib op).

    Computes ``Y = A @ B`` where A and B are INT16 tensors and Y is INT32.
    Unlike :class:`MatMulIntegerOp` (INT8 variant), this operator does not
    accept zero-point inputs; the accumulation is simply
    ``sum_k((int32_t)A[..., k] * (int32_t)B[k, ...])``.
    """

    __io_inputs__ = ("input0", "input1")
    input0: str
    input1: str
    output: str
    input0_shape: tuple[int, ...]
    input1_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    input0_batch_shape: tuple[int, ...]
    input1_batch_shape: tuple[int, ...]
    m: int
    n: int
    k: int
    left_vector: bool
    right_vector: bool
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("output", self.output),
            ]
        )
        output_shape = CEmitterCompat.codegen_shape(self.output_shape)
        loop_nest = ElementLoopNest.over(output_shape)
        output_index_expr = f"{params['output']}{loop_nest.index}"
        batch_rank = len(self.batch_shape)
        batch_vars, row_var, col_var = _matmul_output_vars(
            loop_nest, batch_rank, self.left_vector, self.right_vector
        )
        views = input_views(emitter, self)
        input0_view = views.get("input0")
        input1_view = views.get("input1")
        input0_index_expr, input1_index_expr = CEmitterCompat.matmul_index_exprs(
            batch_vars,
            row_var,
            col_var,
            batch_rank,
            input0=params["input0"],
            input1=params["input1"],
            left_vector=self.left_vector,
            right_vector=self.right_vector,
            input0_shape=self.input0_shape,
            input1_shape=self.input1_shape,
            input0_batch_shape=self.input0_batch_shape,
            input1_batch_shape=self.input1_batch_shape,
            input0_view=input0_view,
            input1_view=input1_view,
        )
        _, input0_suffix = _view_suffix(
            emitter, self.input0, self.input0_shape, input0_view
        )
        _, input1_suffix = _view_suffix(
            emitter, self.input1, self.input1_shape, input1_view
        )
        output_suffix = emitter.param_array_suffix(self.output_shape)
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], ScalarType.I16.c_type, input0_suffix, True),
                (params["input1"], ScalarType.I16.c_type, input1_suffix, True),
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["matmul_integer16"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input1=params["input1"],
                output=params["output"],
                params=param_decls,
                output_c_type=self.dtype.c_type,
                loop_nest=loop_nest,
                output_index_expr=output_index_expr,
                input0_index_expr=input0_index_expr,
                input1_index_expr=input1_index_expr,
                k=self.k,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class MatMulNBitsOp(RenderableOpBase):
    """N-bit block-quantized matrix multiplication (com.microsoft contrib op).

    Computes ``Y = A @ dequantize(B) [+ bias]`` where B is packed N-bit
    unsigned integers with per-block scales and optional zero-points.
    """

    __io_inputs__ = ("input0", "input1", "scales", "zero_points", "bias")
    __io_outputs__ = ("output",)

    input0: str
    input1: str
    scales: str
    zero_points: str | None
    bias: str | None
    output: str

    bits: int
    block_size: int
    k: int
    n: int
    accuracy_level: int
    n_blocks_per_col: int
    blob_size: int

    input0_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    batch_shape: tuple[int, ...]
    m: int

    input0_dtype: ScalarType
    output_dtype: ScalarType
    b_dtype: ScalarType
    scales_dtype: ScalarType
    scales_shape: tuple[int, ...]
    scales_has_block_axis: bool
    zero_points_dtype: ScalarType | None
    zero_points_packed: bool
    zero_points_has_block_axis: bool
    bias_dtype: ScalarType | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        # The int8 (accuracy_level=4) path uses nearbyint()/fabs() from <math.h>.
        if (
            self.accuracy_level == 4
            and self.input0_dtype in {ScalarType.F16, ScalarType.BF16}
            and (self.zero_points is None or self.zero_points_packed)
        ):
            return {"#include <math.h>"}
        return set()

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()

        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("scales", self.scales),
                ("zero_points", self.zero_points),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )

        output_shape_raw = CEmitterCompat.codegen_shape(self.output_shape)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            self.output_shape, output_dim_names
        )
        output_loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        output_index_expr = f"{params['output']}" + "".join(
            f"[{var}]" for var in output_loop_vars
        )

        batch_rank = len(self.batch_shape)
        batch_vars = output_loop_vars[:batch_rank]
        m_var = output_loop_vars[-2] if len(output_loop_vars) >= 2 else "i0"
        n_var = output_loop_vars[-1] if output_loop_vars else "i0"

        input0_index_parts = list(batch_vars) + [m_var, "k"]
        input_param = _viewed_input(
            emitter,
            self,
            "input0",
            params["input0"],
            self.input0_dtype.c_type,
            self.input0_shape,
        )
        input0_index_expr = input_param.ref_at(input0_index_parts)

        b_shape = (self.n, self.n_blocks_per_col, self.blob_size)
        b_suffix = emitter.param_array_suffix(b_shape)

        scales_suffix = emitter.param_array_suffix(self.scales_shape)

        acc_dtype = emitter.accumulation_dtype(self.output_dtype)
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)

        b_c_type = self.b_dtype.c_type

        param_entries: list[tuple[str | None, str, str, bool] | tuple] = [
            input_param.decl_spec(),
            (params["input1"], b_c_type, b_suffix, True),
            (params["scales"], self.scales_dtype.c_type, scales_suffix, True),
        ]

        zp_suffix = ""
        if params["zero_points"]:
            zp_shape_raw = emitter.ctx_shape(self.zero_points)  # type: ignore[arg-type]
            zp_suffix = emitter.param_array_suffix(zp_shape_raw)
            zp_c_type = (
                self.zero_points_dtype.c_type if self.zero_points_dtype else "uint8_t"
            )
            param_entries.append((params["zero_points"], zp_c_type, zp_suffix, True))
        else:
            param_entries.append((None, "", "", True))

        if params["bias"]:
            bias_shape = (self.n,)
            bias_suffix = emitter.param_array_suffix(bias_shape)
            bias_c_type = (
                self.bias_dtype.c_type if self.bias_dtype else self.output_dtype.c_type
            )
            param_entries.append((params["bias"], bias_c_type, bias_suffix, True))
        else:
            param_entries.append((None, "", "", True))

        output_suffix = emitter.param_array_suffix(self.output_shape, output_dim_names)
        param_entries.append(
            (params["output"], self.output_dtype.c_type, output_suffix, False)
        )

        param_decls = emitter.build_param_decls(param_entries)

        bit_mask = (1 << self.bits) - 1
        default_zero_point = 1 << (self.bits - 1)

        # accuracy_level=4 selects ONNX Runtime's int8-quantized activation path:
        # A is dynamically quantized to int8 per block and multiplied with the
        # quantized weights using an exact int32 accumulation. This mirrors ORT's
        # CompInt8 kernel (a major performance win on integer targets).
        #
        # ORT only takes this int8 path for float16/bfloat16 activations; for
        # float32 it keeps a floating-point accumulation, so we restrict the int8
        # lowering to half-precision inputs to stay bitwise-comparable. Float
        # zero-points fall back to the floating-point path as well.
        use_int8 = (
            self.accuracy_level == 4
            and self.input0_dtype in {ScalarType.F16, ScalarType.BF16}
            and (self.zero_points is None or self.zero_points_packed)
        )
        if use_int8:
            batch_m_vars = list(output_loop_vars[:-1])
            batch_m_bounds = list(output_shape[:-1])
            rendered = (
                state.templates["matmul_nbits_int8"]
                .render(
                    model_name=model.name,
                    op_name=op_name,
                    params=param_decls,
                    dim_args=dim_args,
                    acc_type=acc_dtype.c_type,
                    acc_dtype=acc_dtype,
                    acc_zero=acc_zero_literal,
                    output_c_type=self.output_dtype.c_type,
                    output_index_expr=output_index_expr,
                    a_ref=input0_index_expr,
                    qa="qa_row",
                    a_scale="a_scale_row",
                    batch_m_vars=batch_m_vars,
                    batch_m_bounds=batch_m_bounds,
                    n_var=n_var,
                    n_bound=output_shape[-1],
                    input1=params["input1"],
                    scales=params["scales"],
                    zero_points=params["zero_points"],
                    bias=params["bias"],
                    k=self.k,
                    bits=self.bits,
                    block_size=self.block_size,
                    n_blocks=self.n_blocks_per_col,
                    bit_mask=bit_mask,
                    default_zero_point=default_zero_point,
                    has_zero_points=params["zero_points"] is not None,
                    zero_points_has_block_axis=self.zero_points_has_block_axis,
                    scales_has_block_axis=self.scales_has_block_axis,
                    has_bias=params["bias"] is not None,
                )
                .rstrip()
            )
            return emitter.with_node_comment(model, ctx.op_index, rendered)

        rendered = (
            state.templates["matmul_nbits"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                acc_type=acc_dtype.c_type,
                acc_zero=acc_zero_literal,
                output_c_type=self.output_dtype.c_type,
                output_loop_vars=output_loop_vars,
                output_loop_bounds=output_shape,
                output_index_expr=output_index_expr,
                input0_index_expr=input0_index_expr,
                input1=params["input1"],
                scales=params["scales"],
                zero_points=params["zero_points"],
                bias=params["bias"],
                n_var=n_var,
                k=self.k,
                bits=self.bits,
                block_size=self.block_size,
                bit_mask=bit_mask,
                default_zero_point=default_zero_point,
                has_zero_points=params["zero_points"] is not None,
                zero_points_packed=self.zero_points_packed,
                zero_points_has_block_axis=self.zero_points_has_block_axis,
                scales_has_block_axis=self.scales_has_block_axis,
                has_bias=params["bias"] is not None,
                b_c_type=b_c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input0, emitter.ctx_shape(self.input0)),
            (self.input1, (self.n, self.n_blocks_per_col, self.blob_size)),
            (self.scales, self.scales_shape),
        ]
        if self.zero_points is not None:
            inputs.append((self.zero_points, emitter.ctx_shape(self.zero_points)))
        if self.bias is not None:
            inputs.append((self.bias, (self.n,)))
        return tuple(inputs)


# ---------------------------------------------------------------------------
# FP4 / NF4 lookup tables used by bitsandbytes 4-bit quantisation.
# These must match ORT's ``blockwise_quant_block_bnb4.h``.
# ---------------------------------------------------------------------------
_FP4_DEQUANT_TABLE: tuple[float, ...] = (
    0.0,
    5.208333333e-03,
    0.66666667,
    1.0,
    0.33333333,
    0.50000000,
    0.16666667,
    0.25000000,
    -0.0,
    -5.208333333e-03,
    -0.66666667,
    -1.0,
    -0.33333333,
    -0.50000000,
    -0.16666667,
    -0.25000000,
)

_NF4_DEQUANT_TABLE: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


@dataclass(frozen=True)
class MatMulBnb4Op(RenderableOpBase):
    """BitsAndBytes 4-bit block-quantized matrix multiplication (com.microsoft).

    Computes ``Y = A @ dequantize(B)`` where B is a flat packed uint8 array
    of 4-bit FP4 or NF4 values, dequantised using a per-block ``absmax``
    scale factor.  Two 4-bit values are packed per byte (high-nibble first).
    The weight matrix is the transposed original ``[K, N]`` weight stored as
    ``[N, K]`` flattened and blockwise-quantised.
    """

    __io_inputs__ = ("input0", "input1", "absmax")
    __io_outputs__ = ("output",)

    input0: str
    input1: str
    absmax: str
    output: str

    k: int
    n: int
    block_size: int
    quant_type: int  # 0 = FP4, 1 = NF4

    input0_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    m: int

    input0_dtype: ScalarType
    output_dtype: ScalarType
    b_dtype: ScalarType
    absmax_dtype: ScalarType

    n_blocks: int
    packed_size: int

    def _dequant_table(self) -> tuple[float, ...]:
        return _NF4_DEQUANT_TABLE if self.quant_type == 1 else _FP4_DEQUANT_TABLE

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()

        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("absmax", self.absmax),
                ("output", self.output),
            ]
        )

        # Output loop structure  (..., M, N)
        output_shape_raw = CEmitterCompat.codegen_shape(self.output_shape)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            self.output_shape, output_dim_names
        )
        output_loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        output_index_expr = f"{params['output']}" + "".join(
            f"[{var}]" for var in output_loop_vars
        )

        n_var = output_loop_vars[-1] if output_loop_vars else "i0"

        # Input A indexing  (..., m, k)
        input0_index_parts = list(output_loop_vars[:-1]) + ["k"]
        input_param = _viewed_input(
            emitter,
            self,
            "input0",
            params["input0"],
            self.input0_dtype.c_type,
            self.input0_shape,
        )
        input0_index_expr = input_param.ref_at(input0_index_parts)

        # B is flat packed: shape (packed_size,)
        b_suffix = emitter.param_array_suffix((self.packed_size,))

        # absmax is flat: shape (n_blocks,)
        absmax_suffix = emitter.param_array_suffix((self.n_blocks,))

        acc_dtype = emitter.accumulation_dtype(self.output_dtype)
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)

        param_entries: list[tuple[str | None, str, str, bool] | tuple] = [
            input_param.decl_spec(),
            (params["input1"], self.b_dtype.c_type, b_suffix, True),
            (params["absmax"], self.absmax_dtype.c_type, absmax_suffix, True),
            (
                params["output"],
                self.output_dtype.c_type,
                emitter.param_array_suffix(self.output_shape, output_dim_names),
                False,
            ),
        ]

        param_decls = emitter.build_param_decls(param_entries)

        # Format lookup table values as C float literals
        table = self._dequant_table()
        table_strs = [f"{v:.17e}f" for v in table]

        rendered = (
            state.templates["matmul_bnb4"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                acc_type=acc_dtype.c_type,
                acc_zero=acc_zero_literal,
                output_c_type=self.output_dtype.c_type,
                output_loop_vars=output_loop_vars,
                output_loop_bounds=output_shape,
                output_index_expr=output_index_expr,
                input0_index_expr=input0_index_expr,
                input1=params["input1"],
                absmax=params["absmax"],
                n_var=n_var,
                k=self.k,
                block_size=self.block_size,
                dequant_table=table_strs,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            (self.input0, emitter.ctx_shape(self.input0)),
            (self.input1, (self.packed_size,)),
            (self.absmax, (self.n_blocks,)),
        )


@dataclass(frozen=True)
class EinsumOp(MatMulLikeOpBase):
    """``output[out] = sum over the other labels of prod(input_k[labels_k])``.

    One loop per output label, then one per summed label (in the order they
    first appear in the inputs); a repeated label indexes the same loop
    variable (a diagonal), the ``broadcast_axes`` of an input (ellipsis dims
    of size 1 against larger ones) index 0.
    """

    __io_inputs__ = ("inputs",)
    inputs: tuple[str, ...]
    output: str
    input_labels: tuple[tuple[str, ...], ...]
    output_labels: tuple[str, ...]
    broadcast_axes: tuple[tuple[int, ...], ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    dtype: ScalarType
    input_dtype: ScalarType

    @property
    def reduce_labels(self) -> tuple[str, ...]:
        labels: list[str] = []
        for input_labels in self.input_labels:
            for label in input_labels:
                if label not in self.output_labels and label not in labels:
                    labels.append(label)
        return tuple(labels)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("inputs",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                *((f"input{idx}", name) for idx, name in enumerate(self.inputs)),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_params: list[TensorParam] = []
        for idx, (name, shape) in enumerate(zip(self.inputs, self.input_shapes)):
            view = input_views(emitter, self).get(view_key("inputs", idx))
            _, suffix = _view_suffix(emitter, name, shape, view)
            input_params.append(
                TensorParam(
                    params[f"input{idx}"],
                    self.input_dtype.c_type,
                    suffix,
                    False,
                    view=view,
                )
            )
        loop_var: dict[str, str] = {}
        output_loops: list[tuple[str, str | int]] = []
        output_bounds = CEmitterCompat.shape_dim_exprs(
            self.output_shape, output_dim_names
        )
        for index, label in enumerate(self.output_labels):
            loop_var[label] = f"i{index}"
            output_loops.append((loop_var[label], output_bounds[index]))
        reduce_loops: list[tuple[str, str | int]] = []
        for index, label in enumerate(self.reduce_labels):
            loop_var[label] = f"r{index}"
            reduce_loops.append((loop_var[label], self._reduce_bound(label, emitter)))
        input_exprs = []
        for idx, labels in enumerate(self.input_labels):
            subscripts = [
                "0" if axis in self.broadcast_axes[idx] else loop_var[label]
                for axis, label in enumerate(labels)
            ]
            input_exprs.append(
                input_params[idx].ref_at(subscripts)
                if subscripts
                else f"{params[f'input{idx}']}[0]"
            )
        output_expr = params["output"] + "".join(
            f"[{var}]" for var, _ in output_loops or [("0", 1)]
        )
        param_decls = emitter.build_param_decls(
            [
                *(param.decl_spec() for param in input_params),
                (
                    params["output"],
                    self.dtype.c_type,
                    emitter.param_array_suffix(self.output_shape, output_dim_names),
                    False,
                ),
            ]
        )
        acc_dtype = emitter.accumulation_dtype(emitter.ctx_dtype(self.output))
        rendered = (
            state.templates["einsum"]
            .render(
                op_name=op_name,
                params=param_decls,
                dim_args=emitter.dim_args_str(),
                output_loops=output_loops,
                reduce_loops=reduce_loops,
                output_expr=output_expr,
                product_expr=" * ".join(input_exprs),
                acc_type=acc_dtype.c_type,
                zero_literal=emitter.format_literal(acc_dtype, 0),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def _reduce_bound(self, label: str, emitter: Emitter) -> str | int:
        """The size of a summed label, by its dim name if it is a runtime dim
        (lowering made all occurrences of a label agree)."""

        views = input_views(emitter, self)
        for idx, (name, labels, shape) in enumerate(
            zip(self.inputs, self.input_labels, self.input_shapes)
        ):
            dim_names = seen_dim_names(
                emitter.dim_names_for(name), views.get(view_key("inputs", idx))
            )
            for axis, input_label in enumerate(labels):
                if input_label == label:
                    return str(dim_names[axis]) if axis in dim_names else shape[axis]
        raise CodegenError(f"Einsum summed label '{label}' has no input axis")

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return tuple(
            (name, shape) for name, shape in zip(self.inputs, self.input_shapes)
        )


@dataclass(frozen=True)
class GemmOp(GemmLikeOpBase):
    input_a: str
    input_b: str
    input_c: str | None
    output: str
    trans_a: int
    trans_b: int
    alpha: float | int
    beta: float | int

    def accumulation_order(self) -> str | None:
        return "in ascending order of k"

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input_a", "input_b", "input_c")

    @staticmethod
    def _normalize_attrs(
        dtype: ScalarType,
        *,
        alpha: float | int,
        beta: float | int,
        trans_a: int,
        trans_b: int,
    ) -> tuple[float | int, float | int, bool, bool]:
        if trans_a not in {0, 1} or trans_b not in {0, 1}:
            raise UnsupportedOpError(
                "Gemm only supports transA/transB values of 0 or 1"
            )
        if dtype == ScalarType.BOOL:
            raise UnsupportedOpError("Gemm supports numeric inputs only")
        if not dtype.is_float:
            alpha_int = int(alpha)
            beta_int = int(beta)
            if alpha != alpha_int or beta != beta_int:
                raise UnsupportedOpError(
                    "Gemm alpha and beta must be integers for non-float inputs"
                )
            alpha = alpha_int
            beta = beta_int
        return alpha, beta, bool(trans_a), bool(trans_b)

    @staticmethod
    def _validate_bias_shape(
        output_shape: tuple[int, int], bias_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], str]:
        if len(bias_shape) == 0:
            return bias_shape, "scalar"
        if len(bias_shape) == 1:
            m, n = output_shape
            if bias_shape[0] == 1:
                return bias_shape, "scalar"
            if bias_shape[0] == n:
                return bias_shape, "col"
            if bias_shape[0] == m:
                return bias_shape, "row"
            raise ShapeInferenceError(
                "Gemm bias input must be broadcastable to output shape, "
                f"got {bias_shape} vs {output_shape}"
            )
        if len(bias_shape) == 2:
            m, n = output_shape
            if bias_shape[0] not in {1, m} or bias_shape[1] not in {1, n}:
                raise ShapeInferenceError(
                    "Gemm bias input must be broadcastable to output shape, "
                    f"got {bias_shape} vs {output_shape}"
                )
            return bias_shape, "matrix"
        raise ShapeInferenceError(
            f"Gemm bias input must be rank 1 or 2, got {bias_shape}"
        )

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [
                ("input_a", self.input_a),
                ("input_b", self.input_b),
                ("input_c", self.input_c),
                ("output", self.output),
            ]
        )
        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        k = int(emitter.derived(self, "k"))
        trans_a = bool(emitter.derived(self, "trans_a"))
        trans_b = bool(emitter.derived(self, "trans_b"))
        c_shape = emitter.derived(self, "c_shape")
        c_axis = str(emitter.derived(self, "c_axis"))
        dim_args = emitter.dim_args_str()
        output_dim_names = emitter.dim_names_for(self.output)
        # Resolve the m dimension as a string expression (may be a dim name like
        # "batch" when the leading dimension is symbolic rather than a literal).
        output_shape_exprs = CEmitterCompat.shape_dim_exprs((m, n), output_dim_names)
        m_expr = output_shape_exprs[0]
        views = input_views(emitter, self)
        a_param = emitter.tensor_param(
            self,
            self.input_a,
            params["input_a"],
            is_output=False,
            view=views.get("input_a"),
        )
        b_param = emitter.tensor_param(
            self,
            self.input_b,
            params["input_b"],
            is_output=False,
            view=views.get("input_b"),
        )
        output_suffix = emitter.param_array_suffix((m, n), output_dim_names)
        c_param = (
            emitter.tensor_param(
                self,
                self.input_c,
                params["input_c"],
                is_output=False,
                view=views.get("input_c"),
            )
            if self.input_c is not None and c_shape is not None
            else None
        )
        c_suffix = c_param.suffix if c_param is not None else ""
        param_decls = emitter.build_param_decls(
            [
                a_param.decl_spec(),
                b_param.decl_spec(),
                (c_param.decl_spec() if c_param is not None else (None, "", "", True)),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        dtype = emitter.ctx_dtype(self.output)
        alpha_literal = emitter.format_literal(dtype, emitter.derived(self, "alpha"))
        beta_literal = emitter.format_literal(dtype, emitter.derived(self, "beta"))
        acc_dtype = emitter.accumulation_dtype(dtype)
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        c_ref = None
        if c_shape is None:
            c_rank = 0
            c_dim0 = 0
            c_dim1 = 0
        elif len(c_shape) == 0:
            c_rank = 0
            c_dim0 = 0
            c_dim1 = 0
        elif len(c_shape) == 1:
            c_rank = 1
            c_dim0 = 1
            c_dim1 = c_shape[0]
            c_ref = c_param.ref_at(("c_i" if c_axis == "row" else "c_j",))
        else:
            c_rank = 2
            c_dim0 = c_shape[0]
            c_dim1 = c_shape[1]
            c_ref = c_param.ref_at(("c_i", "c_j"))
        rendered = (
            state.templates["gemm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                a_ref=a_param.ref_at(("k", "i") if trans_a else ("i", "k")),
                b_ref=b_param.ref_at(("j", "k") if trans_b else ("k", "j")),
                c_ref=c_ref,
                input_c=params["input_c"],
                output=params["output"],
                params=param_decls,
                c_type=dtype.c_type,
                acc_type=acc_dtype.c_type,
                zero_literal=acc_zero_literal,
                alpha_literal=alpha_literal,
                beta_literal=beta_literal,
                trans_a=int(trans_a),
                trans_b=int(trans_b),
                m=m_expr,
                n=n,
                k=k,
                output_suffix=output_suffix,
                c_suffix=(c_suffix if c_shape is not None else None),
                c_rank=c_rank,
                c_dim0=c_dim0,
                c_dim1=c_dim1,
                c_axis=c_axis,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def infer_types(self, ctx: OpContext) -> None:
        input_a_dtype = ctx.dtype(self.input_a)
        input_b_dtype = ctx.dtype(self.input_b)
        if input_a_dtype != input_b_dtype:
            raise UnsupportedOpError(
                "Gemm expects matching input dtypes, "
                f"got {input_a_dtype.onnx_name} and {input_b_dtype.onnx_name}"
            )
        if self.input_c is not None:
            input_c_dtype = ctx.dtype(self.input_c)
            if input_c_dtype != input_a_dtype:
                raise UnsupportedOpError(
                    "Gemm expects bias dtype to match inputs, "
                    f"got {input_c_dtype.onnx_name} and {input_a_dtype.onnx_name}"
                )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_a_dtype)
            output_dtype = input_a_dtype
        if output_dtype != input_a_dtype:
            raise UnsupportedOpError(
                "Gemm expects output dtype to match inputs, "
                f"got {output_dtype.onnx_name} and {input_a_dtype.onnx_name}"
            )
        alpha, beta, trans_a, trans_b = self._normalize_attrs(
            output_dtype,
            alpha=self.alpha,
            beta=self.beta,
            trans_a=self.trans_a,
            trans_b=self.trans_b,
        )
        ctx.set_derived(self, "alpha", alpha)
        ctx.set_derived(self, "beta", beta)
        ctx.set_derived(self, "trans_a", trans_a)
        ctx.set_derived(self, "trans_b", trans_b)

    def infer_shapes(self, ctx: OpContext) -> None:
        trans_a = ctx.require_derived(self, "trans_a")
        trans_b = ctx.require_derived(self, "trans_b")
        input_a_shape = ctx.shape(self.input_a)
        input_b_shape = ctx.shape(self.input_b)
        if len(input_a_shape) != 2 or len(input_b_shape) != 2:
            raise UnsupportedOpError(
                f"Gemm supports 2D inputs only, got {input_a_shape} x {input_b_shape}"
            )
        if trans_a:
            m, k_left = input_a_shape[1], input_a_shape[0]
        else:
            m, k_left = input_a_shape
        if trans_b:
            n, k_right = input_b_shape[0], input_b_shape[1]
        else:
            k_right, n = input_b_shape
        if k_left != k_right:
            raise ShapeInferenceError(
                f"Gemm inner dimensions must match, got {k_left} and {k_right}"
            )
        output_shape = (m, n)
        try:
            expected = ctx.shape(self.output)
        except ShapeInferenceError:
            expected = None
        if expected is not None and expected != output_shape:
            raise ShapeInferenceError(
                f"Gemm output shape must be {output_shape}, got {expected}"
            )
        ctx.set_shape(self.output, output_shape)
        c_shape = None
        c_axis = "none"
        if self.input_c is not None:
            bias_shape = ctx.shape(self.input_c)
            c_shape, c_axis = self._validate_bias_shape(output_shape, bias_shape)
        ctx.set_derived(self, "m", m)
        ctx.set_derived(self, "n", n)
        ctx.set_derived(self, "k", k_left)
        ctx.set_derived(self, "c_shape", c_shape)
        ctx.set_derived(self, "c_axis", c_axis)


@dataclass(frozen=True)
class QGemmOp(GemmLikeOpBase):
    """Quantized GEMM (com.microsoft contrib op).

    Computes ``Y = alpha * (dequantize(A) @ dequantize(B)) [+ C]``, optionally
    re-quantized to the output type when ``y_scale`` / ``y_zero_point`` are
    present.  B may use per-column quantization.
    """

    __io_inputs__ = (
        "input_a",
        "a_scale",
        "a_zero_point",
        "input_b",
        "b_scale",
        "b_zero_point",
        "input_c",
        "y_scale",
        "y_zero_point",
    )

    input_a: str
    a_scale: str
    a_zero_point: str
    input_b: str
    b_scale: str
    b_zero_point: str
    input_c: str | None
    y_scale: str | None
    y_zero_point: str | None
    output: str
    trans_a: int
    trans_b: int
    alpha: float
    input_a_dtype: ScalarType
    input_b_dtype: ScalarType
    dtype: ScalarType
    a_scale_dtype: ScalarType
    b_scale_dtype: ScalarType
    y_scale_dtype: ScalarType | None
    c_dtype: ScalarType | None
    a_scale_shape: tuple[int, ...]
    a_zero_shape: tuple[int, ...]
    b_scale_shape: tuple[int, ...]
    b_zero_shape: tuple[int, ...]
    y_scale_shape: tuple[int, ...] | None
    y_zero_shape: tuple[int, ...] | None
    b_scale_per_column: bool
    # -a_zero_point * sum_k B[k][j] per column, folded at codegen time when b_zero_point is a constant
    # all-zero initializer; None keeps the runtime subtraction of both zero points.
    zp_folded: tuple[int, ...] | None = None
    # int32_t when the accumulator provably fits (see lowering/qgemm.py), int64_t otherwise.
    acc_type: str = "int32_t"

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <math.h>"}
        output_dtype = ctx.dtype(self.output)
        if output_dtype.is_integer:
            includes.add("#include <limits.h>")
        return includes

    def infer_types(self, ctx: OpContext) -> None:
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, self.dtype)
            output_dtype = self.dtype
        if output_dtype != self.dtype:
            raise UnsupportedOpError(
                "QGemm output dtype mismatch, "
                f"expected {self.dtype.onnx_name}, got {output_dtype.onnx_name}"
            )
        ctx.set_derived(self, "trans_a", bool(self.trans_a))
        ctx.set_derived(self, "trans_b", bool(self.trans_b))

    def infer_shapes(self, ctx: OpContext) -> None:
        trans_a = ctx.require_derived(self, "trans_a")
        trans_b = ctx.require_derived(self, "trans_b")
        input_a_shape = ctx.shape(self.input_a)
        input_b_shape = ctx.shape(self.input_b)
        if len(input_a_shape) != 2 or len(input_b_shape) != 2:
            raise UnsupportedOpError(
                f"QGemm supports 2D inputs only, got {input_a_shape} x {input_b_shape}"
            )
        if trans_a:
            m, k_left = input_a_shape[1], input_a_shape[0]
        else:
            m, k_left = input_a_shape
        if trans_b:
            n, k_right = input_b_shape[0], input_b_shape[1]
        else:
            k_right, n = input_b_shape
        if k_left != k_right:
            raise ShapeInferenceError(
                f"QGemm inner dimensions must match, got {k_left} and {k_right}"
            )
        output_shape = (m, n)
        try:
            expected = ctx.shape(self.output)
        except ShapeInferenceError:
            expected = None
        if expected is not None and expected != output_shape:
            raise ShapeInferenceError(
                f"QGemm output shape must be {output_shape}, got {expected}"
            )
        ctx.set_shape(self.output, output_shape)
        c_shape = None
        c_axis = "none"
        if self.input_c is not None:
            bias_shape = ctx.shape(self.input_c)
            c_shape, c_axis = GemmOp._validate_bias_shape(output_shape, bias_shape)
        ctx.set_derived(self, "m", m)
        ctx.set_derived(self, "n", n)
        ctx.set_derived(self, "k", k_left)
        ctx.set_derived(self, "c_shape", c_shape)
        ctx.set_derived(self, "c_axis", c_axis)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input_a", "input_b")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input_a", self.input_a),
                ("a_scale", self.a_scale),
                ("a_zero_point", self.a_zero_point),
                ("input_b", self.input_b),
                ("b_scale", self.b_scale),
                ("b_zero_point", self.b_zero_point),
                ("input_c", self.input_c),
                ("y_scale", self.y_scale),
                ("y_zero_point", self.y_zero_point),
                ("output", self.output),
            ]
        )

        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        k = int(emitter.derived(self, "k"))
        trans_a = bool(emitter.derived(self, "trans_a"))
        trans_b = bool(emitter.derived(self, "trans_b"))
        c_shape = emitter.derived(self, "c_shape")
        c_axis = str(emitter.derived(self, "c_axis"))

        input_a_shape = (k, m) if trans_a else (m, k)
        input_b_shape = (n, k) if trans_b else (k, n)
        output_suffix = emitter.param_array_suffix((m, n))
        a_scale_suffix = emitter.param_array_suffix(self.a_scale_shape)
        a_zero_suffix = emitter.param_array_suffix(self.a_zero_shape)
        b_scale_suffix = emitter.param_array_suffix(self.b_scale_shape)
        b_zero_suffix = emitter.param_array_suffix(self.b_zero_shape)
        c_suffix = emitter.param_array_suffix(c_shape) if c_shape is not None else ""

        output_dtype = emitter.ctx_dtype(self.output)
        output_c_type = output_dtype.c_type
        a_c_type = self.input_a_dtype.c_type
        b_c_type = self.input_b_dtype.c_type
        a_param = _viewed_input(
            emitter, self, "input_a", params["input_a"], a_c_type, input_a_shape
        )
        b_param = _viewed_input(
            emitter, self, "input_b", params["input_b"], b_c_type, input_b_shape
        )

        param_entries: list[tuple[str | None, str, str, bool]] = [
            a_param.decl_spec(),
            (params["a_scale"], self.a_scale_dtype.c_type, a_scale_suffix, True),
            (
                params["a_zero_point"],
                self.input_a_dtype.c_type,
                a_zero_suffix,
                True,
            ),
            b_param.decl_spec(),
            (params["b_scale"], self.b_scale_dtype.c_type, b_scale_suffix, True),
            (
                params["b_zero_point"],
                self.input_b_dtype.c_type,
                b_zero_suffix,
                True,
            ),
        ]
        if params["input_c"]:
            assert self.c_dtype is not None
            param_entries.append(
                (params["input_c"], self.c_dtype.c_type, c_suffix, True)
            )
        else:
            param_entries.append((None, "", "", True))

        if self.y_scale is not None:
            assert self.y_scale_dtype is not None
            assert self.y_scale_shape is not None
            assert self.y_zero_shape is not None
            y_scale_suffix = emitter.param_array_suffix(self.y_scale_shape)
            y_zero_suffix = emitter.param_array_suffix(self.y_zero_shape)
            param_entries.append(
                (params["y_scale"], self.y_scale_dtype.c_type, y_scale_suffix, True)
            )
            param_entries.append(
                (params["y_zero_point"], output_c_type, y_zero_suffix, True)
            )
        param_entries.append((params["output"], output_c_type, output_suffix, False))
        param_decls = emitter.build_param_decls(param_entries)

        # The requantization runs in float32 on the integer accumulator.
        compute_dtype = ScalarType.F32
        compute_type = "float"

        if output_dtype.is_signed:
            min_literal = "-128"
            max_literal = "127"
        elif output_dtype.is_integer:
            min_literal = "0"
            max_literal = "255"
        else:
            min_literal = "0"
            max_literal = "255"

        has_y_scale = self.y_scale is not None
        alpha_literal = emitter.format_literal(ScalarType.F32, self.alpha)

        if c_shape is None:
            c_rank = 0
            c_dim0 = 0
            c_dim1 = 0
        elif len(c_shape) == 0:
            c_rank = 0
            c_dim0 = 0
            c_dim1 = 0
        elif len(c_shape) == 1:
            c_rank = 1
            c_dim0 = 1
            c_dim1 = c_shape[0]
        else:
            c_rank = 2
            c_dim0 = c_shape[0]
            c_dim1 = c_shape[1]

        tables = []
        zp_folded = None
        if self.zp_folded is not None:
            zp_folded = f"{op_name}_zp_folded"
            values = ", ".join(map(str, self.zp_folded))
            tables.append(
                f"static const int32_t {zp_folded}[{len(self.zp_folded)}] = {{{values}}};"
            )
        rendered = (
            state.templates["qgemm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                a_ref=a_param.ref_at(("k", "i") if trans_a else ("i", "k")),
                a_scale=params["a_scale"],
                a_zero_point=params["a_zero_point"],
                b_ref=b_param.ref_at(("j", "k") if trans_b else ("k", "j")),
                b_scale=params["b_scale"],
                b_zero_point=params["b_zero_point"],
                input_c=params["input_c"],
                y_scale=params.get("y_scale"),
                y_zero_point=params.get("y_zero_point"),
                output=params["output"],
                params=param_decls,
                a_c_type=a_c_type,
                b_c_type=b_c_type,
                output_c_type=output_c_type,
                c_c_type=self.c_dtype.c_type if self.c_dtype is not None else "",
                compute_type=compute_type,
                compute_dtype=compute_dtype,
                dtype=output_dtype,
                alpha_literal=alpha_literal,
                trans_a=int(trans_a),
                trans_b=int(trans_b),
                m=m,
                n=n,
                k=k,
                c_rank=c_rank,
                c_dim0=c_dim0,
                c_dim1=c_dim1,
                c_axis=c_axis,
                has_y_scale=has_y_scale,
                b_scale_per_column=self.b_scale_per_column,
                acc_type=self.acc_type,
                min_literal=min_literal,
                max_literal=max_literal,
                dim_args=emitter.dim_args_str(),
                zp_folded=zp_folded,
            )
            .rstrip()
        )
        return emitter.with_node_comment(
            model, ctx.op_index, "\n".join([*tables, rendered])
        )

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        return (m, n)


@dataclass(frozen=True)
class DynamicQuantizeMatMulOp(GemmLikeOpBase):
    """Dynamic-quantize matmul (com.microsoft contrib op).

    Dynamically quantizes ``A`` to uint8, then computes
    ``Y = a_scale * b_scale * (A_q - a_zero) @ (B - b_zero) + bias``.
    Both ``b_zero_point`` and ``bias`` are optional.  ``b_scale`` may be
    scalar or per-column (shape ``[N]``).
    """

    __io_inputs__ = (
        "input_a",
        "input_b",
        "b_scale",
        "b_zero_point",
        "bias",
    )

    input_a: str
    input_b: str
    b_scale: str
    b_zero_point: str | None
    bias: str | None
    output: str
    input_b_dtype: ScalarType
    b_scale_dtype: ScalarType
    b_scale_shape: tuple[int, ...]
    b_zero_shape: tuple[int, ...] | None
    bias_shape: tuple[int, ...] | None
    b_scale_per_column: bool
    b_zero_per_column: bool

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def infer_types(self, ctx: OpContext) -> None:
        ctx.set_dtype(self.output, ScalarType.F32)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_a_shape = ctx.shape(self.input_a)
        input_b_shape = ctx.shape(self.input_b)
        if len(input_a_shape) != 2 or len(input_b_shape) != 2:
            raise UnsupportedOpError(
                f"DynamicQuantizeMatMul supports 2D inputs only, "
                f"got {input_a_shape} x {input_b_shape}"
            )
        m, k_left = input_a_shape
        k_right, n = input_b_shape
        if k_left != k_right:
            raise ShapeInferenceError(
                f"DynamicQuantizeMatMul inner dimensions must match, "
                f"got {k_left} and {k_right}"
            )
        output_shape = (m, n)
        try:
            expected = ctx.shape(self.output)
        except ShapeInferenceError:
            expected = None
        if expected is not None and expected != output_shape:
            raise ShapeInferenceError(
                f"DynamicQuantizeMatMul output shape must be {output_shape}, "
                f"got {expected}"
            )
        ctx.set_shape(self.output, output_shape)
        ctx.set_derived(self, "m", m)
        ctx.set_derived(self, "n", n)
        ctx.set_derived(self, "k", k_left)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input_a", self.input_a),
                ("input_b", self.input_b),
                ("b_scale", self.b_scale),
                ("b_zero_point", self.b_zero_point),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )

        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        k = int(emitter.derived(self, "k"))

        input_a_shape = (m, k)
        input_b_shape = (k, n)
        output_shape = (m, n)
        input_a_suffix = emitter.param_array_suffix(input_a_shape)
        input_b_suffix = emitter.param_array_suffix(input_b_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        b_scale_suffix = emitter.param_array_suffix(self.b_scale_shape)
        output_c_type = ScalarType.F32.c_type
        # Use float32 compute type to match ORT's internal precision.
        compute_dtype = ScalarType.F32
        compute_type = ScalarType.F32.c_type

        param_entries: list[tuple[str | None, str, str, bool]] = [
            (params["input_a"], ScalarType.F32.c_type, input_a_suffix, True),
            (params["input_b"], self.input_b_dtype.c_type, input_b_suffix, True),
            (params["b_scale"], self.b_scale_dtype.c_type, b_scale_suffix, True),
        ]
        if params["b_zero_point"]:
            assert self.b_zero_shape is not None
            b_zero_suffix = emitter.param_array_suffix(self.b_zero_shape)
            param_entries.append(
                (
                    params["b_zero_point"],
                    self.input_b_dtype.c_type,
                    b_zero_suffix,
                    True,
                )
            )
        else:
            param_entries.append((None, "", "", True))
        if params["bias"]:
            assert self.bias_shape is not None
            bias_suffix = emitter.param_array_suffix(self.bias_shape)
            param_entries.append(
                (params["bias"], ScalarType.F32.c_type, bias_suffix, True)
            )
        else:
            param_entries.append((None, "", "", True))
        param_entries.append((params["output"], output_c_type, output_suffix, False))
        param_decls = emitter.build_param_decls(param_entries)

        rendered = (
            state.templates["dynamic_quantize_matmul"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_a=params["input_a"],
                input_b=params["input_b"],
                b_scale=params["b_scale"],
                b_zero_point=params["b_zero_point"],
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                output_c_type=output_c_type,
                m=m,
                n=n,
                k=k,
                has_b_zero=self.b_zero_point is not None,
                has_bias=self.bias is not None,
                b_scale_per_column=self.b_scale_per_column,
                b_zero_per_column=self.b_zero_per_column,
                compute_dtype=compute_dtype,
                compute_type=compute_type,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        m = int(emitter.derived(self, "m"))
        n = int(emitter.derived(self, "n"))
        return (m, n)


@dataclass(frozen=True)
class MatMulIntegerToFloatOp(GemmLikeOpBase):
    """Quantized matmul with float output (com.microsoft contrib op).

    Computes ``Y = a_scale * b_scale * (dequantize(A) @ dequantize(B)) [+ bias]``.
    B may use per-column quantization.  Zero points are optional (default 0).
    Output is always float32.
    """

    __io_inputs__ = (
        "input_a",
        "input_b",
        "a_scale",
        "b_scale",
        "a_zero_point",
        "b_zero_point",
        "bias",
    )

    input_a: str
    input_b: str
    a_scale: str
    b_scale: str
    a_zero_point: str | None
    b_zero_point: str | None
    bias: str | None
    output: str
    input_a_dtype: ScalarType
    input_b_dtype: ScalarType
    dtype: ScalarType  # always F32
    a_scale_dtype: ScalarType
    b_scale_dtype: ScalarType
    bias_dtype: ScalarType | None
    a_scale_shape: tuple[int, ...]
    b_scale_shape: tuple[int, ...]
    a_zero_shape: tuple[int, ...] | None
    b_zero_shape: tuple[int, ...] | None
    bias_shape: tuple[int, ...] | None
    b_scale_per_column: bool
    m: int
    n: int
    k: int

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def infer_types(self, ctx: OpContext) -> None:
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, self.dtype)
            output_dtype = self.dtype
        if output_dtype != self.dtype:
            raise UnsupportedOpError(
                "MatMulIntegerToFloat output dtype mismatch, "
                f"expected {self.dtype.onnx_name}, got {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        output_shape = (self.m, self.n)
        try:
            expected = ctx.shape(self.output)
        except ShapeInferenceError:
            expected = None
        if expected is not None and expected != output_shape:
            raise ShapeInferenceError(
                f"MatMulIntegerToFloat output shape must be {output_shape}, "
                f"got {expected}"
            )
        ctx.set_shape(self.output, output_shape)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input_a", self.input_a),
                ("input_b", self.input_b),
                ("a_scale", self.a_scale),
                ("b_scale", self.b_scale),
                ("a_zero_point", self.a_zero_point),
                ("b_zero_point", self.b_zero_point),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )

        input_a_suffix = emitter.param_array_suffix((self.m, self.k))
        input_b_suffix = emitter.param_array_suffix((self.k, self.n))
        output_suffix = emitter.param_array_suffix((self.m, self.n))
        a_scale_suffix = emitter.param_array_suffix(self.a_scale_shape)
        b_scale_suffix = emitter.param_array_suffix(self.b_scale_shape)
        a_zero_suffix = emitter.param_array_suffix(self.a_zero_shape or ())
        b_zero_suffix = emitter.param_array_suffix(self.b_zero_shape or ())
        bias_suffix = emitter.param_array_suffix(self.bias_shape or ())

        output_dtype = emitter.ctx_dtype(self.output)
        output_c_type = output_dtype.c_type
        a_c_type = self.input_a_dtype.c_type
        b_c_type = self.input_b_dtype.c_type

        param_entries: list[tuple[str | None, str, str, bool]] = [
            (params["input_a"], a_c_type, input_a_suffix, True),
            (params["input_b"], b_c_type, input_b_suffix, True),
            (params["a_scale"], self.a_scale_dtype.c_type, a_scale_suffix, True),
            (params["b_scale"], self.b_scale_dtype.c_type, b_scale_suffix, True),
        ]
        if params["a_zero_point"]:
            param_entries.append(
                (params["a_zero_point"], a_c_type, a_zero_suffix, True)
            )
        else:
            param_entries.append((None, "", "", True))
        if params["b_zero_point"]:
            param_entries.append(
                (params["b_zero_point"], b_c_type, b_zero_suffix, True)
            )
        else:
            param_entries.append((None, "", "", True))
        if params["bias"]:
            assert self.bias_dtype is not None
            param_entries.append(
                (params["bias"], self.bias_dtype.c_type, bias_suffix, True)
            )
        else:
            param_entries.append((None, "", "", True))
        param_entries.append((params["output"], output_c_type, output_suffix, False))
        param_decls = emitter.build_param_decls(param_entries)

        rendered = (
            state.templates["matmul_integer_to_float"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_a=params["input_a"],
                input_b=params["input_b"],
                a_scale=params["a_scale"],
                b_scale=params["b_scale"],
                a_zero_point=params["a_zero_point"],
                b_zero_point=params["b_zero_point"],
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                a_c_type=a_c_type,
                b_c_type=b_c_type,
                output_c_type=output_c_type,
                m=self.m,
                n=self.n,
                k=self.k,
                b_scale_per_column=self.b_scale_per_column,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.m, self.n)


@dataclass(frozen=True)
class AttentionOp(RenderableOpBase):
    __io_inputs__ = (
        "input_q",
        "input_k",
        "input_v",
        "input_attn_mask",
        "input_past_key",
        "input_past_value",
        "input_nonpad_kv_seqlen",
    )
    __io_outputs__ = (
        "output",
        "output_present_key",
        "output_present_value",
        "output_qk_matmul",
    )
    input_q: str
    input_k: str
    input_v: str
    input_attn_mask: str | None
    input_past_key: str | None
    input_past_value: str | None
    input_nonpad_kv_seqlen: str | None
    output: str
    output_present_key: str | None
    output_present_value: str | None
    output_qk_matmul: str | None
    batch: int
    q_heads: int
    kv_heads: int
    q_seq: int
    kv_seq: int
    total_seq: int
    past_seq: int
    qk_head_size: int
    v_head_size: int
    q_hidden_size: int | None
    k_hidden_size: int | None
    v_hidden_size: int | None
    scale: float
    is_causal: bool
    softcap: float
    qk_matmul_output_mode: int
    q_rank: int
    k_rank: int
    v_rank: int
    output_rank: int
    mask_shape: tuple[int, ...] | None
    mask_is_bool: bool
    mask_kv_seq: int | None
    left_window_size: int
    right_window_size: int
    softmax_dtype: ScalarType
    head_group_size: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        min_literal = output_dtype.min_literal
        params = emitter.shared_param_map(
            [
                ("input_q", self.input_q),
                ("input_k", self.input_k),
                ("input_v", self.input_v),
                ("input_attn_mask", self.input_attn_mask),
                ("input_past_key", self.input_past_key),
                ("input_past_value", self.input_past_value),
                ("input_nonpad_kv_seqlen", self.input_nonpad_kv_seqlen),
                ("output", self.output),
                ("output_present_key", self.output_present_key),
                ("output_present_value", self.output_present_value),
                ("output_qk_matmul", self.output_qk_matmul),
            ]
        )
        if self.q_rank == 4:
            input_q_shape = (self.batch, self.q_heads, self.q_seq, self.qk_head_size)
        else:
            input_q_shape = (self.batch, self.q_seq, self.q_hidden_size)
        if self.k_rank == 4:
            input_k_shape = (self.batch, self.kv_heads, self.kv_seq, self.qk_head_size)
        else:
            input_k_shape = (self.batch, self.kv_seq, self.k_hidden_size)
        if self.v_rank == 4:
            input_v_shape = (self.batch, self.kv_heads, self.kv_seq, self.v_head_size)
        else:
            input_v_shape = (self.batch, self.kv_seq, self.v_hidden_size)
        if self.output_rank == 4:
            output_shape = (self.batch, self.q_heads, self.q_seq, self.v_head_size)
        else:
            output_shape = (
                self.batch,
                self.q_seq,
                self.q_heads * self.v_head_size,
            )
        present_key_shape = (
            (self.batch, self.kv_heads, self.total_seq, self.qk_head_size)
            if self.output_present_key is not None
            else None
        )
        present_value_shape = (
            (self.batch, self.kv_heads, self.total_seq, self.v_head_size)
            if self.output_present_value is not None
            else None
        )
        qk_matmul_shape = (
            (self.batch, self.q_heads, self.q_seq, self.total_seq)
            if self.output_qk_matmul is not None
            else None
        )
        input_q_suffix = emitter.param_array_suffix(input_q_shape)
        input_k_suffix = emitter.param_array_suffix(input_k_shape)
        input_v_suffix = emitter.param_array_suffix(input_v_shape)
        input_mask_suffix = (
            emitter.param_array_suffix(self.mask_shape)
            if self.input_attn_mask is not None
            else ""
        )
        input_past_key_suffix = (
            emitter.param_array_suffix(
                (self.batch, self.kv_heads, self.past_seq, self.qk_head_size)
            )
            if self.input_past_key is not None
            else ""
        )
        input_past_value_suffix = (
            emitter.param_array_suffix(
                (self.batch, self.kv_heads, self.past_seq, self.v_head_size)
            )
            if self.input_past_value is not None
            else ""
        )
        input_nonpad_suffix = (
            emitter.param_array_suffix((self.batch,))
            if self.input_nonpad_kv_seqlen is not None
            else ""
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        output_present_key_suffix = (
            emitter.param_array_suffix(present_key_shape)
            if present_key_shape is not None
            else ""
        )
        output_present_value_suffix = (
            emitter.param_array_suffix(present_value_shape)
            if present_value_shape is not None
            else ""
        )
        output_qk_matmul_suffix = (
            emitter.param_array_suffix(qk_matmul_shape)
            if qk_matmul_shape is not None
            else ""
        )
        mask_c_type = "bool" if self.mask_is_bool else c_type
        # The reference (NumPy) accumulates 16-bit float matmuls in float32
        # and rounds each product matrix back to T1.
        acc_dtype = (
            ScalarType.F32
            if self.dtype in {ScalarType.F16, ScalarType.BF16}
            else emitter.accumulation_dtype(self.dtype)
        )
        acc_cast = "" if acc_dtype == self.dtype else f"({acc_dtype.c_type})"
        out_cast = "" if acc_dtype == self.dtype else f"({c_type})"
        # As in the reference, Q and K are each scaled by sqrt(scale) in T1.
        sqrt_scale = float(self.dtype.np_dtype.type(np.sqrt(np.float64(self.scale))))
        param_decls = emitter.build_param_decls(
            [
                (params["input_q"], c_type, input_q_suffix, True),
                (params["input_k"], c_type, input_k_suffix, True),
                (params["input_v"], c_type, input_v_suffix, True),
                (
                    (
                        params["input_attn_mask"],
                        mask_c_type,
                        input_mask_suffix,
                        True,
                    )
                    if params["input_attn_mask"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_past_key"],
                        c_type,
                        input_past_key_suffix,
                        True,
                    )
                    if params["input_past_key"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_past_value"],
                        c_type,
                        input_past_value_suffix,
                        True,
                    )
                    if params["input_past_value"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_nonpad_kv_seqlen"],
                        ScalarType.I64.c_type,
                        input_nonpad_suffix,
                        True,
                    )
                    if params["input_nonpad_kv_seqlen"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (
                    (
                        params["output_present_key"],
                        c_type,
                        output_present_key_suffix,
                        False,
                    )
                    if params["output_present_key"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_present_value"],
                        c_type,
                        output_present_value_suffix,
                        False,
                    )
                    if params["output_present_value"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_qk_matmul"],
                        c_type,
                        output_qk_matmul_suffix,
                        False,
                    )
                    if params["output_qk_matmul"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["attention"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_q=params["input_q"],
                input_k=params["input_k"],
                input_v=params["input_v"],
                input_attn_mask=params["input_attn_mask"],
                input_past_key=params["input_past_key"],
                input_past_value=params["input_past_value"],
                input_nonpad_kv_seqlen=params["input_nonpad_kv_seqlen"],
                output=params["output"],
                output_present_key=params["output_present_key"],
                output_present_value=params["output_present_value"],
                output_qk_matmul=params["output_qk_matmul"],
                params=param_decls,
                c_type=c_type,
                nonpad_c_type=ScalarType.I64.c_type,
                zero_literal=zero_literal,
                min_literal=min_literal,
                sqrt_scale_literal=emitter.format_floating(sqrt_scale, self.dtype),
                softcap_literal=emitter.format_floating(self.softcap, self.dtype),
                one_literal=emitter.format_literal(self.dtype, 1),
                dtype=self.dtype,
                is_causal=int(self.is_causal),
                qk_matmul_output_mode=self.qk_matmul_output_mode,
                batch=self.batch,
                q_heads=self.q_heads,
                kv_heads=self.kv_heads,
                q_seq=self.q_seq,
                kv_seq=self.kv_seq,
                total_seq=self.total_seq,
                past_seq=self.past_seq,
                qk_head_size=self.qk_head_size,
                v_head_size=self.v_head_size,
                head_group_size=self.head_group_size,
                q_rank=self.q_rank,
                k_rank=self.k_rank,
                v_rank=self.v_rank,
                output_rank=self.output_rank,
                q_hidden_size=self.q_hidden_size,
                k_hidden_size=self.k_hidden_size,
                v_hidden_size=self.v_hidden_size,
                mask_is_bool=int(self.mask_is_bool),
                mask_index=self._mask_index(),
                mask_kv_seq=self.mask_kv_seq or 0,
                left_window_size=self.left_window_size,
                right_window_size=self.right_window_size,
                softmax_dtype=self.softmax_dtype,
                acc_type=acc_dtype.c_type,
                acc_zero_literal=emitter.format_literal(acc_dtype, 0),
                acc_cast=acc_cast,
                out_cast=out_cast,
                softmax_c_type=self.softmax_dtype.c_type,
                softmax_cast=(
                    ""
                    if self.softmax_dtype == self.dtype
                    else f"({self.softmax_dtype.c_type})"
                ),
                probs_cast="" if self.softmax_dtype == self.dtype else f"({c_type})",
                softmax_zero_literal=self.softmax_dtype.zero_literal,
                softmax_one_literal=emitter.format_literal(self.softmax_dtype, 1),
                input_q_suffix=input_q_suffix,
                input_k_suffix=input_k_suffix,
                input_v_suffix=input_v_suffix,
                input_mask_suffix=input_mask_suffix,
                input_past_key_suffix=input_past_key_suffix,
                input_past_value_suffix=input_past_value_suffix,
                input_nonpad_suffix=input_nonpad_suffix,
                output_suffix=output_suffix,
                output_present_key_suffix=output_present_key_suffix,
                output_present_value_suffix=output_present_value_suffix,
                output_qk_matmul_suffix=output_qk_matmul_suffix,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def _mask_index(self) -> str:
        """Right-aligned broadcast index of attn_mask into (b, h, qi, ki)."""
        if self.mask_shape is None:
            return ""
        loop_vars = ("b", "h", "qi")[4 - len(self.mask_shape) :]
        indices = [
            "0" if dim == 1 else var
            for dim, var in zip(self.mask_shape[:-1], loop_vars)
        ]
        return "".join(f"[{index}]" for index in (*indices, "ki"))

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        if self.output_rank == 3:
            return (self.batch, self.q_seq, self.q_heads * self.v_head_size)
        return (self.batch, self.q_heads, self.q_seq, self.v_head_size)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.computed_output_shape(emitter), self.dtype)
        ]
        if self.output_present_key is not None:
            outputs.append(
                (
                    self.output_present_key,
                    (self.batch, self.kv_heads, self.total_seq, self.qk_head_size),
                    self.dtype,
                )
            )
        if self.output_present_value is not None:
            outputs.append(
                (
                    self.output_present_value,
                    (self.batch, self.kv_heads, self.total_seq, self.v_head_size),
                    self.dtype,
                )
            )
        if self.output_qk_matmul is not None:
            outputs.append(
                (
                    self.output_qk_matmul,
                    (self.batch, self.q_heads, self.q_seq, self.total_seq),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class MsAttentionOp(RenderableOpBase):
    """com.microsoft::Attention contrib operator.

    Fused self-attention that projects input via a combined QKV weight matrix,
    splits into Q/K/V heads, optionally concatenates past key/value state,
    computes scaled dot-product attention with optional masking, and writes
    output plus optional present state.
    """

    __io_inputs__ = (
        "input0",
        "weight",
        "bias",
        "mask_index",
        "past",
        "extra_add_qk",
    )
    __io_outputs__ = ("output", "present")
    input0: str
    weight: str
    bias: str
    mask_index: str | None
    past: str | None
    extra_add_qk: str | None
    output: str
    present: str | None
    batch: int
    seq_len: int
    num_heads: int
    qk_head_size: int
    v_head_size: int
    q_hidden_size: int
    k_hidden_size: int
    v_hidden_size: int
    input_hidden_size: int
    past_seq: int
    total_seq: int
    scale: float
    unidirectional: bool
    mask_filter_value: float
    mask_type: int  # 0=NONE, 1=1D_END, 2=1D_END_START, 3=2D, 4=3D
    mask_shape: tuple[int, ...] | None
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        min_literal = output_dtype.min_literal
        scale_literal = emitter.format_floating(self.scale, self.dtype)
        mask_filter_literal = emitter.format_floating(
            self.mask_filter_value, self.dtype
        )
        # Accumulate in the configured accumulation precision (e.g. double for
        # --fp32-accumulation-strategy fp64). This improves accuracy for the
        # near-zero softmax/value reductions; for the default "simple" strategy
        # acc_dtype == output_dtype, so the generated code is byte-for-byte
        # unchanged.
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_cast = "" if acc_dtype == output_dtype else f"({acc_type})"
        out_cast = "" if acc_dtype == output_dtype else f"({c_type})"
        if acc_dtype == output_dtype:
            acc_zero_literal = zero_literal
            acc_min_literal = min_literal
            acc_scale_literal = scale_literal
            acc_mask_filter_literal = mask_filter_literal
        else:
            acc_zero_literal = emitter.format_literal(acc_dtype, 0)
            acc_min_literal = acc_dtype.min_literal
            acc_scale_literal = emitter.format_floating(self.scale, acc_dtype)
            acc_mask_filter_literal = emitter.format_floating(
                self.mask_filter_value, acc_dtype
            )
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weight", self.weight),
                ("bias", self.bias),
                ("mask_index", self.mask_index),
                ("past", self.past),
                ("extra_add_qk", self.extra_add_qk),
                ("output", self.output),
                ("present", self.present),
            ]
        )
        input_shape = (self.batch, self.seq_len, self.input_hidden_size)
        weight_shape = (
            self.input_hidden_size,
            self.q_hidden_size + self.k_hidden_size + self.v_hidden_size,
        )
        bias_shape = (self.q_hidden_size + self.k_hidden_size + self.v_hidden_size,)
        output_shape = (self.batch, self.seq_len, self.v_hidden_size)
        input_suffix = emitter.param_array_suffix(input_shape)
        weight_suffix = emitter.param_array_suffix(weight_shape)
        bias_suffix = emitter.param_array_suffix(bias_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        mask_suffix = (
            emitter.param_array_suffix(self.mask_shape)
            if self.mask_index is not None
            else ""
        )
        past_shape = (
            (2, self.batch, self.num_heads, self.past_seq, self.qk_head_size)
            if self.past is not None
            else None
        )
        past_suffix = (
            emitter.param_array_suffix(past_shape) if past_shape is not None else ""
        )
        extra_shape = (
            (self.batch, self.num_heads, self.seq_len, self.total_seq)
            if self.extra_add_qk is not None
            else None
        )
        extra_suffix = (
            emitter.param_array_suffix(extra_shape) if extra_shape is not None else ""
        )
        present_shape = (
            (2, self.batch, self.num_heads, self.total_seq, self.qk_head_size)
            if self.present is not None
            else None
        )
        present_suffix = (
            emitter.param_array_suffix(present_shape)
            if present_shape is not None
            else ""
        )
        mask_c_type = ScalarType.I32.c_type
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["weight"], c_type, weight_suffix, True),
                (params["bias"], c_type, bias_suffix, True),
                (
                    (params["mask_index"], mask_c_type, mask_suffix, True)
                    if params["mask_index"]
                    else (None, "", "", True)
                ),
                (
                    (params["past"], c_type, past_suffix, True)
                    if params["past"]
                    else (None, "", "", True)
                ),
                (
                    (params["extra_add_qk"], c_type, extra_suffix, True)
                    if params["extra_add_qk"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (
                    (params["present"], c_type, present_suffix, False)
                    if params["present"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["ms_attention"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                weight=params["weight"],
                bias=params["bias"],
                mask_index=params["mask_index"],
                past=params["past"],
                extra_add_qk=params["extra_add_qk"],
                output=params["output"],
                present=params["present"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                acc_cast=acc_cast,
                out_cast=out_cast,
                zero_literal=zero_literal,
                min_literal=min_literal,
                acc_zero_literal=acc_zero_literal,
                acc_min_literal=acc_min_literal,
                mask_filter_literal=mask_filter_literal,
                scale_literal=scale_literal,
                acc_scale_literal=acc_scale_literal,
                acc_mask_filter_literal=acc_mask_filter_literal,
                dtype=self.dtype,
                acc_dtype=acc_dtype,
                batch=self.batch,
                seq_len=self.seq_len,
                num_heads=self.num_heads,
                qk_head_size=self.qk_head_size,
                v_head_size=self.v_head_size,
                q_hidden_size=self.q_hidden_size,
                k_hidden_size=self.k_hidden_size,
                v_hidden_size=self.v_hidden_size,
                input_hidden_size=self.input_hidden_size,
                past_seq=self.past_seq,
                total_seq=self.total_seq,
                unidirectional=int(self.unidirectional),
                mask_type=self.mask_type,
                mask_shape=self.mask_shape,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.seq_len, self.v_hidden_size)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.computed_output_shape(emitter), self.dtype)
        ]
        if self.present is not None:
            outputs.append(
                (
                    self.present,
                    (
                        2,
                        self.batch,
                        self.num_heads,
                        self.total_seq,
                        self.qk_head_size,
                    ),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class MultiHeadAttentionOp(RenderableOpBase):
    """com.microsoft::MultiHeadAttention contrib operator.

    Computes multi-head attention given separate query, key, and value inputs
    (already projected), an optional additive bias, optional key padding mask,
    optional attention bias, optional past key/value cache, and writes the
    attention output plus optional present key/value cache.
    """

    __io_inputs__ = (
        "query",
        "key",
        "value",
        "bias",
        "key_padding_mask",
        "attention_bias",
        "past_key",
        "past_value",
    )
    __io_outputs__ = ("output", "present_key", "present_value")
    query: str
    key: str
    value: str
    bias: str | None
    key_padding_mask: str | None
    attention_bias: str | None
    past_key: str | None
    past_value: str | None
    output: str
    present_key: str | None
    present_value: str | None
    batch: int
    q_seq: int
    num_heads: int
    qk_head_size: int
    v_head_size: int
    q_hidden_size: int
    k_hidden_size: int
    v_hidden_size: int
    kv_3d: bool
    kv_seq: int
    past_seq: int
    total_seq: int
    scale: float
    unidirectional: bool
    mask_filter_value: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        min_literal = output_dtype.min_literal
        scale_literal = emitter.format_floating(self.scale, self.dtype)
        mask_filter_literal = emitter.format_floating(
            self.mask_filter_value, self.dtype
        )
        # Honor --fp32-accumulation-strategy: accumulate the score, softmax and
        # value reductions in the configured precision. Default "simple" keeps
        # acc_dtype == output dtype, so the generated C is byte-for-byte
        # unchanged.
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_cast = "" if acc_dtype == output_dtype else f"({acc_type})"
        out_cast = "" if acc_dtype == output_dtype else f"({c_type})"
        if acc_dtype == output_dtype:
            acc_zero_literal = zero_literal
            acc_min_literal = min_literal
            acc_scale_literal = scale_literal
            acc_mask_filter_literal = mask_filter_literal
        else:
            acc_zero_literal = emitter.format_literal(acc_dtype, 0)
            acc_min_literal = acc_dtype.min_literal
            acc_scale_literal = emitter.format_floating(self.scale, acc_dtype)
            acc_mask_filter_literal = emitter.format_floating(
                self.mask_filter_value, acc_dtype
            )
        params = emitter.shared_param_map(
            [
                ("query", self.query),
                ("key", self.key),
                ("value", self.value),
                ("bias", self.bias),
                ("key_padding_mask", self.key_padding_mask),
                ("attention_bias", self.attention_bias),
                ("past_key", self.past_key),
                ("past_value", self.past_value),
                ("output", self.output),
                ("present_key", self.present_key),
                ("present_value", self.present_value),
            ]
        )
        query_shape = (self.batch, self.q_seq, self.q_hidden_size)
        output_shape = (self.batch, self.q_seq, self.v_hidden_size)
        query_suffix = emitter.param_array_suffix(query_shape)
        output_suffix = emitter.param_array_suffix(output_shape)

        if self.kv_3d:
            key_shape: tuple[int, ...] = (self.batch, self.kv_seq, self.k_hidden_size)
            value_shape: tuple[int, ...] = (
                self.batch,
                self.kv_seq,
                self.v_hidden_size,
            )
        else:
            key_shape = (
                self.batch,
                self.num_heads,
                self.kv_seq,
                self.qk_head_size,
            )
            value_shape = (
                self.batch,
                self.num_heads,
                self.kv_seq,
                self.v_head_size,
            )
        key_suffix = emitter.param_array_suffix(key_shape)
        value_suffix = emitter.param_array_suffix(value_shape)

        bias_shape = (
            (self.q_hidden_size + self.k_hidden_size + self.v_hidden_size,)
            if self.bias is not None
            else None
        )
        bias_suffix = (
            emitter.param_array_suffix(bias_shape) if bias_shape is not None else ""
        )
        mask_shape = (
            (self.batch, self.kv_seq) if self.key_padding_mask is not None else None
        )
        mask_suffix = (
            emitter.param_array_suffix(mask_shape) if mask_shape is not None else ""
        )
        attn_bias_shape = (
            (self.batch, self.num_heads, self.q_seq, self.total_seq)
            if self.attention_bias is not None
            else None
        )
        attn_bias_suffix = (
            emitter.param_array_suffix(attn_bias_shape)
            if attn_bias_shape is not None
            else ""
        )
        past_key_shape = (
            (self.batch, self.num_heads, self.past_seq, self.qk_head_size)
            if self.past_key is not None
            else None
        )
        past_key_suffix = (
            emitter.param_array_suffix(past_key_shape)
            if past_key_shape is not None
            else ""
        )
        past_value_shape = (
            (self.batch, self.num_heads, self.past_seq, self.v_head_size)
            if self.past_value is not None
            else None
        )
        past_value_suffix = (
            emitter.param_array_suffix(past_value_shape)
            if past_value_shape is not None
            else ""
        )
        present_key_shape = (
            (self.batch, self.num_heads, self.total_seq, self.qk_head_size)
            if self.present_key is not None
            else None
        )
        present_key_suffix = (
            emitter.param_array_suffix(present_key_shape)
            if present_key_shape is not None
            else ""
        )
        present_value_shape = (
            (self.batch, self.num_heads, self.total_seq, self.v_head_size)
            if self.present_value is not None
            else None
        )
        present_value_suffix = (
            emitter.param_array_suffix(present_value_shape)
            if present_value_shape is not None
            else ""
        )
        mask_c_type = ScalarType.I32.c_type
        param_decls = emitter.build_param_decls(
            [
                (params["query"], c_type, query_suffix, True),
                (params["key"], c_type, key_suffix, True),
                (params["value"], c_type, value_suffix, True),
                (
                    (params["bias"], c_type, bias_suffix, True)
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (
                    (params["key_padding_mask"], mask_c_type, mask_suffix, True)
                    if params["key_padding_mask"]
                    else (None, "", "", True)
                ),
                (
                    (params["attention_bias"], c_type, attn_bias_suffix, True)
                    if params["attention_bias"]
                    else (None, "", "", True)
                ),
                (
                    (params["past_key"], c_type, past_key_suffix, True)
                    if params["past_key"]
                    else (None, "", "", True)
                ),
                (
                    (params["past_value"], c_type, past_value_suffix, True)
                    if params["past_value"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (
                    (params["present_key"], c_type, present_key_suffix, False)
                    if params["present_key"]
                    else (None, "", "", False)
                ),
                (
                    (params["present_value"], c_type, present_value_suffix, False)
                    if params["present_value"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["multihead_attention"]
            .render(
                model_name=model.name,
                op_name=op_name,
                query=params["query"],
                key=params["key"],
                value=params["value"],
                bias=params["bias"],
                key_padding_mask=params["key_padding_mask"],
                attention_bias=params["attention_bias"],
                past_key=params["past_key"],
                past_value=params["past_value"],
                output=params["output"],
                present_key=params["present_key"],
                present_value=params["present_value"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                acc_cast=acc_cast,
                out_cast=out_cast,
                zero_literal=zero_literal,
                min_literal=min_literal,
                acc_zero_literal=acc_zero_literal,
                acc_min_literal=acc_min_literal,
                mask_filter_literal=mask_filter_literal,
                scale_literal=scale_literal,
                acc_scale_literal=acc_scale_literal,
                acc_mask_filter_literal=acc_mask_filter_literal,
                dtype=self.dtype,
                acc_dtype=acc_dtype,
                batch=self.batch,
                q_seq=self.q_seq,
                num_heads=self.num_heads,
                qk_head_size=self.qk_head_size,
                v_head_size=self.v_head_size,
                q_hidden_size=self.q_hidden_size,
                k_hidden_size=self.k_hidden_size,
                v_hidden_size=self.v_hidden_size,
                kv_3d=self.kv_3d,
                kv_seq=self.kv_seq,
                past_seq=self.past_seq,
                total_seq=self.total_seq,
                has_bias=self.bias is not None,
                has_past=self.past_key is not None,
                has_present_key=self.present_key is not None,
                has_present_value=self.present_value is not None,
                has_key_padding_mask=self.key_padding_mask is not None,
                has_attention_bias=self.attention_bias is not None,
                unidirectional=int(self.unidirectional),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.q_seq, self.v_hidden_size)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.computed_output_shape(emitter), self.dtype)
        ]
        if self.present_key is not None:
            outputs.append(
                (
                    self.present_key,
                    (self.batch, self.num_heads, self.total_seq, self.qk_head_size),
                    self.dtype,
                )
            )
        if self.present_value is not None:
            outputs.append(
                (
                    self.present_value,
                    (self.batch, self.num_heads, self.total_seq, self.v_head_size),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class GroupQueryAttentionParams:
    """Shapes and attributes of a com.microsoft.GroupQueryAttention node."""

    batch: int
    q_seq: int
    kv_seq: int
    num_heads: int
    kv_num_heads: int
    head_size: int
    v_head_size: int
    # Sequence axis of past (0 without past) and present; -1 if a runtime dim.
    past_seq_len: int
    present_seq_len: int
    scale: float
    softcap: float
    local_window_size: int
    smooth_softmax: bool
    seqlens_rank: int
    seqlens_rows: int
    seqlens_cols: int
    do_rotary: bool
    rotary_interleaved: bool
    rotary_half: int
    cos_cache_rows: int
    position_ids_rows: int
    position_ids_cols: int
    # 0 for a float cache, 8 for int8, 4 for int4 packed two per uint8.
    quant_bits: int
    cache_dtype: ScalarType
    k_scale_size: int
    v_scale_size: int
    # attention_bias extents on the batch and head axes (1 broadcasts); 0
    # without attention_bias.
    bias_batch: int = 0
    bias_heads: int = 0

    @property
    def cache_head(self) -> int:
        return self.head_size // 2 if self.quant_bits == 4 else self.head_size

    @property
    def cache_v_head(self) -> int:
        if self.quant_bits == 4:
            return self.v_head_size // 2
        return self.v_head_size


@dataclass(frozen=True)
class GroupQueryAttentionOp(RenderableOpBase):
    """ONNX Runtime's GroupQueryAttention (docs/operator-notes.md).

    One kernel covers both cache layouts: past and present with the same
    length (ORT's shared buffer) or present = past + new tokens.
    """

    __io_inputs__ = (
        "query",
        "key",
        "value",
        "past_key",
        "past_value",
        "seqlens_k",
        "total_sequence_length",
        "cos_cache",
        "sin_cache",
        "position_ids",
        "attention_bias",
        "k_scale",
        "v_scale",
    )
    __io_outputs__ = ("output", "present_key", "present_value")
    query: str
    key: str
    value: str
    past_key: str | None
    past_value: str | None
    seqlens_k: str
    total_sequence_length: str
    cos_cache: str | None
    sin_cache: str | None
    position_ids: str | None
    attention_bias: str | None
    k_scale: str | None
    v_scale: str | None
    output: str
    present_key: str
    present_value: str
    params: GroupQueryAttentionParams
    dtype: ScalarType
    # Set by state aliasing for a growing KV cache: present_key/present_value
    # share the state buffer with past_key/past_value, so the past rows stay
    # in place and past_* is no parameter.
    in_place_key: bool = False
    in_place_value: bool = False

    def writes_outputs_once(self) -> bool:
        # present_key/present_value get the new rows appended and are read.
        return False

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def appends_to_state(
        self, state_input: str, state_output: str, axis: int, rank: int
    ) -> bool:
        if self.past_key is None or rank != 4 or axis != 2:
            return False
        if self.past_key == self.past_value:
            return False
        return (state_input, state_output) in {
            (self.past_key, self.present_key),
            (self.past_value, self.present_value),
        }

    def with_state_prefix(
        self, state_outputs: frozenset[str]
    ) -> "GroupQueryAttentionOp":
        return dataclasses.replace(
            self,
            in_place_key=self.present_key in state_outputs,
            in_place_value=self.present_value in state_outputs,
        )

    def keeps_state_input(self) -> bool:
        # Rows from seqlens_k + 1 - new tokens on are rewritten, which can be
        # rows of past when seqlens_k is shorter than the buffer.
        return False

    def call_args(self) -> tuple[str, ...]:
        dropped = {
            name
            for name, in_place in (
                (self.past_key, self.in_place_key),
                (self.past_value, self.in_place_value),
            )
            if in_place
        }
        args = super().call_args()
        if not dropped:
            return args
        # past_* and present_* are one buffer; only present_* is passed.
        inputs = tuple(name for name in self.input_names if name not in dropped)
        return inputs + args[len(self.input_names) :]

    def _cache_shapes(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        p = self.params
        return (
            (p.batch, p.kv_num_heads, p.past_seq_len, p.cache_head),
            (p.batch, p.kv_num_heads, p.past_seq_len, p.cache_v_head),
            (p.batch, p.kv_num_heads, p.present_seq_len, p.cache_head),
            (p.batch, p.kv_num_heads, p.present_seq_len, p.cache_v_head),
        )

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        p = self.params
        c_type = self.dtype.c_type
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        cache_type = p.cache_dtype.c_type
        names = emitter.shared_param_map(
            [
                (field, getattr(self, field))
                for field in (*self.__io_inputs__, *self.__io_outputs__)
            ]
        )
        past_key_shape, past_value_shape, present_key_shape, present_value_shape = (
            self._cache_shapes()
        )

        def suffix(name: str | None, shape: tuple[int, ...]) -> str:
            return emitter.param_array_suffix(shape, emitter.dim_names_for(name))

        def decl(field: str, c: str, shape: tuple[int, ...], is_input: bool):
            name = getattr(self, field)
            if name is None:
                return (None, "", "", is_input)
            return (names[field], c, suffix(name, shape), is_input)

        seqlens_shape = (
            (p.seqlens_rows,)
            if p.seqlens_rank == 1
            else (p.seqlens_rows, p.seqlens_cols)
        )
        scale_shape_k = (max(p.k_scale_size, 1),)
        scale_shape_v = (max(p.v_scale_size, 1),)
        i32, i64 = ScalarType.I32.c_type, ScalarType.I64.c_type
        param_decls = emitter.build_param_decls(
            [
                decl(
                    "query", c_type, (p.batch, p.q_seq, p.num_heads * p.head_size), True
                ),
                decl(
                    "key",
                    c_type,
                    (p.batch, p.kv_seq, p.kv_num_heads * p.head_size),
                    True,
                ),
                decl(
                    "value",
                    c_type,
                    (p.batch, p.kv_seq, p.kv_num_heads * p.v_head_size),
                    True,
                ),
                (
                    (None, "", "", True)
                    if self.in_place_key
                    else decl("past_key", cache_type, past_key_shape, True)
                ),
                (
                    (None, "", "", True)
                    if self.in_place_value
                    else decl("past_value", cache_type, past_value_shape, True)
                ),
                decl("seqlens_k", i32, seqlens_shape, True),
                (
                    names["total_sequence_length"],
                    i32,
                    emitter.param_array_suffix((1,)),
                    True,
                ),
                decl("cos_cache", c_type, (p.cos_cache_rows, p.rotary_half), True),
                decl("sin_cache", c_type, (p.cos_cache_rows, p.rotary_half), True),
                decl(
                    "position_ids",
                    i64,
                    (p.position_ids_rows, p.position_ids_cols),
                    True,
                ),
                decl(
                    "attention_bias",
                    c_type,
                    (p.bias_batch, p.bias_heads, p.q_seq, p.present_seq_len),
                    True,
                ),
                decl("k_scale", c_type, scale_shape_k, True),
                decl("v_scale", c_type, scale_shape_v, True),
                decl(
                    "output",
                    c_type,
                    (p.batch, p.q_seq, p.num_heads * p.v_head_size),
                    False,
                ),
                decl("present_key", cache_type, present_key_shape, False),
                decl("present_value", cache_type, present_value_shape, False),
            ]
        )

        def axis_expr(name: str | None, shape: tuple[int, ...], axis: int) -> str:
            dims = CEmitterCompat.shape_dim_exprs(shape, emitter.dim_names_for(name))
            return str(dims[axis])

        def seq_expr(name: str | None, shape: tuple[int, ...]) -> str:
            return axis_expr(name, shape, 2)

        acc_cast = "" if acc_dtype == self.dtype else f"({acc_type})"
        fn = emitter.scalar_fn
        rendered = (
            state.templates["group_query_attention"]
            .render(
                op_name=emitter.op_function_name(model, ctx.op_index),
                params=param_decls,
                n=names,
                p=p,
                has_past=self.past_key is not None,
                in_place_key=self.in_place_key,
                in_place_value=self.in_place_value,
                past_len=(
                    seq_expr(self.past_key, past_key_shape)
                    if self.past_key is not None
                    else "0"
                ),
                present_len=seq_expr(self.present_key, present_key_shape),
                q_len=axis_expr(
                    self.query, (p.batch, p.q_seq, p.num_heads * p.head_size), 1
                ),
                kv_len=axis_expr(
                    self.key, (p.batch, p.kv_seq, p.kv_num_heads * p.head_size), 1
                ),
                acc_type=acc_type,
                acc_cast=acc_cast,
                out_cast="" if acc_dtype == self.dtype else f"({c_type})",
                cache_type=cache_type,
                zero_literal=self.dtype.zero_literal,
                cache_zero=p.cache_dtype.zero_literal,
                acc_zero=emitter.format_literal(acc_dtype, 0),
                acc_one=emitter.format_literal(acc_dtype, 1),
                acc_min=acc_dtype.min_literal,
                acc_scale=emitter.format_floating(p.scale, acc_dtype),
                acc_softcap=emitter.format_floating(p.softcap, acc_dtype),
                quant_lo=emitter.format_literal(
                    acc_dtype, -128 if p.quant_bits == 8 else -8
                ),
                quant_hi=emitter.format_literal(
                    acc_dtype, 127 if p.quant_bits == 8 else 7
                ),
                exp_fn=fn(ScalarFunction.EXP, acc_dtype),
                tanh_fn=fn(ScalarFunction.TANH, acc_dtype),
                max_fn=fn(ScalarFunction.MAXIMUM, acc_dtype),
                min_fn=fn(ScalarFunction.MINIMUM, acc_dtype),
                round_fn=fn(ScalarFunction.NEARBYINT, acc_dtype),
                imin=fn(ScalarFunction.MINIMUM, ScalarType.I32),
                imax=fn(ScalarFunction.MAXIMUM, ScalarType.I32),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        p = self.params
        return (p.batch, p.q_seq, p.num_heads * p.v_head_size)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        _, _, present_key_shape, present_value_shape = self._cache_shapes()
        return (
            (self.output, self.computed_output_shape(emitter), self.dtype),
            (self.present_key, present_key_shape, self.params.cache_dtype),
            (self.present_value, present_value_shape, self.params.cache_dtype),
        )


@dataclass(frozen=True)
class LinearAttentionOp(RenderableOpBase):
    __io_inputs__ = ("query", "key", "value", "past_state", "decay", "beta")
    __io_outputs__ = ("output", "present_state")
    query: str
    key: str
    value: str
    past_state: str | None
    decay: str | None
    beta: str | None
    output: str
    present_state: str
    batch: int
    seq_len: int
    q_heads: int
    kv_heads: int
    qk_head_size: int
    v_head_size: int
    q_hidden_size: int
    n_k_heads: int
    k_hidden_size: int
    v_hidden_size: int
    kv_per_k_head: int
    head_group_size: int
    output_hidden_size: int
    scale: float
    update_rule: str
    decay_last_dim: int
    beta_last_dim: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        params = emitter.shared_param_map(
            [
                ("query", self.query),
                ("key", self.key),
                ("value", self.value),
                ("past_state", self.past_state),
                ("decay", self.decay),
                ("beta", self.beta),
                ("output", self.output),
                ("present_state", self.present_state),
            ]
        )
        query_shape = (self.batch, self.seq_len, self.q_hidden_size)
        key_shape = (self.batch, self.seq_len, self.k_hidden_size)
        value_shape = (self.batch, self.seq_len, self.v_hidden_size)
        state_shape = (self.batch, self.kv_heads, self.qk_head_size, self.v_head_size)
        output_shape = (self.batch, self.seq_len, self.output_hidden_size)
        query_suffix = emitter.param_array_suffix(query_shape)
        key_suffix = emitter.param_array_suffix(key_shape)
        value_suffix = emitter.param_array_suffix(value_shape)
        state_suffix = emitter.param_array_suffix(state_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        decay_shape = (
            (self.batch, self.seq_len, self.decay_last_dim)
            if self.decay is not None
            else None
        )
        beta_shape = (
            (self.batch, self.seq_len, self.beta_last_dim)
            if self.beta is not None
            else None
        )
        decay_suffix = (
            emitter.param_array_suffix(decay_shape) if decay_shape is not None else ""
        )
        beta_suffix = (
            emitter.param_array_suffix(beta_shape) if beta_shape is not None else ""
        )
        param_decls = emitter.build_param_decls(
            [
                (params["query"], c_type, query_suffix, True),
                (params["key"], c_type, key_suffix, True),
                (params["value"], c_type, value_suffix, True),
                (
                    (params["past_state"], c_type, state_suffix, True)
                    if params["past_state"]
                    else (None, "", "", True)
                ),
                (
                    (params["decay"], c_type, decay_suffix, True)
                    if params["decay"]
                    else (None, "", "", True)
                ),
                (
                    (params["beta"], c_type, beta_suffix, True)
                    if params["beta"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (params["present_state"], c_type, state_suffix, False),
            ]
        )
        rendered = (
            state.templates["linear_attention"]
            .render(
                model_name=model.name,
                op_name=op_name,
                query=params["query"],
                key=params["key"],
                value=params["value"],
                past_state=params["past_state"],
                decay=params["decay"],
                beta=params["beta"],
                output=params["output"],
                present_state=params["present_state"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                scale_literal=emitter.format_floating(self.scale, self.dtype),
                dtype=self.dtype,
                batch=self.batch,
                seq_len=self.seq_len,
                q_heads=self.q_heads,
                kv_heads=self.kv_heads,
                qk_head_size=self.qk_head_size,
                v_head_size=self.v_head_size,
                q_hidden_size=self.q_hidden_size,
                n_k_heads=self.n_k_heads,
                k_hidden_size=self.k_hidden_size,
                v_hidden_size=self.v_hidden_size,
                kv_per_k_head=self.kv_per_k_head,
                head_group_size=self.head_group_size,
                output_hidden_size=self.output_hidden_size,
                update_rule=self.update_rule,
                decay_last_dim=self.decay_last_dim,
                beta_last_dim=self.beta_last_dim,
                has_past=int(self.past_state is not None),
                has_decay=int(self.decay is not None),
                has_beta=int(self.beta is not None),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.seq_len, self.output_hidden_size)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (self.output, self.computed_output_shape(emitter), self.dtype),
            (
                self.present_state,
                (self.batch, self.kv_heads, self.qk_head_size, self.v_head_size),
                self.dtype,
            ),
        )


@dataclass(frozen=True)
class QAttentionOp(RenderableOpBase):
    """com.microsoft::QAttention contrib operator.

    Quantized self-attention that dequantizes integer input and weight,
    projects via a combined QKV weight matrix, splits into Q/K/V heads,
    optionally concatenates past key/value state, computes scaled
    dot-product attention with optional masking, and writes output plus
    optional present state.
    """

    __io_inputs__ = (
        "input",
        "weight",
        "bias",
        "input_scale",
        "weight_scale",
        "mask_index",
        "input_zero_point",
        "weight_zero_point",
        "past",
    )
    __io_outputs__ = ("output", "present")
    input: str
    weight: str
    bias: str
    input_scale: str
    weight_scale: str
    mask_index: str | None
    input_zero_point: str
    weight_zero_point: str
    past: str | None
    output: str
    present: str | None
    batch: int
    seq_len: int
    num_heads: int
    qk_head_size: int
    v_head_size: int
    q_hidden_size: int
    k_hidden_size: int
    v_hidden_size: int
    input_hidden_size: int
    past_seq: int
    total_seq: int
    scale: float
    unidirectional: bool
    mask_filter_value: float
    mask_type: int  # 0=NONE, 1=1D_END, 2=1D_END_START, 3=2D, 4=3D
    mask_shape: tuple[int, ...] | None
    input_dtype: ScalarType
    weight_dtype: ScalarType
    dtype: ScalarType
    weight_scale_per_column: bool

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        min_literal = output_dtype.min_literal
        params = emitter.shared_param_map(
            [
                ("input", self.input),
                ("weight", self.weight),
                ("bias", self.bias),
                ("input_scale", self.input_scale),
                ("weight_scale", self.weight_scale),
                ("mask_index", self.mask_index),
                ("input_zero_point", self.input_zero_point),
                ("weight_zero_point", self.weight_zero_point),
                ("past", self.past),
                ("output", self.output),
                ("present", self.present),
            ]
        )
        input_shape = (self.batch, self.seq_len, self.input_hidden_size)
        total_qkv = self.q_hidden_size + self.k_hidden_size + self.v_hidden_size
        weight_shape = (self.input_hidden_size, total_qkv)
        bias_shape = (total_qkv,)
        input_scale_shape = (1,)
        input_zp_shape = (1,)
        weight_scale_shape = (total_qkv,) if self.weight_scale_per_column else (1,)
        weight_zp_shape = (total_qkv,) if self.weight_scale_per_column else (1,)
        output_shape = (self.batch, self.seq_len, self.v_hidden_size)
        input_suffix = emitter.param_array_suffix(input_shape)
        weight_suffix = emitter.param_array_suffix(weight_shape)
        bias_suffix = emitter.param_array_suffix(bias_shape)
        input_scale_suffix = emitter.param_array_suffix(input_scale_shape)
        input_zp_suffix = emitter.param_array_suffix(input_zp_shape)
        weight_scale_suffix = emitter.param_array_suffix(weight_scale_shape)
        weight_zp_suffix = emitter.param_array_suffix(weight_zp_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        mask_suffix = (
            emitter.param_array_suffix(self.mask_shape)
            if self.mask_index is not None
            else ""
        )
        past_shape = (
            (2, self.batch, self.num_heads, self.past_seq, self.qk_head_size)
            if self.past is not None
            else None
        )
        past_suffix = (
            emitter.param_array_suffix(past_shape) if past_shape is not None else ""
        )
        present_shape = (
            (2, self.batch, self.num_heads, self.total_seq, self.qk_head_size)
            if self.present is not None
            else None
        )
        present_suffix = (
            emitter.param_array_suffix(present_shape)
            if present_shape is not None
            else ""
        )
        float_c_type = self.dtype.c_type
        input_c_type = self.input_dtype.c_type
        weight_c_type = self.weight_dtype.c_type
        mask_c_type = ScalarType.I32.c_type
        param_decls = emitter.build_param_decls(
            [
                (params["input"], input_c_type, input_suffix, True),
                (params["weight"], weight_c_type, weight_suffix, True),
                (params["bias"], float_c_type, bias_suffix, True),
                (params["input_scale"], float_c_type, input_scale_suffix, True),
                (params["weight_scale"], float_c_type, weight_scale_suffix, True),
                (
                    (params["mask_index"], mask_c_type, mask_suffix, True)
                    if params["mask_index"]
                    else (None, "", "", True)
                ),
                (params["input_zero_point"], input_c_type, input_zp_suffix, True),
                (params["weight_zero_point"], weight_c_type, weight_zp_suffix, True),
                (
                    (params["past"], float_c_type, past_suffix, True)
                    if params["past"]
                    else (None, "", "", True)
                ),
                (params["output"], float_c_type, output_suffix, False),
                (
                    (params["present"], float_c_type, present_suffix, False)
                    if params["present"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["qattention"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input=params["input"],
                weight=params["weight"],
                bias=params["bias"],
                input_scale=params["input_scale"],
                weight_scale=params["weight_scale"],
                mask_index=params["mask_index"],
                input_zero_point=params["input_zero_point"],
                weight_zero_point=params["weight_zero_point"],
                past=params["past"],
                output=params["output"],
                present=params["present"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                min_literal=min_literal,
                mask_filter_literal=emitter.format_floating(
                    self.mask_filter_value, self.dtype
                ),
                scale_literal=emitter.format_floating(self.scale, self.dtype),
                dtype=self.dtype,
                batch=self.batch,
                seq_len=self.seq_len,
                num_heads=self.num_heads,
                qk_head_size=self.qk_head_size,
                v_head_size=self.v_head_size,
                q_hidden_size=self.q_hidden_size,
                k_hidden_size=self.k_hidden_size,
                v_hidden_size=self.v_hidden_size,
                input_hidden_size=self.input_hidden_size,
                past_seq=self.past_seq,
                total_seq=self.total_seq,
                unidirectional=int(self.unidirectional),
                mask_type=self.mask_type,
                mask_shape=self.mask_shape,
                weight_scale_per_column=self.weight_scale_per_column,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.seq_len, self.v_hidden_size)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.computed_output_shape(emitter), self.dtype)
        ]
        if self.present is not None:
            outputs.append(
                (
                    self.present,
                    (
                        2,
                        self.batch,
                        self.num_heads,
                        self.total_seq,
                        self.qk_head_size,
                    ),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class RotaryEmbeddingOp(RenderableOpBase):
    __io_inputs__ = ("input0", "cos_cache", "sin_cache", "position_ids")
    __io_outputs__ = ("output",)
    input0: str
    cos_cache: str
    sin_cache: str
    position_ids: str | None
    output: str
    input_shape: tuple[int, ...]
    cos_shape: tuple[int, ...]
    sin_shape: tuple[int, ...]
    position_ids_shape: tuple[int, ...] | None
    dtype: ScalarType
    position_ids_dtype: ScalarType | None
    rotary_dim: int
    rotary_dim_half: int
    head_size: int
    num_heads: int
    seq_len: int
    batch: int
    input_rank: int
    interleaved: bool
    # True when position_ids has shape (1,) and is broadcast to all positions.
    position_ids_broadcast: bool

    def _seq_len_expr(self, emitter: Emitter) -> str | int:
        # The token axis may be a runtime dim (sequence_length of a prefill).
        if self.seq_len >= 0:
            return self.seq_len
        axis = 1 if self.input_rank == 3 else 2
        dims = CEmitterCompat.shape_dim_exprs(
            self.input_shape, emitter.dim_names_for(self.input0)
        )
        return str(dims[axis])

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("cos_cache", self.cos_cache),
                ("sin_cache", self.sin_cache),
                ("position_ids", self.position_ids),
                ("output", self.output),
            ]
        )
        input_suffix = emitter.param_array_suffix(
            self.input_shape, emitter.dim_names_for(self.input0)
        )
        cos_suffix = emitter.param_array_suffix(self.cos_shape)
        sin_suffix = emitter.param_array_suffix(self.sin_shape)
        position_suffix = (
            emitter.param_array_suffix(
                self.position_ids_shape, emitter.dim_names_for(self.position_ids)
            )
            if self.position_ids_shape is not None
            else ""
        )
        output_suffix = emitter.param_array_suffix(
            self.input_shape, emitter.dim_names_for(self.output)
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["cos_cache"], c_type, cos_suffix, True),
                (params["sin_cache"], c_type, sin_suffix, True),
                (
                    (
                        params["position_ids"],
                        self.position_ids_dtype.c_type,
                        position_suffix,
                        True,
                    )
                    if params["position_ids"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["rotary_embedding"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                cos_cache=params["cos_cache"],
                sin_cache=params["sin_cache"],
                position_ids=params["position_ids"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                input_suffix=input_suffix,
                cos_suffix=cos_suffix,
                sin_suffix=sin_suffix,
                position_suffix=position_suffix,
                output_suffix=output_suffix,
                batch=self.batch,
                seq_len=self._seq_len_expr(emitter),
                num_heads=self.num_heads,
                head_size=self.head_size,
                rotary_dim=self.rotary_dim,
                rotary_dim_half=self.rotary_dim_half,
                input_rank=self.input_rank,
                interleaved=int(self.interleaved),
                has_position_ids=int(self.position_ids is not None),
                position_ids_broadcast=int(self.position_ids_broadcast),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.input_shape


@dataclass(frozen=True)
class ConvOp(ConvLikeOpBase):
    input0: str
    weights: str
    bias: str | None
    output: str
    batch: int
    in_channels: int
    out_channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    group: int
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    @property
    def out_h(self) -> int:
        if self.spatial_rank < 1:
            raise ValueError("Conv output height is undefined for spatial_rank < 1")
        return self.out_spatial[0]

    @property
    def out_w(self) -> int:
        if self.spatial_rank < 2:
            raise ValueError("Conv output width is undefined for spatial_rank < 2")
        return self.out_spatial[1]

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        input_shape = (self.batch, self.in_channels, *self.in_spatial)
        weight_shape = (
            self.out_channels,
            self.in_channels // self.group,
            *self.kernel_shape,
        )
        output_shape = (self.batch, self.out_channels, *self.out_spatial)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_views(emitter, self).get("input0")
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        out_indices = tuple(f"od{dim}" for dim in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{dim}" for dim in range(self.spatial_rank))
        in_indices = tuple(f"id{dim}" for dim in range(self.spatial_rank))
        pad_begin = self.pads[: self.spatial_rank]
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, input_shape
        )
        weight_param = _viewed_input(
            emitter, self, "weights", params["weights"], c_type, weight_shape
        )
        bias_suffix = emitter.param_array_suffix((self.out_channels,))
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                weight_param.decl_spec(),
                (
                    (params["bias"], c_type, bias_suffix, True)
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["conv"]
            .render(
                bounds_checks=window_bounds_checks(
                    emitter,
                    self.input0,
                    self.output,
                    self.in_spatial,
                    self.out_spatial,
                    self.kernel_shape,
                    self.strides,
                    self.dilations,
                    self.pads[: self.spatial_rank],
                    input_views(emitter, self).get("input0"),
                ),
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(("n", "ic_global", *in_indices)),
                weight_ref=weight_param.ref_at(("oc_global", "ic", *kernel_indices)),
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                zero_literal=zero_literal,
                bias_suffix=bias_suffix,
                output_suffix=output_suffix,
                batch=input_shape_expr[0],
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                spatial_rank=self.spatial_rank,
                in_spatial=input_shape_expr[2:],
                out_spatial=output_shape_expr[2:],
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads_begin=pad_begin,
                dilations=self.dilations,
                group=self.group,
                group_in_channels=group_in_channels,
                group_out_channels=group_out_channels,
                out_indices=out_indices,
                kernel_indices=kernel_indices,
                in_indices=in_indices,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class CausalConvWithStateOp(RenderableOpBase):
    """com.microsoft::CausalConvWithState depthwise causal 1D convolution."""

    __io_inputs__ = ("input0", "weights", "bias", "past_state")
    __io_outputs__ = ("output", "present_state")

    input0: str
    weights: str
    bias: str | None
    past_state: str | None
    output: str
    present_state: str
    batch: int
    channels: int
    seq_len: int
    kernel_size: int
    pad: int
    dtype: ScalarType
    activation: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        silu_fn = None
        if self.activation == "silu":
            silu_fn = emitter.scalar_fn(ScalarFunction.SWISH, acc_dtype)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("bias", self.bias),
                ("past_state", self.past_state),
                ("output", self.output),
                ("present_state", self.present_state),
            ]
        )
        views = input_views(emitter, self)
        input0_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        weights_param = emitter.tensor_param(
            self,
            self.weights,
            params["weights"],
            is_output=False,
            view=views.get("weights"),
        )
        input_shape = (self.batch, self.channels, self.seq_len)
        state_shape = (self.batch, self.channels, self.pad)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), views.get("input0")
        )
        output_dim_names = emitter.dim_names_for(self.output)
        present_dim_names = emitter.dim_names_for(self.present_state)
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            input_shape, output_dim_names
        )
        state_shape_expr = CEmitterCompat.shape_dim_exprs(
            state_shape, present_dim_names
        )
        bias_suffix = emitter.param_array_suffix((self.channels,))
        state_suffix = emitter.param_array_suffix(state_shape, present_dim_names)
        output_suffix = emitter.param_array_suffix(input_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                weights_param.decl_spec(),
                (
                    (params["bias"], c_type, bias_suffix, True)
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (
                    (params["past_state"], c_type, state_suffix, True)
                    if params["past_state"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (params["present_state"], c_type, state_suffix, False),
            ]
        )
        rendered = (
            state.templates["causal_conv_with_state"]
            .render(
                dim_args=dim_args,
                op_name=op_name,
                params=param_decls,
                input0=params["input0"],
                input_at=input0_param.ref_at,
                weights=params["weights"],
                weight_at=weights_param.ref_at,
                bias=params["bias"],
                past_state=params["past_state"],
                output=params["output"],
                present_state=params["present_state"],
                c_type=c_type,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                zero_literal=zero_literal,
                batch=input_shape_expr[0],
                channels=self.channels,
                seq_len=input_shape_expr[2],
                kernel_size=self.kernel_size,
                pad=self.pad,
                output_seq_len=output_shape_expr[2],
                state_len=state_shape_expr[2],
                apply_silu=int(self.activation == "silu"),
                silu_fn=silu_fn,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.channels, self.seq_len)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (self.output, self.computed_output_shape(emitter), self.dtype),
            (
                self.present_state,
                (self.batch, self.channels, self.pad),
                self.dtype,
            ),
        )


@dataclass(frozen=True)
class FusedConvOp(ConvLikeOpBase):
    """com.microsoft::FusedConv — Conv with optional Z residual and fused activation."""

    __io_inputs__ = ("input0", "weights", "bias", "z_input")

    input0: str
    weights: str
    bias: str | None
    z_input: str | None
    output: str
    batch: int
    in_channels: int
    out_channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    group: int
    dtype: ScalarType
    activation: str
    activation_params: tuple[float, ...]

    @property
    def out_h(self) -> int:
        if self.spatial_rank < 1:
            raise ValueError(
                "FusedConv output height is undefined for spatial_rank < 1"
            )
        return self.out_spatial[0]

    @property
    def out_w(self) -> int:
        if self.spatial_rank < 2:
            raise ValueError("FusedConv output width is undefined for spatial_rank < 2")
        return self.out_spatial[1]

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params_map = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("bias", self.bias),
                ("z_input", self.z_input),
                ("output", self.output),
            ]
        )
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        one_literal = emitter.format_literal(acc_dtype, 1)
        input_shape = (self.batch, self.in_channels, *self.in_spatial)
        weight_shape = (
            self.out_channels,
            self.in_channels // self.group,
            *self.kernel_shape,
        )
        output_shape = (self.batch, self.out_channels, *self.out_spatial)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_views(emitter, self).get("input0")
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        out_indices = tuple(f"od{dim}" for dim in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{dim}" for dim in range(self.spatial_rank))
        in_indices = tuple(f"id{dim}" for dim in range(self.spatial_rank))
        pad_begin = self.pads[: self.spatial_rank]
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        input_param = _viewed_input(
            emitter, self, "input0", params_map["input0"], c_type, input_shape
        )
        weight_param = _viewed_input(
            emitter, self, "weights", params_map["weights"], c_type, weight_shape
        )
        bias_suffix = emitter.param_array_suffix((self.out_channels,))
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_entries = [
            input_param.decl_spec(),
            weight_param.decl_spec(),
            (
                (params_map["bias"], c_type, bias_suffix, True)
                if params_map["bias"]
                else (None, "", "", True)
            ),
            (
                (params_map["z_input"], c_type, output_suffix, True)
                if params_map["z_input"]
                else (None, "", "", True)
            ),
            (params_map["output"], c_type, output_suffix, False),
        ]
        param_decls = emitter.build_param_decls(param_entries)
        alpha_literal = emitter.format_literal(
            acc_dtype, self.activation_params[0] if self.activation_params else 0.0
        )
        beta_literal = emitter.format_literal(
            acc_dtype,
            self.activation_params[1] if len(self.activation_params) > 1 else 0.0,
        )
        rendered = (
            state.templates["fused_conv"]
            .render(
                bounds_checks=window_bounds_checks(
                    emitter,
                    self.input0,
                    self.output,
                    self.in_spatial,
                    self.out_spatial,
                    self.kernel_shape,
                    self.strides,
                    self.dilations,
                    self.pads[: self.spatial_rank],
                    input_views(emitter, self).get("input0"),
                ),
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(("n", "ic_global", *in_indices)),
                weight_ref=weight_param.ref_at(("oc_global", "ic", *kernel_indices)),
                bias=params_map["bias"],
                z_input=params_map["z_input"],
                output=params_map["output"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                zero_literal=zero_literal,
                one_literal=one_literal,
                alpha_literal=alpha_literal,
                beta_literal=beta_literal,
                bias_suffix=bias_suffix,
                output_suffix=output_suffix,
                batch=input_shape_expr[0],
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                spatial_rank=self.spatial_rank,
                in_spatial=input_shape_expr[2:],
                out_spatial=output_shape_expr[2:],
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads_begin=pad_begin,
                dilations=self.dilations,
                group=self.group,
                group_in_channels=group_in_channels,
                group_out_channels=group_out_channels,
                out_indices=out_indices,
                kernel_indices=kernel_indices,
                in_indices=in_indices,
                activation=self.activation,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ConvIntegerOp(ConvLikeOpBase):
    __io_inputs__ = ("input0", "weights", "x_zero_point", "w_zero_point")
    input0: str
    weights: str
    x_zero_point: str | None
    w_zero_point: str | None
    output: str
    batch: int
    in_channels: int
    out_channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    group: int
    input_dtype: ScalarType
    weight_dtype: ScalarType
    dtype: ScalarType
    x_zero_point_shape: tuple[int, ...] | None
    w_zero_point_shape: tuple[int, ...] | None
    w_zero_point_per_channel: bool

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("x_zero_point", self.x_zero_point),
                ("w_zero_point", self.w_zero_point),
                ("output", self.output),
            ]
        )
        acc_dtype = self.dtype
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        input_shape = (self.batch, self.in_channels, *self.in_spatial)
        weight_shape = (
            self.out_channels,
            self.in_channels // self.group,
            *self.kernel_shape,
        )
        output_shape = (self.batch, self.out_channels, *self.out_spatial)
        out_indices = tuple(f"od{dim}" for dim in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{dim}" for dim in range(self.spatial_rank))
        in_indices = tuple(f"id{dim}" for dim in range(self.spatial_rank))
        pad_begin = self.pads[: self.spatial_rank]
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        input_param = _viewed_input(
            emitter,
            self,
            "input0",
            params["input0"],
            self.input_dtype.c_type,
            input_shape,
        )
        weight_param = _viewed_input(
            emitter,
            self,
            "weights",
            params["weights"],
            self.weight_dtype.c_type,
            weight_shape,
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        x_zero_suffix = (
            emitter.param_array_suffix(self.x_zero_point_shape)
            if self.x_zero_point_shape is not None
            else ""
        )
        w_zero_suffix = (
            emitter.param_array_suffix(self.w_zero_point_shape)
            if self.w_zero_point_shape is not None
            else ""
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                weight_param.decl_spec(),
                (
                    (
                        params["x_zero_point"],
                        self.input_dtype.c_type,
                        x_zero_suffix,
                        True,
                    )
                    if params["x_zero_point"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["w_zero_point"],
                        self.weight_dtype.c_type,
                        w_zero_suffix,
                        True,
                    )
                    if params["w_zero_point"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        x_zero_expr = f"{params['x_zero_point']}[0]" if params["x_zero_point"] else "0"
        if params["w_zero_point"]:
            if self.w_zero_point_per_channel:
                w_zero_expr = f"{params['w_zero_point']}[oc_global]"
            else:
                w_zero_expr = f"{params['w_zero_point']}[0]"
        else:
            w_zero_expr = "0"
        rendered = (
            state.templates["conv_integer"]
            .render(
                bounds_checks=window_bounds_checks(
                    emitter,
                    self.input0,
                    self.output,
                    self.in_spatial,
                    self.out_spatial,
                    self.kernel_shape,
                    self.strides,
                    self.dilations,
                    self.pads[: self.spatial_rank],
                    input_views(emitter, self).get("input0"),
                ),
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(("n", "ic_global", *in_indices)),
                weight_ref=weight_param.ref_at(("oc_global", "ic", *kernel_indices)),
                x_zero_point=params["x_zero_point"],
                w_zero_point=params["w_zero_point"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                x_zero_suffix=x_zero_suffix,
                w_zero_suffix=w_zero_suffix,
                output_suffix=output_suffix,
                batch=self.batch,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                spatial_rank=self.spatial_rank,
                in_spatial=self.in_spatial,
                out_spatial=self.out_spatial,
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads_begin=pad_begin,
                dilations=self.dilations,
                group=self.group,
                group_in_channels=group_in_channels,
                group_out_channels=group_out_channels,
                out_indices=out_indices,
                kernel_indices=kernel_indices,
                in_indices=in_indices,
                x_zero_expr=x_zero_expr,
                w_zero_expr=w_zero_expr,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class QLinearConvOp(ConvLikeOpBase):
    __io_inputs__ = (
        "input0",
        "input_scale",
        "input_zero_point",
        "weights",
        "weight_scale",
        "weight_zero_point",
        "output_scale",
        "output_zero_point",
        "bias",
    )
    input0: str
    input_scale: str
    input_zero_point: str
    weights: str
    weight_scale: str
    weight_zero_point: str
    output_scale: str
    output_zero_point: str
    bias: str | None
    output: str
    batch: int
    in_channels: int
    out_channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    group: int
    input_dtype: ScalarType
    weight_dtype: ScalarType
    dtype: ScalarType
    input_scale_dtype: ScalarType
    weight_scale_dtype: ScalarType
    output_scale_dtype: ScalarType
    input_scale_shape: tuple[int, ...]
    weight_scale_shape: tuple[int, ...]
    output_scale_shape: tuple[int, ...]
    input_zero_shape: tuple[int, ...]
    weight_zero_shape: tuple[int, ...]
    output_zero_shape: tuple[int, ...]
    weight_scale_per_channel: bool
    weight_zero_per_channel: bool
    # w_zero_point is a constant all-zero initializer: the weight term drops its subtraction.
    weight_zero_is_zero: bool = False
    # bias - x_zero_point * sum(w - w_zero_point) per output channel, folded at codegen time when no
    # padding tap can be skipped (or x_zero_point is 0); None keeps the runtime subtraction.
    folded_bias: tuple[int, ...] | None = None
    # float32 x_scale * w_scale[oc] / y_scale per output channel, folded at codegen time when all
    # three scales are initializers; None keeps the runtime computation.
    requant_scale_table: tuple[float, ...] | None = None

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input_scale", self.input_scale),
                ("input_zero_point", self.input_zero_point),
                ("weights", self.weights),
                ("weight_scale", self.weight_scale),
                ("weight_zero_point", self.weight_zero_point),
                ("output_scale", self.output_scale),
                ("output_zero_point", self.output_zero_point),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )
        input_shape = (self.batch, self.in_channels, *self.in_spatial)
        weight_shape = (
            self.out_channels,
            self.in_channels // self.group,
            *self.kernel_shape,
        )
        output_shape = (self.batch, self.out_channels, *self.out_spatial)
        out_indices = tuple(f"od{dim}" for dim in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{dim}" for dim in range(self.spatial_rank))
        in_indices = tuple(f"id{dim}" for dim in range(self.spatial_rank))
        pad_begin = self.pads[: self.spatial_rank]
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        input_param = _viewed_input(
            emitter,
            self,
            "input0",
            params["input0"],
            self.input_dtype.c_type,
            input_shape,
        )
        weight_param = _viewed_input(
            emitter,
            self,
            "weights",
            params["weights"],
            self.weight_dtype.c_type,
            weight_shape,
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        input_scale_suffix = emitter.param_array_suffix(self.input_scale_shape)
        weight_scale_suffix = emitter.param_array_suffix(self.weight_scale_shape)
        output_scale_suffix = emitter.param_array_suffix(self.output_scale_shape)
        input_zero_suffix = emitter.param_array_suffix(self.input_zero_shape)
        weight_zero_suffix = emitter.param_array_suffix(self.weight_zero_shape)
        output_zero_suffix = emitter.param_array_suffix(self.output_zero_shape)
        bias_suffix = emitter.param_array_suffix((self.out_channels,))
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    params["input_scale"],
                    self.input_scale_dtype.c_type,
                    input_scale_suffix,
                    True,
                ),
                (
                    params["input_zero_point"],
                    self.input_dtype.c_type,
                    input_zero_suffix,
                    True,
                ),
                weight_param.decl_spec(),
                (
                    params["weight_scale"],
                    self.weight_scale_dtype.c_type,
                    weight_scale_suffix,
                    True,
                ),
                (
                    params["weight_zero_point"],
                    self.weight_dtype.c_type,
                    weight_zero_suffix,
                    True,
                ),
                (
                    params["output_scale"],
                    self.output_scale_dtype.c_type,
                    output_scale_suffix,
                    True,
                ),
                (
                    params["output_zero_point"],
                    self.dtype.c_type,
                    output_zero_suffix,
                    True,
                ),
                (
                    (params["bias"], ScalarType.I32.c_type, bias_suffix, True)
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )

        compute_dtype = (
            ScalarType.F64
            if ScalarType.F64
            in {
                self.input_scale_dtype,
                self.weight_scale_dtype,
                self.output_scale_dtype,
            }
            else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        weight_scale_expr = (
            f"{params['weight_scale']}[oc_global]"
            if self.weight_scale_per_channel
            else f"{params['weight_scale']}[0]"
        )
        weight_zero_expr = (
            f"{params['weight_zero_point']}[oc_global]"
            if self.weight_zero_per_channel
            else f"{params['weight_zero_point']}[0]"
        )
        tables = []
        folded_bias = None
        if self.folded_bias is not None:
            folded_bias = f"{op_name}_bias_folded"
            values = ", ".join(map(str, self.folded_bias))
            tables.append(
                f"static const int32_t {folded_bias}[{len(self.folded_bias)}] = {{{values}}};"
            )
        requant_scale_table = None
        if self.requant_scale_table is not None and compute_dtype == ScalarType.F32:
            requant_scale_table = f"{op_name}_requant_scale"
            values = ", ".join(f"{value.hex()}f" for value in self.requant_scale_table)
            tables.append(
                f"static const float {requant_scale_table}[{self.out_channels}] = {{{values}}};"
            )
        rendered = (
            state.templates["qlinear_conv"]
            .render(
                bounds_checks=window_bounds_checks(
                    emitter,
                    self.input0,
                    self.output,
                    self.in_spatial,
                    self.out_spatial,
                    self.kernel_shape,
                    self.strides,
                    self.dilations,
                    self.pads[: self.spatial_rank],
                    input_views(emitter, self).get("input0"),
                ),
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(("n", "ic_global", *in_indices)),
                input_scale=params["input_scale"],
                input_zero_point=params["input_zero_point"],
                weight_ref=weight_param.ref_at(("oc_global", "ic", *kernel_indices)),
                weight_scale=params["weight_scale"],
                weight_zero_point=params["weight_zero_point"],
                output_scale=params["output_scale"],
                output_zero_point=params["output_zero_point"],
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                output_c_type=self.dtype.c_type,
                compute_type=compute_type,
                input_scale_suffix=input_scale_suffix,
                weight_scale_suffix=weight_scale_suffix,
                output_scale_suffix=output_scale_suffix,
                input_zero_suffix=input_zero_suffix,
                weight_zero_suffix=weight_zero_suffix,
                output_zero_suffix=output_zero_suffix,
                bias_suffix=bias_suffix,
                output_suffix=output_suffix,
                batch=self.batch,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                spatial_rank=self.spatial_rank,
                in_spatial=self.in_spatial,
                out_spatial=self.out_spatial,
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads_begin=pad_begin,
                dilations=self.dilations,
                group=self.group,
                group_in_channels=group_in_channels,
                group_out_channels=group_out_channels,
                out_indices=out_indices,
                kernel_indices=kernel_indices,
                in_indices=in_indices,
                input_scale_expr=f"{params['input_scale']}[0]",
                weight_scale_expr=weight_scale_expr,
                output_scale_expr=f"{params['output_scale']}[0]",
                input_zero_expr=f"{params['input_zero_point']}[0]",
                weight_zero_expr=weight_zero_expr,
                output_zero_expr=f"{params['output_zero_point']}[0]",
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
                round_dtype=compute_dtype,
                compute_dtype=compute_dtype,
                weight_zero_is_zero=self.weight_zero_is_zero,
                folded_bias=folded_bias,
                requant_scale_table=requant_scale_table,
            )
            .rstrip()
        )
        return emitter.with_node_comment(
            model, ctx.op_index, "\n".join([*tables, rendered])
        )


@dataclass(frozen=True)
class ConvTransposeOp(ConvLikeOpBase):
    input0: str
    weights: str
    bias: str | None
    output: str
    batch: int
    in_channels: int
    out_channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    output_padding: tuple[int, ...]
    group: int
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )
        input_shape = (self.batch, self.in_channels, *self.in_spatial)
        weight_shape = (
            self.in_channels,
            self.out_channels // self.group,
            *self.kernel_shape,
        )
        output_shape = (self.batch, self.out_channels, *self.out_spatial)
        in_indices = tuple(f"id{dim}" for dim in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{dim}" for dim in range(self.spatial_rank))
        out_indices = tuple(f"od{dim}" for dim in range(self.spatial_rank))
        pad_begin = self.pads[: self.spatial_rank]
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, input_shape
        )
        weight_param = _viewed_input(
            emitter, self, "weights", params["weights"], c_type, weight_shape
        )
        bias_suffix = emitter.param_array_suffix((self.out_channels,))
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                weight_param.decl_spec(),
                (
                    (
                        params["bias"],
                        c_type,
                        bias_suffix,
                        True,
                    )
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["conv_transpose"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(
                    (
                        "n",
                        "ic_global",
                        *(
                            index if stride == 1 else f"({index} / {stride})"
                            for index, stride in zip(in_indices, self.strides)
                        ),
                    )
                ),
                weight_ref=weight_param.ref_at(("ic_global", "oc", *kernel_indices)),
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                bias_suffix=bias_suffix,
                output_suffix=output_suffix,
                batch=self.batch,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                spatial_rank=self.spatial_rank,
                in_spatial=self.in_spatial,
                out_spatial=self.out_spatial,
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads_begin=pad_begin,
                dilations=self.dilations,
                group=self.group,
                group_in_channels=group_in_channels,
                group_out_channels=group_out_channels,
                in_indices=in_indices,
                kernel_indices=kernel_indices,
                out_indices=out_indices,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class Col2ImOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    batch: int
    channels: int
    spatial_rank: int
    image_shape: tuple[int, ...]
    block_shape: tuple[int, ...]
    col_dims: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        kernel_total = 1
        for b in self.block_shape:
            kernel_total *= b
        col_total = 1
        for c in self.col_dims:
            col_total *= c
        output_shape = (self.batch, self.channels, *self.image_shape)
        out_indices = tuple(f"od{dim}" for dim in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{dim}" for dim in range(self.spatial_rank))
        col_indices = tuple(f"cd{dim}" for dim in range(self.spatial_rank))
        im_indices = tuple(f"im{dim}" for dim in range(self.spatial_rank))
        pad_begin = self.pads[: self.spatial_rank]
        kernel_multipliers: list[int] = []
        for dim in range(self.spatial_rank - 1):
            mul = 1
            for d in range(dim + 1, self.spatial_rank):
                mul *= self.block_shape[d]
            kernel_multipliers.append(mul)
        col_multipliers: list[int] = []
        for dim in range(self.spatial_rank - 1):
            mul = 1
            for d in range(dim + 1, self.spatial_rank):
                mul *= self.col_dims[d]
            col_multipliers.append(mul)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["col2im"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input0_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                batch=self.batch,
                channels=self.channels,
                spatial_rank=self.spatial_rank,
                image_shape=self.image_shape,
                block_shape=self.block_shape,
                col_dims=self.col_dims,
                strides=self.strides,
                pads_begin=pad_begin,
                dilations=self.dilations,
                kernel_total=kernel_total,
                kernel_multipliers=kernel_multipliers,
                col_multipliers=col_multipliers,
                out_indices=out_indices,
                kernel_indices=kernel_indices,
                col_indices=col_indices,
                im_indices=im_indices,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.channels, *self.image_shape)


@dataclass(frozen=True)
class DeformConvOp(ConvLikeOpBase):
    __io_inputs__ = ("input0", "weights", "offset", "bias", "mask")
    input0: str
    weights: str
    offset: str
    bias: str | None
    mask: str | None
    output: str
    batch: int
    in_channels: int
    out_channels: int
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    kernel_h: int
    kernel_w: int
    stride_h: int
    stride_w: int
    pad_top: int
    pad_left: int
    dilation_h: int
    dilation_w: int
    group: int
    offset_group: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights", "offset", "mask")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("offset", self.offset),
                ("bias", self.bias),
                ("mask", self.mask),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        weights_param = emitter.tensor_param(
            self,
            self.weights,
            params["weights"],
            is_output=False,
            view=views.get("weights"),
        )
        offset_param = emitter.tensor_param(
            self,
            self.offset,
            params["offset"],
            is_output=False,
            view=views.get("offset"),
        )
        mask_param = (
            emitter.tensor_param(
                self, self.mask, params["mask"], is_output=False, view=views.get("mask")
            )
            if self.mask is not None
            else None
        )
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        acc_one_literal = emitter.format_literal(acc_dtype, 1)
        bias_shape = (self.out_channels,)
        output_shape = (self.batch, self.out_channels, self.out_h, self.out_w)
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        ics_per_offset_group = self.in_channels // self.offset_group
        bias_suffix = emitter.param_array_suffix(bias_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                weights_param.decl_spec(),
                offset_param.decl_spec(),
                (
                    (params["bias"], c_type, bias_suffix, True)
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (mask_param.decl_spec() if params["mask"] else (None, "", "", True)),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["deform_conv"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input0_param.ref_at,
                weights=params["weights"],
                weight_at=weights_param.ref_at,
                offset=params["offset"],
                offset_at=offset_param.ref_at,
                bias=params["bias"],
                mask=params["mask"],
                mask_at=mask_param.ref_at if mask_param else None,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                zero_literal=acc_zero_literal,
                one_literal=acc_one_literal,
                acc_scalar_dtype=acc_dtype,
                batch=self.batch,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                in_h=self.in_h,
                in_w=self.in_w,
                out_h=self.out_h,
                out_w=self.out_w,
                kernel_h=self.kernel_h,
                kernel_w=self.kernel_w,
                stride_h=self.stride_h,
                stride_w=self.stride_w,
                pad_top=self.pad_top,
                pad_left=self.pad_left,
                dilation_h=self.dilation_h,
                dilation_w=self.dilation_w,
                group=self.group,
                offset_group=self.offset_group,
                group_in_channels=group_in_channels,
                group_out_channels=group_out_channels,
                ics_per_offset_group=ics_per_offset_group,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.out_channels, self.out_h, self.out_w)


@dataclass(frozen=True)
class AveragePoolOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    batch: int
    channels: int
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    kernel_h: int
    kernel_w: int
    dilation_h: int
    dilation_w: int
    stride_h: int
    stride_w: int
    pad_top: int
    pad_left: int
    pad_bottom: int
    pad_right: int
    count_include_pad: bool
    dtype: ScalarType
    spatial_rank: int = 2
    in_d: int = 1
    out_d: int = 1
    kernel_d: int = 1
    dilation_d: int = 1
    stride_d: int = 1
    pad_front: int = 0
    pad_back: int = 0

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_views(emitter, self).get("input0")
        )
        output_dim_names = emitter.dim_names_for(self.output)
        if self.spatial_rank == 3:
            input_shape = (
                self.batch,
                self.channels,
                self.in_d,
                self.in_h,
                self.in_w,
            )
            output_shape = (
                self.batch,
                self.channels,
                self.out_d,
                self.out_h,
                self.out_w,
            )
        elif self.spatial_rank == 1:
            input_shape = (self.batch, self.channels, self.in_w)
            output_shape = (self.batch, self.channels, self.out_w)
        else:
            input_shape = (self.batch, self.channels, self.in_h, self.in_w)
            output_shape = (self.batch, self.channels, self.out_h, self.out_w)
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        spatial = slice(2, 2 + self.spatial_rank)
        in_spatial = input_shape[spatial]
        out_spatial = output_shape[spatial]
        if self.spatial_rank == 3:
            kernel_shape = (self.kernel_d, self.kernel_h, self.kernel_w)
            strides = (self.stride_d, self.stride_h, self.stride_w)
            dilations = (self.dilation_d, self.dilation_h, self.dilation_w)
            pads_begin = (self.pad_front, self.pad_top, self.pad_left)
            pads_end = (self.pad_back, self.pad_bottom, self.pad_right)
        elif self.spatial_rank == 1:
            kernel_shape = (self.kernel_w,)
            strides = (self.stride_w,)
            dilations = (self.dilation_w,)
            pads_begin = (self.pad_left,)
            pads_end = (self.pad_right,)
        else:
            kernel_shape = (self.kernel_h, self.kernel_w)
            strides = (self.stride_h, self.stride_w)
            dilations = (self.dilation_h, self.dilation_w)
            pads_begin = (self.pad_top, self.pad_left)
            pads_end = (self.pad_bottom, self.pad_right)
        bounds_checks = window_bounds_checks(
            emitter,
            self.input0,
            self.output,
            in_spatial,
            out_spatial,
            kernel_shape,
            strides,
            dilations,
            pads_begin,
            input_views(emitter, self).get("input0"),
        )
        # With count_include_pad, a window position counts if it lies inside the padded input;
        # it can only leave it at the end (ceil_mode) or with a dynamic dimension.
        dynamic = any(index >= 2 for index in input_dim_names) or any(
            index >= 2 for index in output_dim_names
        )
        pad_checks = tuple(
            dynamic or (out - 1) * stride + (kernel - 1) * dilation - pad >= size + end
            for size, out, kernel, stride, dilation, pad, end in zip(
                in_spatial,
                out_spatial,
                kernel_shape,
                strides,
                dilations,
                pads_begin,
                pads_end,
            )
        )
        kernel_size = 1
        for kernel in kernel_shape:
            kernel_size *= kernel
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, input_shape
        )
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["avg_pool"]
            .render(
                op_name=op_name,
                input0=params["input0"],
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                batch=input_shape_expr[0],
                channels=input_shape_expr[1],
                spatial_rank=self.spatial_rank,
                in_spatial=input_shape_expr[spatial],
                out_spatial=output_shape_expr[spatial],
                out_indices=tuple(f"od{dim}" for dim in range(self.spatial_rank)),
                kernel_indices=tuple(f"kd{dim}" for dim in range(self.spatial_rank)),
                in_indices=tuple(f"id{dim}" for dim in range(self.spatial_rank)),
                kernel_shape=kernel_shape,
                kernel_size=kernel_size,
                strides=strides,
                dilations=dilations,
                pads_begin=pads_begin,
                pads_end=pads_end,
                bounds_checks=bounds_checks,
                pad_checks=pad_checks,
                count_include_pad=self.count_include_pad,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        if self.spatial_rank == 3:
            return (self.batch, self.channels, self.out_d, self.out_h, self.out_w)
        if self.spatial_rank == 1:
            return (self.batch, self.channels, self.out_w)
        return (self.batch, self.channels, self.out_h, self.out_w)


@dataclass(frozen=True)
class QLinearAveragePoolOp(RenderableOpBase):
    __io_inputs__ = (
        "input0",
        "input_scale",
        "input_zero_point",
        "output_scale",
        "output_zero_point",
    )
    __io_outputs__ = ("output",)
    input0: str
    input_scale: str
    input_zero_point: str
    output_scale: str
    output_zero_point: str
    output: str
    batch: int
    channels: int
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    kernel_h: int
    kernel_w: int
    dilation_h: int
    dilation_w: int
    stride_h: int
    stride_w: int
    pad_top: int
    pad_left: int
    pad_bottom: int
    pad_right: int
    count_include_pad: bool
    input_dtype: ScalarType
    dtype: ScalarType
    input_scale_dtype: ScalarType
    output_scale_dtype: ScalarType
    input_scale_shape: tuple[int, ...]
    output_scale_shape: tuple[int, ...]
    input_zero_shape: tuple[int, ...]
    output_zero_shape: tuple[int, ...]
    spatial_rank: int = 2
    in_d: int = 1
    out_d: int = 1
    kernel_d: int = 1
    dilation_d: int = 1
    stride_d: int = 1
    pad_front: int = 0
    pad_back: int = 0
    channels_last: bool = False

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input_scale", self.input_scale),
                ("input_zero_point", self.input_zero_point),
                ("output_scale", self.output_scale),
                ("output_zero_point", self.output_zero_point),
                ("output", self.output),
            ]
        )
        if self.channels_last:
            input_shape = (
                (self.batch, self.in_d, self.in_h, self.in_w, self.channels)
                if self.spatial_rank == 3
                else (
                    (self.batch, self.in_w, self.channels)
                    if self.spatial_rank == 1
                    else (self.batch, self.in_h, self.in_w, self.channels)
                )
            )
            output_shape = (
                (self.batch, self.out_d, self.out_h, self.out_w, self.channels)
                if self.spatial_rank == 3
                else (
                    (self.batch, self.out_w, self.channels)
                    if self.spatial_rank == 1
                    else (self.batch, self.out_h, self.out_w, self.channels)
                )
            )
        else:
            input_shape = (
                (self.batch, self.channels, self.in_d, self.in_h, self.in_w)
                if self.spatial_rank == 3
                else (
                    (self.batch, self.channels, self.in_w)
                    if self.spatial_rank == 1
                    else (self.batch, self.channels, self.in_h, self.in_w)
                )
            )
            output_shape = (
                (self.batch, self.channels, self.out_d, self.out_h, self.out_w)
                if self.spatial_rank == 3
                else (
                    (self.batch, self.channels, self.out_w)
                    if self.spatial_rank == 1
                    else (self.batch, self.channels, self.out_h, self.out_w)
                )
            )
        input_param = _viewed_input(
            emitter,
            self,
            "input0",
            params["input0"],
            self.input_dtype.c_type,
            input_shape,
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        input_scale_suffix = emitter.param_array_suffix(self.input_scale_shape)
        output_scale_suffix = emitter.param_array_suffix(self.output_scale_shape)
        input_zero_suffix = emitter.param_array_suffix(self.input_zero_shape)
        output_zero_suffix = emitter.param_array_suffix(self.output_zero_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    params["input_scale"],
                    self.input_scale_dtype.c_type,
                    input_scale_suffix,
                    True,
                ),
                (
                    params["input_zero_point"],
                    self.input_dtype.c_type,
                    input_zero_suffix,
                    True,
                ),
                (
                    params["output_scale"],
                    self.output_scale_dtype.c_type,
                    output_scale_suffix,
                    True,
                ),
                (
                    params["output_zero_point"],
                    self.dtype.c_type,
                    output_zero_suffix,
                    True,
                ),
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )
        compute_dtype = (
            ScalarType.F64
            if ScalarType.F64 in {self.input_scale_dtype, self.output_scale_dtype}
            else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        rendered = (
            state.templates["qlinear_avg_pool"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input_param.ref_at,
                input_scale=params["input_scale"],
                input_zero_point=params["input_zero_point"],
                output_scale=params["output_scale"],
                output_zero_point=params["output_zero_point"],
                output=params["output"],
                params=param_decls,
                compute_type=compute_type,
                compute_dtype=compute_dtype,
                dtype=self.dtype,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
                input_scale_expr=f"{params['input_scale']}[0]",
                input_zero_expr=f"{params['input_zero_point']}[0]",
                output_scale_expr=f"{params['output_scale']}[0]",
                output_zero_expr=f"{params['output_zero_point']}[0]",
                spatial_rank=self.spatial_rank,
                batch=self.batch,
                channels=self.channels,
                in_d=self.in_d,
                in_h=self.in_h,
                in_w=self.in_w,
                out_d=self.out_d,
                out_h=self.out_h,
                out_w=self.out_w,
                kernel_d=self.kernel_d,
                kernel_h=self.kernel_h,
                kernel_w=self.kernel_w,
                dilation_d=self.dilation_d,
                dilation_h=self.dilation_h,
                dilation_w=self.dilation_w,
                stride_d=self.stride_d,
                stride_h=self.stride_h,
                stride_w=self.stride_w,
                pad_front=self.pad_front,
                pad_top=self.pad_top,
                pad_left=self.pad_left,
                count_include_pad=self.count_include_pad,
                channels_last=self.channels_last,
                dim_args=emitter.dim_args_str(),
                output_c_type=self.dtype.c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        if self.channels_last:
            if self.spatial_rank == 3:
                return (self.batch, self.out_d, self.out_h, self.out_w, self.channels)
            if self.spatial_rank == 1:
                return (self.batch, self.out_w, self.channels)
            return (self.batch, self.out_h, self.out_w, self.channels)
        if self.spatial_rank == 3:
            return (self.batch, self.channels, self.out_d, self.out_h, self.out_w)
        if self.spatial_rank == 1:
            return (self.batch, self.channels, self.out_w)
        return (self.batch, self.channels, self.out_h, self.out_w)


@dataclass(frozen=True)
class QLinearGlobalAveragePoolOp(RenderableOpBase):
    __io_inputs__ = (
        "input0",
        "input_scale",
        "input_zero_point",
        "output_scale",
        "output_zero_point",
    )
    __io_outputs__ = ("output",)
    input0: str
    input_scale: str
    input_zero_point: str
    output_scale: str
    output_zero_point: str
    output: str
    batch: int
    channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    channels_last: bool
    input_dtype: ScalarType
    dtype: ScalarType
    input_scale_dtype: ScalarType
    output_scale_dtype: ScalarType
    input_scale_shape: tuple[int, ...]
    output_scale_shape: tuple[int, ...]
    input_zero_shape: tuple[int, ...]
    output_zero_shape: tuple[int, ...]

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input_scale", self.input_scale),
                ("input_zero_point", self.input_zero_point),
                ("output_scale", self.output_scale),
                ("output_zero_point", self.output_zero_point),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        out_spatial = tuple(1 for _ in self.in_spatial)
        if self.channels_last:
            output_shape = (self.batch, *out_spatial, self.channels)
        else:
            output_shape = (self.batch, self.channels, *out_spatial)
        output_suffix = emitter.param_array_suffix(output_shape)
        input_scale_suffix = emitter.param_array_suffix(self.input_scale_shape)
        output_scale_suffix = emitter.param_array_suffix(self.output_scale_shape)
        input_zero_suffix = emitter.param_array_suffix(self.input_zero_shape)
        output_zero_suffix = emitter.param_array_suffix(self.output_zero_shape)
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                (
                    params["input_scale"],
                    self.input_scale_dtype.c_type,
                    input_scale_suffix,
                    True,
                ),
                (
                    params["input_zero_point"],
                    self.input_dtype.c_type,
                    input_zero_suffix,
                    True,
                ),
                (
                    params["output_scale"],
                    self.output_scale_dtype.c_type,
                    output_scale_suffix,
                    True,
                ),
                (
                    params["output_zero_point"],
                    self.dtype.c_type,
                    output_zero_suffix,
                    True,
                ),
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )
        compute_dtype = (
            ScalarType.F64
            if ScalarType.F64 in {self.input_scale_dtype, self.output_scale_dtype}
            else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"
        in_d = self.in_spatial[0] if self.spatial_rank == 3 else 1
        in_h = self.in_spatial[-2] if self.spatial_rank >= 2 else 1
        in_w = self.in_spatial[-1]
        rendered = (
            state.templates["qlinear_global_avg_pool"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input0_param.ref_at,
                input_scale=params["input_scale"],
                input_zero_point=params["input_zero_point"],
                output_scale=params["output_scale"],
                output_zero_point=params["output_zero_point"],
                output=params["output"],
                params=param_decls,
                compute_type=compute_type,
                compute_dtype=compute_dtype,
                dtype=self.dtype,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
                input_scale_expr=f"{params['input_scale']}[0]",
                input_zero_expr=f"{params['input_zero_point']}[0]",
                output_scale_expr=f"{params['output_scale']}[0]",
                output_zero_expr=f"{params['output_zero_point']}[0]",
                spatial_rank=self.spatial_rank,
                channels_last=self.channels_last,
                batch=self.batch,
                channels=self.channels,
                in_d=in_d,
                in_h=in_h,
                in_w=in_w,
                dim_args=emitter.dim_args_str(),
                output_c_type=self.dtype.c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        out_spatial = tuple(1 for _ in self.in_spatial)
        if self.channels_last:
            return (self.batch, *out_spatial, self.channels)
        return (self.batch, self.channels, *out_spatial)


@dataclass(frozen=True)
class LpPoolOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    batch: int
    channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    dilations: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    p: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_shape = (self.batch, self.channels, *self.in_spatial)
        output_shape = (self.batch, self.channels, *self.out_spatial)
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, input_shape
        )
        input_suffix = input_param.suffix
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["lp_pool"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                input_suffix=input_suffix,
                output_suffix=output_suffix,
                batch=self.batch,
                channels=self.channels,
                spatial_rank=self.spatial_rank,
                in_spatial=self.in_spatial,
                out_spatial=self.out_spatial,
                kernel_shape=self.kernel_shape,
                dilations=self.dilations,
                strides=self.strides,
                pads=self.pads,
                p=self.p,
                zero_literal=zero_literal,
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.channels, *self.out_spatial)


def _softmax_helper_calls(
    op: SoftmaxOp | LogSoftmaxOp, emitter: Emitter
) -> tuple[HelperCall, ...]:
    """The running maximum starts at an element of the input, and exp()
    gets x - max(x) (softmax_op.c.j2, logsoftmax_op.c.j2)."""
    dtype = emitter.ctx_dtype(op.output)
    element = InputElement((0,))
    return (
        HelperCall(
            ScalarFunction.MAXIMUM,
            dtype,
            (element, element),
            "input 0 of {op_type} and its running maximum",
        ),
        HelperCall(
            ScalarFunction.EXP,
            dtype,
            (MinusMaximum(),),
            "x - max(x) over the {op_type} axis, for x of input 0",
        ),
    )


def _softmax_reduced_count(
    op: SoftmaxOp | LogSoftmaxOp, emitter: Emitter
) -> int | None:
    """The number of elements the kernel sums over; None for a dynamic axis.
    Like the kernel, it reads the output's shape."""
    shape = emitter.ctx_shape(op.output)
    axis = emitter.derived(op, "axis")
    end = len(shape) if op.use_legacy_axis_semantics else axis + 1
    dynamic = emitter.dim_names_for(op.output)
    count = 1
    for index in range(axis, end):
        if index in dynamic:
            return None
        count *= shape[index]
    return count


@dataclass(frozen=True)
class SoftmaxOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    axis: int | None
    use_legacy_axis_semantics: bool = False

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape_exprs = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        output_dtype = emitter.ctx_dtype(self.output)
        axis = emitter.derived(self, "axis")
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        array_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, array_suffix, False),
            ]
        )
        # The legacy semantics (opset < 13) reduce over all axes from `axis` on, opset 13 over
        # `axis` only
        reduce_end = (
            len(output_shape_exprs) if self.use_legacy_axis_semantics else axis + 1
        )
        nest = AxisLoopNest.over(output_shape_exprs, axis, reduce_end)
        reduce_bytes: int | None = output_dtype.np_dtype.itemsize
        for size in nest.reduce_sizes:
            reduce_bytes = (
                reduce_bytes * size
                if isinstance(size, int) and reduce_bytes is not None
                else None
            )
        rendered = (
            state.templates["softmax"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(nest.subscripts),
                input_first_ref=input_param.ref_at(nest.first_subscripts),
                output=params["output"],
                params=param_decls,
                c_type=output_dtype.c_type,
                dtype=output_dtype,
                nest=nest,
                # exp() of a long or runtime-sized axis is computed again instead of
                # kept on the stack (--large-temp-threshold); an empty axis needs none
                exp_in_local_array=reduce_bytes != 0
                and emitter.fits_on_stack(reduce_bytes),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        if not input_dtype.is_float:
            raise UnsupportedOpError(
                "Softmax supports bfloat16, float16, float, and double inputs only"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_dtype)
            return None
        if output_dtype != input_dtype:
            raise UnsupportedOpError(
                "Softmax expects output dtype to match input dtype"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        axis = self.axis
        if axis is None:
            axis = 1 if self.use_legacy_axis_semantics else -1
        if axis < 0:
            axis += len(input_shape)
        if axis < 0 or axis >= len(input_shape):
            raise ShapeInferenceError(
                f"Softmax axis {self.axis} is out of bounds for shape {input_shape}"
            )
        ctx.set_shape(self.output, input_shape)
        ctx.set_derived(self, "axis", axis)
        outer = 1
        for dim in input_shape[:axis]:
            outer *= dim
        if self.use_legacy_axis_semantics:
            axis_size = 1
            for dim in input_shape[axis:]:
                axis_size *= dim
            inner = 1
        else:
            axis_size = input_shape[axis]
            inner = 1
            for dim in input_shape[axis + 1 :]:
                inner *= dim
        ctx.set_derived(self, "outer", outer)
        ctx.set_derived(self, "axis_size", axis_size)
        ctx.set_derived(self, "inner", inner)

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        return _softmax_helper_calls(self, emitter)


@dataclass(frozen=True)
class QLinearSoftmaxOp(RenderableOpBase):
    __io_inputs__ = (
        "input0",
        "input_scale",
        "input_zero_point",
        "output_scale",
        "output_zero_point",
    )
    __io_outputs__ = ("output",)
    input0: str
    input_scale: str
    input_zero_point: str
    output_scale: str
    output_zero_point: str
    output: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    axis: int
    use_legacy_axis_semantics: bool
    dtype: ScalarType
    input_dtype: ScalarType
    input_scale_dtype: ScalarType
    output_scale_dtype: ScalarType
    input_scale_shape: tuple[int, ...]
    output_scale_shape: tuple[int, ...]
    input_zero_shape: tuple[int, ...]
    output_zero_shape: tuple[int, ...]

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <math.h>"}
        if ctx.dtype(self.output).is_integer:
            includes.add("#include <limits.h>")
        return includes

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_dtype)
            return None
        if output_dtype != input_dtype:
            raise UnsupportedOpError(
                "QLinearSoftmax expects output dtype to match input dtype"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        try:
            output_shape = ctx.shape(self.output)
        except ShapeInferenceError:
            ctx.set_shape(self.output, input_shape)
            return None
        if not output_shape and input_shape:
            ctx.set_shape(self.output, input_shape)
            return None
        if output_shape != input_shape:
            raise ShapeInferenceError(
                f"QLinearSoftmax output shape must be {input_shape}, got {output_shape}"
            )

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input_scale", self.input_scale),
                ("input_zero_point", self.input_zero_point),
                ("output_scale", self.output_scale),
                ("output_zero_point", self.output_zero_point),
                ("output", self.output),
            ]
        )
        view = input_views(emitter, self).get("input0")
        input_param = TensorParam(
            params["input0"],
            self.input_dtype.c_type,
            emitter.param_array_suffix(
                self.input_shape if view is None else emitter.ctx_shape(self.input0)
            ),
            False,
            view=view,
        )
        output_suffix = emitter.param_array_suffix(self.output_shape)
        input_scale_suffix = emitter.param_array_suffix(self.input_scale_shape)
        output_scale_suffix = emitter.param_array_suffix(self.output_scale_shape)
        input_zero_suffix = emitter.param_array_suffix(self.input_zero_shape)
        output_zero_suffix = emitter.param_array_suffix(self.output_zero_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    params["input_scale"],
                    self.input_scale_dtype.c_type,
                    input_scale_suffix,
                    True,
                ),
                (
                    params["input_zero_point"],
                    self.input_dtype.c_type,
                    input_zero_suffix,
                    True,
                ),
                (
                    params["output_scale"],
                    self.output_scale_dtype.c_type,
                    output_scale_suffix,
                    True,
                ),
                (
                    params["output_zero_point"],
                    self.dtype.c_type,
                    output_zero_suffix,
                    True,
                ),
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )
        compute_dtype = ScalarType.F32
        if (
            self.input_scale_dtype == ScalarType.F64
            or self.output_scale_dtype == ScalarType.F64
        ):
            compute_dtype = ScalarType.F64
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"
        # The legacy semantics (opset < 13) reduce over all axes from `axis` on
        nest = AxisLoopNest.over(
            self.output_shape,
            self.axis,
            (
                len(self.output_shape)
                if self.use_legacy_axis_semantics
                else self.axis + 1
            ),
        )
        rendered = (
            state.templates["qlinear_softmax"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                compute_type=compute_type,
                input_c_type=self.input_dtype.c_type,
                output_c_type=self.dtype.c_type,
                input_ref=input_param.ref_at(nest.subscripts),
                input_first_ref=input_param.ref_at(nest.first_subscripts),
                output=params["output"],
                input_scale_expr=f"{params['input_scale']}[0]",
                output_scale_expr=f"{params['output_scale']}[0]",
                input_zero_expr=f"{params['input_zero_point']}[0]",
                output_zero_expr=f"{params['output_zero_point']}[0]",
                nest=nest,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
                compute_dtype=compute_dtype,
                output_wrap=emitter.replicate_ort_bugs,
                output_is_signed=self.dtype.is_signed,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class LogSoftmaxOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    axis: int | None
    use_legacy_axis_semantics: bool = False

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape_exprs = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        output_dtype = emitter.ctx_dtype(self.output)
        axis = emitter.derived(self, "axis")
        # The legacy semantics (opset < 13) reduce over all axes from `axis` on, opset 13 over
        # `axis` only
        reduce_end = (
            len(output_shape_exprs) if self.use_legacy_axis_semantics else axis + 1
        )
        nest = AxisLoopNest.over(output_shape_exprs, axis, reduce_end)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        array_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, array_suffix, False),
            ]
        )
        rendered = (
            state.templates["logsoftmax"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(nest.subscripts),
                input_first_ref=input_param.ref_at(nest.first_subscripts),
                output=params["output"],
                params=param_decls,
                c_type=output_dtype.c_type,
                nest=nest,
                dtype=output_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        if not input_dtype.is_float:
            raise UnsupportedOpError(
                "LogSoftmax supports bfloat16, float16, float, and double inputs only"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_dtype)
            return None
        if output_dtype != input_dtype:
            raise UnsupportedOpError(
                "LogSoftmax expects output dtype to match input dtype"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        axis = self.axis
        if axis is None:
            axis = 1 if self.use_legacy_axis_semantics else -1
        if axis < 0:
            axis += len(input_shape)
        if axis < 0 or axis >= len(input_shape):
            raise ShapeInferenceError(
                f"LogSoftmax axis {self.axis} is out of bounds for shape {input_shape}"
            )
        ctx.set_shape(self.output, input_shape)
        ctx.set_derived(self, "axis", axis)

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        count = _softmax_reduced_count(self, emitter)
        return (
            *_softmax_helper_calls(self, emitter),
            HelperCall(
                ScalarFunction.LOG,
                emitter.ctx_dtype(self.output),
                (SumOfExpMinusMaximum(count),),
                f"the sum of exp(x - max(x)) over the {count} elements of the "
                "{op_type} axis",
            ),
        )


@dataclass(frozen=True)
class HardmaxOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    axis: int | None
    use_legacy_axis_semantics: bool = False

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape_exprs = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        output_dtype = emitter.ctx_dtype(self.output)
        zero_literal = output_dtype.zero_literal
        axis = emitter.derived(self, "axis")
        # The legacy semantics (opset < 13) take the first maximum over all axes from `axis`
        # on, opset 13 over `axis` only
        reduce_end = (
            len(output_shape_exprs) if self.use_legacy_axis_semantics else axis + 1
        )
        nest = AxisLoopNest.over(output_shape_exprs, axis, reduce_end)
        # The row-major position within the reduced axes and their element count
        position = " + ".join(
            " * ".join((var, *(str(size) for size in nest.reduce_sizes[index + 1 :])))
            for index, var in enumerate(nest.reduce_vars)
        )
        reduce_count = " * ".join(str(size) for size in nest.reduce_sizes)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        array_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, array_suffix, False),
            ]
        )
        rendered = (
            state.templates["hardmax"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(nest.subscripts),
                input_first_ref=input_param.ref_at(nest.first_subscripts),
                output=params["output"],
                params=param_decls,
                c_type=output_dtype.c_type,
                nest=nest,
                position=position,
                reduce_count=reduce_count,
                zero_literal=zero_literal,
                one_literal=emitter.format_literal(output_dtype, 1),
                dtype=output_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        if input_dtype not in {
            ScalarType.F16,
            ScalarType.BF16,
            ScalarType.F32,
            ScalarType.F64,
        }:
            raise UnsupportedOpError(
                "Hardmax supports bfloat16, float16, float, and double inputs only"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_dtype)
            return None
        if output_dtype != input_dtype:
            raise UnsupportedOpError(
                "Hardmax expects output dtype to match input dtype"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        axis = self.axis
        if axis is None:
            axis = 1 if self.use_legacy_axis_semantics else -1
        if axis < 0:
            axis += len(input_shape)
        if axis < 0 or axis >= len(input_shape):
            raise ShapeInferenceError(
                f"Hardmax axis {self.axis} is out of bounds for shape {input_shape}"
            )
        ctx.set_shape(self.output, input_shape)
        ctx.set_derived(self, "axis", axis)


def _loss_sample_loops(input_dims: tuple[int | str, ...]) -> dict[str, object]:
    """Template arguments of a loss kernel over an input `[N, C, d1, ..., dk]` with the
    dimension expressions `input_dims`: one loop per sample axis (`i0` for N, `i2`... for the
    spatial axes); the class axis is indexed explicitly."""
    spatial_vars = tuple(f"i{axis}" for axis in range(2, len(input_dims)))
    spatial_index = "".join(f"[{var}]" for var in spatial_vars)
    sample_sizes = (input_dims[0], *input_dims[2:])
    return {
        "sample_vars": ("i0", *spatial_vars),
        "sample_sizes": sample_sizes,
        "sample_count": " * ".join(str(size) for size in sample_sizes),
        "sample_index": f"[i0]{spatial_index}",
        "spatial_index": spatial_index,
        "classes": input_dims[1],
    }


@dataclass(frozen=True)
class _LossInputs:
    """The parameters of the inputs of a loss kernel: the scores `[N, C, d1, ...]`,
    the target classes `[N, d1, ...]` and the optional class weights `[C]`."""

    input0: TensorParam
    target: TensorParam
    weight: TensorParam | None
    # Dimension expressions of the scores as the kernel sees them.
    input_dims: tuple[int | str, ...]

    @classmethod
    def of(
        cls,
        emitter: Emitter,
        op: "NegativeLogLikelihoodLossOp | SoftmaxCrossEntropyLossOp",
        params: dict[str, str | None],
        c_type: str,
    ) -> "_LossInputs":
        views = input_views(emitter, op)
        input_param = _viewed_input(
            emitter, op, "input0", params["input0"], c_type, op.input_shape
        )
        input_dims = CEmitterCompat.shape_dim_exprs(
            op.input_shape,
            seen_dim_names(emitter.dim_names_for(op.input0), input_param.view),
        )
        target_param = _viewed_input(
            emitter,
            op,
            "target",
            params["target"],
            op.target_dtype.c_type,
            op.target_shape,
        )
        weight_param = None
        if params["weight"] and op.weight is not None:
            weight_view = views.get("weight")
            weight_suffix = (
                f"[{input_dims[1]}]"
                if weight_view is None
                else emitter.param_array_suffix(
                    emitter.ctx_shape(op.weight), emitter.dim_names_for(op.weight)
                )
            )
            weight_param = TensorParam(
                params["weight"], c_type, weight_suffix, False, view=weight_view
            )
        return cls(input_param, target_param, weight_param, input_dims)

    def decl_specs(self) -> list[tuple[str | None, str, str, bool]]:
        return [
            self.input0.decl_spec(),
            self.target.decl_spec(),
            (
                self.weight.decl_spec()
                if self.weight is not None
                else (None, "", "", True)
            ),
        ]

    def template_args(self) -> dict[str, object]:
        loops = _loss_sample_loops(self.input_dims)
        sample_vars = loops["sample_vars"]
        spatial_vars = sample_vars[1:]
        return {
            **loops,
            "input_at_class": lambda cls: self.input0.ref_at(
                ("i0", cls, *spatial_vars)
            ),
            "target_ref": self.target.ref_at(sample_vars),
            "weight_ref": (
                self.weight.ref_at(("class_index",))
                if self.weight is not None
                else None
            ),
        }


@dataclass(frozen=True)
class NegativeLogLikelihoodLossOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0", "target", "weight")
    __io_outputs__ = ("output",)
    input0: str
    target: str
    weight: str | None
    output: str
    input_shape: tuple[int, ...]
    target_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    n: int
    c: int
    d: int
    reduction: str
    ignore_index: int
    input_dtype: ScalarType
    weight_dtype: ScalarType | None
    weight_shape: tuple[int, ...] | None
    dtype: ScalarType
    target_dtype: ScalarType

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        return {self.target_dtype}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "target", "weight")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The kernel reads the scores and weights of the target class unchecked.
        return {self.target: self.c} if self.c > 0 else {}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        acc_one_literal = emitter.format_literal(acc_dtype, 1)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("target", self.target),
                ("weight", self.weight),
                ("output", self.output),
            ]
        )
        inputs = _LossInputs.of(emitter, self, params, c_type)
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        param_decls = emitter.build_param_decls(
            [*inputs.decl_specs(), output_param.decl_spec()]
        )
        input_args = inputs.template_args()
        rendered = (
            state.templates["nllloss"]
            .render(
                model_name=model.name,
                op_name=op_name,
                output_sample_ref=output_param.ref(input_args["sample_index"]),
                output_total_ref=output_param.ref_at(("0",) * len(self.output_shape)),
                dim_args=emitter.dim_args_str(),
                params=param_decls,
                c_type=c_type,
                target_c_type=self.target_dtype.c_type,
                **input_args,
                reduction=self.reduction,
                ignore_index=self.ignore_index,
                zero_literal=zero_literal,
                one_literal=emitter.format_literal(self.dtype, 1),
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                acc_one_literal=acc_one_literal,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class SoftmaxCrossEntropyLossOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0", "target", "weight")
    __io_outputs__ = ("output", "log_prob")
    input0: str
    target: str
    weight: str | None
    output: str
    log_prob: str | None
    input_shape: tuple[int, ...]
    target_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    log_prob_shape: tuple[int, ...] | None
    n: int
    c: int
    d: int
    reduction: str
    ignore_index: int | None
    input_dtype: ScalarType
    weight_dtype: ScalarType | None
    weight_shape: tuple[int, ...] | None
    dtype: ScalarType
    target_dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <math.h>"}
        if self.ignore_index is not None:
            includes.add("#include <stdbool.h>")
        return includes

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        return {self.target_dtype}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "target", "weight")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The kernel reads the weight of the target class unchecked, and its
        # score unless it computes every log probability.
        if self.c <= 0 or (self.weight is None and self.log_prob is not None):
            return {}
        return {self.target: self.c}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        acc_one_literal = emitter.format_literal(acc_dtype, 1)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("target", self.target),
                ("weight", self.weight),
                ("output", self.output),
                ("log_prob", self.log_prob),
            ]
        )
        use_ignore_index = int(self.ignore_index is not None)
        ignore_index = self.ignore_index if self.ignore_index is not None else -1
        inputs = _LossInputs.of(emitter, self, params, c_type)
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        log_prob_suffix = (
            emitter.param_array_suffix(
                self.log_prob_shape, emitter.dim_names_for(self.log_prob)
            )
            if self.log_prob_shape is not None
            else ""
        )
        param_decls = emitter.build_param_decls(
            [
                *inputs.decl_specs(),
                output_param.decl_spec(),
                (
                    (
                        params["log_prob"],
                        c_type,
                        log_prob_suffix,
                        False,
                    )
                    if params["log_prob"]
                    else (None, "", "", False)
                ),
            ]
        )
        input_args = inputs.template_args()
        rendered = (
            state.templates["softmax_cross_entropy_loss"]
            .render(
                model_name=model.name,
                op_name=op_name,
                output_sample_ref=output_param.ref(input_args["sample_index"]),
                output_total_ref=output_param.ref_at(("0",) * len(self.output_shape)),
                dim_args=emitter.dim_args_str(),
                log_prob=params["log_prob"],
                params=param_decls,
                c_type=c_type,
                target_c_type=self.target_dtype.c_type,
                **input_args,
                reduction=self.reduction,
                use_ignore_index=use_ignore_index,
                ignore_index=ignore_index,
                zero_literal=zero_literal,
                one_literal=emitter.format_literal(self.dtype, 1),
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                acc_one_literal=acc_one_literal,
                acc_dtype=acc_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.output_shape, self.dtype)
        ]
        if self.log_prob is not None and self.log_prob_shape is not None:
            outputs.append((self.log_prob, self.log_prob_shape, self.dtype))
        return tuple(outputs)


@dataclass(frozen=True)
class BatchNormOp(RenderableOpBase):
    __io_inputs__ = ("input0", "scale", "bias", "mean", "variance")
    __io_outputs__ = ("output", "running_mean", "running_variance")
    input0: str
    scale: str
    bias: str
    mean: str
    variance: str
    output: str
    running_mean: str | None
    running_variance: str | None
    shape: tuple[int, ...]
    channels: int
    epsilon: float
    momentum: float
    training_mode: bool
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("bias", self.bias),
                ("mean", self.mean),
                ("variance", self.variance),
                ("output", self.output),
                ("running_mean", self.running_mean),
                ("running_variance", self.running_variance),
            ]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, shape
        )
        output_suffix = emitter.param_array_suffix(shape)
        scale_suffix = emitter.param_array_suffix((self.channels,))
        bias_suffix = emitter.param_array_suffix((self.channels,))
        mean_suffix = emitter.param_array_suffix((self.channels,))
        variance_suffix = emitter.param_array_suffix((self.channels,))
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["scale"], c_type, scale_suffix, True),
                (params["bias"], c_type, bias_suffix, True),
                (params["mean"], c_type, mean_suffix, True),
                (params["variance"], c_type, variance_suffix, True),
                (params["output"], c_type, output_suffix, False),
                (params.get("running_mean"), c_type, mean_suffix, False),
                (params.get("running_variance"), c_type, variance_suffix, False),
            ]
        )
        reduce_count_expr = " * ".join(
            str(dim) for idx, dim in enumerate(shape) if idx != 1
        )
        rendered = (
            state.templates["batch_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                scale=params["scale"],
                bias=params["bias"],
                mean=params["mean"],
                variance=params["variance"],
                output=params["output"],
                running_mean=params.get("running_mean"),
                running_variance=params.get("running_variance"),
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                scale_suffix=scale_suffix,
                bias_suffix=bias_suffix,
                mean_suffix=mean_suffix,
                variance_suffix=variance_suffix,
                shape=shape,
                loop_vars=loop_vars,
                channels=self.channels,
                reduce_count_expr=reduce_count_expr or "1",
                training_mode=self.training_mode,
                momentum_literal=emitter.format_floating(self.momentum, self.dtype),
                one_minus_momentum_literal=emitter.format_floating(
                    1.0 - self.momentum, self.dtype
                ),
                epsilon_literal=emitter.format_floating(self.epsilon, self.dtype),
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape


@dataclass(frozen=True)
class LpNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    shape: tuple[int, ...]
    axis: int
    p: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape_exprs = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        array_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, array_suffix, False),
            ]
        )
        nest = AxisLoopNest.over(output_shape_exprs, self.axis, self.axis + 1)
        rendered = (
            state.templates["lp_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(nest.subscripts),
                input_first_ref=input_param.ref_at(nest.first_subscripts),
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                nest=nest,
                p=self.p,
                zero_literal=zero_literal,
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, emitter.ctx_shape(self.input0)),)


@dataclass(frozen=True)
class InstanceNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0", "scale", "bias")
    __io_outputs__ = ("output",)
    input0: str
    scale: str
    bias: str
    output: str
    shape: tuple[int, ...]
    channels: int
    spatial_size: int
    epsilon: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, shape
        )
        output_suffix = emitter.param_array_suffix(shape)
        scale_suffix = emitter.param_array_suffix((self.channels,))
        bias_suffix = emitter.param_array_suffix((self.channels,))
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["scale"], c_type, scale_suffix, True),
                (params["bias"], c_type, bias_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["instance_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                scale=params["scale"],
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                output_suffix=output_suffix,
                scale_suffix=scale_suffix,
                bias_suffix=bias_suffix,
                shape=shape,
                loop_vars=loop_vars,
                spatial_size=self.spatial_size,
                epsilon_literal=emitter.format_floating(self.epsilon, self.dtype),
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            (self.input0, self.shape),
            (self.scale, (self.channels,)),
            (self.bias, (self.channels,)),
        )


@dataclass(frozen=True)
class GroupNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0", "scale", "bias")
    __io_outputs__ = ("output",)
    input0: str
    scale: str
    bias: str
    output: str
    shape: tuple[int, ...]
    channels: int
    num_groups: int
    group_size: int
    spatial_size: int
    epsilon: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("bias", self.bias),
                ("output", self.output),
            ]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, shape
        )
        output_suffix = emitter.param_array_suffix(shape)
        scale_suffix = emitter.param_array_suffix((self.channels,))
        bias_suffix = emitter.param_array_suffix((self.channels,))
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["scale"], c_type, scale_suffix, True),
                (params["bias"], c_type, bias_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["group_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                scale=params["scale"],
                bias=params["bias"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                output_suffix=output_suffix,
                scale_suffix=scale_suffix,
                bias_suffix=bias_suffix,
                shape=shape,
                loop_vars=loop_vars,
                channel_subscripts=(loop_vars[0], "c", *loop_vars[2:]),
                num_groups=self.num_groups,
                group_size=self.group_size,
                spatial_size=self.spatial_size,
                epsilon_literal=emitter.format_floating(self.epsilon, self.dtype),
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            (self.input0, self.shape),
            (self.scale, (self.channels,)),
            (self.bias, (self.channels,)),
        )


@dataclass(frozen=True)
class LayerNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0", "scale", "bias")
    __io_outputs__ = ("output", "mean_output", "invstd_output")
    input0: str
    scale: str
    bias: str | None
    output: str
    mean_output: str | None
    invstd_output: str | None
    shape: tuple[int, ...]
    normalized_shape: tuple[int, ...]
    scale_shape: tuple[int, ...]
    bias_shape: tuple[int, ...] | None
    outer: int
    inner: int
    axis: int
    epsilon: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "scale", "bias")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        acc_one_literal = emitter.format_literal(acc_dtype, 1)
        acc_epsilon_literal = emitter.format_floating(self.epsilon, acc_dtype)
        use_kahan = False
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("bias", self.bias),
                ("output", self.output),
                ("mean_output", self.mean_output),
                ("invstd_output", self.invstd_output),
            ]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        prefix_loop_vars = loop_vars[: self.axis]
        norm_loop_vars = loop_vars[self.axis :]
        all_loop_vars = [*prefix_loop_vars, *norm_loop_vars]
        input_rank = len(self.shape)

        def _broadcast_index_vars(
            tensor_shape: tuple[int, ...],
        ) -> list[str]:
            if not tensor_shape:
                # Scalar: C array is declared as [1]; access the single element.
                return ["0"]
            rank = len(tensor_shape)
            offset = input_rank - rank
            return [
                "0" if tensor_shape[i] == 1 else all_loop_vars[offset + i]
                for i in range(rank)
            ]

        scale_index_vars = _broadcast_index_vars(self.scale_shape)
        bias_index_vars = None
        if self.bias_shape is not None and self.bias is not None:
            bias_index_vars = _broadcast_index_vars(self.bias_shape)
        mean_index_vars = [
            *prefix_loop_vars,
            *("0" for _ in norm_loop_vars),
        ]
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, shape
        )
        scale_param = _viewed_input(
            emitter, self, "scale", params["scale"], c_type, self.scale_shape
        )
        bias_param = (
            _viewed_input(
                emitter, self, "bias", params["bias"], c_type, self.bias_shape
            )
            if self.bias is not None and self.bias_shape is not None
            else None
        )
        output_suffix = emitter.param_array_suffix(shape)
        mean_suffix = (
            emitter.param_array_suffix(
                self.shape[: self.axis] + (1,) * len(self.normalized_shape)
            )
            if self.mean_output is not None
            else ""
        )
        invstd_suffix = (
            emitter.param_array_suffix(
                self.shape[: self.axis] + (1,) * len(self.normalized_shape)
            )
            if self.invstd_output is not None
            else ""
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                scale_param.decl_spec(),
                (
                    bias_param.decl_spec()
                    if bias_param is not None
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (
                    (
                        params["mean_output"],
                        c_type,
                        mean_suffix,
                        False,
                    )
                    if params["mean_output"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["invstd_output"],
                        c_type,
                        invstd_suffix,
                        False,
                    )
                    if params["invstd_output"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["layer_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                scale_at=scale_param.ref_at,
                bias_at=bias_param.ref_at if bias_param is not None else None,
                output=params["output"],
                mean_output=params["mean_output"],
                invstd_output=params["invstd_output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                output_suffix=output_suffix,
                mean_suffix=mean_suffix,
                invstd_suffix=invstd_suffix,
                prefix_shape=shape[: self.axis],
                norm_shape=shape[self.axis :],
                prefix_loop_vars=prefix_loop_vars,
                norm_loop_vars=norm_loop_vars,
                all_loop_vars=all_loop_vars,
                scale_index_vars=scale_index_vars,
                bias_index_vars=bias_index_vars,
                mean_index_vars=mean_index_vars,
                inner=self.inner,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                acc_one_literal=acc_one_literal,
                acc_epsilon_literal=acc_epsilon_literal,
                acc_dtype=acc_dtype,
                use_kahan=use_kahan,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input0, self.shape),
            (self.scale, self.scale_shape),
        ]
        if self.bias is not None and self.bias_shape is not None:
            inputs.append((self.bias, self.bias_shape))
        return tuple(inputs)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.shape, self.dtype)
        ]
        if self.mean_output is not None:
            mean_shape = self.shape[: self.axis] + (1,) * len(self.normalized_shape)
            outputs.append((self.mean_output, mean_shape, self.dtype))
        if self.invstd_output is not None:
            invstd_shape = self.shape[: self.axis] + (1,) * len(self.normalized_shape)
            outputs.append((self.invstd_output, invstd_shape, self.dtype))
        return tuple(outputs)


@dataclass(frozen=True)
class SkipLayerNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0", "skip", "gamma", "beta", "bias")
    __io_outputs__ = ("output", "skip_input_bias_add_output")
    input0: str
    skip: str
    gamma: str
    beta: str | None
    bias: str | None
    output: str
    skip_input_bias_add_output: str | None
    shape: tuple[int, ...]
    skip_shape: tuple[int, ...]
    gamma_shape: tuple[int, ...]
    beta_shape: tuple[int, ...] | None
    bias_shape: tuple[int, ...] | None
    hidden_size: int
    outer: int
    epsilon: float
    dtype: ScalarType
    # SkipSimplifiedLayerNormalization: RMS normalization without mean and beta.
    simplified: bool = False

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "skip")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        acc_one_literal = emitter.format_literal(acc_dtype, 1)
        acc_epsilon_literal = emitter.format_floating(self.epsilon, acc_dtype)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("skip", self.skip),
                ("gamma", self.gamma),
                ("beta", self.beta),
                ("bias", self.bias),
                ("output", self.output),
                ("skip_input_bias_add_output", self.skip_input_bias_add_output),
            ]
        )
        # Leading axes may be runtime dims (sequence_length of a prefill).
        dim_names = emitter.dim_names_for(self.output)
        shape = tuple(
            str(dim) if not isinstance(dim, int) else max(dim, 1)
            for dim in CEmitterCompat.shape_dim_exprs(self.shape, dim_names)
        )
        loop_vars = CEmitterCompat.loop_vars(shape)
        # Normalization is always along the last dimension
        prefix_loop_vars = loop_vars[:-1]
        norm_loop_var = loop_vars[-1]

        # skip index vars: right-align skip_shape with shape, use "0" for broadcast dims
        skip_rank = len(self.skip_shape)
        input_rank = len(self.shape)
        skip_offset = input_rank - skip_rank
        skip_index_vars = [
            "0" if self.skip_shape[i - skip_offset] == 1 else loop_vars[i]
            for i in range(skip_offset, input_rank)
        ]

        # gamma/beta/bias are always 1D [hidden_size] along the last dim
        gamma_index_var = norm_loop_var
        beta_index_var = norm_loop_var
        bias_index_var = norm_loop_var

        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, self.shape
        )
        output_suffix = emitter.param_array_suffix(
            self.shape, emitter.dim_names_for(self.output)
        )
        skip_param = _viewed_input(
            emitter, self, "skip", params["skip"], c_type, self.skip_shape
        )
        gamma_suffix = emitter.param_array_suffix(
            CEmitterCompat.codegen_shape(self.gamma_shape)
        )
        beta_suffix = (
            emitter.param_array_suffix(CEmitterCompat.codegen_shape(self.beta_shape))
            if self.beta_shape is not None
            else ""
        )
        bias_suffix = (
            emitter.param_array_suffix(CEmitterCompat.codegen_shape(self.bias_shape))
            if self.bias_shape is not None
            else ""
        )
        skip_input_bias_add_suffix = output_suffix

        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                skip_param.decl_spec(),
                (params["gamma"], c_type, gamma_suffix, True),
                (
                    (params["beta"], c_type, beta_suffix, True)
                    if params["beta"]
                    else (None, "", "", True)
                ),
                (
                    (params["bias"], c_type, bias_suffix, True)
                    if params["bias"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (
                    (
                        params["skip_input_bias_add_output"],
                        c_type,
                        skip_input_bias_add_suffix,
                        False,
                    )
                    if params["skip_input_bias_add_output"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["skip_layer_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                simplified=self.simplified,
                input_at=input_param.ref_at,
                skip_at=skip_param.ref_at,
                gamma=params["gamma"],
                beta=params["beta"],
                bias=params["bias"],
                output=params["output"],
                skip_input_bias_add_output=params["skip_input_bias_add_output"],
                params=param_decls,
                c_type=c_type,
                prefix_shape=shape[:-1],
                norm_dim=shape[-1],
                prefix_loop_vars=prefix_loop_vars,
                norm_loop_var=norm_loop_var,
                loop_vars=loop_vars,
                skip_index_vars=skip_index_vars,
                gamma_index_var=gamma_index_var,
                beta_index_var=beta_index_var,
                bias_index_var=bias_index_var,
                hidden_size=self.hidden_size,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                acc_one_literal=acc_one_literal,
                acc_epsilon_literal=acc_epsilon_literal,
                acc_dtype=acc_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input0, self.shape),
            (self.skip, self.skip_shape),
            (self.gamma, self.gamma_shape),
        ]
        if self.beta is not None and self.beta_shape is not None:
            inputs.append((self.beta, self.beta_shape))
        if self.bias is not None and self.bias_shape is not None:
            inputs.append((self.bias, self.bias_shape))
        return tuple(inputs)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, self.shape, self.dtype)
        ]
        if self.skip_input_bias_add_output is not None:
            outputs.append((self.skip_input_bias_add_output, self.shape, self.dtype))
        return tuple(outputs)


@dataclass(frozen=True)
class EmbedLayerNormOp(RenderableOpBase):
    __io_inputs__ = (
        "input_ids",
        "segment_ids",
        "word_embedding",
        "position_embedding",
        "segment_embedding",
        "gamma",
        "beta",
        "mask",
        "position_ids",
    )
    __io_outputs__ = ("output", "mask_index", "embedding_sum")

    input_ids: str
    segment_ids: str | None
    word_embedding: str
    position_embedding: str
    segment_embedding: str | None
    gamma: str
    beta: str
    mask: str | None
    position_ids: str | None
    output: str
    mask_index: str | None
    embedding_sum: str | None

    batch: int
    seq: int
    hidden_size: int
    vocab_size: int
    max_pos: int
    pos_ids_batch: int  # 1 if position_ids is broadcast over batch, else batch

    dtype: ScalarType  # float dtype for embeddings and output
    ids_dtype: ScalarType  # int dtype for input_ids / segment_ids / position_ids

    epsilon: float

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return (
            "input_ids",
            "segment_ids",
            "word_embedding",
            "position_embedding",
            "segment_embedding",
            "mask",
            "position_ids",
        )

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The ids select rows of the embedding tables without a bounds check.
        bounds = {self.input_ids: self.vocab_size}
        if self.segment_ids is not None and self.segment_embedding is not None:
            bounds[self.segment_ids] = ctx.shape(self.segment_embedding)[0]
        if self.position_ids is not None:
            bounds[self.position_ids] = self.max_pos
        return bounds

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        dtypes: set[ScalarType] = {self.ids_dtype}
        dtypes.add(ScalarType.I32)
        return dtypes

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        ids_c_type = self.ids_dtype.c_type
        mask_c_type = ScalarType.I32.c_type
        mask_index_c_type = ScalarType.I32.c_type
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_type = acc_dtype.c_type
        acc_zero_literal = emitter.format_literal(acc_dtype, 0)
        acc_one_literal = emitter.format_literal(acc_dtype, 1)
        acc_epsilon_literal = emitter.format_floating(self.epsilon, acc_dtype)
        params = emitter.shared_param_map(
            [
                ("input_ids", self.input_ids),
                ("segment_ids", self.segment_ids),
                ("word_embedding", self.word_embedding),
                ("position_embedding", self.position_embedding),
                ("segment_embedding", self.segment_embedding),
                ("gamma", self.gamma),
                ("beta", self.beta),
                ("mask", self.mask),
                ("position_ids", self.position_ids),
                ("output", self.output),
                ("mask_index", self.mask_index),
                ("embedding_sum", self.embedding_sum),
            ]
        )
        gamma_suffix = emitter.param_array_suffix((self.hidden_size,))
        beta_suffix = emitter.param_array_suffix((self.hidden_size,))
        output_suffix = emitter.param_array_suffix(
            (self.batch, self.seq, self.hidden_size)
        )
        mask_index_suffix = emitter.param_array_suffix((self.batch,))
        emb_sum_suffix = emitter.param_array_suffix(
            (self.batch, self.seq, self.hidden_size)
        )
        # The two-dimensional inputs, read through a view if they have one.
        viewed = {
            "input_ids": (ids_c_type, (self.batch, self.seq)),
            "segment_ids": (ids_c_type, (self.batch, self.seq)),
            "word_embedding": (c_type, (self.vocab_size, self.hidden_size)),
            "position_embedding": (c_type, (self.max_pos, self.hidden_size)),
            "segment_embedding": (
                c_type,
                (
                    emitter.ctx_shape(self.segment_embedding)
                    if self.segment_embedding is not None
                    else ()
                ),
            ),
            "mask": (mask_c_type, (self.batch, self.seq)),
            "position_ids": (ids_c_type, (self.pos_ids_batch, self.seq)),
        }
        viewed_params = {
            field: _viewed_input(emitter, self, field, params[field], c_type_, shape)
            for field, (c_type_, shape) in viewed.items()
            if getattr(self, field) is not None
        }
        param_decls = emitter.build_param_decls(
            [
                viewed_params["input_ids"].decl_spec(),
                (
                    viewed_params["segment_ids"].decl_spec()
                    if params["segment_ids"]
                    else (None, "", "", True)
                ),
                viewed_params["word_embedding"].decl_spec(),
                viewed_params["position_embedding"].decl_spec(),
                (
                    viewed_params["segment_embedding"].decl_spec()
                    if params["segment_embedding"]
                    else (None, "", "", True)
                ),
                (params["gamma"], c_type, gamma_suffix, True),
                (params["beta"], c_type, beta_suffix, True),
                (
                    viewed_params["mask"].decl_spec()
                    if params["mask"]
                    else (None, "", "", True)
                ),
                (
                    viewed_params["position_ids"].decl_spec()
                    if params["position_ids"]
                    else (None, "", "", True)
                ),
                (params["output"], c_type, output_suffix, False),
                (
                    (params["mask_index"], mask_index_c_type, mask_index_suffix, False)
                    if params["mask_index"]
                    else (None, "", "", False)
                ),
                (
                    (params["embedding_sum"], c_type, emb_sum_suffix, False)
                    if params["embedding_sum"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["embed_layer_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                gamma=params["gamma"],
                beta=params["beta"],
                output=params["output"],
                mask_index=params["mask_index"],
                embedding_sum=params["embedding_sum"],
                params=param_decls,
                **{
                    f"{field}_at": param.ref_at
                    for field, param in viewed_params.items()
                },
                c_type=c_type,
                batch=self.batch,
                seq=self.seq,
                hidden_size=self.hidden_size,
                acc_type=acc_type,
                acc_zero_literal=acc_zero_literal,
                acc_one_literal=acc_one_literal,
                acc_epsilon_literal=acc_epsilon_literal,
                acc_dtype=acc_dtype,
                has_segment_embedding=self.segment_embedding is not None,
                has_mask=self.mask is not None,
                has_mask_index=self.mask_index is not None,
                has_embedding_sum=self.embedding_sum is not None,
                has_position_ids=self.position_ids is not None,
                pos_broadcast=self.pos_ids_batch == 1,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.seq, self.hidden_size)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input_ids, (self.batch, self.seq)),
        ]
        if self.segment_ids is not None:
            inputs.append((self.segment_ids, (self.batch, self.seq)))
        inputs.extend(
            [
                (self.word_embedding, (self.vocab_size, self.hidden_size)),
                (self.position_embedding, (self.max_pos, self.hidden_size)),
            ]
        )
        if self.segment_embedding is not None:
            inputs.append((self.segment_embedding, (2, self.hidden_size)))
        inputs.extend(
            [
                (self.gamma, (self.hidden_size,)),
                (self.beta, (self.hidden_size,)),
            ]
        )
        if self.mask is not None:
            inputs.append((self.mask, (self.batch, self.seq)))
        if self.position_ids is not None:
            inputs.append((self.position_ids, (self.pos_ids_batch, self.seq)))
        return tuple(inputs)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, (self.batch, self.seq, self.hidden_size), self.dtype),
        ]
        if self.mask_index is not None:
            outputs.append((self.mask_index, (self.batch,), ScalarType.I32))
        if self.embedding_sum is not None:
            outputs.append(
                (
                    self.embedding_sum,
                    (self.batch, self.seq, self.hidden_size),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class QEmbedLayerNormOp(RenderableOpBase):
    __io_inputs__ = (
        "input_ids",
        "segment_ids",
        "word_embedding_data",
        "position_embedding_data",
        "segment_embedding_data",
        "gamma",
        "beta",
        "mask",
    )
    __io_outputs__ = ("output", "mask_index")

    input_ids: str
    segment_ids: str | None
    word_embedding_data: str
    position_embedding_data: str
    segment_embedding_data: str | None
    gamma: str
    beta: str
    mask: str | None
    output: str
    mask_index: str | None

    batch: int
    seq: int
    hidden_size: int
    vocab_size: int
    max_pos: int

    word_scale: float
    word_zp: int
    pos_scale: float
    pos_zp: int
    seg_scale: float
    seg_zp: int
    gamma_scale: float
    gamma_zp: int
    beta_scale: float
    beta_zp: int

    ids_dtype: ScalarType
    data_dtype: ScalarType  # INT8 or UINT8 for embedding data
    epsilon: float

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return (
            "input_ids",
            "segment_ids",
            "word_embedding_data",
            "position_embedding_data",
            "segment_embedding_data",
            "mask",
        )

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The ids select rows of the embedding tables without a bounds check.
        bounds = {self.input_ids: self.vocab_size}
        if self.segment_ids is not None and self.segment_embedding_data is not None:
            bounds[self.segment_ids] = ctx.shape(self.segment_embedding_data)[0]
        return bounds

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        return {self.ids_dtype, self.data_dtype, ScalarType.I32}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        ids_c_type = self.ids_dtype.c_type
        mask_c_type = ScalarType.I32.c_type
        data_c_type = self.data_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("input_ids", self.input_ids),
                ("segment_ids", self.segment_ids),
                ("word_embedding_data", self.word_embedding_data),
                ("position_embedding_data", self.position_embedding_data),
                ("segment_embedding_data", self.segment_embedding_data),
                ("gamma", self.gamma),
                ("beta", self.beta),
                ("mask", self.mask),
                ("output", self.output),
                ("mask_index", self.mask_index),
            ]
        )
        gamma_suffix = emitter.param_array_suffix((self.hidden_size,))
        beta_suffix = emitter.param_array_suffix((self.hidden_size,))
        output_suffix = emitter.param_array_suffix(
            (self.batch, self.seq, self.hidden_size)
        )
        mask_index_suffix = emitter.param_array_suffix((self.batch,))
        # The two-dimensional inputs, read through a view if they have one.
        viewed = {
            "input_ids": (ids_c_type, (self.batch, self.seq)),
            "segment_ids": (ids_c_type, (self.batch, self.seq)),
            "word_embedding_data": (data_c_type, (self.vocab_size, self.hidden_size)),
            "position_embedding_data": (data_c_type, (self.max_pos, self.hidden_size)),
            "segment_embedding_data": (
                data_c_type,
                (
                    emitter.ctx_shape(self.segment_embedding_data)
                    if self.segment_embedding_data is not None
                    else ()
                ),
            ),
            "mask": (mask_c_type, (self.batch, self.seq)),
        }
        viewed_params = {
            field: _viewed_input(emitter, self, field, params[field], c_type_, shape)
            for field, (c_type_, shape) in viewed.items()
            if getattr(self, field) is not None
        }
        param_decls = emitter.build_param_decls(
            [
                viewed_params["input_ids"].decl_spec(),
                (
                    viewed_params["segment_ids"].decl_spec()
                    if params["segment_ids"]
                    else (None, "", "", True)
                ),
                viewed_params["word_embedding_data"].decl_spec(),
                viewed_params["position_embedding_data"].decl_spec(),
                (
                    viewed_params["segment_embedding_data"].decl_spec()
                    if params["segment_embedding_data"]
                    else (None, "", "", True)
                ),
                (params["gamma"], data_c_type, gamma_suffix, True),
                (params["beta"], data_c_type, beta_suffix, True),
                (
                    viewed_params["mask"].decl_spec()
                    if params["mask"]
                    else (None, "", "", True)
                ),
                (params["output"], "float", output_suffix, False),
                (
                    (params["mask_index"], mask_c_type, mask_index_suffix, False)
                    if params["mask_index"]
                    else (None, "", "", False)
                ),
            ]
        )
        float_dtype = ScalarType.F32
        acc_dtype = emitter.accumulation_dtype(float_dtype)
        rendered = (
            state.templates["qembed_layer_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                **{
                    f"{field}_at": param.ref_at
                    for field, param in viewed_params.items()
                },
                gamma=params["gamma"],
                beta=params["beta"],
                output=params["output"],
                mask_index=params["mask_index"],
                batch=self.batch,
                seq=self.seq,
                hidden_size=self.hidden_size,
                acc_type=acc_dtype.c_type,
                acc_zero_literal=emitter.format_literal(acc_dtype, 0),
                acc_one_literal=emitter.format_literal(acc_dtype, 1),
                acc_epsilon_literal=emitter.format_floating(self.epsilon, acc_dtype),
                acc_dtype=acc_dtype,
                word_scale=emitter.format_double(self.word_scale),
                word_zp=self.word_zp,
                pos_scale=emitter.format_double(self.pos_scale),
                pos_zp=self.pos_zp,
                seg_scale=emitter.format_double(self.seg_scale),
                seg_zp=self.seg_zp,
                gamma_scale=emitter.format_double(self.gamma_scale),
                gamma_zp=self.gamma_zp,
                beta_scale=emitter.format_double(self.beta_scale),
                beta_zp=self.beta_zp,
                has_segment_embedding=self.segment_embedding_data is not None,
                has_mask=self.mask is not None,
                has_mask_index=self.mask_index is not None,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input_ids, (self.batch, self.seq)),
        ]
        if self.segment_ids is not None:
            inputs.append((self.segment_ids, (self.batch, self.seq)))
        inputs.extend(
            [
                (self.word_embedding_data, (self.vocab_size, self.hidden_size)),
                (self.position_embedding_data, (self.max_pos, self.hidden_size)),
            ]
        )
        if self.segment_embedding_data is not None:
            inputs.append((self.segment_embedding_data, (2, self.hidden_size)))
        inputs.extend(
            [
                (self.gamma, (self.hidden_size,)),
                (self.beta, (self.hidden_size,)),
            ]
        )
        if self.mask is not None:
            inputs.append((self.mask, (self.batch, self.seq)))
        return tuple(inputs)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, (self.batch, self.seq, self.hidden_size), ScalarType.F32),
        ]
        if self.mask_index is not None:
            outputs.append((self.mask_index, (self.batch,), ScalarType.I32))
        return tuple(outputs)


@dataclass(frozen=True)
class MeanVarianceNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    shape: tuple[int, ...]
    axes: tuple[int, ...]
    non_axes: tuple[int, ...]
    reduce_count: int
    normalize_variance: bool
    epsilon: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, shape
        )
        output_suffix = emitter.param_array_suffix(shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["mean_variance_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                output_suffix=output_suffix,
                shape=shape,
                loop_vars=loop_vars,
                axes=self.axes,
                non_axes=self.non_axes,
                reduce_count=self.reduce_count,
                normalize_variance=self.normalize_variance,
                epsilon_literal=emitter.format_floating(self.epsilon, self.dtype),
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, self.shape),)


@dataclass(frozen=True)
class RMSNormalizationOp(RenderableOpBase):
    __io_inputs__ = ("input0", "scale")
    __io_outputs__ = ("output",)
    input0: str
    scale: str
    output: str
    shape: tuple[int, ...]
    normalized_shape: tuple[int, ...]
    scale_shape: tuple[int, ...]
    outer: int
    inner: int
    axis: int
    epsilon: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "scale")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        # stash_type=1: the statistics are computed in float for fp16 inputs.
        acc_dtype = emitter.accumulation_dtype(self.dtype)
        acc_cast = "" if acc_dtype == self.dtype else f"({acc_dtype.c_type})"
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("output", self.output),
            ]
        )
        # Leading (non-normalized) axes may be runtime dims, e.g. sequence_length.
        dim_names = emitter.dim_names_for(self.output)
        shape = tuple(
            str(dim) if not isinstance(dim, int) else max(dim, 1)
            for dim in CEmitterCompat.shape_dim_exprs(self.shape, dim_names)
        )
        loop_vars = CEmitterCompat.loop_vars(shape)
        prefix_loop_vars = loop_vars[: self.axis]
        norm_loop_vars = loop_vars[self.axis :]
        scale_index_vars = [
            "0" if dim == 1 else var
            for dim, var in zip(self.scale_shape, norm_loop_vars)
        ]
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, self.shape
        )
        output_suffix = emitter.param_array_suffix(
            self.shape, emitter.dim_names_for(self.output)
        )
        scale_param = _viewed_input(
            emitter, self, "scale", params["scale"], c_type, self.scale_shape
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                scale_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["rms_norm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                scale_at=scale_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                output_suffix=output_suffix,
                prefix_shape=shape[: self.axis],
                norm_shape=shape[self.axis :],
                prefix_loop_vars=prefix_loop_vars,
                norm_loop_vars=norm_loop_vars,
                all_loop_vars=loop_vars,
                scale_index_vars=scale_index_vars,
                inner=self.inner,
                epsilon_literal=emitter.format_floating(self.epsilon, acc_dtype),
                dtype=self.dtype,
                acc_dtype=acc_dtype,
                acc_type=acc_dtype.c_type,
                acc_zero_literal=emitter.format_literal(acc_dtype, 0),
                acc_cast=acc_cast,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, self.shape), (self.scale, self.scale_shape))


@dataclass(frozen=True)
class LrnOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    shape: tuple[int, ...]
    channels: int
    size: int
    half: int
    alpha: float
    beta: float
    bias: float
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, shape
        )
        output_suffix = emitter.param_array_suffix(shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["lrn"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                shape=shape,
                channels=self.channels,
                half=self.half,
                loop_vars=loop_vars,
                channel_subscripts=(loop_vars[0], "c", *loop_vars[2:]),
                zero_literal=zero_literal,
                alpha_div_size_literal=emitter.format_floating(
                    self.alpha / self.size, self.dtype
                ),
                beta_literal=emitter.format_floating(self.beta, self.dtype),
                bias_literal=emitter.format_floating(self.bias, self.dtype),
                dtype=self.dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape


@dataclass(frozen=True)
class GruOp(RenderableOpBase):
    __io_inputs__ = (
        "input_x",
        "input_w",
        "input_r",
        "input_b",
        "input_sequence_lens",
        "input_initial_h",
    )
    __io_outputs__ = ("output_y", "output_y_h")
    input_x: str
    input_w: str
    input_r: str
    input_b: str | None
    input_sequence_lens: str | None
    input_initial_h: str | None
    output_y: str | None
    output_y_h: str | None
    seq_length: int
    batch_size: int
    input_size: int
    hidden_size: int
    num_directions: int
    direction: str
    layout: int
    linear_before_reset: int
    clip: float | None
    activation_kinds: tuple[int, ...]
    activation_alphas: tuple[float, ...]
    activation_betas: tuple[float, ...]
    dtype: ScalarType
    sequence_lens_dtype: ScalarType | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output_y or self.output_y_h)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        params = emitter.shared_param_map(
            [
                ("input_x", self.input_x),
                ("input_w", self.input_w),
                ("input_r", self.input_r),
                ("input_b", self.input_b),
                ("input_sequence_lens", self.input_sequence_lens),
                ("input_initial_h", self.input_initial_h),
                ("output_y", self.output_y),
                ("output_y_h", self.output_y_h),
            ]
        )
        input_x_shape = (
            (self.seq_length, self.batch_size, self.input_size)
            if self.layout == 0
            else (self.batch_size, self.seq_length, self.input_size)
        )
        w_shape = (self.num_directions, 3 * self.hidden_size, self.input_size)
        r_shape = (self.num_directions, 3 * self.hidden_size, self.hidden_size)
        b_shape = (
            (self.num_directions, 6 * self.hidden_size)
            if self.input_b is not None
            else None
        )
        seq_shape = (self.batch_size,) if self.input_sequence_lens is not None else None
        state_shape = (
            (self.num_directions, self.batch_size, self.hidden_size)
            if self.layout == 0
            else (self.batch_size, self.num_directions, self.hidden_size)
        )
        h_shape = (
            state_shape
            if self.input_initial_h is not None or self.output_y_h is not None
            else None
        )
        y_shape = (
            (self.seq_length, self.num_directions, self.batch_size, self.hidden_size)
            if self.layout == 0
            else (
                self.batch_size,
                self.seq_length,
                self.num_directions,
                self.hidden_size,
            )
        )
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_x"],
                    c_type,
                    emitter.param_array_suffix(input_x_shape),
                    True,
                ),
                (
                    params["input_w"],
                    c_type,
                    emitter.param_array_suffix(w_shape),
                    True,
                ),
                (
                    params["input_r"],
                    c_type,
                    emitter.param_array_suffix(r_shape),
                    True,
                ),
                (
                    (
                        params["input_b"],
                        c_type,
                        emitter.param_array_suffix(b_shape),
                        True,
                    )
                    if params["input_b"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_sequence_lens"],
                        (self.sequence_lens_dtype or ScalarType.I64).c_type,
                        emitter.param_array_suffix(seq_shape),
                        True,
                    )
                    if params["input_sequence_lens"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_initial_h"],
                        c_type,
                        emitter.param_array_suffix(h_shape),
                        True,
                    )
                    if params["input_initial_h"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["output_y"],
                        c_type,
                        emitter.param_array_suffix(y_shape),
                        False,
                    )
                    if params["output_y"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_y_h"],
                        c_type,
                        emitter.param_array_suffix(h_shape),
                        False,
                    )
                    if params["output_y_h"]
                    else (None, "", "", False)
                ),
            ]
        )
        activation_functions = tuple(
            emitter.rnn_activation_function_name(kind, alpha, beta, self.dtype)
            for kind, alpha, beta in zip(
                self.activation_kinds,
                self.activation_alphas,
                self.activation_betas,
            )
        )
        rendered = (
            state.templates["gru"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_x=params["input_x"],
                input_w=params["input_w"],
                input_r=params["input_r"],
                input_b=params["input_b"],
                input_sequence_lens=params["input_sequence_lens"],
                input_initial_h=params["input_initial_h"],
                output_y=params["output_y"],
                output_y_h=params["output_y_h"],
                params=param_decls,
                c_type=c_type,
                seq_c_type=(self.sequence_lens_dtype or ScalarType.I64).c_type,
                zero_literal=zero_literal,
                one_literal=emitter.format_literal(self.dtype, 1),
                clip_literal=(
                    emitter.format_floating(self.clip, self.dtype)
                    if self.clip is not None
                    else emitter.format_literal(self.dtype, 0)
                ),
                use_clip=int(self.clip is not None and self.clip > 0),
                seq_length=self.seq_length,
                batch_size=self.batch_size,
                input_size=self.input_size,
                hidden_size=self.hidden_size,
                num_directions=self.num_directions,
                layout=self.layout,
                direction=self.direction,
                linear_before_reset=self.linear_before_reset,
                activation_functions=activation_functions,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = []
        if self.output_y is not None:
            if self.layout == 0:
                y_shape = (
                    self.seq_length,
                    self.num_directions,
                    self.batch_size,
                    self.hidden_size,
                )
            else:
                y_shape = (
                    self.batch_size,
                    self.seq_length,
                    self.num_directions,
                    self.hidden_size,
                )
            outputs.append((self.output_y, y_shape, self.dtype))
        if self.output_y_h is not None:
            if self.layout == 0:
                state_shape = (
                    self.num_directions,
                    self.batch_size,
                    self.hidden_size,
                )
            else:
                state_shape = (
                    self.batch_size,
                    self.num_directions,
                    self.hidden_size,
                )
            outputs.append((self.output_y_h, state_shape, self.dtype))
        return tuple(outputs)


@dataclass(frozen=True)
class RnnOp(RenderableOpBase):
    __io_inputs__ = (
        "input_x",
        "input_w",
        "input_r",
        "input_b",
        "input_sequence_lens",
        "input_initial_h",
    )
    __io_outputs__ = ("output_y", "output_y_h")
    input_x: str
    input_w: str
    input_r: str
    input_b: str | None
    input_sequence_lens: str | None
    input_initial_h: str | None
    output_y: str | None
    output_y_h: str | None
    seq_length: int
    batch_size: int
    input_size: int
    hidden_size: int
    num_directions: int
    direction: str
    layout: int
    clip: float | None
    activation_kinds: tuple[int, ...]
    activation_alphas: tuple[float, ...]
    activation_betas: tuple[float, ...]
    dtype: ScalarType
    sequence_lens_dtype: ScalarType | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output_y or self.output_y_h)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        params = emitter.shared_param_map(
            [
                ("input_x", self.input_x),
                ("input_w", self.input_w),
                ("input_r", self.input_r),
                ("input_b", self.input_b),
                ("input_sequence_lens", self.input_sequence_lens),
                ("input_initial_h", self.input_initial_h),
                ("output_y", self.output_y),
                ("output_y_h", self.output_y_h),
            ]
        )
        input_x_shape = (
            (self.seq_length, self.batch_size, self.input_size)
            if self.layout == 0
            else (self.batch_size, self.seq_length, self.input_size)
        )
        w_shape = (self.num_directions, self.hidden_size, self.input_size)
        r_shape = (self.num_directions, self.hidden_size, self.hidden_size)
        b_shape = (
            (self.num_directions, 2 * self.hidden_size)
            if self.input_b is not None
            else None
        )
        seq_shape = (self.batch_size,) if self.input_sequence_lens is not None else None
        state_shape = (
            (self.num_directions, self.batch_size, self.hidden_size)
            if self.layout == 0
            else (self.batch_size, self.num_directions, self.hidden_size)
        )
        h_shape = (
            state_shape
            if self.input_initial_h is not None or self.output_y_h is not None
            else None
        )
        y_shape = (
            (self.seq_length, self.num_directions, self.batch_size, self.hidden_size)
            if self.layout == 0
            else (
                self.batch_size,
                self.seq_length,
                self.num_directions,
                self.hidden_size,
            )
        )
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_x"],
                    c_type,
                    emitter.param_array_suffix(input_x_shape),
                    True,
                ),
                (
                    params["input_w"],
                    c_type,
                    emitter.param_array_suffix(w_shape),
                    True,
                ),
                (
                    params["input_r"],
                    c_type,
                    emitter.param_array_suffix(r_shape),
                    True,
                ),
                (
                    (
                        params["input_b"],
                        c_type,
                        emitter.param_array_suffix(b_shape),
                        True,
                    )
                    if params["input_b"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_sequence_lens"],
                        (self.sequence_lens_dtype or ScalarType.I64).c_type,
                        emitter.param_array_suffix(seq_shape),
                        True,
                    )
                    if params["input_sequence_lens"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_initial_h"],
                        c_type,
                        emitter.param_array_suffix(h_shape),
                        True,
                    )
                    if params["input_initial_h"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["output_y"],
                        c_type,
                        emitter.param_array_suffix(y_shape),
                        False,
                    )
                    if params["output_y"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_y_h"],
                        c_type,
                        emitter.param_array_suffix(h_shape),
                        False,
                    )
                    if params["output_y_h"]
                    else (None, "", "", False)
                ),
            ]
        )
        activation_functions = tuple(
            emitter.rnn_activation_function_name(kind, alpha, beta, self.dtype)
            for kind, alpha, beta in zip(
                self.activation_kinds,
                self.activation_alphas,
                self.activation_betas,
            )
        )
        rendered = (
            state.templates["rnn"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_x=params["input_x"],
                input_w=params["input_w"],
                input_r=params["input_r"],
                input_b=params["input_b"],
                input_sequence_lens=params["input_sequence_lens"],
                input_initial_h=params["input_initial_h"],
                output_y=params["output_y"],
                output_y_h=params["output_y_h"],
                params=param_decls,
                c_type=c_type,
                seq_c_type=(self.sequence_lens_dtype or ScalarType.I64).c_type,
                zero_literal=zero_literal,
                clip_literal=(
                    emitter.format_floating(self.clip, self.dtype)
                    if self.clip is not None
                    else emitter.format_literal(self.dtype, 0)
                ),
                use_clip=int(self.clip is not None and self.clip > 0),
                seq_length=self.seq_length,
                batch_size=self.batch_size,
                input_size=self.input_size,
                hidden_size=self.hidden_size,
                num_directions=self.num_directions,
                layout=self.layout,
                direction=self.direction,
                activation_functions=activation_functions,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = []
        if self.output_y is not None:
            if self.layout == 0:
                y_shape = (
                    self.seq_length,
                    self.num_directions,
                    self.batch_size,
                    self.hidden_size,
                )
            else:
                y_shape = (
                    self.batch_size,
                    self.seq_length,
                    self.num_directions,
                    self.hidden_size,
                )
            outputs.append((self.output_y, y_shape, self.dtype))
        if self.output_y_h is not None:
            if self.layout == 0:
                state_shape = (
                    self.num_directions,
                    self.batch_size,
                    self.hidden_size,
                )
            else:
                state_shape = (
                    self.batch_size,
                    self.num_directions,
                    self.hidden_size,
                )
            outputs.append((self.output_y_h, state_shape, self.dtype))
        return tuple(outputs)


@dataclass(frozen=True)
class LstmOp(RenderableOpBase):
    __io_inputs__ = (
        "input_x",
        "input_w",
        "input_r",
        "input_b",
        "input_sequence_lens",
        "input_initial_h",
        "input_initial_c",
        "input_p",
    )
    __io_outputs__ = ("output_y", "output_y_h", "output_y_c")
    input_x: str
    input_w: str
    input_r: str
    input_b: str | None
    input_sequence_lens: str | None
    input_initial_h: str | None
    input_initial_c: str | None
    input_p: str | None
    output_y: str | None
    output_y_h: str | None
    output_y_c: str | None
    seq_length: int
    batch_size: int
    input_size: int
    hidden_size: int
    num_directions: int
    direction: str
    layout: int
    input_forget: int
    clip: float | None
    activation_kinds: tuple[int, ...]
    activation_alphas: tuple[float, ...]
    activation_betas: tuple[float, ...]
    dtype: ScalarType
    sequence_lens_dtype: ScalarType | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.ctx_dtype(
            self.output_y or self.output_y_h or self.output_y_c
        )
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        params = emitter.shared_param_map(
            [
                ("input_x", self.input_x),
                ("input_w", self.input_w),
                ("input_r", self.input_r),
                ("input_b", self.input_b),
                ("input_sequence_lens", self.input_sequence_lens),
                ("input_initial_h", self.input_initial_h),
                ("input_initial_c", self.input_initial_c),
                ("input_p", self.input_p),
                ("output_y", self.output_y),
                ("output_y_h", self.output_y_h),
                ("output_y_c", self.output_y_c),
            ]
        )
        input_x_shape = emitter.ctx_shape(self.input_x)
        input_x_dim_names = emitter.dim_names_for(self.input_x)
        input_x_dims = CEmitterCompat.shape_dim_exprs(input_x_shape, input_x_dim_names)
        seq_length = input_x_dims[0] if self.layout == 0 else input_x_dims[1]
        batch_size = input_x_dims[1] if self.layout == 0 else input_x_dims[0]
        w_shape = emitter.ctx_shape(self.input_w)
        r_shape = emitter.ctx_shape(self.input_r)
        b_shape = emitter.ctx_shape(self.input_b) if self.input_b is not None else None
        seq_shape = (
            emitter.ctx_shape(self.input_sequence_lens)
            if self.input_sequence_lens is not None
            else None
        )
        h_name = self.input_initial_h or self.output_y_h
        h_shape = emitter.ctx_shape(h_name) if h_name is not None else None
        c_name = self.input_initial_c or self.output_y_c
        c_shape = emitter.ctx_shape(c_name) if c_name is not None else None
        p_shape = emitter.ctx_shape(self.input_p) if self.input_p is not None else None
        y_shape = (
            emitter.ctx_shape(self.output_y) if self.output_y is not None else None
        )
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_x"],
                    c_type,
                    emitter.param_array_suffix(input_x_shape, input_x_dim_names),
                    True,
                ),
                (
                    params["input_w"],
                    c_type,
                    emitter.param_array_suffix(
                        w_shape, emitter.dim_names_for(self.input_w)
                    ),
                    True,
                ),
                (
                    params["input_r"],
                    c_type,
                    emitter.param_array_suffix(
                        r_shape, emitter.dim_names_for(self.input_r)
                    ),
                    True,
                ),
                (
                    (
                        params["input_b"],
                        c_type,
                        emitter.param_array_suffix(
                            b_shape, emitter.dim_names_for(self.input_b)
                        ),
                        True,
                    )
                    if params["input_b"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_sequence_lens"],
                        (self.sequence_lens_dtype or ScalarType.I64).c_type,
                        emitter.param_array_suffix(
                            seq_shape, emitter.dim_names_for(self.input_sequence_lens)
                        ),
                        True,
                    )
                    if params["input_sequence_lens"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_initial_h"],
                        c_type,
                        emitter.param_array_suffix(
                            h_shape, emitter.dim_names_for(self.input_initial_h)
                        ),
                        True,
                    )
                    if params["input_initial_h"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_initial_c"],
                        c_type,
                        emitter.param_array_suffix(
                            c_shape, emitter.dim_names_for(self.input_initial_c)
                        ),
                        True,
                    )
                    if params["input_initial_c"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_p"],
                        c_type,
                        emitter.param_array_suffix(
                            p_shape, emitter.dim_names_for(self.input_p)
                        ),
                        True,
                    )
                    if params["input_p"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["output_y"],
                        c_type,
                        emitter.param_array_suffix(
                            y_shape, emitter.dim_names_for(self.output_y)
                        ),
                        False,
                    )
                    if params["output_y"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_y_h"],
                        c_type,
                        emitter.param_array_suffix(
                            h_shape, emitter.dim_names_for(self.output_y_h)
                        ),
                        False,
                    )
                    if params["output_y_h"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_y_c"],
                        c_type,
                        emitter.param_array_suffix(
                            c_shape, emitter.dim_names_for(self.output_y_c)
                        ),
                        False,
                    )
                    if params["output_y_c"]
                    else (None, "", "", False)
                ),
            ]
        )
        activation_functions = tuple(
            emitter.rnn_activation_function_name(kind, alpha, beta, self.dtype)
            for kind, alpha, beta in zip(
                self.activation_kinds,
                self.activation_alphas,
                self.activation_betas,
            )
        )
        rendered = (
            state.templates["lstm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_x=params["input_x"],
                input_w=params["input_w"],
                input_r=params["input_r"],
                input_b=params["input_b"],
                input_sequence_lens=params["input_sequence_lens"],
                input_initial_h=params["input_initial_h"],
                input_initial_c=params["input_initial_c"],
                input_p=params["input_p"],
                output_y=params["output_y"],
                output_y_h=params["output_y_h"],
                output_y_c=params["output_y_c"],
                dim_args=dim_args,
                params=param_decls,
                c_type=c_type,
                seq_c_type=(self.sequence_lens_dtype or ScalarType.I64).c_type,
                zero_literal=zero_literal,
                one_literal=emitter.format_literal(self.dtype, 1),
                clip_literal=(
                    emitter.format_floating(self.clip, self.dtype)
                    if self.clip is not None
                    else emitter.format_literal(self.dtype, 0)
                ),
                use_clip=int(self.clip is not None and self.clip > 0),
                seq_length=seq_length,
                batch_size=batch_size,
                input_size=self.input_size,
                hidden_size=self.hidden_size,
                num_directions=self.num_directions,
                layout=self.layout,
                direction=self.direction,
                input_forget=self.input_forget,
                activation_functions=activation_functions,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = []
        if self.output_y is not None:
            if self.layout == 0:
                y_shape = (
                    self.seq_length,
                    self.num_directions,
                    self.batch_size,
                    self.hidden_size,
                )
            else:
                y_shape = (
                    self.batch_size,
                    self.seq_length,
                    self.num_directions,
                    self.hidden_size,
                )
            outputs.append((self.output_y, y_shape, self.dtype))
        if self.output_y_h is not None:
            outputs.append(
                (
                    self.output_y_h,
                    (self.num_directions, self.batch_size, self.hidden_size),
                    self.dtype,
                )
            )
        if self.output_y_c is not None:
            outputs.append(
                (
                    self.output_y_c,
                    (self.num_directions, self.batch_size, self.hidden_size),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class DynamicQuantizeLstmOp(RenderableOpBase):
    __io_inputs__ = (
        "input_x",
        "input_w",
        "input_r",
        "input_b",
        "input_sequence_lens",
        "input_initial_h",
        "input_initial_c",
        "input_p",
        "w_scale",
        "w_zero_point",
        "r_scale",
        "r_zero_point",
    )
    __io_outputs__ = ("output_y", "output_y_h", "output_y_c")
    input_x: str
    input_w: str
    input_r: str
    input_b: str | None
    input_sequence_lens: str | None
    input_initial_h: str | None
    input_initial_c: str | None
    input_p: str | None
    w_scale: str
    w_zero_point: str
    r_scale: str
    r_zero_point: str
    output_y: str | None
    output_y_h: str | None
    output_y_c: str | None
    seq_length: int
    batch_size: int
    input_size: int
    hidden_size: int
    num_directions: int
    direction: str
    input_forget: int
    clip: float | None
    activation_kinds: tuple[int, ...]
    activation_alphas: tuple[float, ...]
    activation_betas: tuple[float, ...]
    dtype: ScalarType
    w_dtype: ScalarType
    r_dtype: ScalarType
    sequence_lens_dtype: ScalarType | None
    w_scale_shape: tuple[int, ...]
    w_zero_point_shape: tuple[int, ...]
    r_scale_shape: tuple[int, ...]
    r_zero_point_shape: tuple[int, ...]

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.ctx_dtype(
            self.output_y or self.output_y_h or self.output_y_c
        )
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        layout = 0
        params = emitter.shared_param_map(
            [
                ("input_x", self.input_x),
                ("input_w", self.input_w),
                ("input_r", self.input_r),
                ("input_b", self.input_b),
                ("input_sequence_lens", self.input_sequence_lens),
                ("input_initial_h", self.input_initial_h),
                ("input_initial_c", self.input_initial_c),
                ("input_p", self.input_p),
                ("w_scale", self.w_scale),
                ("w_zero_point", self.w_zero_point),
                ("r_scale", self.r_scale),
                ("r_zero_point", self.r_zero_point),
                ("output_y", self.output_y),
                ("output_y_h", self.output_y_h),
                ("output_y_c", self.output_y_c),
            ]
        )
        input_x_shape = emitter.ctx_shape(self.input_x)
        input_x_dim_names = emitter.dim_names_for(self.input_x)
        input_x_dims = CEmitterCompat.shape_dim_exprs(input_x_shape, input_x_dim_names)
        seq_length = input_x_dims[0]
        batch_size = input_x_dims[1]
        w_shape = emitter.ctx_shape(self.input_w)
        r_shape = emitter.ctx_shape(self.input_r)
        b_shape = emitter.ctx_shape(self.input_b) if self.input_b is not None else None
        seq_shape = (
            emitter.ctx_shape(self.input_sequence_lens)
            if self.input_sequence_lens is not None
            else None
        )
        h_name = self.input_initial_h or self.output_y_h
        h_shape = emitter.ctx_shape(h_name) if h_name is not None else None
        c_name = self.input_initial_c or self.output_y_c
        c_shape = emitter.ctx_shape(c_name) if c_name is not None else None
        p_shape = emitter.ctx_shape(self.input_p) if self.input_p is not None else None
        y_shape = (
            emitter.ctx_shape(self.output_y) if self.output_y is not None else None
        )
        w_scale_shape = emitter.ctx_shape(self.w_scale)
        w_zp_shape = emitter.ctx_shape(self.w_zero_point)
        r_scale_shape = emitter.ctx_shape(self.r_scale)
        r_zp_shape = emitter.ctx_shape(self.r_zero_point)

        per_column_w = len(w_scale_shape) == 2 and w_scale_shape[1] > 1
        per_column_r = len(r_scale_shape) == 2 and r_scale_shape[1] > 1

        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_x"],
                    c_type,
                    emitter.param_array_suffix(input_x_shape, input_x_dim_names),
                    True,
                ),
                (
                    params["input_w"],
                    self.w_dtype.c_type,
                    emitter.param_array_suffix(
                        w_shape, emitter.dim_names_for(self.input_w)
                    ),
                    True,
                ),
                (
                    params["input_r"],
                    self.r_dtype.c_type,
                    emitter.param_array_suffix(
                        r_shape, emitter.dim_names_for(self.input_r)
                    ),
                    True,
                ),
                (
                    (
                        params["input_b"],
                        c_type,
                        emitter.param_array_suffix(
                            b_shape, emitter.dim_names_for(self.input_b)
                        ),
                        True,
                    )
                    if params["input_b"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_sequence_lens"],
                        (self.sequence_lens_dtype or ScalarType.I64).c_type,
                        emitter.param_array_suffix(
                            seq_shape, emitter.dim_names_for(self.input_sequence_lens)
                        ),
                        True,
                    )
                    if params["input_sequence_lens"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_initial_h"],
                        c_type,
                        emitter.param_array_suffix(
                            h_shape, emitter.dim_names_for(self.input_initial_h)
                        ),
                        True,
                    )
                    if params["input_initial_h"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_initial_c"],
                        c_type,
                        emitter.param_array_suffix(
                            c_shape, emitter.dim_names_for(self.input_initial_c)
                        ),
                        True,
                    )
                    if params["input_initial_c"]
                    else (None, "", "", True)
                ),
                (
                    (
                        params["input_p"],
                        c_type,
                        emitter.param_array_suffix(
                            p_shape, emitter.dim_names_for(self.input_p)
                        ),
                        True,
                    )
                    if params["input_p"]
                    else (None, "", "", True)
                ),
                (
                    params["w_scale"],
                    c_type,
                    emitter.param_array_suffix(
                        w_scale_shape, emitter.dim_names_for(self.w_scale)
                    ),
                    True,
                ),
                (
                    params["w_zero_point"],
                    self.w_dtype.c_type,
                    emitter.param_array_suffix(
                        w_zp_shape, emitter.dim_names_for(self.w_zero_point)
                    ),
                    True,
                ),
                (
                    params["r_scale"],
                    c_type,
                    emitter.param_array_suffix(
                        r_scale_shape, emitter.dim_names_for(self.r_scale)
                    ),
                    True,
                ),
                (
                    params["r_zero_point"],
                    self.r_dtype.c_type,
                    emitter.param_array_suffix(
                        r_zp_shape, emitter.dim_names_for(self.r_zero_point)
                    ),
                    True,
                ),
                (
                    (
                        params["output_y"],
                        c_type,
                        emitter.param_array_suffix(
                            y_shape, emitter.dim_names_for(self.output_y)
                        ),
                        False,
                    )
                    if params["output_y"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_y_h"],
                        c_type,
                        emitter.param_array_suffix(
                            h_shape, emitter.dim_names_for(self.output_y_h)
                        ),
                        False,
                    )
                    if params["output_y_h"]
                    else (None, "", "", False)
                ),
                (
                    (
                        params["output_y_c"],
                        c_type,
                        emitter.param_array_suffix(
                            c_shape, emitter.dim_names_for(self.output_y_c)
                        ),
                        False,
                    )
                    if params["output_y_c"]
                    else (None, "", "", False)
                ),
            ]
        )
        activation_functions = tuple(
            emitter.rnn_activation_function_name(kind, alpha, beta, self.dtype)
            for kind, alpha, beta in zip(
                self.activation_kinds,
                self.activation_alphas,
                self.activation_betas,
            )
        )
        rendered = (
            state.templates["dynamic_quantize_lstm"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_x=params["input_x"],
                input_w=params["input_w"],
                input_r=params["input_r"],
                input_b=params["input_b"],
                input_sequence_lens=params["input_sequence_lens"],
                input_initial_h=params["input_initial_h"],
                input_initial_c=params["input_initial_c"],
                input_p=params["input_p"],
                w_scale=params["w_scale"],
                w_zero_point=params["w_zero_point"],
                r_scale=params["r_scale"],
                r_zero_point=params["r_zero_point"],
                output_y=params["output_y"],
                output_y_h=params["output_y_h"],
                output_y_c=params["output_y_c"],
                dim_args=dim_args,
                params=param_decls,
                c_type=c_type,
                w_c_type=self.w_dtype.c_type,
                r_c_type=self.r_dtype.c_type,
                seq_c_type=(self.sequence_lens_dtype or ScalarType.I64).c_type,
                zero_literal=zero_literal,
                one_literal=emitter.format_literal(self.dtype, 1),
                clip_literal=(
                    emitter.format_floating(self.clip, self.dtype)
                    if self.clip is not None
                    else emitter.format_literal(self.dtype, 0)
                ),
                use_clip=int(self.clip is not None and self.clip > 0),
                seq_length=seq_length,
                batch_size=batch_size,
                input_size=self.input_size,
                hidden_size=self.hidden_size,
                num_directions=self.num_directions,
                layout=layout,
                direction=self.direction,
                input_forget=self.input_forget,
                activation_functions=activation_functions,
                per_column_w=per_column_w,
                per_column_r=per_column_r,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = []
        if self.output_y is not None:
            y_shape = (
                self.seq_length,
                self.num_directions,
                self.batch_size,
                self.hidden_size,
            )
            outputs.append((self.output_y, y_shape, self.dtype))
        if self.output_y_h is not None:
            outputs.append(
                (
                    self.output_y_h,
                    (self.num_directions, self.batch_size, self.hidden_size),
                    self.dtype,
                )
            )
        if self.output_y_c is not None:
            outputs.append(
                (
                    self.output_y_c,
                    (self.num_directions, self.batch_size, self.hidden_size),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class AdamOp(RenderableOpBase):
    __io_inputs__ = (
        "rate",
        "timestep",
        "inputs",
        "gradients",
        "velocities",
        "accumulators",
    )
    __io_outputs__ = ("outputs", "velocity_outputs", "accumulator_outputs")
    rate: str
    timestep: str
    inputs: tuple[str, ...]
    gradients: tuple[str, ...]
    velocities: tuple[str, ...]
    accumulators: tuple[str, ...]
    outputs: tuple[str, ...]
    velocity_outputs: tuple[str, ...]
    accumulator_outputs: tuple[str, ...]
    rate_shape: tuple[int, ...]
    timestep_shape: tuple[int, ...]
    tensor_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    dtype: ScalarType
    rate_dtype: ScalarType
    timestep_dtype: ScalarType
    alpha: float
    beta: float
    epsilon: float
    norm_coefficient: float
    norm_coefficient_post: float

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def call_args(self) -> tuple[str, ...]:
        args = [self.rate, self.timestep]
        for index in range(len(self.inputs)):
            args.extend(
                [
                    self.inputs[index],
                    self.gradients[index],
                    self.velocities[index],
                    self.accumulators[index],
                    self.outputs[index],
                    self.velocity_outputs[index],
                    self.accumulator_outputs[index],
                ]
            )
        return tuple(args)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.outputs[0])
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("rate", self.rate),
                ("timestep", self.timestep),
                *((f"input{idx}", name) for idx, name in enumerate(self.inputs)),
                *((f"grad{idx}", name) for idx, name in enumerate(self.gradients)),
                *((f"vel{idx}", name) for idx, name in enumerate(self.velocities)),
                *((f"acc{idx}", name) for idx, name in enumerate(self.accumulators)),
                *((f"output{idx}", name) for idx, name in enumerate(self.outputs)),
                *(
                    (f"vel_output{idx}", name)
                    for idx, name in enumerate(self.velocity_outputs)
                ),
                *(
                    (f"acc_output{idx}", name)
                    for idx, name in enumerate(self.accumulator_outputs)
                ),
            ]
        )
        rate_suffix = emitter.param_array_suffix(
            self.rate_shape, emitter.dim_names_for(self.rate)
        )
        timestep_suffix = emitter.param_array_suffix(
            self.timestep_shape, emitter.dim_names_for(self.timestep)
        )
        param_specs = [
            (params["rate"], self.rate_dtype.c_type, rate_suffix, True),
            (
                params["timestep"],
                self.timestep_dtype.c_type,
                timestep_suffix,
                True,
            ),
        ]
        tensor_specs = []
        for idx, shape in enumerate(self.output_shapes):
            input_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.inputs[idx])
            )
            grad_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.gradients[idx])
            )
            vel_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.velocities[idx])
            )
            acc_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.accumulators[idx])
            )
            output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx], emitter.dim_names_for(self.outputs[idx])
            )
            vel_output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx],
                emitter.dim_names_for(self.velocity_outputs[idx]),
            )
            acc_output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx],
                emitter.dim_names_for(self.accumulator_outputs[idx]),
            )
            param_specs.extend(
                [
                    (params[f"input{idx}"], c_type, input_suffix, True),
                    (params[f"grad{idx}"], c_type, grad_suffix, True),
                    (params[f"vel{idx}"], c_type, vel_suffix, True),
                    (params[f"acc{idx}"], c_type, acc_suffix, True),
                    (params[f"output{idx}"], c_type, output_suffix, False),
                    (params[f"vel_output{idx}"], c_type, vel_output_suffix, False),
                    (params[f"acc_output{idx}"], c_type, acc_output_suffix, False),
                ]
            )
            output_dim_names = emitter.dim_names_for(self.outputs[idx])
            shape_exprs = CEmitterCompat.shape_dim_exprs(shape, output_dim_names)
            loop_vars = CEmitterCompat.loop_vars(shape)
            index_suffix = "".join(f"[{var}]" for var in loop_vars)
            tensor_specs.append(
                {
                    "shape": shape_exprs,
                    "loop_vars": loop_vars,
                    "input_expr": f"{params[f'input{idx}']}{index_suffix}",
                    "grad_expr": f"{params[f'grad{idx}']}{index_suffix}",
                    "vel_expr": f"{params[f'vel{idx}']}{index_suffix}",
                    "acc_expr": f"{params[f'acc{idx}']}{index_suffix}",
                    "output_expr": f"{params[f'output{idx}']}{index_suffix}",
                    "vel_output_expr": f"{params[f'vel_output{idx}']}{index_suffix}",
                    "acc_output_expr": f"{params[f'acc_output{idx}']}{index_suffix}",
                }
            )
        param_decls = emitter.build_param_decls(param_specs)
        rendered = (
            state.templates["adam"]
            .render(
                model_name=model.name,
                op_name=op_name,
                rate=params["rate"],
                timestep=params["timestep"],
                params=param_decls,
                c_type=c_type,
                one_literal=emitter.format_literal(self.dtype, 1),
                alpha_literal=emitter.format_floating(self.alpha, self.dtype),
                beta_literal=emitter.format_floating(self.beta, self.dtype),
                epsilon_literal=emitter.format_floating(self.epsilon, self.dtype),
                norm_coefficient_literal=emitter.format_floating(
                    self.norm_coefficient, self.dtype
                ),
                norm_coefficient_post_literal=emitter.format_floating(
                    self.norm_coefficient_post, self.dtype
                ),
                dtype=self.dtype,
                tensors=tensor_specs,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs = [
            (name, shape, self.dtype)
            for name, shape in zip(self.outputs, self.output_shapes)
        ]
        outputs.extend(
            (name, shape, self.dtype)
            for name, shape in zip(self.velocity_outputs, self.output_shapes)
        )
        outputs.extend(
            (name, shape, self.dtype)
            for name, shape in zip(self.accumulator_outputs, self.output_shapes)
        )
        return tuple(outputs)


@dataclass(frozen=True)
class AdagradOp(RenderableOpBase):
    __io_inputs__ = ("rate", "timestep", "inputs", "gradients", "accumulators")
    __io_outputs__ = ("outputs", "accumulator_outputs")
    rate: str
    timestep: str
    inputs: tuple[str, ...]
    gradients: tuple[str, ...]
    accumulators: tuple[str, ...]
    outputs: tuple[str, ...]
    accumulator_outputs: tuple[str, ...]
    rate_shape: tuple[int, ...]
    timestep_shape: tuple[int, ...]
    tensor_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    dtype: ScalarType
    rate_dtype: ScalarType
    timestep_dtype: ScalarType
    norm_coefficient: float
    epsilon: float
    decay_factor: float

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def call_args(self) -> tuple[str, ...]:
        args = [self.rate, self.timestep]
        for index in range(len(self.inputs)):
            args.extend(
                [
                    self.inputs[index],
                    self.gradients[index],
                    self.accumulators[index],
                    self.outputs[index],
                    self.accumulator_outputs[index],
                ]
            )
        return tuple(args)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.outputs[0])
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("rate", self.rate),
                ("timestep", self.timestep),
                *((f"input{idx}", name) for idx, name in enumerate(self.inputs)),
                *((f"grad{idx}", name) for idx, name in enumerate(self.gradients)),
                *((f"acc{idx}", name) for idx, name in enumerate(self.accumulators)),
                *((f"output{idx}", name) for idx, name in enumerate(self.outputs)),
                *(
                    (f"acc_output{idx}", name)
                    for idx, name in enumerate(self.accumulator_outputs)
                ),
            ]
        )
        rate_suffix = emitter.param_array_suffix(
            self.rate_shape, emitter.dim_names_for(self.rate)
        )
        timestep_suffix = emitter.param_array_suffix(
            self.timestep_shape, emitter.dim_names_for(self.timestep)
        )
        param_specs = [
            (params["rate"], self.rate_dtype.c_type, rate_suffix, True),
            (
                params["timestep"],
                self.timestep_dtype.c_type,
                timestep_suffix,
                True,
            ),
        ]
        tensor_specs = []
        for idx, shape in enumerate(self.output_shapes):
            input_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.inputs[idx])
            )
            grad_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.gradients[idx])
            )
            acc_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.accumulators[idx])
            )
            output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx], emitter.dim_names_for(self.outputs[idx])
            )
            acc_output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx],
                emitter.dim_names_for(self.accumulator_outputs[idx]),
            )
            param_specs.extend(
                [
                    (params[f"input{idx}"], c_type, input_suffix, True),
                    (params[f"grad{idx}"], c_type, grad_suffix, True),
                    (params[f"acc{idx}"], c_type, acc_suffix, True),
                    (params[f"output{idx}"], c_type, output_suffix, False),
                    (
                        params[f"acc_output{idx}"],
                        c_type,
                        acc_output_suffix,
                        False,
                    ),
                ]
            )
            output_dim_names = emitter.dim_names_for(self.outputs[idx])
            shape_exprs = CEmitterCompat.shape_dim_exprs(shape, output_dim_names)
            loop_vars = CEmitterCompat.loop_vars(shape)
            index_suffix = "".join(f"[{var}]" for var in loop_vars)
            tensor_specs.append(
                {
                    "shape": shape_exprs,
                    "loop_vars": loop_vars,
                    "input_expr": f"{params[f'input{idx}']}{index_suffix}",
                    "grad_expr": f"{params[f'grad{idx}']}{index_suffix}",
                    "acc_expr": f"{params[f'acc{idx}']}{index_suffix}",
                    "output_expr": f"{params[f'output{idx}']}{index_suffix}",
                    "acc_output_expr": f"{params[f'acc_output{idx}']}{index_suffix}",
                }
            )
        param_decls = emitter.build_param_decls(param_specs)
        rendered = (
            state.templates["adagrad"]
            .render(
                model_name=model.name,
                op_name=op_name,
                rate=params["rate"],
                timestep=params["timestep"],
                params=param_decls,
                c_type=c_type,
                one_literal=emitter.format_literal(self.dtype, 1),
                decay_factor_literal=emitter.format_floating(
                    self.decay_factor, self.dtype
                ),
                norm_coefficient_literal=emitter.format_floating(
                    self.norm_coefficient, self.dtype
                ),
                epsilon_literal=emitter.format_floating(self.epsilon, self.dtype),
                dtype=self.dtype,
                tensors=tensor_specs,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs = [
            (name, shape, self.dtype)
            for name, shape in zip(self.outputs, self.output_shapes)
        ]
        outputs.extend(
            (name, shape, self.dtype)
            for name, shape in zip(self.accumulator_outputs, self.output_shapes)
        )
        return tuple(outputs)


@dataclass(frozen=True)
class MomentumOp(RenderableOpBase):
    __io_inputs__ = ("rate", "timestep", "inputs", "gradients", "velocities")
    __io_outputs__ = ("outputs", "velocity_outputs")
    rate: str
    timestep: str
    inputs: tuple[str, ...]
    gradients: tuple[str, ...]
    velocities: tuple[str, ...]
    outputs: tuple[str, ...]
    velocity_outputs: tuple[str, ...]
    rate_shape: tuple[int, ...]
    timestep_shape: tuple[int, ...]
    tensor_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    dtype: ScalarType
    rate_dtype: ScalarType
    timestep_dtype: ScalarType
    norm_coefficient: float
    alpha: float
    beta: float
    mode: str

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def call_args(self) -> tuple[str, ...]:
        args = [self.rate, self.timestep]
        for index in range(len(self.inputs)):
            args.extend(
                [
                    self.inputs[index],
                    self.gradients[index],
                    self.velocities[index],
                    self.outputs[index],
                    self.velocity_outputs[index],
                ]
            )
        return tuple(args)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.outputs[0])
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("rate", self.rate),
                ("timestep", self.timestep),
                *((f"input{idx}", name) for idx, name in enumerate(self.inputs)),
                *((f"grad{idx}", name) for idx, name in enumerate(self.gradients)),
                *((f"vel{idx}", name) for idx, name in enumerate(self.velocities)),
                *((f"output{idx}", name) for idx, name in enumerate(self.outputs)),
                *(
                    (f"vel_output{idx}", name)
                    for idx, name in enumerate(self.velocity_outputs)
                ),
            ]
        )
        rate_suffix = emitter.param_array_suffix(
            self.rate_shape, emitter.dim_names_for(self.rate)
        )
        timestep_suffix = emitter.param_array_suffix(
            self.timestep_shape, emitter.dim_names_for(self.timestep)
        )
        param_specs = [
            (params["rate"], self.rate_dtype.c_type, rate_suffix, True),
            (
                params["timestep"],
                self.timestep_dtype.c_type,
                timestep_suffix,
                True,
            ),
        ]
        tensor_specs = []
        for idx, shape in enumerate(self.output_shapes):
            input_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.inputs[idx])
            )
            grad_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.gradients[idx])
            )
            vel_suffix = emitter.param_array_suffix(
                self.tensor_shapes[idx], emitter.dim_names_for(self.velocities[idx])
            )
            output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx], emitter.dim_names_for(self.outputs[idx])
            )
            vel_output_suffix = emitter.param_array_suffix(
                self.output_shapes[idx],
                emitter.dim_names_for(self.velocity_outputs[idx]),
            )
            param_specs.extend(
                [
                    (params[f"input{idx}"], c_type, input_suffix, True),
                    (params[f"grad{idx}"], c_type, grad_suffix, True),
                    (params[f"vel{idx}"], c_type, vel_suffix, True),
                    (params[f"output{idx}"], c_type, output_suffix, False),
                    (
                        params[f"vel_output{idx}"],
                        c_type,
                        vel_output_suffix,
                        False,
                    ),
                ]
            )
            output_dim_names = emitter.dim_names_for(self.outputs[idx])
            shape_exprs = CEmitterCompat.shape_dim_exprs(shape, output_dim_names)
            loop_vars = CEmitterCompat.loop_vars(shape)
            index_suffix = "".join(f"[{var}]" for var in loop_vars)
            tensor_specs.append(
                {
                    "shape": shape_exprs,
                    "loop_vars": loop_vars,
                    "input_expr": f"{params[f'input{idx}']}{index_suffix}",
                    "grad_expr": f"{params[f'grad{idx}']}{index_suffix}",
                    "vel_expr": f"{params[f'vel{idx}']}{index_suffix}",
                    "output_expr": f"{params[f'output{idx}']}{index_suffix}",
                    "vel_output_expr": f"{params[f'vel_output{idx}']}{index_suffix}",
                }
            )
        param_decls = emitter.build_param_decls(param_specs)
        rendered = (
            state.templates["momentum"]
            .render(
                model_name=model.name,
                op_name=op_name,
                rate=params["rate"],
                timestep=params["timestep"],
                params=param_decls,
                c_type=c_type,
                one_literal=emitter.format_literal(self.dtype, 1),
                norm_coefficient_literal=emitter.format_floating(
                    self.norm_coefficient, self.dtype
                ),
                alpha_literal=emitter.format_floating(self.alpha, self.dtype),
                beta_literal=emitter.format_floating(self.beta, self.dtype),
                mode=self.mode,
                tensors=tensor_specs,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs = [
            (name, shape, self.dtype)
            for name, shape in zip(self.outputs, self.output_shapes)
        ]
        outputs.extend(
            (name, shape, self.dtype)
            for name, shape in zip(self.velocity_outputs, self.output_shapes)
        )
        return tuple(outputs)


@dataclass(frozen=True)
class MaxPoolOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output", "indices")
    input0: str
    output: str
    indices: str | None
    batch: int
    channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    ceil_mode: bool
    storage_order: int
    dtype: ScalarType
    indices_dtype: ScalarType | None

    _INT_TYPES = frozenset(
        {ScalarType.I64, ScalarType.I32, ScalarType.I16, ScalarType.I8}
    )

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = set()
        if self.dtype.is_float:
            includes.add("#include <math.h>")
        if self.dtype in self._INT_TYPES:
            includes.add("#include <limits.h>")
        return includes

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        if self.indices_dtype is not None:
            return {self.indices_dtype}
        return set()

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        min_literal = output_dtype.min_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("output", self.output),
                ("indices", self.indices),
            ]
        )
        input_shape = (self.batch, self.channels, *self.in_spatial)
        output_shape = (self.batch, self.channels, *self.out_spatial)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_views(emitter, self).get("input0")
        )
        output_dim_names = emitter.dim_names_for(self.output)
        indices_c_type = (
            self.indices_dtype.c_type
            if self.indices is not None and self.indices_dtype is not None
            else None
        )
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        input_param = _viewed_input(
            emitter, self, "input0", params["input0"], c_type, input_shape
        )
        input_suffix = input_param.suffix
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        indices_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
                (
                    (
                        params["indices"],
                        indices_c_type or ScalarType.I64.c_type,
                        indices_suffix,
                        False,
                    )
                    if params["indices"]
                    else (None, "", "", False)
                ),
            ]
        )
        rendered = (
            state.templates["maxpool"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input_param.ref_at,
                output=params["output"],
                indices=params["indices"],
                params=param_decls,
                c_type=c_type,
                min_literal=min_literal,
                input_suffix=input_suffix,
                output_suffix=output_suffix,
                indices_suffix=indices_suffix,
                indices_c_type=indices_c_type,
                dtype=self.dtype,
                batch=input_shape_expr[0],
                channels=input_shape_expr[1],
                spatial_rank=self.spatial_rank,
                in_spatial=input_shape_expr[2:],
                out_spatial=output_shape_expr[2:],
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads=self.pads,
                dilations=self.dilations,
                ceil_mode=int(self.ceil_mode),
                storage_order=self.storage_order,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.channels, *self.out_spatial)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        shape = self.computed_output_shape(emitter)
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (self.output, shape, self.dtype)
        ]
        if self.indices is not None and self.indices_dtype is not None:
            outputs.append((self.indices, shape, self.indices_dtype))
        return tuple(outputs)


@dataclass(frozen=True)
class NhwcMaxPoolOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    batch: int
    channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    pads: tuple[int, ...]
    dilations: tuple[int, ...]
    ceil_mode: bool
    dtype: ScalarType

    _INT_TYPES = frozenset(
        {ScalarType.I64, ScalarType.I32, ScalarType.I16, ScalarType.I8}
    )

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = set()
        if self.dtype.is_float:
            includes.add("#include <math.h>")
        if self.dtype in self._INT_TYPES:
            includes.add("#include <limits.h>")
        return includes

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        min_literal = output_dtype.min_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        input_shape = (self.batch, *self.in_spatial, self.channels)
        output_shape = (self.batch, *self.out_spatial, self.channels)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), views.get("input0")
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["nhwc_maxpool"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_at=input0_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                min_literal=min_literal,
                dtype=self.dtype,
                batch=input_shape_expr[0],
                channels=input_shape_expr[-1],
                spatial_rank=self.spatial_rank,
                in_spatial=input_shape_expr[1:-1],
                out_spatial=output_shape_expr[1:-1],
                kernel_shape=self.kernel_shape,
                strides=self.strides,
                pads=self.pads,
                dilations=self.dilations,
                ceil_mode=int(self.ceil_mode),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, *self.out_spatial, self.channels)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        shape = self.computed_output_shape(emitter)
        return ((self.output, shape, self.dtype),)


@dataclass(frozen=True)
class MaxUnpoolOp(RenderableOpBase):
    __io_inputs__ = ("input0", "indices")
    __io_outputs__ = ("output",)
    input0: str
    indices: str
    output_shape: str | None
    output: str
    batch: int
    channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    inferred_out_spatial: tuple[int, ...]
    dtype: ScalarType
    indices_dtype: ScalarType

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        indices_c_type = self.indices_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("indices", self.indices),
                ("output", self.output),
            ]
        )
        input_shape = (self.batch, self.channels, *self.in_spatial)
        output_shape = (self.batch, self.channels, *self.out_spatial)
        input_suffix = emitter.param_array_suffix(input_shape)
        indices_suffix = emitter.param_array_suffix(input_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["indices"], indices_c_type, indices_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["maxunpool"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                indices=params["indices"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                zero_literal=output_dtype.zero_literal,
                indices_c_type=indices_c_type,
                dtype=self.dtype,
                batch=self.batch,
                channels=self.channels,
                spatial_rank=self.spatial_rank,
                in_spatial=self.in_spatial,
                out_spatial=self.out_spatial,
                inferred_out_spatial=self.inferred_out_spatial,
                input_suffix=input_suffix,
                indices_suffix=indices_suffix,
                output_suffix=output_suffix,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        shape = (self.batch, self.channels, *self.out_spatial)
        return ((self.output, shape, self.dtype),)


@dataclass(frozen=True)
class RoiAlignOp(RenderableOpBase):
    __io_inputs__ = ("input0", "rois", "batch_indices")
    __io_outputs__ = ("output",)
    input0: str
    rois: str
    batch_indices: str
    output: str
    num_rois: int
    channels: int
    input_height: int
    input_width: int
    output_height: int
    output_width: int
    sampling_ratio: int
    spatial_scale: float
    mode: str
    coordinate_transformation_mode: str
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("rois", self.rois),
                ("batch_indices", self.batch_indices),
                ("output", self.output),
            ]
        )
        input_shape = emitter.ctx_shape(self.input0)
        rois_shape = emitter.ctx_shape(self.rois)
        batch_indices_shape = emitter.ctx_shape(self.batch_indices)
        output_shape = emitter.ctx_shape(self.output)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input0"],
                    c_type,
                    emitter.param_array_suffix(input_shape),
                    True,
                ),
                (
                    params["rois"],
                    c_type,
                    emitter.param_array_suffix(rois_shape),
                    True,
                ),
                (
                    params["batch_indices"],
                    ScalarType.I64.c_type,
                    emitter.param_array_suffix(batch_indices_shape),
                    True,
                ),
                (
                    params["output"],
                    c_type,
                    emitter.param_array_suffix(output_shape),
                    False,
                ),
            ]
        )
        rendered = (
            state.templates["roi_align"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                input0=params["input0"],
                rois=params["rois"],
                batch_indices=params["batch_indices"],
                output=params["output"],
                c_type=c_type,
                dtype=self.dtype,
                num_rois=self.num_rois,
                channels=self.channels,
                input_height=self.input_height,
                input_width=self.input_width,
                output_height=self.output_height,
                output_width=self.output_width,
                sampling_ratio=self.sampling_ratio,
                spatial_scale=emitter.format_double(self.spatial_scale),
                mode=self.mode,
                coordinate_transformation_mode=self.coordinate_transformation_mode,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class CropAndResizeOp(RenderableOpBase):
    __io_inputs__ = ("x", "rois", "box_ind")
    __io_outputs__ = ("output",)
    x: str
    rois: str
    box_ind: str
    output: str
    num_rois: int
    channels: int
    input_height: int
    input_width: int
    output_height: int
    output_width: int
    extrapolation_value: float
    method: str

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        output_dtype = emitter.ctx_dtype(self.output)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("x", self.x),
                ("rois", self.rois),
                ("box_ind", self.box_ind),
                ("output", self.output),
            ]
        )
        x_shape = emitter.ctx_shape(self.x)
        rois_shape = emitter.ctx_shape(self.rois)
        box_ind_shape = emitter.ctx_shape(self.box_ind)
        output_shape = emitter.ctx_shape(self.output)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["x"],
                    c_type,
                    emitter.param_array_suffix(x_shape),
                    True,
                ),
                (
                    params["rois"],
                    c_type,
                    emitter.param_array_suffix(rois_shape),
                    True,
                ),
                (
                    params["box_ind"],
                    ScalarType.I32.c_type,
                    emitter.param_array_suffix(box_ind_shape),
                    True,
                ),
                (
                    params["output"],
                    c_type,
                    emitter.param_array_suffix(output_shape),
                    False,
                ),
            ]
        )
        rendered = (
            state.templates["crop_and_resize"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                x=params["x"],
                rois=params["rois"],
                box_ind=params["box_ind"],
                output=params["output"],
                c_type=c_type,
                num_rois=self.num_rois,
                channels=self.channels,
                input_height=self.input_height,
                input_width=self.input_width,
                output_height=self.output_height,
                output_width=self.output_width,
                extrapolation_value=emitter.format_double(self.extrapolation_value),
                method=self.method,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class AttnLSTMOp(RenderableOpBase):
    __io_inputs__ = (
        "input_x",
        "input_w",
        "input_r",
        "input_b",
        "input_sequence_lens",
        "input_initial_h",
        "input_initial_c",
        "input_qw",
        "input_mw",
        "input_v",
        "input_m",
        "input_memory_seq_lens",
        "input_aw",
    )
    __io_outputs__ = ("output_y", "output_y_h", "output_y_c")
    input_x: str
    input_w: str
    input_r: str
    input_b: str | None
    input_sequence_lens: str | None
    input_initial_h: str | None
    input_initial_c: str | None
    input_qw: str
    input_mw: str
    input_v: str
    input_m: str
    input_memory_seq_lens: str | None
    input_aw: str | None
    output_y: str | None
    output_y_h: str | None
    output_y_c: str | None
    seq_length: int
    batch_size: int
    input_only_size: int
    hidden_size: int
    attn_ctx_size: int
    attn_dim: int
    memory_depth: int
    memory_seq_length: int
    num_directions: int
    direction: str
    input_forget: int
    clip: float | None
    activation_kinds: tuple[int, ...]
    activation_alphas: tuple[float, ...]
    activation_betas: tuple[float, ...]
    dtype: ScalarType
    sequence_lens_dtype: ScalarType | None
    memory_seq_lens_dtype: ScalarType | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_ref = self.output_y or self.output_y_h or self.output_y_c
        output_dtype = emitter.ctx_dtype(output_ref)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        min_literal = output_dtype.min_literal

        io_pairs = [
            ("input_x", self.input_x),
            ("input_w", self.input_w),
            ("input_r", self.input_r),
            ("input_b", self.input_b),
            ("input_sequence_lens", self.input_sequence_lens),
            ("input_initial_h", self.input_initial_h),
            ("input_initial_c", self.input_initial_c),
            ("input_qw", self.input_qw),
            ("input_mw", self.input_mw),
            ("input_v", self.input_v),
            ("input_m", self.input_m),
            ("input_memory_seq_lens", self.input_memory_seq_lens),
            ("input_aw", self.input_aw),
            ("output_y", self.output_y),
            ("output_y_h", self.output_y_h),
            ("output_y_c", self.output_y_c),
        ]
        params = emitter.shared_param_map(io_pairs)

        def _shape(name: str | None) -> tuple[int, ...] | None:
            return emitter.ctx_shape(name) if name else None

        def _dim_names(name: str | None):
            return emitter.dim_names_for(name) if name else None

        def _suffix(name: str | None, shape):
            return (
                emitter.param_array_suffix(shape, _dim_names(name))
                if shape is not None
                else ""
            )

        x_shape = emitter.ctx_shape(self.input_x)
        w_shape = emitter.ctx_shape(self.input_w)
        r_shape = emitter.ctx_shape(self.input_r)
        b_shape = _shape(self.input_b)
        seq_shape = _shape(self.input_sequence_lens)
        h_shape_name = self.input_initial_h or self.output_y_h
        h_shape = _shape(h_shape_name)
        c_shape_name = self.input_initial_c or self.output_y_c
        c_shape = _shape(c_shape_name)
        qw_shape = emitter.ctx_shape(self.input_qw)
        mw_shape = emitter.ctx_shape(self.input_mw)
        v_shape = emitter.ctx_shape(self.input_v)
        m_shape = emitter.ctx_shape(self.input_m)
        mseq_shape = _shape(self.input_memory_seq_lens)
        aw_shape = _shape(self.input_aw)
        y_shape = _shape(self.output_y)

        seq_c_type = (self.sequence_lens_dtype or ScalarType.I32).c_type
        mseq_c_type = (self.memory_seq_lens_dtype or ScalarType.I32).c_type

        decls_list = [
            (params["input_x"], c_type, _suffix(self.input_x, x_shape), True),
            (params["input_w"], c_type, _suffix(self.input_w, w_shape), True),
            (params["input_r"], c_type, _suffix(self.input_r, r_shape), True),
            (
                (params["input_b"], c_type, _suffix(self.input_b, b_shape), True)
                if params["input_b"]
                else (None, "", "", True)
            ),
            (
                (
                    params["input_sequence_lens"],
                    seq_c_type,
                    _suffix(self.input_sequence_lens, seq_shape),
                    True,
                )
                if params["input_sequence_lens"]
                else (None, "", "", True)
            ),
            (
                (
                    params["input_initial_h"],
                    c_type,
                    _suffix(self.input_initial_h, h_shape),
                    True,
                )
                if params["input_initial_h"]
                else (None, "", "", True)
            ),
            (
                (
                    params["input_initial_c"],
                    c_type,
                    _suffix(self.input_initial_c, c_shape),
                    True,
                )
                if params["input_initial_c"]
                else (None, "", "", True)
            ),
            (params["input_qw"], c_type, _suffix(self.input_qw, qw_shape), True),
            (params["input_mw"], c_type, _suffix(self.input_mw, mw_shape), True),
            (params["input_v"], c_type, _suffix(self.input_v, v_shape), True),
            (params["input_m"], c_type, _suffix(self.input_m, m_shape), True),
            (
                (
                    params["input_memory_seq_lens"],
                    mseq_c_type,
                    _suffix(self.input_memory_seq_lens, mseq_shape),
                    True,
                )
                if params["input_memory_seq_lens"]
                else (None, "", "", True)
            ),
            (
                (params["input_aw"], c_type, _suffix(self.input_aw, aw_shape), True)
                if params["input_aw"]
                else (None, "", "", True)
            ),
            (
                (params["output_y"], c_type, _suffix(self.output_y, y_shape), False)
                if params["output_y"]
                else (None, "", "", False)
            ),
            (
                (params["output_y_h"], c_type, _suffix(self.output_y_h, h_shape), False)
                if params["output_y_h"]
                else (None, "", "", False)
            ),
            (
                (params["output_y_c"], c_type, _suffix(self.output_y_c, c_shape), False)
                if params["output_y_c"]
                else (None, "", "", False)
            ),
        ]
        param_decls = emitter.build_param_decls(decls_list)

        activation_functions = tuple(
            emitter.rnn_activation_function_name(kind, alpha, beta, self.dtype)
            for kind, alpha, beta in zip(
                self.activation_kinds, self.activation_alphas, self.activation_betas
            )
        )

        x_dim_names = emitter.dim_names_for(self.input_x)
        x_dims = CEmitterCompat.shape_dim_exprs(x_shape, x_dim_names)
        seq_length = x_dims[0]
        batch_size = x_dims[1]

        rendered = (
            state.templates["attn_lstm"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                min_literal=min_literal,
                input_x=params["input_x"],
                input_w=params["input_w"],
                input_r=params["input_r"],
                input_b=params["input_b"],
                input_sequence_lens=params["input_sequence_lens"],
                input_initial_h=params["input_initial_h"],
                input_initial_c=params["input_initial_c"],
                input_qw=params["input_qw"],
                input_mw=params["input_mw"],
                input_v=params["input_v"],
                input_m=params["input_m"],
                input_memory_seq_lens=params["input_memory_seq_lens"],
                input_aw=params["input_aw"],
                output_y=params["output_y"],
                output_y_h=params["output_y_h"],
                output_y_c=params["output_y_c"],
                seq_length=seq_length,
                batch_size=batch_size,
                input_only_size=self.input_only_size,
                hidden_size=self.hidden_size,
                attn_ctx_size=self.attn_ctx_size,
                attn_dim=self.attn_dim,
                memory_depth=self.memory_depth,
                memory_seq_length=self.memory_seq_length,
                num_directions=self.num_directions,
                direction=self.direction,
                input_forget=self.input_forget,
                activation_functions=activation_functions,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = []
        if self.output_y is not None:
            outputs.append(
                (
                    self.output_y,
                    (
                        self.seq_length,
                        self.num_directions,
                        self.batch_size,
                        self.hidden_size,
                    ),
                    self.dtype,
                )
            )
        if self.output_y_h is not None:
            outputs.append(
                (
                    self.output_y_h,
                    (self.num_directions, self.batch_size, self.hidden_size),
                    self.dtype,
                )
            )
        if self.output_y_c is not None:
            outputs.append(
                (
                    self.output_y_c,
                    (self.num_directions, self.batch_size, self.hidden_size),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class DecoderMaskedMHAOp(RenderableOpBase):
    __io_inputs__ = (
        "query",
        "key",
        "value",
        "mask_index",
        "attn_bias",
        "past_key",
        "past_value",
        "past_seq_len_input",
    )
    __io_outputs__ = ("output", "present_key", "present_value", "qk_output")
    query: str
    key: str
    value: str
    mask_index: str
    attn_bias: str | None
    past_key: str | None
    past_value: str | None
    past_seq_len_input: str | None
    output: str
    present_key: str | None
    present_value: str | None
    qk_output: str | None
    batch: int
    num_heads: int
    head_size: int
    hidden_size: int
    is_self_attn: bool
    kv_seq: int
    total_seq: int
    mask_filter_value: float
    scale_value: float
    output_qk: bool
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = self.dtype.c_type
        zero_literal = self.dtype.zero_literal
        min_literal = self.dtype.min_literal

        io_pairs = [
            ("query", self.query),
            ("key", self.key),
            ("value", self.value),
            ("mask_index", self.mask_index),
            ("attn_bias", self.attn_bias),
            ("past_key", self.past_key),
            ("past_value", self.past_value),
            ("past_seq_len_input", self.past_seq_len_input),
            ("output", self.output),
            ("present_key", self.present_key),
            ("present_value", self.present_value),
            ("qk_output", self.qk_output),
        ]
        params = emitter.shared_param_map(io_pairs)

        def _shape(name: str | None):
            return emitter.ctx_shape(name) if name else None

        def _suffix(name: str | None, shape):
            return (
                emitter.param_array_suffix(shape, emitter.dim_names_for(name))
                if (name and shape is not None)
                else ""
            )

        q_shape = emitter.ctx_shape(self.query)
        key_shape = emitter.ctx_shape(self.key)
        val_shape = emitter.ctx_shape(self.value)
        mask_shape = emitter.ctx_shape(self.mask_index)
        bias_shape = _shape(self.attn_bias)
        past_key_shape = _shape(self.past_key)
        past_val_shape = _shape(self.past_value)
        psl_shape = _shape(self.past_seq_len_input)
        out_shape = emitter.ctx_shape(self.output)
        pk_shape = _shape(self.present_key)
        pv_shape = _shape(self.present_value)
        qk_shape = _shape(self.qk_output)

        decls = [
            (params["query"], c_type, _suffix(self.query, q_shape), True),
            (params["key"], c_type, _suffix(self.key, key_shape), True),
            (params["value"], c_type, _suffix(self.value, val_shape), True),
            (
                params["mask_index"],
                "int32_t",
                _suffix(self.mask_index, mask_shape),
                True,
            ),
            (
                (params["attn_bias"], c_type, _suffix(self.attn_bias, bias_shape), True)
                if params["attn_bias"]
                else (None, "", "", True)
            ),
            (
                (
                    params["past_key"],
                    c_type,
                    _suffix(self.past_key, past_key_shape),
                    True,
                )
                if params["past_key"]
                else (None, "", "", True)
            ),
            (
                (
                    params["past_value"],
                    c_type,
                    _suffix(self.past_value, past_val_shape),
                    True,
                )
                if params["past_value"]
                else (None, "", "", True)
            ),
            (
                (
                    params["past_seq_len_input"],
                    "int32_t",
                    _suffix(self.past_seq_len_input, psl_shape),
                    True,
                )
                if params["past_seq_len_input"]
                else (None, "", "", True)
            ),
            (params["output"], c_type, _suffix(self.output, out_shape), False),
            (
                (
                    params["present_key"],
                    c_type,
                    _suffix(self.present_key, pk_shape),
                    False,
                )
                if params["present_key"]
                else (None, "", "", False)
            ),
            (
                (
                    params["present_value"],
                    c_type,
                    _suffix(self.present_value, pv_shape),
                    False,
                )
                if params["present_value"]
                else (None, "", "", False)
            ),
            (
                (params["qk_output"], c_type, _suffix(self.qk_output, qk_shape), False)
                if params["qk_output"]
                else (None, "", "", False)
            ),
        ]
        param_decls = emitter.build_param_decls(decls)

        rendered = (
            state.templates["decoder_masked_mha"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                min_literal=min_literal,
                scale_literal=emitter.format_floating(self.scale_value, self.dtype),
                mask_filter_literal=emitter.format_floating(
                    self.mask_filter_value, self.dtype
                ),
                query=params["query"],
                key=params["key"],
                value=params["value"],
                mask_index=params["mask_index"],
                attn_bias=params["attn_bias"],
                past_key=params["past_key"],
                past_value=params["past_value"],
                past_seq_len_input=params["past_seq_len_input"],
                output=params["output"],
                present_key=params["present_key"],
                present_value=params["present_value"],
                qk_output=params["qk_output"],
                batch=self.batch,
                num_heads=self.num_heads,
                head_size=self.head_size,
                is_self_attn=int(self.is_self_attn),
                kv_seq=self.kv_seq,
                total_seq=self.total_seq,
                static_total_seq=self.total_seq,
                output_qk=int(self.output_qk),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = []
        outputs.append((self.output, (self.batch, 1, self.hidden_size), self.dtype))
        if self.present_key is not None:
            outputs.append(
                (
                    self.present_key,
                    (self.batch, self.num_heads, self.total_seq, self.head_size),
                    self.dtype,
                )
            )
        if self.present_value is not None:
            outputs.append(
                (
                    self.present_value,
                    (self.batch, self.num_heads, self.total_seq, self.head_size),
                    self.dtype,
                )
            )
        if self.qk_output is not None:
            outputs.append(
                (
                    self.qk_output,
                    (self.batch, self.num_heads, 1, self.kv_seq),
                    self.dtype,
                )
            )
        return tuple(outputs)


@dataclass(frozen=True)
class MoEOp(RenderableOpBase):
    __io_inputs__ = (
        "input",
        "router_probs",
        "fc1_w",
        "fc1_bias",
        "fc2_w",
        "fc2_bias",
    )
    __io_outputs__ = ("output",)
    input: str
    router_probs: str
    fc1_w: str
    fc1_bias: str | None
    fc2_w: str
    fc2_bias: str | None
    output: str
    batch: int
    model_dim: int
    num_experts: int
    k: int
    fc1_out_size: int
    fc2_in_size: int
    normalize_routing_weights: int
    activation_beta: float
    dtype: ScalarType
    activation: str = "swiglu"
    # Expert weights are declared as [E, out, in], the layout ORT reads them in;
    # otherwise they are declared [E, in, out] and viewed as [E][out][in].
    weights_out_in: bool = False

    _ACTIVATION_FUNCTIONS = {
        "relu": (ScalarFunction.RELU, ()),
        # ORT's MoE uses the tanh approximation of GELU.
        "gelu": (ScalarFunction.GELU_TANH, ()),
        "silu": (ScalarFunction.SWISH, (1.0,)),
    }

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = self.dtype.c_type
        zero_literal = self.dtype.zero_literal
        min_literal = self.dtype.min_literal
        activation_fn = None
        if self.activation in self._ACTIVATION_FUNCTIONS:
            function, function_params = self._ACTIVATION_FUNCTIONS[self.activation]
            activation_fn = emitter.scalar_fn(
                function, self.dtype, params=function_params
            )

        io_pairs = [
            ("input", self.input),
            ("router_probs", self.router_probs),
            ("fc1_w", self.fc1_w),
            ("fc1_bias", self.fc1_bias),
            ("fc2_w", self.fc2_w),
            ("fc2_bias", self.fc2_bias),
            ("output", self.output),
        ]
        params = emitter.shared_param_map(io_pairs)

        def _shape(name):
            return emitter.ctx_shape(name) if name else None

        def _suffix(name, shape):
            return (
                emitter.param_array_suffix(shape, emitter.dim_names_for(name))
                if (name and shape is not None)
                else ""
            )

        inp_shape = emitter.ctx_shape(self.input)
        router_shape = emitter.ctx_shape(self.router_probs)
        fc1_shape = emitter.ctx_shape(self.fc1_w)
        fc1b_shape = _shape(self.fc1_bias)
        fc2_shape = emitter.ctx_shape(self.fc2_w)
        fc2b_shape = _shape(self.fc2_bias)
        out_shape = emitter.ctx_shape(self.output)

        decls = [
            (params["input"], c_type, _suffix(self.input, inp_shape), True),
            (
                params["router_probs"],
                c_type,
                _suffix(self.router_probs, router_shape),
                True,
            ),
            (params["fc1_w"], c_type, _suffix(self.fc1_w, fc1_shape), True),
            (
                (params["fc1_bias"], c_type, _suffix(self.fc1_bias, fc1b_shape), True)
                if params["fc1_bias"]
                else (None, "", "", True)
            ),
            (params["fc2_w"], c_type, _suffix(self.fc2_w, fc2_shape), True),
            (
                (params["fc2_bias"], c_type, _suffix(self.fc2_bias, fc2b_shape), True)
                if params["fc2_bias"]
                else (None, "", "", True)
            ),
            (params["output"], c_type, _suffix(self.output, out_shape), False),
        ]
        param_decls = emitter.build_param_decls(decls)

        rendered = (
            state.templates["moe"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                c_type=c_type,
                zero_literal=zero_literal,
                min_literal=min_literal,
                beta_literal=emitter.format_floating(self.activation_beta, self.dtype),
                input=params["input"],
                router_probs=params["router_probs"],
                fc1_w=params["fc1_w"],
                fc1_bias=params["fc1_bias"],
                fc2_w=params["fc2_w"],
                fc2_bias=params["fc2_bias"],
                output=params["output"],
                batch=self.batch,
                model_dim=self.model_dim,
                num_experts=self.num_experts,
                k=self.k,
                fc1_out_size=self.fc1_out_size,
                fc2_in_size=self.fc2_in_size,
                normalize_routing_weights=self.normalize_routing_weights,
                activation=self.activation,
                activation_fn=activation_fn,
                weights_out_in=self.weights_out_in,
                exp_fn=emitter.scalar_fn(ScalarFunction.EXP, self.dtype),
                max_fn=emitter.scalar_fn(ScalarFunction.MAXIMUM, self.dtype),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return ((self.output, (self.batch, self.model_dim), self.dtype),)


@dataclass(frozen=True)
class SparseToDenseMatMulOp(RenderableOpBase):
    """com.microsoft::SparseToDenseMatMul with A passed as COO values/indices."""

    __io_inputs__ = ("values", "indices", "input_b")
    __io_outputs__ = ("output",)
    values: str
    indices: str
    input_b: str
    output: str
    m: int
    k: int
    n: int
    trans_a: bool
    trans_b: bool
    alpha: float
    dtype: ScalarType

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("values", self.values),
                ("indices", self.indices),
                ("input_b", self.input_b),
                ("output", self.output),
            ]
        )

        def _suffix(name: str) -> str:
            return emitter.param_array_suffix(
                emitter.ctx_shape(name), emitter.dim_names_for(name)
            )

        param_decls = emitter.build_param_decls(
            [
                (params["values"], self.dtype.c_type, _suffix(self.values), True),
                (
                    params["indices"],
                    ScalarType.I64.c_type,
                    _suffix(self.indices),
                    True,
                ),
                (params["input_b"], self.dtype.c_type, _suffix(self.input_b), True),
                (params["output"], self.dtype.c_type, _suffix(self.output), False),
            ]
        )
        nnz = emitter.dim_names_for(self.values).get(0)
        if nnz is None:
            nnz = str(emitter.ctx_shape(self.values)[0])
        scale = (
            emitter.format_floating(self.alpha, self.dtype)
            if self.alpha != 1.0
            else None
        )
        rendered = (
            state.templates["sparse_to_dense_matmul"]
            .render(
                op_name=op_name,
                dim_args=emitter.dim_args_str(),
                params=param_decls,
                values=params["values"],
                indices=params["indices"],
                input_b=params["input_b"],
                output=params["output"],
                c_type=self.dtype.c_type,
                zero_literal=self.dtype.zero_literal,
                nnz=nnz,
                m=self.m,
                k=self.k,
                n=self.n,
                trans_a=self.trans_a,
                trans_b=self.trans_b,
                scale=scale,
                # A long output row is summed element by element instead of
                # in a local array on the stack (--large-temp-threshold).
                row_in_local_array=self.n > 0
                and emitter.fits_on_stack(self.n * self.dtype.np_dtype.itemsize),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return ((self.output, (self.m, self.n), self.dtype),)


@dataclass(frozen=True)
class QMoEOp(RenderableOpBase):
    """com.microsoft::QMoE contrib operator.

    Quantized Mixture-of-Experts with INT8 expert weights and per-row scale
    factors.  Router selection is based on router_probs; routing weights come
    from the separate router_weights input when provided.
    """

    __io_inputs__ = (
        "input",
        "router_probs",
        "fc1_w",
        "fc1_scales",
        "fc1_bias",
        "fc2_w",
        "fc2_scales",
        "fc2_bias",
        "router_weights",
    )
    __io_outputs__ = ("output",)
    input: str
    router_probs: str
    fc1_w: str
    fc1_scales: str
    fc1_bias: str | None
    fc2_w: str
    fc2_scales: str
    fc2_bias: str | None
    router_weights: str | None
    output: str
    batch: int
    model_dim: int
    num_experts: int
    k: int
    fc1_out_size: int
    fc2_in_size: int
    normalize_routing_weights: int
    activation_beta: float
    dtype: ScalarType
    weight_dtype: ScalarType
    scale_dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = self.dtype.c_type
        min_literal = self.dtype.min_literal
        zero_literal = self.dtype.zero_literal
        acc_type = self.scale_dtype.c_type
        weight_c_type = self.weight_dtype.c_type

        io_pairs = [
            ("input", self.input),
            ("router_probs", self.router_probs),
            ("fc1_w", self.fc1_w),
            ("fc1_scales", self.fc1_scales),
            ("fc1_bias", self.fc1_bias),
            ("fc2_w", self.fc2_w),
            ("fc2_scales", self.fc2_scales),
            ("fc2_bias", self.fc2_bias),
            ("router_weights", self.router_weights),
            ("output", self.output),
        ]
        params = emitter.shared_param_map(io_pairs)

        def _shape(name: str | None) -> tuple[int, ...] | None:
            return emitter.ctx_shape(name) if name else None

        def _suffix(
            name: str | None, shape: tuple[int, ...] | None, dtype_hint: ScalarType
        ) -> str:
            return (
                emitter.param_array_suffix(
                    shape, emitter.dim_names_for(name), dtype=dtype_hint
                )
                if (name and shape is not None)
                else ""
            )

        inp_shape = emitter.ctx_shape(self.input)
        router_shape = emitter.ctx_shape(self.router_probs)
        fc1_w_shape = emitter.ctx_shape(self.fc1_w)
        fc1_s_shape = emitter.ctx_shape(self.fc1_scales)
        fc1b_shape = _shape(self.fc1_bias)
        fc2_w_shape = emitter.ctx_shape(self.fc2_w)
        fc2_s_shape = emitter.ctx_shape(self.fc2_scales)
        fc2b_shape = _shape(self.fc2_bias)
        rw_shape = _shape(self.router_weights)
        out_shape = emitter.ctx_shape(self.output)

        decls = [
            (params["input"], c_type, _suffix(self.input, inp_shape, self.dtype), True),
            (
                params["router_probs"],
                c_type,
                _suffix(self.router_probs, router_shape, self.dtype),
                True,
            ),
            (
                params["fc1_w"],
                weight_c_type,
                _suffix(self.fc1_w, fc1_w_shape, self.weight_dtype),
                True,
            ),
            (
                params["fc1_scales"],
                acc_type,
                _suffix(self.fc1_scales, fc1_s_shape, self.scale_dtype),
                True,
            ),
            (
                (
                    params["fc1_bias"],
                    c_type,
                    _suffix(self.fc1_bias, fc1b_shape, self.dtype),
                    True,
                )
                if params["fc1_bias"]
                else (None, "", "", True)
            ),
            (
                params["fc2_w"],
                weight_c_type,
                _suffix(self.fc2_w, fc2_w_shape, self.weight_dtype),
                True,
            ),
            (
                params["fc2_scales"],
                acc_type,
                _suffix(self.fc2_scales, fc2_s_shape, self.scale_dtype),
                True,
            ),
            (
                (
                    params["fc2_bias"],
                    c_type,
                    _suffix(self.fc2_bias, fc2b_shape, self.dtype),
                    True,
                )
                if params["fc2_bias"]
                else (None, "", "", True)
            ),
            (
                (
                    params["router_weights"],
                    c_type,
                    _suffix(self.router_weights, rw_shape, self.dtype),
                    True,
                )
                if params["router_weights"]
                else (None, "", "", True)
            ),
            (
                params["output"],
                c_type,
                _suffix(self.output, out_shape, self.dtype),
                False,
            ),
        ]
        param_decls = emitter.build_param_decls(decls)

        beta_literal = emitter.format_floating(self.activation_beta, self.scale_dtype)

        rendered = (
            state.templates["qmoe"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                c_type=c_type,
                acc_type=acc_type,
                zero_literal=zero_literal,
                min_literal=min_literal,
                beta_literal=beta_literal,
                input=params["input"],
                router_probs=params["router_probs"],
                fc1_w=params["fc1_w"],
                fc1_scales=params["fc1_scales"],
                fc1_bias=params["fc1_bias"],
                fc2_w=params["fc2_w"],
                fc2_scales=params["fc2_scales"],
                fc2_bias=params["fc2_bias"],
                router_weights=params["router_weights"],
                output=params["output"],
                batch=self.batch,
                model_dim=self.model_dim,
                num_experts=self.num_experts,
                k=self.k,
                fc1_out_size=self.fc1_out_size,
                fc2_in_size=self.fc2_in_size,
                normalize_routing_weights=self.normalize_routing_weights,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return ((self.output, (self.batch, self.model_dim), self.dtype),)
