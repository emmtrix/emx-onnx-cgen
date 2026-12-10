from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from shared.scalar_functions import ScalarFunction
from shared.scalar_types import ScalarType

from ..helper_calls import (
    Constant,
    HelperArgument,
    HelperCall,
    InputElement,
    MinusMaximum,
    OneOf,
    SumOfExpMinusMaximum,
    SumOfTerms,
)

from ..op_base import CEmitterCompat, Emitter, EmitContext, ReduceOpBase
from ..op_context import OpContext
from ..tensor_param import TensorParam
from ..tensor_view import input_views, seen_shape

from ...errors import CodegenError


_ELEMENT = "an element of input 0 of {op_type}"
_RUNNING = "the running {name} and an element of input 0 of {{op_type}}"
_SUM = "the sum of {term} over the reduced elements x of input 0 of {{op_type}}"


@dataclass(frozen=True)
class ReduceOp(ReduceOpBase):
    __io_inputs__ = ("input0", "axes_input")
    input0: str
    output: str
    axes: tuple[int, ...]
    axes_input: str | None
    keepdims: bool
    noop_with_empty_axes: bool
    reduce_kind: str
    reduce_count: int | None

    _INT_TYPES = frozenset(
        {ScalarType.I64, ScalarType.I32, ScalarType.I16, ScalarType.I8}
    )

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = set()
        if self.axes_input is not None:
            includes.add("#include <stdbool.h>")
        if self.reduce_kind in {"l1", "l2", "logsum", "logsumexp"}:
            includes.add("#include <math.h>")
        if self.reduce_kind in {"min", "max"}:
            output_dtype = ctx.dtype(self.output)
            if output_dtype.is_float:
                includes.add("#include <math.h>")
            if output_dtype in self._INT_TYPES:
                includes.add("#include <limits.h>")
        return includes

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        if self.axes_input is None:
            axes = self.normalize_axes(self.axes, len(input_shape))
            output_shape = self.reduced_shape(input_shape, axes, keepdims=self.keepdims)
        else:
            axes = self.axes
            output_shape = ctx.shape(self.output)
        ctx.set_shape(self.output, output_shape)
        ctx.set_derived(self, "axes", axes)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        """The helpers of the kernel (CEmitter._render_reduce_like_op): abs
        gets an element, sqrt and log the sum over the reduced elements, the
        maximum and minimum the running value and an element. It adds in the
        accumulation type for constant axes and in the output type
        otherwise."""
        output_dtype = emitter.ctx_dtype(self.output)
        dtype = (
            emitter.accumulation_dtype(output_dtype)
            if self.axes_input is None
            else output_dtype
        )
        element = (InputElement((0,)),)
        if self.reduce_kind == "l1":
            return (HelperCall(ScalarFunction.ABS, dtype, element, _ELEMENT),)
        if self.reduce_kind in ("max", "min"):
            function = (
                ScalarFunction.MAX_OR_NAN
                if self.reduce_kind == "max"
                else ScalarFunction.MIN_OR_NAN
            )
            name = "maximum" if self.reduce_kind == "max" else "minimum"
            return (
                HelperCall(
                    function,
                    dtype,
                    (self._running_extremum(dtype), *element),
                    _RUNNING.format(name=name),
                ),
            )
        if not dtype.is_float:
            return ()
        limit = float(np.finfo(dtype.np_dtype).max)
        count = self.reduce_count if self.axes_input is None else None

        def sum_of(term: str, power: float = 1.0) -> tuple[HelperArgument, ...]:
            return (SumOfTerms(count, term, limit, power=power),)

        if self.reduce_kind == "l2":
            return (
                HelperCall(
                    ScalarFunction.SQRT,
                    dtype,
                    sum_of("power", 2.0),
                    _SUM.format(term="x^2"),
                ),
            )
        if self.reduce_kind == "logsum":
            return (
                HelperCall(
                    ScalarFunction.LOG, dtype, sum_of("x"), _SUM.format(term="x")
                ),
            )
        if self.reduce_kind == "logsumexp":
            return (
                HelperCall(
                    ScalarFunction.MAXIMUM,
                    dtype,
                    (self._running_extremum(dtype), *element),
                    _RUNNING.format(name="maximum"),
                ),
                HelperCall(
                    ScalarFunction.EXP,
                    dtype,
                    (MinusMaximum(),),
                    "x - max(x), x an element of input 0 of {op_type} and max(x) "
                    "the maximum over the reduced elements",
                ),
                HelperCall(
                    ScalarFunction.LOG,
                    dtype,
                    (SumOfExpMinusMaximum(count),),
                    _SUM.format(term="exp(x - max(x))"),
                ),
            )
        return ()

    def _running_extremum(self, dtype: ScalarType) -> HelperArgument:
        """The running maximum (minimum): it starts at the first reduced
        element, or at the bound of the type (-inf, the smallest integer)
        if the reduction is empty or has dynamic axes."""
        element = InputElement((0,))
        if self.axes_input is None and self.reduce_count:
            return element
        if dtype.is_float:
            low, high = -math.inf, math.inf
        elif dtype == ScalarType.BOOL:
            low, high = 0.0, 1.0
        else:
            info = np.iinfo(dtype.np_dtype)
            low, high = float(info.min), float(info.max)
        start = high if self.reduce_kind == "min" else low
        return OneOf((Constant(start), element))

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, emitter.ctx_shape(self.input0)),)


@dataclass(frozen=True)
class DetOp(ReduceOpBase):
    __scalar_rank0__ = True
    input0: str
    output: str

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        if len(input_shape) < 2:
            raise CodegenError(f"Det expects rank >= 2 input, got shape {input_shape}")
        if input_shape[-1] != input_shape[-2]:
            raise CodegenError(f"Det expects square matrices, got shape {input_shape}")
        ctx.set_shape(self.output, input_shape[:-2])

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        view = input_views(emitter, self).get("input0")
        input_shape_raw = seen_shape(emitter.ctx_shape(self.input0), view)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        if input_dtype != output_dtype:
            raise CodegenError(
                f"Det expects matching input/output dtypes, got {input_dtype.onnx_name} and {output_dtype.onnx_name}"
            )
        matrix_dim = input_shape_raw[-1]
        if matrix_dim < 0:
            raise CodegenError("Det requires a static matrix dimension")
        batch_shape = input_shape_raw[:-2]
        batch_shape_codegen = (
            CEmitterCompat.codegen_shape(batch_shape) if batch_shape else ()
        )
        batch_loop_vars = (
            CEmitterCompat.loop_vars(batch_shape_codegen) if batch_shape else ()
        )
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = TensorParam(
            params["input0"],
            input_dtype.c_type,
            emitter.param_array_suffix(emitter.ctx_shape(self.input0)),
            False,
            view=view,
        )
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                output_param.decl_spec(),
            ]
        )
        rendered = (
            state.templates["det"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                c_type=input_dtype.c_type,
                matrix_dim=matrix_dim,
                batch_shape=batch_shape_codegen,
                batch_loop_vars=batch_loop_vars,
                input_ref=input_param.ref_at((*batch_loop_vars, "r0", "c0")),
                output_ref=output_param.ref_at(batch_loop_vars),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class InverseOp(ReduceOpBase):
    input0: str
    output: str

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        if len(input_shape) < 2:
            raise CodegenError(
                f"Inverse expects rank >= 2 input, got shape {input_shape}"
            )
        if input_shape[-1] != input_shape[-2]:
            raise CodegenError(
                f"Inverse expects square matrices, got shape {input_shape}"
            )
        ctx.set_shape(self.output, input_shape)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        view = input_views(emitter, self).get("input0")
        input_shape_raw = seen_shape(emitter.ctx_shape(self.input0), view)
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        if input_dtype != output_dtype:
            raise CodegenError(
                f"Inverse expects matching input/output dtypes, got {input_dtype.onnx_name} and {output_dtype.onnx_name}"
            )
        matrix_dim = input_shape_raw[-1]
        if matrix_dim < 0:
            raise CodegenError("Inverse requires a static matrix dimension")
        batch_shape = input_shape_raw[:-2]
        batch_shape_codegen = CEmitterCompat.codegen_shape(batch_shape)
        batch_loop_vars = CEmitterCompat.loop_vars(batch_shape_codegen)
        batch_index_expr = (
            "".join(f"[{var}]" for var in batch_loop_vars) if batch_shape else ""
        )
        # Use float32 for f16/bf16/f64 to match ORT's implementation behavior.
        compute_type = (
            "float"
            if input_dtype in {ScalarType.F16, ScalarType.BF16, ScalarType.F64}
            else input_dtype.c_type
        )
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = TensorParam(
            params["input0"],
            input_dtype.c_type,
            emitter.param_array_suffix(emitter.ctx_shape(self.input0)),
            False,
            view=view,
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["inverse"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                output=params["output"],
                c_type=input_dtype.c_type,
                compute_type=compute_type,
                matrix_dim=matrix_dim,
                batch_shape=batch_shape_codegen,
                batch_loop_vars=batch_loop_vars,
                input_ref=input_param.ref_at(
                    (*(batch_loop_vars if batch_shape else ()), "r0", "c0")
                ),
                batch_index_expr=batch_index_expr,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class CDistOp(ReduceOpBase):
    """Pairwise distance computation between two sets of vectors (com.microsoft::CDist)."""

    __io_inputs__ = ("input_a", "input_b")

    input_a: str
    input_b: str
    output: str
    metric: str  # "euclidean" or "sqeuclidean"

    def required_includes(self, ctx: OpContext) -> set[str]:
        if self.metric == "euclidean":
            return {"#include <math.h>"}
        return set()

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input_a)
        ctx.dtype(self.input_b)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        shape_a = ctx.shape(self.input_a)  # [M, K]
        shape_b = ctx.shape(self.input_b)  # [N, K]
        ctx.set_shape(self.output, (shape_a[0], shape_b[0]))  # [M, N]

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input_a", "input_b")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        views = input_views(emitter, self)
        shape_a = seen_shape(emitter.ctx_shape(self.input_a), views.get("input_a"))
        shape_b = seen_shape(emitter.ctx_shape(self.input_b), views.get("input_b"))
        output_shape = emitter.ctx_shape(self.output)  # [M, N]
        dtype_a = emitter.ctx_dtype(self.input_a)
        dtype_b = emitter.ctx_dtype(self.input_b)
        output_dtype = emitter.ctx_dtype(self.output)
        if shape_a[1] < 0 or shape_b[0] < 0 or shape_b[1] < 0 or shape_a[0] < 0:
            raise CodegenError(
                "CDist requires static shapes; export with static shapes"
            )
        compute_type = dtype_a.c_type
        sqrt_fn = "sqrtf" if dtype_a == ScalarType.F32 else "sqrt"
        params = emitter.shared_param_map(
            [
                ("input_a", self.input_a),
                ("input_b", self.input_b),
                ("output", self.output),
            ]
        )
        param_a, param_b = (
            TensorParam(
                params[field],
                dtype.c_type,
                emitter.param_array_suffix(emitter.ctx_shape(tensor)),
                False,
                view=views.get(field),
            )
            for field, tensor, dtype in (
                ("input_a", self.input_a, dtype_a),
                ("input_b", self.input_b, dtype_b),
            )
        )
        suffix_out = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                param_a.decl_spec(),
                param_b.decl_spec(),
                (params["output"], output_dtype.c_type, suffix_out, False),
            ]
        )
        rendered = (
            state.templates["cdist"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                input_a_ref=param_a.ref_at(("i0", "k0")),
                input_b_ref=param_b.ref_at(("j0", "k0")),
                output=params["output"],
                c_type=dtype_a.c_type,
                compute_type=compute_type,
                M=shape_a[0],
                N=shape_b[0],
                K=shape_a[1],
                metric=self.metric,
                sqrt_fn=sqrt_fn,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class DynamicTimeWarpingOp(ReduceOpBase):
    """com.microsoft::DynamicTimeWarping — DTW path computation."""

    __io_inputs__ = ("input0",)

    input0: str
    output: str
    rows: int  # M
    cols: int  # N
    path_len: int  # declared output path length

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.set_dtype(self.output, ScalarType.I32)

    def infer_shapes(self, ctx: OpContext) -> None:
        ctx.set_shape(self.output, (2, self.path_len))

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_shape = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = TensorParam(
            params["input0"],
            input_dtype.c_type,
            emitter.param_array_suffix(emitter.ctx_shape(self.input0)),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["dynamic_time_warping"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_at=input_param.ref_at,
                output=params["output"],
                cost_type=input_dtype.c_type,
                M=self.rows,
                N=self.cols,
                max_path_len=self.rows + self.cols - 1,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ArgReduceOp(ReduceOpBase):
    input0: str
    output: str
    axis: int
    keepdims: bool
    select_last_index: bool
    reduce_kind: str

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        return {ctx.dtype(self.input0), ctx.dtype(self.output)}

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        axes = self.normalize_axes((self.axis,), len(input_shape))
        output_shape = self.reduced_shape(input_shape, axes, keepdims=self.keepdims)
        ctx.set_shape(self.output, output_shape)
        ctx.set_derived(self, "axis", axes[0])

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        view = input_views(emitter, self).get("input0")
        input_shape = seen_shape(emitter.ctx_shape(self.input0), view)
        output_shape_raw = emitter.ctx_shape(self.output)
        axis = emitter.derived(self, "axis")
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        output_loop_vars = CEmitterCompat.loop_vars(output_shape)
        reduce_var = "r0"
        reduce_dim = input_shape[axis]
        if self.keepdims:
            input_indices = [
                reduce_var if axis_index == axis else output_loop_vars[axis_index]
                for axis_index in range(len(input_shape))
            ]
        else:
            kept_axes = [
                axis_index
                for axis_index in range(len(input_shape))
                if axis_index != axis
            ]
            input_indices = [
                (
                    reduce_var
                    if axis_index == axis
                    else output_loop_vars[kept_axes.index(axis_index)]
                )
                for axis_index in range(len(input_shape))
            ]
        init_indices = [
            "0" if axis_index == axis else input_indices[axis_index]
            for axis_index in range(len(input_shape))
        ]
        output_index_expr = "".join(f"[{var}]" for var in output_loop_vars)
        if self.reduce_kind == "max":
            compare_op = ">=" if self.select_last_index else ">"
        elif self.reduce_kind == "min":
            compare_op = "<=" if self.select_last_index else "<"
        else:
            raise CodegenError(f"Unsupported arg reduce kind {self.reduce_kind}")
        input_param = TensorParam(
            params["input0"],
            input_dtype.c_type,
            emitter.param_array_suffix(emitter.ctx_shape(self.input0)),
            False,
            view=view,
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["arg_reduce"]
            .render(
                model_name=model.name,
                op_name=op_name,
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                output_suffix=output_suffix,
                output_shape=output_shape,
                output_loop_vars=output_loop_vars,
                reduce_var=reduce_var,
                reduce_dim=reduce_dim,
                input_ref=input_param.ref_at(input_indices),
                input_init_ref=input_param.ref_at(init_indices),
                output_index_expr=output_index_expr,
                compare_op=compare_op,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class TopKOp(ReduceOpBase):
    __io_inputs__ = ("input0", "k_input")
    __io_outputs__ = ("output_values", "output_indices")
    input0: str
    k_input: str
    output_values: str
    output_indices: str
    axis: int
    k: int
    largest: bool
    sorted: bool

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # `k` is constant (`self.k`); the kernel does not read `k_input`.
        return ("input0",)

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        return {
            ctx.dtype(self.input0),
            ctx.dtype(self.output_values),
            ctx.dtype(self.output_indices),
        }

    def call_args(self) -> tuple[str, ...]:
        return (self.input0, self.output_values, self.output_indices)

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output_values)
        ctx.dtype(self.output_indices)

    def infer_shapes(self, ctx: OpContext) -> None:
        output_shape = ctx.shape(self.output_values)
        ctx.set_shape(self.output_values, output_shape)
        ctx.set_shape(self.output_indices, ctx.shape(self.output_indices))

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        view = input_views(emitter, self).get("input0")
        input_shape = seen_shape(emitter.ctx_shape(self.input0), view)
        output_shape_raw = emitter.ctx_shape(self.output_values)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_values_dtype = emitter.ctx_dtype(self.output_values)
        output_indices_dtype = emitter.ctx_dtype(self.output_indices)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("output_values", self.output_values),
                ("output_indices", self.output_indices),
            ]
        )
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        outer_shape = tuple(
            dim for axis, dim in enumerate(output_shape) if axis != self.axis
        )
        outer_loop_vars = CEmitterCompat.loop_vars(outer_shape)
        reduce_var = "r0"
        k_var = "k0"
        input_indices: list[str] = []
        output_indices: list[str] = []
        outer_index = 0
        for axis in range(len(input_shape)):
            if axis == self.axis:
                input_indices.append(reduce_var)
                output_indices.append(k_var)
            else:
                input_indices.append(outer_loop_vars[outer_index])
                output_indices.append(outer_loop_vars[outer_index])
                outer_index += 1
        output_index_expr = "".join(f"[{var}]" for var in output_indices)
        compare_expr = (
            "(a > b) || ((a == b) && (ai < bi))"
            if self.largest
            else "(a < b) || ((a == b) && (ai < bi))"
        )
        input_param = emitter.tensor_param(
            self, self.input0, params["input0"], is_output=False, view=view
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    params["output_values"],
                    output_values_dtype.c_type,
                    output_suffix,
                    False,
                ),
                (
                    params["output_indices"],
                    output_indices_dtype.c_type,
                    output_suffix,
                    False,
                ),
            ]
        )
        rendered = (
            state.templates["topk"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output_values=params["output_values"],
                output_indices=params["output_indices"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                output_values_c_type=output_values_dtype.c_type,
                output_indices_c_type=output_indices_dtype.c_type,
                output_suffix=output_suffix,
                output_shape=output_shape,
                outer_shape=outer_shape,
                outer_loop_vars=outer_loop_vars,
                reduce_var=reduce_var,
                k_var=k_var,
                axis_dim=input_shape[self.axis],
                k=self.k,
                input_ref=input_param.ref_at(input_indices),
                output_index_expr=output_index_expr,
                compare_expr=compare_expr,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        shape = self.computed_output_shape(emitter)
        return (
            (self.output_values, shape, emitter.ctx_dtype(self.output_values)),
            (self.output_indices, shape, emitter.ctx_dtype(self.output_indices)),
        )
