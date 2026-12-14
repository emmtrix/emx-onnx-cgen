from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import itertools
import math
import re
from collections.abc import Sequence

import numpy as np

from shared.scalar_functions import ScalarFunction
from shared.scalar_types import ScalarType

from ...errors import CodegenError, ShapeInferenceError, UnsupportedOpError
from ..model import SequenceType
from ..axis_loops import ConcatPart, ElementLoopNest
from ..tensor_param import TensorParam
from ..tensor_view import (
    TensorView,
    ValueMap,
    ViewAxis,
    input_views,
    output_views,
    seen_dim_names,
    seen_shape,
    view_key,
)
from ..op_base import (
    CEmitterCompat,
    same_dim,
    EmitContext,
    Emitter,
    GatherLikeOpBase,
    RenderableOpBase,
    ShapeLikeOpBase,
    runtime_dim_name,
    seen_output_dim_names,
    viewed_output,
)
from ..op_context import OpContext
from ...ops import format_float_literal


def _compute_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    stride = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    return tuple(reversed(strides))


def _shape_product(shape: tuple[int, ...]) -> int:
    product = 1
    for dim in shape:
        product *= dim
    return product


def _viewed_param(
    emitter: Emitter,
    op: RenderableOpBase,
    field: str,
    name: str,
    c_type: str,
    *,
    with_dim_names: bool = True,
) -> TensorParam:
    """Input `field` of `op` as an array parameter, declared with the shape of
    the tensor it is passed (the source, if `op` reads it through a view).

    `with_dim_names=False` is for kernels that loop over the static dims only:
    the declaration names no runtime dim (`CEmitterCompat.codegen_shape`)."""
    tensor = getattr(op, field)
    shape = emitter.ctx_shape(tensor)
    suffix = (
        emitter.param_array_suffix(shape, emitter.dim_names_for(tensor))
        if with_dim_names
        else emitter.param_array_suffix(CEmitterCompat.codegen_shape(shape))
    )
    return TensorParam(
        name, c_type, suffix, False, view=input_views(emitter, op).get(field)
    )


def _cast_fn_for_float8(
    input_dtype: ScalarType,
    output_dtype: ScalarType,
    emitter: Emitter,
    *,
    saturate: bool = True,
) -> tuple[str, str]:
    """Return ``(cast_prefix, cast_suffix)`` for the cast template.

    When either side is a float8 type a plain C cast ``(target_type)value`` is
    not sufficient because the storage type is ``uint8_t``.  Instead we chain
    the appropriate ``to_f32`` / ``from_f32`` scalar conversion helpers.

    For regular casts the pair ``("(target_type)", "")`` is returned.
    """
    from shared.scalar_functions import ScalarFunction, ScalarFunctionKey

    src_f8 = input_dtype.is_typedef_float
    dst_f8 = output_dtype.is_typedef_float

    if not src_f8 and not dst_f8:
        return f"({output_dtype.c_type})", ""

    registry = emitter.scalar_registry()
    if registry is None:
        return f"({output_dtype.c_type})", ""

    from_f32_fn = (
        ScalarFunction.FROM_F32_NO_SAT
        if not saturate
        else ScalarFunction.CONVERT_FROM_F32
    )

    if src_f8 and dst_f8:
        to_name = registry.request(
            ScalarFunctionKey(
                function=ScalarFunction.CONVERT_FROM_BOOL,
                return_type=input_dtype,
            )
        )
        from_name = registry.request(
            ScalarFunctionKey(
                function=from_f32_fn,
                return_type=output_dtype,
            )
        )
        return f"{from_name}({to_name}(", "))"

    if src_f8:
        to_name = registry.request(
            ScalarFunctionKey(
                function=ScalarFunction.CONVERT_FROM_BOOL,
                return_type=input_dtype,
            )
        )
        return f"({output_dtype.c_type}){to_name}(", ")"

    from_name = registry.request(
        ScalarFunctionKey(
            function=from_f32_fn,
            return_type=output_dtype,
        )
    )
    return f"{from_name}((float)", ")"


@dataclass(frozen=True)
class CastOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def value_source_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    saturate: bool = True

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        shape = ctx.shape(self.input0)
        ctx.set_shape(self.output, shape)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def view_output_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("output",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        output_view = output_views(emitter, self).get("output")
        output_shape_raw = seen_shape(emitter.ctx_shape(self.output), output_view)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_dim_names = seen_output_dim_names(emitter, self)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        array_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        output_param = viewed_output(
            emitter, self, params["output"], output_dtype.c_type, array_suffix
        )
        input_param = TensorParam(
            params["input0"],
            input_dtype.c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.input0), emitter.dim_names_for(self.input0)
            ),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                output_param.decl_spec(),
            ]
        )
        cast_prefix, cast_suffix = _cast_fn_for_float8(
            input_dtype, output_dtype, emitter, saturate=self.saturate
        )
        rendered = (
            state.templates["cast"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_expr=input_param.ref_at(loop_nest.index_vars),
                output_ref=output_param.ref_at(loop_nest.index_vars),
                params=param_decls,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                array_suffix=array_suffix,
                shape=shape,
                loop_nest=loop_nest,
                dim_args=dim_args,
                cast_prefix=cast_prefix,
                cast_suffix=cast_suffix,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class BitCastOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        shape = ctx.shape(self.input0)
        ctx.set_shape(self.output, shape)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        output_shape_raw = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        array_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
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
            state.templates["bitcast"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_param.ref_at(loop_vars),
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                array_suffix=array_suffix,
                shape=shape,
                loop_vars=loop_vars,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


def _block_index(index: str, block_size: int) -> str:
    """Subscript of the block of a blockwise-quantized axis that holds `index`."""
    if index == "0":
        return "0"
    return f"({index}) / {block_size}"


def _quant_param_shape(
    data_shape: tuple[int, ...], axis: int | None, block_size: int | None
) -> tuple[int, ...]:
    """Shape of the scale and zero point of a (de)quantization of `data_shape`."""
    if axis is None:
        return ()
    if block_size:
        shape = list(data_shape)
        shape[axis] = data_shape[axis] // block_size
        return tuple(shape)
    return (data_shape[axis],)


def _quant_param_subscripts(
    loop_vars: tuple[str, ...], axis: int | None, block_size: int | None
) -> tuple[str, ...]:
    """Subscripts of the scale and zero point that apply to element `loop_vars`."""
    if axis is None:
        return ("0",)
    if block_size:
        subscripts = list(loop_vars)
        subscripts[axis] = _block_index(loop_vars[axis], block_size)
        return tuple(subscripts)
    return (loop_vars[axis],)


def _quant_view_fields(axis: int | None) -> tuple[str, ...]:
    # A per-tensor scale and zero point are declared with a fixed shape (a
    # scalar or `[1]`), not with their tensor's, so only per-axis and
    # blockwise ones take a view.
    if axis is None:
        return ("input0",)
    return ("input0", "scale", "zero_point")


def _quant_c_op_inputs(
    emitter: Emitter,
    data: str,
    data_shape: tuple[int, ...],
    scale: str,
    zero_point: str | None,
    axis: int | None,
    block_size: int | None,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """The parameters of a (de)quantization: `data_shape` is the shape of the
    data the op sees (its output shape), the parameters are declared with the
    shapes of their tensors."""
    if axis is None:
        param_shape = _quant_param_shape(data_shape, axis, block_size)
        param_shapes = {scale: param_shape, zero_point: param_shape}
    else:
        param_shapes = {
            name: emitter.ctx_shape(name)
            for name in (scale, zero_point)
            if name is not None
        }
    inputs: list[tuple[str, tuple[int, ...]]] = [
        (data, emitter.ctx_shape(data)),
        (scale, param_shapes[scale]),
    ]
    if zero_point is not None:
        inputs.append((zero_point, param_shapes[zero_point]))
    return tuple(inputs)


@dataclass(frozen=True)
class QuantizeLinearOp(RenderableOpBase):
    __io_inputs__ = ("input0", "scale", "zero_point")
    __io_outputs__ = ("output",)
    input0: str
    scale: str
    zero_point: str | None
    output: str
    axis: int | None
    block_size: int | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <math.h>"}
        if ctx.dtype(self.output).is_integer:
            includes.add("#include <limits.h>")
        return includes

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("zero_point", self.zero_point),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape = emitter.ctx_shape(self.output)
        output_dtype = emitter.ctx_dtype(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        scale_dtype = emitter.ctx_dtype(self.scale)
        shape = CEmitterCompat.shape_dim_exprs(input_shape, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        loop_vars = loop_nest.index_vars
        views = input_views(emitter, self)
        declared = dict(
            _quant_c_op_inputs(
                emitter,
                self.input0,
                input_shape,
                self.scale,
                self.zero_point,
                self.axis,
                self.block_size,
            )
        )
        quant_params = {
            field: TensorParam(
                params[field],
                c_type,
                emitter.param_array_suffix(
                    declared[tensor], emitter.dim_names_for(tensor)
                ),
                False,
                view=views.get(field),
            )
            for field, tensor, c_type in (
                ("input0", self.input0, input_dtype.c_type),
                ("scale", self.scale, scale_dtype.c_type),
                ("zero_point", self.zero_point, output_dtype.c_type),
            )
            if tensor is not None and params[field]
        }
        output_suffix = emitter.param_array_suffix(input_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                quant_params["input0"].decl_spec(),
                quant_params["scale"].decl_spec(),
                (
                    quant_params["zero_point"].decl_spec()
                    if "zero_point" in quant_params
                    else (None, "", "", True)
                ),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        compute_type = "double" if input_dtype == ScalarType.F64 else "float"
        input_expr = quant_params["input0"].ref_at(loop_vars)
        output_expr = f"{params['output']}" + "".join(f"[{var}]" for var in loop_vars)
        param_subscripts = _quant_param_subscripts(
            loop_vars, self.axis, self.block_size
        )
        scale_expr = quant_params["scale"].ref_at(param_subscripts)
        zero_expr = (
            quant_params["zero_point"].ref_at(param_subscripts)
            if "zero_point" in quant_params
            else "0"
        )
        from_f32_fn = ""
        to_f32_fn = ""
        if output_dtype.is_typedef_float:
            from shared.scalar_functions import ScalarFunction, ScalarFunctionKey

            registry = emitter.scalar_registry()
            if registry is not None:
                from_f32_fn = registry.request(
                    ScalarFunctionKey(
                        function=ScalarFunction.CONVERT_FROM_F32,
                        return_type=output_dtype,
                    )
                )
                to_f32_fn = registry.request(
                    ScalarFunctionKey(
                        function=ScalarFunction.CONVERT_FROM_BOOL,
                        return_type=output_dtype,
                    )
                )
        rendered = (
            state.templates["quantize_linear"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                scale=params["scale"],
                zero_point=params["zero_point"],
                output=params["output"],
                params=param_decls,
                compute_type=compute_type,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                loop_nest=loop_nest,
                input_expr=input_expr,
                scale_expr=scale_expr,
                zero_expr=zero_expr,
                output_expr=output_expr,
                compute_dtype=input_dtype,
                min_literal=output_dtype.min_literal,
                max_literal=output_dtype.max_literal,
                dim_args=dim_args,
                output_is_typedef_float=output_dtype.is_typedef_float,
                from_f32_fn=from_f32_fn,
                to_f32_fn=to_f32_fn,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return _quant_view_fields(self.axis)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return _quant_c_op_inputs(
            emitter,
            self.input0,
            emitter.ctx_shape(self.output),
            self.scale,
            self.zero_point,
            self.axis,
            self.block_size,
        )


@dataclass(frozen=True)
class DynamicQuantizeLinearOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output", "scale", "zero_point")
    input0: str
    output: str
    scale: str
    zero_point: str

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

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
                ("output", self.output),
                ("scale", self.scale),
                ("zero_point", self.zero_point),
            ]
        )
        output_shape = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        scale_dtype = emitter.ctx_dtype(self.scale)
        zero_point_dtype = emitter.ctx_dtype(self.zero_point)
        output_dim_names = emitter.dim_names_for(self.output)
        loop_nest = ElementLoopNest.over(
            CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        )
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
                (params["scale"], scale_dtype.c_type, "[1]", False),
                (params["zero_point"], zero_point_dtype.c_type, "[1]", False),
            ]
        )
        compute_type = "double" if input_dtype == ScalarType.F64 else "float"
        input_expr = input_param.ref_at(loop_nest.index_vars)
        output_expr = f"{params['output']}{loop_nest.index}"
        rendered = (
            state.templates["dynamic_quantize_linear"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                compute_type=compute_type,
                output_c_type=output_dtype.c_type,
                scale_c_type=scale_dtype.c_type,
                zero_point_c_type=zero_point_dtype.c_type,
                loop_nest=loop_nest,
                input_expr=input_expr,
                output_expr=output_expr,
                scale_expr=f"{params['scale']}[0]",
                zero_point_expr=f"{params['zero_point']}[0]",
                compute_dtype=input_dtype,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (
                self.output,
                emitter.ctx_shape(self.output),
                emitter.ctx_dtype(self.output),
            ),
            (self.scale, emitter.ctx_shape(self.scale), emitter.ctx_dtype(self.scale)),
            (
                self.zero_point,
                emitter.ctx_shape(self.zero_point),
                emitter.ctx_dtype(self.zero_point),
            ),
        )


@dataclass(frozen=True)
class DequantizeLinearOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0", "scale", "zero_point")
    __io_outputs__ = ("output",)
    input0: str
    scale: str
    zero_point: str | None
    output: str
    axis: int | None
    block_size: int | None

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("scale", self.scale),
                ("zero_point", self.zero_point),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape = emitter.ctx_shape(self.output)
        output_dtype = emitter.ctx_dtype(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        scale_dtype = emitter.ctx_dtype(self.scale)
        shape = CEmitterCompat.shape_dim_exprs(input_shape, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        loop_vars = loop_nest.index_vars
        views = input_views(emitter, self)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )

        def quant_param(field: str, tensor: str, c_type: str) -> TensorParam:
            # A per-tensor scale and zero point are scalars or of shape [1].
            if self.axis is None:
                return emitter.tensor_param(
                    self, tensor, params[field], is_output=False
                )
            return TensorParam(
                params[field],
                c_type,
                emitter.param_array_suffix(
                    emitter.ctx_shape(tensor), emitter.dim_names_for(tensor)
                ),
                False,
                view=views.get(field),
            )

        scale_param = quant_param("scale", self.scale, scale_dtype.c_type)
        zero_point_param = None
        if params["zero_point"] and self.zero_point is not None:
            zero_point_param = quant_param(
                "zero_point", self.zero_point, input_dtype.c_type
            )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                scale_param.decl_spec(),
                (
                    zero_point_param.decl_spec()
                    if zero_point_param is not None
                    else (None, "", "", True)
                ),
                output_param.decl_spec(),
            ]
        )
        compute_type = "double" if output_dtype == ScalarType.F64 else "float"
        input_expr = input_param.ref_at(loop_vars)
        output_expr = output_param.ref(loop_nest.index)
        param_subscripts = _quant_param_subscripts(
            loop_vars, self.axis, self.block_size
        )
        scale_expr = scale_param.ref_at(param_subscripts)
        zero_expr = (
            zero_point_param.ref_at(param_subscripts)
            if zero_point_param is not None
            else "0"
        )
        to_f32_fn = ""
        if input_dtype.is_typedef_float:
            from shared.scalar_functions import ScalarFunction, ScalarFunctionKey

            registry = emitter.scalar_registry()
            if registry is not None:
                to_f32_fn = registry.request(
                    ScalarFunctionKey(
                        function=ScalarFunction.CONVERT_FROM_BOOL,
                        return_type=input_dtype,
                    )
                )
        rendered = (
            state.templates["dequantize_linear"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                scale=params["scale"],
                zero_point=params["zero_point"],
                output=params["output"],
                params=param_decls,
                compute_type=compute_type,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                loop_nest=loop_nest,
                input_expr=input_expr,
                scale_expr=scale_expr,
                zero_expr=zero_expr,
                output_expr=output_expr,
                dim_args=dim_args,
                input_is_typedef_float=input_dtype.is_typedef_float,
                to_f32_fn=to_f32_fn,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return _quant_view_fields(self.axis)

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        """A view that computes its elements if the scale and the zero point
        are constant scalars, the input an integer and the output float: the
        kernels that read the output (`OpBase.reads_value_view`) dequantize
        each element as they read it, with the arithmetic of this kernel."""
        if (
            self.block_size
            or ctx.dtype(self.output) != ScalarType.F32
            or ctx.dtype(self.scale) != ScalarType.F32
            or ctx.dtype(self.input0) not in _VALUE_VIEW_INPUT_TYPES
        ):
            return None
        scale = _constant_scalar(ctx, self.scale)
        zero_point = (
            0.0 if self.zero_point is None else _constant_scalar(ctx, self.zero_point)
        )
        if scale is None or zero_point is None or not math.isfinite(scale):
            return None
        # The kernel converts both to float before it computes.
        scale = float(np.float32(scale))
        zero_point = float(np.float32(zero_point))
        value_map = ValueMap(
            "float",
            format_float_literal(zero_point, ScalarType.F32) if zero_point else None,
            format_float_literal(scale, ScalarType.F32),
        )
        view = TensorView.identity(len(ctx.shape(self.output)))
        return {self.output: ("input0", dataclasses.replace(view, value_map=value_map))}

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return _quant_c_op_inputs(
            emitter,
            self.input0,
            emitter.ctx_shape(self.output),
            self.scale,
            self.zero_point,
            self.axis,
            self.block_size,
        )


# Input types whose conversion to float a value map can state.
_VALUE_VIEW_INPUT_TYPES = frozenset(
    {ScalarType.I8, ScalarType.U8, ScalarType.I16, ScalarType.U16, ScalarType.I32}
)


def _constant_scalar(ctx: OpContext, name: str) -> float | None:
    """The value of a constant input with one element."""
    initializer = ctx.initializer(name)
    if initializer is None or initializer.data.size != 1:
        return None
    return float(initializer.data.reshape(()))


@dataclass(frozen=True)
class ConcatOp(RenderableOpBase):
    __io_inputs__ = ("inputs",)
    __io_outputs__ = ("output",)
    inputs: tuple[str, ...]
    output: str
    axis: int
    # The parts that are in the output buffer already, so that the kernel
    # does not copy them and they are no parameters: the valid prefix of a
    # growing state (KV cache, state aliasing), and the parts that their
    # producers write in place (`--tensor-views multi-write`).
    in_place_parts: tuple[int, ...] = ()

    def call_args(self) -> tuple[str, ...]:
        args = super().call_args()
        skipped = set(self.in_place_parts)
        return tuple(
            arg
            for index, arg in enumerate(args)
            if index >= len(self.inputs) or index not in skipped
        )

    def appends_to_state(
        self, state_input: str, state_output: str, axis: int, rank: int
    ) -> bool:
        return (
            self.output == state_output
            and bool(self.inputs)
            and self.inputs[0] == state_input
            and state_input not in self.inputs[1:]
            and self.axis % rank == axis
        )

    def with_state_prefix(self, state_outputs: frozenset[str]) -> "ConcatOp":
        return self.with_parts_in_place((0,))

    def elides_in_place(self) -> bool:
        # The rows of a growing state and the new rows written behind them.
        return set(self.in_place_parts) == set(range(len(self.inputs)))

    def with_parts_in_place(self, parts: tuple[int, ...]) -> "ConcatOp":
        """The variant that does not copy ``parts``: they are in the output
        buffer already."""
        return dataclasses.replace(
            self, in_place_parts=tuple(sorted({*self.in_place_parts, *parts}))
        )

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("inputs",)

    def view_output_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("output",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        input_params = [
            (f"input_{index}", name) for index, name in enumerate(self.inputs)
        ]
        params = emitter.shared_param_map([*input_params, ("output", self.output)])
        input_names = tuple(
            params[f"input_{index}"] for index in range(len(self.inputs))
        )
        axis = self.axis
        if axis < 0:
            axis += len(emitter.ctx_shape(self.output))
        views = input_views(emitter, self)
        part_params = [
            TensorParam(
                param,
                c_type,
                emitter.param_array_suffix(
                    emitter.ctx_shape(tensor), emitter.dim_names_for(tensor)
                ),
                False,
                view=views.get(view_key("inputs", index)),
            )
            for index, (param, tensor) in enumerate(zip(input_names, self.inputs))
        ]
        parts = ConcatPart.along(
            axis,
            [
                CEmitterCompat.shape_dim_exprs(
                    seen_shape(emitter.ctx_shape(tensor), param.view),
                    seen_dim_names(emitter.dim_names_for(tensor), param.view),
                )
                for tensor, param in zip(self.inputs, part_params)
            ],
        )
        copied = [
            index
            for index in range(len(self.inputs))
            if index not in self.in_place_parts
        ]
        output_param = viewed_output(
            emitter,
            self,
            params["output"],
            c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.output), emitter.dim_names_for(self.output)
            ),
        )
        copies = tuple(
            {
                "part": parts[index],
                "target": output_param.ref_at(parts[index].whole_subscripts),
                "source": part_params[index].ref_at(parts[index].part_subscripts),
            }
            for index in copied
            if parts[index] is not None
        )
        param_decls = emitter.build_param_decls(
            [
                *(part_params[index].decl_spec() for index in copied),
                output_param.decl_spec(),
            ]
        )
        rendered = (
            state.templates["part_copy"]
            .render(
                op_name=op_name,
                params=param_decls,
                copies=copies,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class QLinearConcatOp(RenderableOpBase):
    __io_inputs__ = (
        "output_scale",
        "output_zero_point",
        "inputs",
        "input_scales",
        "input_zero_points",
    )
    __io_outputs__ = ("output",)
    output_scale: str
    output_zero_point: str
    inputs: tuple[str, ...]
    input_scales: tuple[str, ...]
    input_zero_points: tuple[str, ...]
    output: str
    axis: int
    input_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    dtype: ScalarType
    input_dtypes: tuple[ScalarType, ...]
    output_scale_dtype: ScalarType
    input_scale_dtypes: tuple[ScalarType, ...]
    output_scale_shape: tuple[int, ...]
    output_zero_shape: tuple[int, ...]
    input_scale_shapes: tuple[tuple[int, ...], ...]
    input_zero_shapes: tuple[tuple[int, ...], ...]
    output_zero_dtype_match: bool
    input_zero_dtype_matches: tuple[bool, ...]
    input_zero_dtypes: tuple[ScalarType, ...]
    output_zero_dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <math.h>"}
        if ctx.dtype(self.output).is_integer:
            includes.add("#include <limits.h>")
        return includes

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("inputs",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)

        n = len(self.inputs)

        param_map_entries = [
            ("output_scale", self.output_scale),
            ("output_zero_point", self.output_zero_point),
        ]
        for i in range(n):
            param_map_entries.append((f"input_{i}", self.inputs[i]))
        for i in range(n):
            param_map_entries.append((f"input_scale_{i}", self.input_scales[i]))
        for i in range(n):
            param_map_entries.append((f"input_zero_{i}", self.input_zero_points[i]))
        param_map_entries.append(("output", self.output))
        params = emitter.shared_param_map(param_map_entries)

        output_shape = self.output_shape

        param_decls_list = [
            (
                params["output_scale"],
                self.output_scale_dtype.c_type,
                emitter.param_array_suffix(self.output_scale_shape),
                True,
            ),
            (
                params["output_zero_point"],
                self.output_zero_dtype.c_type,
                emitter.param_array_suffix(self.output_zero_shape),
                True,
            ),
        ]
        views = input_views(emitter, self)
        input_params = tuple(
            TensorParam(
                params[f"input_{i}"],
                self.input_dtypes[i].c_type,
                emitter.param_array_suffix(emitter.ctx_shape(self.inputs[i])),
                False,
                view=views.get(view_key("inputs", i)),
            )
            for i in range(n)
        )
        # All data inputs first (matching __io_inputs__ order)
        param_decls_list.extend(param.decl_spec() for param in input_params)
        # All input scales
        for i in range(n):
            param_decls_list.append(
                (
                    params[f"input_scale_{i}"],
                    self.input_scale_dtypes[i].c_type,
                    emitter.param_array_suffix(self.input_scale_shapes[i]),
                    True,
                )
            )
        # All input zero points
        for i in range(n):
            param_decls_list.append(
                (
                    params[f"input_zero_{i}"],
                    self.input_zero_dtypes[i].c_type,
                    emitter.param_array_suffix(self.input_zero_shapes[i]),
                    True,
                )
            )
        param_decls_list.append(
            (
                params["output"],
                self.dtype.c_type,
                emitter.param_array_suffix(output_shape),
                False,
            )
        )
        param_decls = emitter.build_param_decls(param_decls_list)

        all_scale_dtypes = set(self.input_scale_dtypes) | {self.output_scale_dtype}
        compute_dtype = (
            ScalarType.F64 if ScalarType.F64 in all_scale_dtypes else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        scale_index = "0"
        input_scale_exprs = tuple(
            f"{params[f'input_scale_{i}']}[{scale_index}]" for i in range(n)
        )
        # When a zero-point's dtype mismatches the input dtype, use 0 (ORT behaviour).
        input_zero_exprs = tuple(
            (
                f"{params[f'input_zero_{i}']}[{scale_index}]"
                if self.input_zero_dtype_matches[i]
                else "0"
            )
            for i in range(n)
        )
        unused_zero_params = tuple(
            params[f"input_zero_{i}"]
            for i in range(n)
            if not self.input_zero_dtype_matches[i]
        )
        y_scale_expr = f"{params['output_scale']}[{scale_index}]"
        y_zero_expr = (
            f"{params['output_zero_point']}[{scale_index}]"
            if self.output_zero_dtype_match
            else "0"
        )
        unused_y_zero_param = (
            () if self.output_zero_dtype_match else (params["output_zero_point"],)
        )
        output_name = params["output"]
        copies = tuple(
            {
                "part": part,
                "source": param.ref_at(part.part_subscripts),
                "scale_expr": scale_expr,
                "zero_expr": zero_expr,
            }
            for part, param, scale_expr, zero_expr in zip(
                ConcatPart.along(self.axis, self.input_shapes),
                input_params,
                input_scale_exprs,
                input_zero_exprs,
            )
            if part is not None
        )
        rendered = (
            state.templates["qlinear_concat"]
            .render(
                model_name=model.name,
                op_name=op_name,
                copies=copies,
                output_name=output_name,
                params=param_decls,
                compute_type=compute_type,
                output_c_type=self.dtype.c_type,
                y_scale_expr=y_scale_expr,
                y_zero_expr=y_zero_expr,
                unused_zero_params=unused_zero_params + unused_y_zero_param,
                compute_dtype=compute_dtype,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class CompressOp(RenderableOpBase):
    __io_inputs__ = ("data", "condition")
    __reads_views__ = False  # ONNX reads the input flat without axis
    __io_outputs__ = ("output",)
    data: str
    condition: str
    output: str
    axis: int | None

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("condition", self.condition),
                ("output", self.output),
            ]
        )
        data_shape = emitter.ctx_shape(self.data)
        condition_shape = emitter.ctx_shape(self.condition)
        output_shape_raw = emitter.ctx_shape(self.output)
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        output_size = CEmitterCompat.element_count(output_shape_raw)
        condition_length = condition_shape[0]
        data_suffix = emitter.param_array_suffix(data_shape)
        condition_suffix = emitter.param_array_suffix(condition_shape)
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        reversed_strides: list[int] = []
        stride = 1
        for dim in reversed(output_shape_raw):
            reversed_strides.append(stride)
            stride *= dim
        output_strides = tuple(reversed(reversed_strides))
        param_decls = emitter.build_param_decls(
            [
                (params["data"], c_type, data_suffix, True),
                (
                    params["condition"],
                    emitter.ctx_dtype(self.condition).c_type,
                    condition_suffix,
                    True,
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["compress"]
            .render(
                model_name=model.name,
                op_name=op_name,
                data=params["data"],
                condition=params["condition"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                data_suffix=data_suffix,
                condition_suffix=condition_suffix,
                output_suffix=output_suffix,
                output_shape=output_shape,
                output_size=output_size,
                output_strides=output_strides,
                condition_length=condition_length,
                axis=self.axis,
                axis_is_none=self.axis is None,
                loop_vars=loop_vars,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class GatherElementsOp(RenderableOpBase):
    __io_inputs__ = ("data", "indices")
    __io_outputs__ = ("output",)
    data: str
    indices: str
    output: str
    axis: int

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("data", "indices")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("output", self.output),
            ]
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        data_indices = list(loop_vars)
        data_indices[self.axis] = "gather_index"
        views = input_views(emitter, self)
        data_param = emitter.tensor_param(
            self, self.data, params["data"], is_output=False, view=views.get("data")
        )
        indices_param = emitter.tensor_param(
            self,
            self.indices,
            params["indices"],
            is_output=False,
            view=views.get("indices"),
        )
        data_shape = seen_shape(emitter.ctx_shape(self.data), data_param.view)
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["gather_elements"]
            .render(
                model_name=model.name,
                op_name=op_name,
                indices_ref=indices_param.ref_at(loop_vars),
                data_ref=data_param.ref_at(data_indices),
                output=params["output"],
                params=param_decls,
                output_shape=output_shape,
                loop_vars=loop_vars,
                axis_dim=data_shape[self.axis],
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class GatherOp(GatherLikeOpBase):
    data: str
    indices: str
    output: str
    axis: int

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        """A view if the index is a constant scalar: a fixed subscript."""
        initializer = ctx.initializer(self.indices)
        if initializer is None or initializer.data.ndim != 0:
            return None
        data_shape = ctx.shape(self.data)
        axis = self.axis % len(data_shape)
        index = int(initializer.data)
        extent = data_shape[axis]
        if extent < 0 or not -extent <= index < extent:
            return None
        index %= extent
        view = TensorView(
            tuple(
                ViewAxis(None, index)
                if source == axis
                else ViewAxis(source if source < axis else source - 1)
                for source in range(len(data_shape))
            ),
            (None,) * (len(data_shape) - 1),
        )
        return {self.output: ("data", view)}

    def _gather_data(self) -> str:
        return self.data

    def _gather_indices(self) -> str:
        return self.indices

    def _gather_output(self) -> str:
        return self.output

    def _gather_axis(self) -> int:
        return self.axis

    def _gather_mode(self) -> str:
        return "gather"


@dataclass(frozen=True)
class GatherBlockQuantizedOp(RenderableOpBase):
    """Block-quantized gather with inline dequantization (com.microsoft)."""

    __scalar_rank0__ = True
    __io_inputs__ = ("data", "indices", "scales", "zero_points")
    __io_outputs__ = ("output",)

    data: str
    indices: str
    scales: str
    zero_points: str | None
    output: str

    gather_axis: int
    quantize_axis: int
    block_size: int
    bits: int
    packed: bool
    values_per_element: int
    logical_quantize_dim: int
    n_blocks: int
    zero_points_packed: bool

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # Packed data and zero points hold their values along the quantize
        # axis of the tensor the op sees; every other axis is a plain axis.
        return self.__io_inputs__

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()

        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("scales", self.scales),
                ("zero_points", self.zero_points),
                ("output", self.output),
            ]
        )

        views = input_views(emitter, self)
        data_view = views.get("data")
        data_shape = seen_shape(emitter.ctx_shape(self.data), data_view)
        data_dims = CEmitterCompat.shape_dim_exprs(
            data_shape, seen_dim_names(emitter.dim_names_for(self.data), data_view)
        )
        indices_rank = len(
            seen_shape(emitter.ctx_shape(self.indices), views.get("indices"))
        )
        data_dtype = emitter.ctx_dtype(self.data)
        output_dtype = emitter.ctx_dtype(self.output)

        data_param, indices_param, scales_param, zero_points_param = (
            emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            if tensor is not None and params[field]
            else None
            for field, tensor in (
                ("data", self.data),
                ("indices", self.indices),
                ("scales", self.scales),
                ("zero_points", self.zero_points),
            )
        )
        assert data_param and indices_param and scales_param
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                scales_param.decl_spec(),
                zero_points_param.decl_spec()
                if zero_points_param is not None
                else (None, "", "", True),
                output_param.decl_spec(),
            ]
        )

        # The output axes are those of data, with the gather axis replaced by
        # the axes of indices.
        loop_nest = ElementLoopNest.over(
            CEmitterCompat.shape_dim_exprs(
                emitter.ctx_shape(self.output), emitter.dim_names_for(self.output)
            )
        )
        output_vars = loop_nest.index_vars
        indices_vars = output_vars[self.gather_axis : self.gather_axis + indices_rank]
        data_subscripts = (
            *output_vars[: self.gather_axis],
            "gather_index",
            *output_vars[self.gather_axis + indices_rank :],
        )

        def at_quantize_axis(subscript: str) -> tuple[str, ...]:
            """`data_subscripts` with `subscript` on the quantize axis."""
            return tuple(
                subscript if axis == self.quantize_axis else var
                for axis, var in enumerate(data_subscripts)
            )

        qaxis_var = data_subscripts[self.quantize_axis]
        data_ref = data_param.ref_at(
            at_quantize_axis("packed_idx") if self.packed else data_subscripts
        )
        zero_point_ref = (
            zero_points_param.ref_at(
                at_quantize_axis(
                    "zp_byte_idx" if self.zero_points_packed else "block_idx"
                )
            )
            if zero_points_param is not None
            else None
        )

        compute_type = "double" if output_dtype == ScalarType.F64 else "float"
        bit_mask = (1 << self.bits) - 1
        # Unsigned quantized data uses midpoint zero to center values.
        # For packed data (UINT8 storing sub-byte nibbles), the quantization
        # bit-width is self.bits.  For all other (unpacked) types the
        # effective bit-width is determined by the data type itself so that
        # ORT's default zero-point matches (e.g. UINT4 → 8 regardless of the
        # bits attribute).
        effective_bits = self.bits if self.packed else data_dtype.bits
        if not data_dtype.is_signed:
            default_zero_point = 1 << (effective_bits - 1)
        else:
            default_zero_point = 0

        # UINT32/UINT64 values are stored as two's-complement bit patterns of
        # signed integers.  A direct (float)uint32_val cast loses precision for
        # large values (e.g. 4294967292 rounds to 4294967296.0f instead of
        # keeping the -4 semantics).  Reinterpret to the signed counterpart
        # before converting to the compute type.
        _signed_reinterpret = {ScalarType.U32: "int32_t", ScalarType.U64: "int64_t"}
        data_signed_c_type = _signed_reinterpret.get(data_dtype, data_dtype.c_type)

        rendered = (
            state.templates["gather_block_quantized"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                loop_nest=loop_nest,
                index_ref=indices_param.ref_at(indices_vars),
                data_ref=data_ref,
                scale_ref=scales_param.ref_at(at_quantize_axis("block_idx")),
                zero_point_ref=zero_point_ref,
                output_ref=output_param.ref_at(output_vars),
                axis_dim=data_dims[self.gather_axis],
                qaxis_var=qaxis_var,
                block_size=self.block_size,
                bits=self.bits,
                packed=self.packed,
                compute_type=compute_type,
                output_c_type=output_dtype.c_type,
                bit_mask=bit_mask,
                default_zero_point=default_zero_point,
                zero_points_packed=self.zero_points_packed,
                data_signed_c_type=data_signed_c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def required_includes(self, ctx: "OpContext") -> set[str]:
        return set()

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return emitter.ctx_shape(self.output)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.data, emitter.ctx_shape(self.data)),
            (self.indices, emitter.ctx_shape(self.indices)),
            (self.scales, emitter.ctx_shape(self.scales)),
        ]
        if self.zero_points is not None:
            inputs.append((self.zero_points, emitter.ctx_shape(self.zero_points)))
        return tuple(inputs)


@dataclass(frozen=True)
class ArrayFeatureExtractorOp(RenderableOpBase):
    __io_inputs__ = ("data", "indices")
    __io_outputs__ = ("output",)
    data: str
    indices: str
    output: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("data", "indices")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        data_shape = seen_shape(
            ctx.shape(self.data), input_views(ctx, self).get("data")
        )
        return {self.indices: data_shape[-1]}

    def infer_types(self, ctx: OpContext) -> None:
        data_dtype = ctx.dtype(self.data)
        if data_dtype == ScalarType.STRING:
            raise UnsupportedOpError(
                "ArrayFeatureExtractor with string tensors is not supported"
            )
        output_dtype = ctx.dtype(self.output)
        if output_dtype != data_dtype:
            raise UnsupportedOpError(
                f"ArrayFeatureExtractor output dtype must match input dtype, "
                f"got {output_dtype.onnx_name} and {data_dtype.onnx_name}"
            )
        indices_dtype = ctx.dtype(self.indices)
        if indices_dtype not in {ScalarType.I64, ScalarType.I32}:
            raise UnsupportedOpError(
                "ArrayFeatureExtractor indices must be int32 or int64, "
                f"got {indices_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        data_shape = ctx.shape(self.data)
        indices_shape = ctx.shape(self.indices)
        if not data_shape:
            raise ShapeInferenceError(
                "ArrayFeatureExtractor does not support scalar input tensors"
            )
        if not indices_shape:
            raise ShapeInferenceError(
                "ArrayFeatureExtractor requires indices to have rank >= 1"
            )
        num_indices = _shape_product(indices_shape)
        # A vector gives one row, as in onnxruntime and onnx.reference.
        ctx.set_shape(self.output, (*(data_shape[:-1] or (1,)), num_indices))

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        data_param, indices_param = (
            TensorParam(
                params[field],
                emitter.ctx_dtype(tensor).c_type,
                emitter.param_array_suffix(emitter.ctx_shape(tensor)),
                False,
                view=views.get(field),
            )
            for field, tensor in (("data", self.data), ("indices", self.indices))
        )
        data_shape = seen_shape(emitter.ctx_shape(self.data), data_param.view)
        indices_shape = seen_shape(emitter.ctx_shape(self.indices), indices_param.view)
        output_shape = emitter.ctx_shape(self.output)
        prefix_shape = output_shape[:-1]
        prefix_loop_vars = CEmitterCompat.loop_vars(prefix_shape)
        indices_loop_vars = tuple(f"j{index}" for index in range(len(indices_shape)))
        num_indices = _shape_product(indices_shape)
        indices_strides = _compute_strides(indices_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["array_feature_extractor"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                output=params["output"],
                prefix_shape=CEmitterCompat.codegen_shape(prefix_shape),
                prefix_loop_vars=prefix_loop_vars,
                indices_shape=CEmitterCompat.codegen_shape(indices_shape),
                indices_loop_vars=indices_loop_vars,
                index_components=tuple(zip(indices_loop_vars, indices_strides)),
                index_expr=indices_param.ref_at(indices_loop_vars),
                data_expr=data_param.ref_at(
                    [*prefix_loop_vars[: len(data_shape) - 1], "feature_index"]
                ),
                num_indices=num_indices,
                last_axis_dim=data_shape[-1],
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class GatherNDOp(RenderableOpBase):
    __io_inputs__ = ("data", "indices")
    __io_outputs__ = ("output",)
    data: str
    indices: str
    output: str
    batch_dims: int

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("data", "indices")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        data_param = emitter.tensor_param(
            self, self.data, params["data"], is_output=False, view=views.get("data")
        )
        indices_param = emitter.tensor_param(
            self,
            self.indices,
            params["indices"],
            is_output=False,
            view=views.get("indices"),
        )
        indices_dim_names = seen_dim_names(
            emitter.dim_names_for(self.indices), indices_param.view
        )
        data_dim_names = seen_dim_names(
            emitter.dim_names_for(self.data), data_param.view
        )
        data_shape_raw = seen_shape(emitter.ctx_shape(self.data), data_param.view)
        indices_shape_raw = seen_shape(
            emitter.ctx_shape(self.indices), indices_param.view
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        data_shape = CEmitterCompat.shape_dim_exprs(data_shape_raw, data_dim_names)
        indices_shape = CEmitterCompat.shape_dim_exprs(
            indices_shape_raw, indices_dim_names
        )
        indices_prefix_shape = indices_shape[:-1]
        indices_prefix_loop_vars = (
            CEmitterCompat.loop_vars(indices_shape_raw[:-1])
            if indices_shape_raw[:-1]
            else ()
        )
        index_depth = indices_shape_raw[-1]
        tail_shape = data_shape[self.batch_dims + index_depth :]
        tail_loop_vars = (
            tuple(f"t{index}" for index in range(len(tail_shape))) if tail_shape else ()
        )
        output_loop_vars = (*indices_prefix_loop_vars, *tail_loop_vars)
        if output_loop_vars:
            output_index_expr = params["output"] + "".join(
                f"[{var}]" for var in output_loop_vars
            )
        else:
            output_index_expr = f"{params['output']}[0]"
        data_index_vars = (
            *indices_prefix_loop_vars[: self.batch_dims],
            *tuple(f"index{idx}" for idx in range(index_depth)),
            *tail_loop_vars,
        )
        data_index_expr = data_param.ref_at(data_index_vars)
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["gather_nd"]
            .render(
                model_name=model.name,
                op_name=op_name,
                index_refs=tuple(
                    indices_param.ref_at((*indices_prefix_loop_vars, str(idx)))
                    for idx in range(index_depth)
                ),
                output=params["output"],
                params=param_decls,
                indices_prefix_shape=indices_prefix_shape,
                indices_prefix_loop_vars=indices_prefix_loop_vars,
                index_depth=index_depth,
                tail_shape=tail_shape,
                tail_loop_vars=tail_loop_vars,
                output_index_expr=output_index_expr,
                data_index_expr=data_index_expr,
                batch_dims=self.batch_dims,
                data_shape=data_shape,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ScatterNDOp(RenderableOpBase):
    __io_inputs__ = ("data", "indices", "updates")
    __io_outputs__ = ("output",)
    data: str
    indices: str
    updates: str
    output: str
    reduction: str

    def writes_outputs_once(self) -> bool:
        # The output starts as a copy of data, then the updates overwrite it.
        return False

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("data", "indices", "updates")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("updates", self.updates),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        data_param, indices_param, updates_param = (
            emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in (
                ("data", self.data),
                ("indices", self.indices),
                ("updates", self.updates),
            )
        )
        output_dim_names = emitter.dim_names_for(self.output)
        indices_dim_names = seen_dim_names(
            emitter.dim_names_for(self.indices), indices_param.view
        )
        data_dim_names = seen_dim_names(
            emitter.dim_names_for(self.data), data_param.view
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        data_shape_raw = seen_shape(emitter.ctx_shape(self.data), data_param.view)
        indices_shape_raw = seen_shape(
            emitter.ctx_shape(self.indices), indices_param.view
        )
        updates_shape_raw = emitter.ctx_shape(self.updates)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        data_shape = CEmitterCompat.shape_dim_exprs(data_shape_raw, data_dim_names)
        indices_shape = CEmitterCompat.shape_dim_exprs(
            indices_shape_raw, indices_dim_names
        )
        copy_nest = ElementLoopNest.over(output_shape)
        # One update per index tuple (the prefix of `indices`), each a slice of the output
        # (the tail axes after the indexed ones).
        prefix_nest = ElementLoopNest.over(indices_shape[:-1])
        index_depth = indices_shape_raw[-1]
        tail_nest = ElementLoopNest.over(output_shape[index_depth:], var_prefix="t")
        index_vars = tuple(f"index{idx}" for idx in range(index_depth))
        output_index_expr = (
            f"{params['output']}"
            + "".join(f"[{var}]" for var in index_vars)
            + tail_nest.index
        )
        updates_index_vars = (*prefix_nest.index_vars, *tail_nest.index_vars)
        if not updates_shape_raw:
            updates_index_expr = f"{params['updates']}[0]"
        else:
            updates_index_expr = updates_param.ref_at(updates_index_vars)
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                updates_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["scatter_nd"]
            .render(
                model_name=model.name,
                op_name=op_name,
                data_ref=data_param.ref_at(copy_nest.index_vars),
                index_refs=tuple(
                    indices_param.ref_at((*prefix_nest.index_vars, str(idx)))
                    for idx in range(index_depth)
                ),
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                copy_nest=copy_nest,
                prefix_nest=prefix_nest,
                index_depth=index_depth,
                data_shape=data_shape,
                tail_nest=tail_nest,
                output_index_expr=output_index_expr,
                updates_index_expr=updates_index_expr,
                reduction=self.reduction,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.data, emitter.ctx_shape(self.data)),)


@dataclass(frozen=True)
class ScatterElementsOp(RenderableOpBase):
    __io_inputs__ = ("data", "indices", "updates")
    __io_outputs__ = ("output",)
    data: str
    indices: str
    updates: str
    output: str
    axis: int
    reduction: str

    def writes_outputs_once(self) -> bool:
        # The output starts as a copy of data, then the updates overwrite it.
        return False

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("data", "indices", "updates")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("updates", self.updates),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        data_param, indices_param, updates_param = (
            emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in (
                ("data", self.data),
                ("indices", self.indices),
                ("updates", self.updates),
            )
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        updates_shape_raw = seen_shape(
            emitter.ctx_shape(self.updates), updates_param.view
        )
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        updates_shape = CEmitterCompat.codegen_shape(updates_shape_raw)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        output_indices = list(loop_vars)
        output_indices[self.axis] = "scatter_index"
        data_shape = seen_shape(emitter.ctx_shape(self.data), data_param.view)
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                updates_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["scatter_elements"]
            .render(
                model_name=model.name,
                op_name=op_name,
                data_ref=data_param.ref_at(loop_vars),
                indices_ref=indices_param.ref_at(loop_vars),
                updates_ref=updates_param.ref_at(loop_vars),
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_shape=output_shape,
                updates_shape=updates_shape,
                loop_vars=loop_vars,
                output_indices=output_indices,
                axis_dim=data_shape[self.axis],
                reduction=self.reduction,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ScatterOp(RenderableOpBase):
    __io_inputs__ = ("data", "indices", "updates")
    __io_outputs__ = ("output",)
    data: str
    indices: str
    updates: str
    output: str
    axis: int

    def writes_outputs_once(self) -> bool:
        # The output starts as a copy of data, then the updates overwrite it.
        return False

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("data", "indices", "updates")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The kernel wraps negative indices but does not check the upper bound.
        axis_dim = ctx.shape(self.data)[self.axis]
        return {self.indices: axis_dim} if axis_dim > 0 else {}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("data", self.data),
                ("indices", self.indices),
                ("updates", self.updates),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        data_param, indices_param, updates_param = (
            TensorParam(
                params[field],
                param_c_type,
                emitter.param_array_suffix(emitter.ctx_shape(tensor)),
                False,
                view=views.get(field),
            )
            for field, tensor, param_c_type in (
                ("data", self.data, c_type),
                ("indices", self.indices, emitter.ctx_dtype(self.indices).c_type),
                ("updates", self.updates, c_type),
            )
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        updates_shape_raw = seen_shape(
            emitter.ctx_shape(self.updates), updates_param.view
        )
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        updates_shape = CEmitterCompat.codegen_shape(updates_shape_raw)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        output_indices = list(loop_vars)
        output_indices[self.axis] = "scatter_index"
        data_shape = seen_shape(emitter.ctx_shape(self.data), data_param.view)
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        param_decls = emitter.build_param_decls(
            [
                data_param.decl_spec(),
                indices_param.decl_spec(),
                updates_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["scatter"]
            .render(
                model_name=model.name,
                op_name=op_name,
                data_ref=data_param.ref_at(loop_vars),
                indices_ref=indices_param.ref_at(loop_vars),
                updates_ref=updates_param.ref_at(loop_vars),
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_shape=output_shape,
                updates_shape=updates_shape,
                loop_vars=loop_vars,
                output_indices=output_indices,
                axis_dim=data_shape[self.axis],
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class TensorScatterOp(RenderableOpBase):
    __io_inputs__ = ("past_cache", "update", "write_indices")
    __io_outputs__ = ("output",)
    past_cache: str
    update: str
    write_indices: str | None
    output: str
    axis: int
    mode: str

    @property
    def in_place(self) -> bool:
        """Whether ``past_cache`` and ``output`` are one buffer (state aliasing)."""
        return self.past_cache == self.output

    def in_place_input_fields(
        self, ctx: OpContext, output_name: str
    ) -> tuple[str, ...]:
        # Only the scattered rows change, so updating the cache in place
        # yields the same result as copy-then-scatter. ``update`` is read
        # while rows are written and therefore never qualifies.
        if output_name != self.output or "past_cache" in input_views(ctx, self):
            return ()
        return ("past_cache",)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # In place, past_cache is the output buffer: it cannot read a view.
        if self.in_place:
            return ("update", "write_indices")
        return ("past_cache", "update", "write_indices")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        if self.write_indices is None:
            return {}
        max_length = ctx.shape(self.past_cache)[self.axis]
        update_length = ctx.shape(self.update)[self.axis]
        if self.mode == "circular":
            return {self.write_indices: max_length}
        return {self.write_indices: max_length - update_length + 1}

    def call_args(self) -> tuple[str, ...]:
        args = super().call_args()
        if self.in_place:
            return args[1:]
        return args

    def infer_types(self, ctx: OpContext) -> None:
        past_dtype = ctx.dtype(self.past_cache)
        update_dtype = ctx.dtype(self.update)
        if past_dtype != update_dtype:
            raise UnsupportedOpError(
                f"{self.kind} expects matching past_cache/update dtypes, "
                f"got {past_dtype.onnx_name} and {update_dtype.onnx_name}"
            )
        if self.write_indices is not None:
            write_dtype = ctx.dtype(self.write_indices)
            if write_dtype not in {ScalarType.I32, ScalarType.I64}:
                raise UnsupportedOpError(
                    f"{self.kind} write_indices must be int32 or int64, "
                    f"got {write_dtype.onnx_name}"
                )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, past_dtype)
            output_dtype = past_dtype
        if output_dtype != past_dtype:
            raise UnsupportedOpError(
                f"{self.kind} expects output dtype {past_dtype.onnx_name}, "
                f"got {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        past_shape = ctx.shape(self.past_cache)
        update_shape = ctx.shape(self.update)
        output_shape = ctx.shape(self.output)
        if output_shape != past_shape:
            raise ShapeInferenceError(
                f"{self.kind} output shape must match past_cache shape, "
                f"got {output_shape} and {past_shape}"
            )
        if len(update_shape) != len(past_shape):
            raise ShapeInferenceError(
                f"{self.kind} update rank must match past_cache rank, "
                f"got {len(update_shape)} and {len(past_shape)}"
            )
        for index, (past_dim, update_dim) in enumerate(zip(past_shape, update_shape)):
            if index == self.axis:
                if update_dim > past_dim:
                    raise ShapeInferenceError(
                        f"{self.kind} update dim at axis {self.axis} must not exceed "
                        f"past_cache dim {past_dim}, got {update_dim}"
                    )
                continue
            if update_dim != past_dim:
                raise ShapeInferenceError(
                    f"{self.kind} update shape must match past_cache outside axis {self.axis}, "
                    f"got {update_shape} vs {past_shape}"
                )
        if self.write_indices is not None:
            write_shape = ctx.shape(self.write_indices)
            if len(write_shape) != 1:
                raise ShapeInferenceError(
                    f"{self.kind} write_indices must be rank-1, got shape {write_shape}"
                )
            if write_shape[0] != past_shape[0]:
                raise ShapeInferenceError(
                    f"{self.kind} write_indices length must match batch dim {past_shape[0]}, got {write_shape[0]}"
                )

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        param_pairs = [
            ("past_cache", self.past_cache),
            ("update", self.update),
            ("output", self.output),
        ]
        if self.write_indices is not None:
            param_pairs.insert(2, ("write_indices", self.write_indices))
        if self.in_place:
            param_pairs = param_pairs[1:]
        params = emitter.shared_param_map(param_pairs)
        views = input_views(emitter, self)
        output_dim_names = emitter.dim_names_for(self.output)
        update_dim_names = seen_dim_names(
            emitter.dim_names_for(self.update), views.get("update")
        )
        output_shape_tuple = emitter.ctx_shape(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_tuple, output_dim_names
        )
        update_shape = CEmitterCompat.shape_dim_exprs(
            seen_shape(emitter.ctx_shape(self.update), views.get("update")),
            update_dim_names,
        )
        prefix_shape = output_shape[: self.axis]
        prefix_loop_vars = (
            CEmitterCompat.loop_vars(output_shape_tuple[: self.axis])
            if output_shape_tuple[: self.axis]
            else ()
        )
        tail_shape = output_shape[self.axis + 1 :]
        tail_loop_vars = (
            tuple(
                f"t{index}" for index in range(len(output_shape_tuple[self.axis + 1 :]))
            )
            if output_shape_tuple[self.axis + 1 :]
            else ()
        )
        output_loop_vars = CEmitterCompat.loop_vars(output_shape_tuple)
        sequence_loop_var = "seq"
        cache_index_var = "cache_index"
        write_index_var = "write_index"
        index_vars = (*prefix_loop_vars, cache_index_var, *tail_loop_vars)
        output_index_expr = f"{params['output']}" + "".join(
            f"[{var}]" for var in index_vars
        )
        update_index_vars = (
            *prefix_loop_vars,
            sequence_loop_var,
            *tail_loop_vars,
        )

        def input_param(field: str, tensor: str) -> TensorParam:
            return TensorParam(
                params[field],
                emitter.ctx_dtype(tensor).c_type,
                emitter.param_array_suffix(
                    emitter.ctx_shape(tensor), emitter.dim_names_for(tensor)
                ),
                False,
                view=views.get(field),
            )

        # In place, past_cache is the output buffer and no parameter of its own.
        past_param = (
            None if self.in_place else input_param("past_cache", self.past_cache)
        )
        update_param = input_param("update", self.update)
        write_indices_param = (
            input_param("write_indices", self.write_indices)
            if self.write_indices is not None
            else None
        )
        batch_index_var = prefix_loop_vars[0] if prefix_loop_vars else "0"
        output_suffix = emitter.param_array_suffix(output_shape_tuple, output_dim_names)
        param_decls = [
            param.decl_spec()
            for param in (past_param, update_param, write_indices_param)
            if param is not None
        ]
        param_decls.append((params["output"], c_type, output_suffix, False))
        param_decls_rendered = emitter.build_param_decls(param_decls)
        rendered = (
            state.templates["tensor_scatter"]
            .render(
                model_name=model.name,
                op_name=op_name,
                past_cache_ref=(
                    past_param.ref_at(output_loop_vars)
                    if past_param is not None
                    else None
                ),
                in_place=self.in_place,
                write_index_ref=(
                    write_indices_param.ref_at((batch_index_var,))
                    if write_indices_param is not None
                    else None
                ),
                output=params["output"],
                params=param_decls_rendered,
                c_type=c_type,
                output_shape=output_shape,
                output_loop_vars=output_loop_vars,
                prefix_shape=prefix_shape,
                prefix_loop_vars=prefix_loop_vars,
                sequence_dim=update_shape[self.axis],
                sequence_loop_var=sequence_loop_var,
                tail_shape=tail_shape,
                tail_loop_vars=tail_loop_vars,
                output_index_expr=output_index_expr,
                update_index_expr=update_param.ref_at(update_index_vars),
                max_sequence_length=output_shape[self.axis],
                write_indices_present=self.write_indices is not None,
                write_index_var=write_index_var,
                cache_index_var=cache_index_var,
                circular=self.mode == "circular",
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.past_cache, emitter.ctx_shape(self.past_cache)),
            (self.update, emitter.ctx_shape(self.update)),
        ]
        if self.write_indices is not None:
            inputs.append((self.write_indices, emitter.ctx_shape(self.write_indices)))
        return tuple(inputs)


@dataclass(frozen=True)
class TransposeOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # the fold composes Transposes itself
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def value_source_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    perm: tuple[int, ...]

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]]:
        return {self.output: ("input0", TensorView.permutation(self.perm))}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dtype = emitter.ctx_dtype(self.output)
        c_type = dtype.c_type
        input_shape = emitter.ctx_shape(self.input0)
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dim_names = emitter.dim_names_for(self.input0)
        output_dim_names = emitter.dim_names_for(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_nest = ElementLoopNest.over(output_shape)
        output_suffix = emitter.param_array_suffix(
            output_shape_raw, output_dim_names, dtype=dtype
        )
        input_suffix = emitter.param_array_suffix(
            input_shape, input_dim_names, dtype=dtype
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        if not input_shape:
            input_indices = [loop_nest.index_vars[0]]
        else:
            input_indices = [None] * len(self.perm)
            for output_axis, input_axis in enumerate(self.perm):
                input_indices[input_axis] = loop_nest.index_vars[output_axis]
        rendered = (
            state.templates["transpose"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                input_suffix=input_suffix,
                output_suffix=output_suffix,
                loop_nest=loop_nest,
                input_indices=input_indices,
                is_string=dtype == ScalarType.STRING,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        if len(self.perm) != len(input_shape):
            raise ShapeInferenceError(
                "Transpose perm rank must match input rank, "
                f"got perm {self.perm} for input shape {input_shape}"
            )
        output_shape = tuple(input_shape[axis] for axis in self.perm)
        ctx.set_shape(self.output, output_shape)


@dataclass(frozen=True)
class ReshapeOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # ONNX reads its input flat
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        """A view if the Reshape only inserts or removes axes of extent 1
        (Squeeze, Unsqueeze): the other axes keep their order."""
        input_shape = ctx.shape(self.input0)
        output_shape = ctx.shape(self.output)
        kept_inputs = [axis for axis, dim in enumerate(input_shape) if dim != 1]
        kept_outputs = [axis for axis, dim in enumerate(output_shape) if dim != 1]
        if len(kept_inputs) != len(kept_outputs) or not all(
            same_dim(ctx, self.input0, source, self.output, axis)
            for source, axis in zip(kept_inputs, kept_outputs)
        ):
            return None
        view_axis_of = dict(zip(kept_inputs, kept_outputs))
        view = TensorView(
            tuple(
                ViewAxis(view_axis_of[axis]) if axis in view_axis_of else ViewAxis(None)
                for axis in range(len(input_shape))
            ),
            tuple(
                None if axis in kept_outputs else 1 for axis in range(len(output_shape))
            ),
        )
        return {self.output: ("input0", view)}

    def value_source_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <string.h>"}

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        input_shape = emitter.ctx_shape(self.input0)
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dim_names = emitter.dim_names_for(self.input0)
        output_dim_names = emitter.dim_names_for(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_suffix = emitter.param_array_suffix(input_shape, input_dim_names)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        loop_nest = ElementLoopNest.over(output_shape)
        # Unsqueeze/Squeeze-like reshapes index the input directly; the
        # generic kernel needs ONNX's flattened view of the input.
        input_index = (
            self.unit_axes_input_index(
                CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names),
                output_shape,
                loop_nest.index_vars,
            )
            if input_shape
            and output_shape_raw
            and emitter.ctx_dtype(self.output) != ScalarType.STRING
            else None
        )
        strided_input = any(dim.storage is not None for dim in input_dim_names.values())
        if input_index is not None or strided_input:
            if input_index is None:
                # A view into a larger buffer (a growing state): the flat view
                # of the generic kernel would use wrong strides.
                raise CodegenError(
                    f"{self.kind} {self.output}: reading a growing state buffer "
                    f"(input shape {input_shape}) is only supported when the "
                    "reshape only inserts or removes axes of size 1"
                )
            rendered = (
                state.templates["reshape_unit_axes"]
                .render(
                    op_name=op_name,
                    input0=params["input0"],
                    output=params["output"],
                    params=param_decls,
                    loop_nest=loop_nest,
                    input_index=input_index,
                )
                .rstrip()
            )
            return emitter.with_node_comment(model, ctx.op_index, rendered)
        rendered = (
            state.templates["reshape"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                input_suffix=input_suffix,
                output_suffix=output_suffix,
                loop_nest=loop_nest,
                input_offset=self.row_major_offset(loop_nest.index_vars, output_shape),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    @staticmethod
    def row_major_offset(
        index_vars: tuple[str, ...], dims: tuple[int | str, ...]
    ) -> str:
        """Offset of the element `index_vars` in the row-major order of `dims`, e.g.
        `((i0 * 3 + i1) * 5 + i2)`; subscripts `0` drop out."""
        offset = "0"
        for var, dim in zip(index_vars, dims):
            if offset == "0":
                offset = var
            elif var == "0":
                offset = f"({offset} * {dim})"
            else:
                offset = f"({offset} * {dim} + {var})"
        return offset

    @staticmethod
    def unit_axes_input_index(
        input_dims: tuple[int | str, ...],
        output_dims: tuple[int | str, ...],
        index_vars: tuple[str, ...],
    ) -> str | None:
        """Input subscript of a reshape that only adds or drops size-1 axes.

        The axes that are not 1 must appear in the same order with the same
        extent (dynamic ones by name); each takes the subscript of its
        output axis, size-1 input axes take 0. ``None`` for other reshapes.
        """

        def unit(dim: int | str) -> bool:
            return isinstance(dim, int) and dim == 1

        # An unnamed dynamic dim (-1) cannot be matched to its output axis.
        if any(isinstance(dim, int) and dim < 0 for dim in (*input_dims, *output_dims)):
            return None
        output_axes = [axis for axis, dim in enumerate(output_dims) if not unit(dim)]
        subscripts: list[str] = []
        next_output = 0
        for dim in input_dims:
            if unit(dim):
                subscripts.append("[0]")
                continue
            if next_output >= len(output_axes):
                return None
            output_axis = output_axes[next_output]
            if str(output_dims[output_axis]) != str(dim):
                return None
            subscripts.append(f"[{index_vars[output_axis]}]")
            next_output += 1
        if next_output != len(output_axes):
            return None
        return "".join(subscripts)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        output_shape = ctx.shape(self.output)
        if _shape_product(input_shape) != _shape_product(output_shape):
            input_dim_params = ctx.graph.find_value(self.input0).tensor_type.dim_params
            output_dim_params = ctx.graph.find_value(self.output).tensor_type.dim_params
            if any(input_dim_params) or any(output_dim_params):
                return
            raise ShapeInferenceError(
                f"{self.kind} input/output element counts must match, "
                f"got {input_shape} and {output_shape}"
            )


def _matrix_batch_loops(shape: tuple[str | int, ...]) -> dict[str, object]:
    """Template arguments of a kernel over the last two axes (`row`, `col`) of `shape`, with
    one loop per leading batch axis."""
    batch_vars = tuple(f"i{axis}" for axis in range(len(shape) - 2))
    return {
        "batch_vars": batch_vars,
        "batch_sizes": shape[:-2],
        "rows": shape[-2],
        "cols": shape[-1],
        "index": "".join(f"[{var}]" for var in batch_vars) + "[row][col]",
    }


@dataclass(frozen=True)
class EyeLikeOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    k: int

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # Reads no element; the output has the shape the view gives.
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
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
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["eye_like"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                input_suffix=input_param.suffix,
                output_suffix=output_suffix,
                **_matrix_batch_loops(shape),
                k=self.k,
                zero_literal=zero_literal,
                one_literal=f"(({c_type})1)",
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class BernoulliOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    seed: int | None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        zero_literal = output_dtype.zero_literal
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = emitter.ctx_shape(self.output)
        output_dtype = emitter.ctx_dtype(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        loop_vars = CEmitterCompat.loop_vars(output_shape)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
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
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        one_literal = (
            "true" if output_dtype == ScalarType.BOOL else f"({output_dtype.c_type})1"
        )
        zero_literal = (
            "false" if output_dtype == ScalarType.BOOL else output_dtype.zero_literal
        )
        rendered = (
            state.templates["bernoulli"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_expr=input_param.ref_at(loop_vars),
                output=params["output"],
                output_index_expr="".join(f"[{var}]" for var in loop_vars),
                shape=shape,
                loop_vars=loop_vars,
                seed=self.seed if self.seed is not None else 0,
                one_literal=one_literal,
                zero_literal=zero_literal,
                dim_args=dim_args,
                params=param_decls,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class RandomUniformOp(RenderableOpBase):
    __io_inputs__ = ()
    __io_outputs__ = ("output",)
    output: str
    low: float
    high: float
    seed: int | None

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        params = emitter.shared_param_map([("output", self.output)])
        param_decls = emitter.build_param_decls(
            [
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["random_uniform"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                output=params["output"],
                shape=CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names),
                loop_vars=CEmitterCompat.loop_vars(output_shape),
                output_index_expr="".join(
                    f"[{var}]" for var in CEmitterCompat.loop_vars(output_shape)
                ),
                low=self.low,
                high=self.high,
                c_type=output_dtype.c_type,
                seed=self.seed if self.seed is not None else 0,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def call_args(self) -> tuple[str, ...]:
        return (self.output,)


@dataclass(frozen=True)
class RandomUniformLikeOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    low: float
    high: float
    seed: int | None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # Reads no element; the output has the shape the view gives.
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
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
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["random_uniform"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                output=params["output"],
                shape=CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names),
                loop_vars=CEmitterCompat.loop_vars(output_shape),
                output_index_expr="".join(
                    f"[{var}]" for var in CEmitterCompat.loop_vars(output_shape)
                ),
                low=self.low,
                high=self.high,
                c_type=output_dtype.c_type,
                seed=self.seed if self.seed is not None else 0,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class DropoutOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0", "ratio", "training_mode")
    __io_outputs__ = ("output", "mask")
    input0: str
    output: str
    ratio: str | None
    training_mode: str | None
    mask: str | None
    seed: int | None

    def required_includes(self, ctx: OpContext) -> set[str]:
        if self.training_mode is not None or self.mask is not None:
            return {"#include <stdbool.h>"}
        return set()

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "ratio", "training_mode")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_dtype = emitter.ctx_dtype(self.output)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("ratio", self.ratio),
                ("training_mode", self.training_mode),
                ("output", self.output),
                ("mask", self.mask),
            ]
        )
        views = input_views(emitter, self)
        input_params = {
            field: emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in (
                ("input0", self.input0),
                ("ratio", self.ratio),
                ("training_mode", self.training_mode),
            )
            if tensor is not None
        }
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        mask_param = (
            emitter.tensor_param(self, self.mask, params["mask"], is_output=True)
            if self.mask is not None
            else None
        )
        param_decls = emitter.build_param_decls(
            [
                *(param.decl_spec() for param in input_params.values()),
                output_param.decl_spec(),
                *((mask_param.decl_spec(),) if mask_param is not None else ()),
            ]
        )
        shape = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        loop_vars = CEmitterCompat.loop_vars(output_shape)
        output_subscripts = loop_vars if output_shape else ()
        index_expr = "".join(f"[{var}]" for var in output_subscripts)

        def scalar_ref(field: str) -> str | None:
            # ratio and training_mode are scalars or of shape [1].
            param = input_params.get(field)
            if param is None:
                return None
            rank = len(emitter.ctx_shape(getattr(self, field)))
            return param.ref_at(("0",) * rank)

        rendered = (
            state.templates["dropout"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_ref=input_params["input0"].ref_at(output_subscripts),
                ratio_ref=scalar_ref("ratio"),
                training_mode_ref=scalar_ref("training_mode"),
                output_ref=output_param.ref(index_expr),
                mask_ref=mask_param.ref(index_expr) if mask_param else None,
                params=param_decls,
                dim_args=dim_args,
                shape=shape,
                loop_vars=loop_vars,
                c_type=output_dtype.c_type,
                seed=self.seed if self.seed is not None else 0,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        outputs: list[tuple[str, tuple[int, ...], ScalarType]] = [
            (
                self.output,
                emitter.ctx_shape(self.output),
                emitter.ctx_dtype(self.output),
            )
        ]
        if self.mask is not None:
            outputs.append(
                (self.mask, emitter.ctx_shape(self.mask), emitter.ctx_dtype(self.mask))
            )
        return tuple(outputs)


def _trilu_offset(k: int, rows: int | str, cols: int | str) -> int:
    """The constant diagonal offset of Trilu clamped to the `idx_t` range of the kernel: an offset
    beyond the matrix selects all or nothing, like `-rows` or `cols`."""
    if isinstance(rows, int) and isinstance(cols, int):
        return max(-rows, min(cols, k))
    limit = 2**31 - 1
    return max(-limit, min(limit, k))


@dataclass(frozen=True)
class TriluOp(RenderableOpBase):
    __io_inputs__ = ("input0", "k_input")
    __io_outputs__ = ("output",)
    input0: str
    output: str
    upper: bool
    k_value: int
    k_input: str | None

    __scalar_rank0__ = True

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "k_input")

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        if self.k_input is not None:
            return {ctx.dtype(self.k_input)}
        return set()

    def call_args(self) -> tuple[str, ...]:
        args = [self.input0, self.output]
        if self.k_input is not None:
            args.append(self.k_input)
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        zero_literal = output_dtype.zero_literal
        output_shape = emitter.ctx_shape(self.output)
        emitter.ctx_dtype(self.input0)
        param_specs = [("input0", self.input0), ("output", self.output)]
        if self.k_input is not None:
            param_specs.append(("k_input", self.k_input))
        params = emitter.shared_param_map(param_specs)
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        views = input_views(emitter, self)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        param_decls = [
            input_param.decl_spec(),
            (params["output"], c_type, output_suffix, False),
        ]
        k_ref = None
        if self.k_input is not None:
            k_param = emitter.tensor_param(
                self,
                self.k_input,
                params["k_input"],
                is_output=False,
                view=views.get("k_input"),
            )
            param_decls.append(k_param.decl_spec())
            k_ref = k_param.ref_at(["0"] * len(emitter.ctx_shape(self.k_input)))
        batch_loops = _matrix_batch_loops(shape)
        rendered = (
            state.templates["trilu"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                k_ref=k_ref,
                params=emitter.build_param_decls(param_decls),
                c_type=c_type,
                k_c_type=(
                    emitter.ctx_dtype(self.k_input).c_type
                    if self.k_input is not None
                    else ScalarType.I64.c_type
                ),
                output_suffix=output_suffix,
                input_ref=input_param.ref_at(
                    [*batch_loops["batch_vars"], "row", "col"]
                ),
                **batch_loops,
                k_value=_trilu_offset(self.k_value, shape[-2], shape[-1]),
                upper=self.upper,
                zero_literal=zero_literal,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input0, emitter.ctx_shape(self.input0))
        ]
        if self.k_input is not None:
            inputs.append((self.k_input, emitter.ctx_shape(self.k_input)))
        return tuple(inputs)


@dataclass(frozen=True)
class TileOp(RenderableOpBase):
    __io_inputs__ = ("input0", "repeats_input")
    __io_outputs__ = ("output",)
    input0: str
    repeats_input: str
    output: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        view = input_views(emitter, self).get("input0")
        input_shape = seen_shape(emitter.ctx_shape(self.input0), view)
        input_dim_names = seen_dim_names(emitter.dim_names_for(self.input0), view)
        output_shape_raw = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("repeats_input", self.repeats_input),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_nest = ElementLoopNest.over(output_shape)
        index_vars = loop_nest.index_vars
        input_param = TensorParam(
            params["input0"],
            c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.input0), emitter.dim_names_for(self.input0)
            ),
            False,
            view=view,
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    params["repeats_input"],
                    emitter.ctx_dtype(self.repeats_input).c_type,
                    emitter.param_array_suffix(
                        emitter.ctx_shape(self.repeats_input),
                        emitter.dim_names_for(self.repeats_input),
                    ),
                    True,
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        # Output index `i` reads the input at `i % input_dim` on every axis
        input_dims = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        input_expr = input_param.ref_at(
            tuple(
                "0" if dim == 1 else f"{var} % {dim}"
                for var, dim in zip(index_vars, input_dims)
            )
        )
        rendered = (
            state.templates["broadcast_copy"]
            .render(
                model_name=model.name,
                op_name=op_name,
                output=params["output"],
                params=param_decls,
                output_shape=output_shape,
                loop_nest=loop_nest,
                input_expr=input_expr,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class CenterCropPadOp(RenderableOpBase):
    __io_inputs__ = ("input0", "shape_input")
    __io_outputs__ = ("output",)
    input0: str
    shape_input: str
    output: str
    axes: (
        tuple[int, ...] | None
    )  # None means all axes; already normalized (non-negative)
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # The kernel reads no element of `shape_input`: the output shape is static.
        return ("input0", "shape_input")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        input_shape_raw = list(self.input_shape)
        output_shape_raw = list(self.output_shape)
        rank = len(output_shape_raw)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("shape_input", self.shape_input),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            tuple(output_shape_raw), output_dim_names
        )
        out_loop_vars = CEmitterCompat.loop_vars(tuple(output_shape_raw))
        input_param = _viewed_param(emitter, self, "input0", params["input0"], c_type)
        shape_param = _viewed_param(
            emitter,
            self,
            "shape_input",
            params["shape_input"],
            emitter.ctx_dtype(self.shape_input).c_type,
        )
        output_suffix = emitter.param_array_suffix(
            tuple(output_shape_raw), output_dim_names
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                shape_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        # Compute per-axis crop_start and pad_start
        axes = self.axes if self.axes is not None else tuple(range(rank))
        crop_starts = [0] * rank
        pad_starts = [0] * rank
        for a in axes:
            in_dim = input_shape_raw[a]
            out_dim = output_shape_raw[a]
            if in_dim > out_dim:
                crop_starts[a] = (in_dim - out_dim) // 2
            elif out_dim > in_dim:
                pad_starts[a] = (out_dim - in_dim) // 2
        rendered = (
            state.templates["center_crop_pad"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_shape=output_shape,
                input_shape=input_shape_raw,
                out_loop_vars=out_loop_vars,
                in_vars=[f"in_{axis}" for axis in range(rank)],
                crop_starts=crop_starts,
                pad_starts=pad_starts,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class PadOp(RenderableOpBase):
    __io_inputs__ = ("input0", "pads_input", "axes_input", "value_input")
    __io_outputs__ = ("output",)
    input0: str
    output: str
    pads_begin: tuple[int, ...] | None
    pads_end: tuple[int, ...] | None
    pads_input: str | None
    pads_values: tuple[int, ...] | None
    axes_input: str | None
    mode: str
    value: float | int | bool
    value_input: str | None
    # Set when the op that computes the input wrote it into the interior of
    # the output already (`--tensor-views multi-write`): the kernel writes
    # only the padding, and the input is no parameter.
    input_in_place: bool = False

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <stddef.h>"}

    def call_args(self) -> tuple[str, ...]:
        args = super().call_args()
        return args[1:] if self.input_in_place else args

    def interior_view(self, ctx: OpContext) -> TensorView | None:
        """Where the input lies in the output, if the input may be written
        there by the op that computes it: constant padding with static,
        non-negative pads and static shapes. Axes without padding are read
        whole."""
        if (
            self.mode != "constant"
            or self.pads_input is not None
            or self.axes_input is not None
            or self.value_input is not None
            or self.pads_begin is None
            or self.pads_end is None
        ):
            return None
        shape = ctx.shape(self.input0)
        if (
            not shape
            or any(dim <= 0 for dim in (*shape, *ctx.shape(self.output)))
            or any(pad < 0 for pad in (*self.pads_begin, *self.pads_end))
        ):
            return None
        return TensorView.inside(
            self.pads_begin,
            tuple(
                None if begin == end == 0 else dim
                for dim, begin, end in zip(shape, self.pads_begin, self.pads_end)
            ),
        )

    def with_input_in_place(self) -> "PadOp":
        """The variant that writes only the padding: the input is in the
        output buffer already."""
        return dataclasses.replace(self, input_in_place=True)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        if self.input_in_place:
            return self._emit_padding_only(emitter, ctx)
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        input_param = TensorParam(
            self.input0,
            c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.input0), emitter.dim_names_for(self.input0)
            ),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        input_shape_raw = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape = CEmitterCompat.shape_dim_exprs(input_shape_raw, input_dim_names)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        in_loop_vars = CEmitterCompat.loop_vars(input_shape_raw)
        out_loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        idx_vars = tuple(f"pad_idx{index}" for index in range(len(output_shape_raw)))
        reflect_vars = tuple(
            f"pad_reflect{index}" for index in range(len(output_shape_raw))
        )
        pads_c_type = None
        pads_suffix = None
        pads_values = self.pads_values
        if self.pads_input is not None:
            pads_c_type = emitter.ctx_dtype(self.pads_input).c_type
            pads_suffix = emitter.param_array_suffix(
                emitter.ctx_shape(self.pads_input),
                emitter.dim_names_for(self.pads_input),
            )
        elif pads_values is not None:
            pads_c_type = "int64_t"

        axes_c_type = None
        axes_suffix = None
        axes_length = None
        if self.axes_input is not None:
            axes_c_type = emitter.ctx_dtype(self.axes_input).c_type
            axes_suffix = emitter.param_array_suffix(
                emitter.ctx_shape(self.axes_input),
                emitter.dim_names_for(self.axes_input),
            )
            axes_length = emitter.ctx_shape(self.axes_input)[0]
            pad_begin_exprs = tuple(
                f"pad_begin[{index}]" for index in range(len(output_shape_raw))
            )
        elif self.pads_input is not None:
            pad_begin_exprs = tuple(
                f"{self.pads_input}[{index}]" for index in range(len(output_shape_raw))
            )
        else:
            pad_begin_exprs = tuple(str(value) for value in (self.pads_begin or ()))
        if self.value_input is not None:
            value_suffix = emitter.param_array_suffix(
                emitter.ctx_shape(self.value_input),
                emitter.dim_names_for(self.value_input),
            )
            pad_value_expr = f"{self.value_input}[0]"
        else:
            value_suffix = None
            pad_value_expr = emitter.format_literal(
                emitter.ctx_dtype(self.output), self.value
            )
        # Constant padding with static non-negative pads and static shapes: fill the output and
        # copy the input into it with plain loop nests, without a bounds check per element
        direct_constant = (
            self.mode == "constant"
            and self.pads_input is None
            and self.axes_input is None
            and self.pads_begin is not None
            and self.pads_end is not None
            and all(pad >= 0 for pad in (*self.pads_begin, *self.pads_end))
            and not input_dim_names
            and not output_dim_names
            and len(input_shape_raw) > 0
        )
        rendered = (
            state.templates["pad"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=self.input0,
                pads_input=self.pads_input,
                axes_input=self.axes_input,
                value_input=self.value_input,
                output=self.output,
                c_type=c_type,
                pads_c_type=pads_c_type,
                axes_c_type=axes_c_type,
                input_suffix=input_param.suffix,
                input_copy_ref=input_param.ref_at(in_loop_vars),
                input_ref=input_param.ref_at(idx_vars),
                pads_suffix=pads_suffix,
                axes_suffix=axes_suffix,
                value_suffix=value_suffix,
                output_suffix=emitter.param_array_suffix(
                    output_shape_raw, output_dim_names
                ),
                input_shape=input_shape,
                output_shape=output_shape,
                in_loop_vars=in_loop_vars,
                out_loop_vars=out_loop_vars,
                pad_begin_exprs=pad_begin_exprs,
                axes_length=axes_length,
                pads_values=pads_values,
                mode=self.mode,
                pad_value_expr=pad_value_expr,
                idx_vars=idx_vars,
                reflect_vars=reflect_vars,
                direct_constant=direct_constant,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def _emit_padding_only(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        """The kernel that writes the border around the input, which is in
        place: one loop nest per slab, each element once."""
        assert self.pads_begin is not None and self.pads_end is not None
        state = emitter.require_emit_state()
        model = state.model
        c_type = emitter.op_output_dtype(self).c_type
        shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map([("output", self.output)])
        value = emitter.format_literal(emitter.ctx_dtype(self.output), self.value)
        copies = tuple(
            {
                "part": slab,
                "target": f"{params['output']}{slab.whole_index}",
                "source": value,
            }
            for slab in _border_slabs(self.pads_begin, self.pads_end, shape)
        )
        param_decls = emitter.build_param_decls(
            [
                (
                    params["output"],
                    c_type,
                    emitter.param_array_suffix(
                        shape, emitter.dim_names_for(self.output)
                    ),
                    False,
                )
            ]
        )
        rendered = (
            state.templates["part_copy"]
            .render(
                op_name=emitter.op_function_name(model, ctx.op_index),
                params=param_decls,
                copies=copies,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.input0, emitter.ctx_shape(self.input0))
        ]
        if self.pads_input is not None:
            inputs.append((self.pads_input, emitter.ctx_shape(self.pads_input)))
        if self.axes_input is not None:
            inputs.append((self.axes_input, emitter.ctx_shape(self.axes_input)))
        if self.value_input is not None:
            inputs.append((self.value_input, emitter.ctx_shape(self.value_input)))
        return tuple(inputs)


def _border_slabs(
    begin: Sequence[int], end: Sequence[int], shape: Sequence[int]
) -> tuple[ConcatPart, ...]:
    """The border of a padded tensor of `shape`, as disjoint boxes: per axis,
    the padding before and after the input along it, within the input's
    range on the axes before it and whole on the axes after it."""
    slabs: list[ConcatPart] = []
    inner = [dim - first - last for dim, first, last in zip(shape, begin, end)]
    for axis in range(len(shape)):
        for start, extent in (
            (0, begin[axis]),
            (begin[axis] + inner[axis], end[axis]),
        ):
            starts = [*begin[:axis], start, *(0 for _ in shape[axis + 1 :])]
            extents = [*inner[:axis], extent, *shape[axis + 1 :]]
            if all(dim > 0 for dim in extents):
                slabs.append(ConcatPart.box(starts, extents))
    return tuple(slabs)


@dataclass(frozen=True)
class DepthToSpaceOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    blocksize: int
    mode: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = _viewed_param(emitter, self, "input0", params["input0"], c_type)
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_dims = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_dims = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["depth_to_space"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                batch=input_dims[0],
                in_channels=input_dims[1],
                out_channels=output_dims[1],
                out_h=output_dims[2],
                out_w=output_dims[3],
                blocksize=self.blocksize,
                mode=self.mode,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class SpaceToDepthOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    blocksize: int
    mode: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = _viewed_param(emitter, self, "input0", params["input0"], c_type)
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_dims = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_dims = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["space_to_depth"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input_at=input_param.ref_at,
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                batch=input_dims[0],
                in_channels=input_dims[1],
                out_channels=output_dims[1],
                out_h=output_dims[2],
                out_w=output_dims[3],
                blocksize=self.blocksize,
                mode=self.mode,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class SliceOp(RenderableOpBase):
    __io_inputs__ = (
        "input0",
        "starts_input",
        "ends_input",
        "axes_input",
        "steps_input",
    )
    __io_outputs__ = ("output",)
    input0: str
    output: str
    starts: tuple[int, ...] | None
    steps: tuple[int, ...] | None
    axes: tuple[int, ...] | None
    starts_input: str | None
    ends_input: str | None
    axes_input: str | None
    steps_input: str | None

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        dtypes: set[ScalarType] = set()
        for name in (
            self.starts_input,
            self.ends_input,
            self.axes_input,
            self.steps_input,
        ):
            if name is not None:
                dtypes.add(ctx.dtype(name))
        return dtypes

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        """A view if the starts and steps are constants."""
        if self.starts is None or self.steps is None:
            return None
        output_shape = ctx.shape(self.output)
        if 0 in output_shape:
            return None
        extents: list[int | None] = []
        for axis, (start, step) in enumerate(zip(self.starts, self.steps)):
            if (start, step) == (0, 1) and same_dim(
                ctx, self.input0, axis, self.output, axis
            ):
                extents.append(None)
            elif output_shape[axis] < 0:
                return None
            else:
                extents.append(output_shape[axis])
        view = TensorView(
            tuple(
                ViewAxis(axis, start, step)
                for axis, (start, step) in enumerate(zip(self.starts, self.steps))
            ),
            tuple(extents),
        )
        return {self.output: ("input0", view)}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        name_params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("starts_input", self.starts_input),
                ("ends_input", self.ends_input),
                ("axes_input", self.axes_input),
                ("steps_input", self.steps_input),
                ("output", self.output),
            ]
        )
        view = input_views(emitter, self).get("input0")
        input_param = TensorParam(
            name_params["input0"],
            c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.input0),
                emitter.dim_names_for(self.input0),
                dtype=output_dtype,
            ),
            False,
            view=view,
        )
        input_shape_raw = seen_shape(emitter.ctx_shape(self.input0), view)
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dim_names = seen_dim_names(emitter.dim_names_for(self.input0), view)
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        if self.starts is not None and self.steps is not None:
            input_indices: list[str] = []
            for start, step, loop_var in zip(self.starts, self.steps, loop_vars):
                if step == 1:
                    if start == 0:
                        input_indices.append(loop_var)
                    else:
                        input_indices.append(f"{start} + {loop_var}")
                else:
                    input_indices.append(f"{start} + {step} * {loop_var}")
            output_suffix = emitter.param_array_suffix(
                output_shape_raw, output_dim_names, dtype=output_dtype
            )
            param_decls = emitter.build_param_decls(
                [
                    input_param.decl_spec(),
                    (name_params["output"], c_type, output_suffix, False),
                ]
            )
            rendered = (
                state.templates["slice"]
                .render(
                    model_name=model.name,
                    op_name=op_name,
                    output=name_params["output"],
                    params=param_decls,
                    c_type=c_type,
                    output_shape=output_shape,
                    loop_vars=loop_vars,
                    input_ref=input_param.ref_at(input_indices),
                    is_string=output_dtype == ScalarType.STRING,
                )
                .rstrip()
            )
            return emitter.with_node_comment(model, ctx.op_index, rendered)
        output_suffix = emitter.param_array_suffix(
            output_shape_raw, output_dim_names, dtype=output_dtype
        )
        params = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    (
                        name_params["starts_input"],
                        emitter.ctx_dtype(self.starts_input).c_type,
                        emitter.param_array_suffix(
                            emitter.ctx_shape(self.starts_input)
                        ),
                        True,
                    )
                    if self.starts_input
                    else (None, "", "", True)
                ),
                (
                    (
                        name_params["ends_input"],
                        emitter.ctx_dtype(self.ends_input).c_type,
                        emitter.param_array_suffix(emitter.ctx_shape(self.ends_input)),
                        True,
                    )
                    if self.ends_input
                    else (None, "", "", True)
                ),
                (
                    (
                        name_params["axes_input"],
                        emitter.ctx_dtype(self.axes_input).c_type,
                        emitter.param_array_suffix(emitter.ctx_shape(self.axes_input)),
                        True,
                    )
                    if self.axes_input
                    else (None, "", "", True)
                ),
                (
                    (
                        name_params["steps_input"],
                        emitter.ctx_dtype(self.steps_input).c_type,
                        emitter.param_array_suffix(emitter.ctx_shape(self.steps_input)),
                        True,
                    )
                    if self.steps_input
                    else (None, "", "", True)
                ),
                (name_params["output"], c_type, output_suffix, False),
            ]
        )
        input_dims = CEmitterCompat.shape_dim_exprs(input_shape_raw, input_dim_names)
        rendered = (
            state.templates["slice_dynamic"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=params,
                input_ref=input_param.ref_at(
                    tuple(
                        f"start_indices[{axis}] + ({var} * step_values[{axis}])"
                        for axis, var in enumerate(loop_vars)
                    )
                ),
                starts_input=name_params["starts_input"],
                ends_input=name_params["ends_input"],
                axes_input=name_params["axes_input"],
                steps_input=name_params["steps_input"],
                output=name_params["output"],
                c_type=c_type,
                input_shape=input_dims,
                output_shape=output_shape,
                output_loop_vars=loop_vars,
                input_rank=len(input_shape_raw),
                starts_len=(
                    emitter.ctx_shape(self.starts_input)[0] if self.starts_input else 0
                ),
                is_string=output_dtype == ScalarType.STRING,
                i64_min=emitter.scalar_fn(ScalarFunction.MINIMUM, ScalarType.I64),
                i64_max=emitter.scalar_fn(ScalarFunction.MAXIMUM, ScalarType.I64),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ResizeOp(RenderableOpBase):
    __io_inputs__ = ("input0", "roi_input", "scales_input", "sizes_input")
    __io_outputs__ = ("output",)
    input0: str
    output: str
    scales: tuple[float, ...]
    scales_input: str | None
    sizes_input: str | None
    roi_input: str | None
    axes: tuple[int, ...]
    mode: str
    coordinate_transformation_mode: str
    nearest_mode: str
    cubic_coeff_a: float
    exclude_outside: bool
    extrapolation_value: float
    antialias: bool
    keep_aspect_ratio_policy: str

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "roi_input", "scales_input", "sizes_input")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        name_params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("roi_input", self.roi_input),
                ("scales_input", self.scales_input),
                ("sizes_input", self.sizes_input),
                ("output", self.output),
            ]
        )
        params_by_field = {
            field: _viewed_param(
                emitter,
                self,
                field,
                name_params[field],
                c_type if field == "input0" else emitter.ctx_dtype(tensor).c_type,
                with_dim_names=False,
            )
            for field, tensor in (
                ("input0", self.input0),
                ("roi_input", self.roi_input),
                ("scales_input", self.scales_input),
                ("sizes_input", self.sizes_input),
            )
            if tensor
        }
        input_shape_raw = seen_shape(
            emitter.ctx_shape(self.input0), params_by_field["input0"].view
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        output_suffix = emitter.param_array_suffix(output_shape_raw)
        params = emitter.build_param_decls(
            [
                *(param.decl_spec() for param in params_by_field.values()),
                (name_params["output"], c_type, output_suffix, False),
            ]
        )
        rank = len(input_shape_raw)
        scales_axis_map = None
        if self.scales_input:
            scales_len = seen_shape(
                emitter.ctx_shape(self.scales_input),
                params_by_field["scales_input"].view,
            )[0]
            scales_axis_map = (
                tuple(range(scales_len))
                if scales_len == rank
                else tuple(range(len(self.axes)))
            )
        sizes_axis_map = None
        if self.sizes_input:
            sizes_len = seen_shape(
                emitter.ctx_shape(self.sizes_input), params_by_field["sizes_input"].view
            )[0]
            sizes_axis_map = (
                tuple(range(sizes_len))
                if sizes_len == rank
                else tuple(range(len(self.axes)))
            )
        roi_axis_map = None
        if self.roi_input:
            roi_len = seen_shape(
                emitter.ctx_shape(self.roi_input), params_by_field["roi_input"].view
            )[0]
            roi_axis_map = (
                tuple(range(roi_len // 2))
                if roi_len == 2 * rank
                else tuple(range(len(self.axes)))
            )
        rendered = (
            state.templates["resize"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=params,
                output=name_params["output"],
                c_type=c_type,
                input_shape=input_shape_raw,
                output_shape=output_shape_raw,
                rank=len(input_shape_raw),
                loop_vars=CEmitterCompat.loop_vars(output_shape_raw),
                idx_vars=tuple(f"idx{dim}" for dim in range(len(input_shape_raw))),
                scales=self.scales,
                **{
                    f"{field}_at": param.ref_at
                    for field, param in params_by_field.items()
                },
                scales_input=name_params["scales_input"],
                sizes_input=name_params["sizes_input"],
                roi_input=name_params["roi_input"],
                axes=self.axes,
                scales_axis_map=scales_axis_map,
                sizes_axis_map=sizes_axis_map,
                roi_axis_map=roi_axis_map,
                mode=self.mode,
                coordinate_transformation_mode=self.coordinate_transformation_mode,
                nearest_mode=self.nearest_mode,
                cubic_coeff_a=emitter.format_double(self.cubic_coeff_a),
                exclude_outside=self.exclude_outside,
                extrapolation_value=emitter.format_double(self.extrapolation_value),
                antialias=self.antialias,
                keep_aspect_ratio_policy=self.keep_aspect_ratio_policy,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class GridSampleOp(RenderableOpBase):
    __io_inputs__ = ("input0", "grid")
    __io_outputs__ = ("output",)
    input0: str
    grid: str
    output: str
    mode: str
    padding_mode: str
    align_corners: bool

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "grid")

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        grid_dtype = ctx.dtype(self.grid)
        if not grid_dtype.is_float:
            raise UnsupportedOpError(
                f"{self.kind} grid dtype must be float, got {grid_dtype.onnx_name}"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_dtype)
            output_dtype = input_dtype
        if output_dtype != input_dtype:
            raise UnsupportedOpError(
                f"{self.kind} output dtype must match input dtype {input_dtype.onnx_name}, "
                f"got {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        grid_shape = ctx.shape(self.grid)
        output_shape = ctx.shape(self.output)
        if len(input_shape) < 3:
            raise ShapeInferenceError(
                f"{self.kind} input rank must be >= 3, got {len(input_shape)}"
            )
        spatial_rank = len(input_shape) - 2
        if spatial_rank > 3:
            raise UnsupportedOpError(
                f"{self.kind} supports up to 3 spatial dims, got {spatial_rank}"
            )
        if len(grid_shape) != spatial_rank + 2:
            raise ShapeInferenceError(
                f"{self.kind} grid rank must be {spatial_rank + 2}, got {len(grid_shape)}"
            )
        if len(output_shape) != len(input_shape):
            raise ShapeInferenceError(
                f"{self.kind} output rank must match input rank {len(input_shape)}, got {len(output_shape)}"
            )
        if output_shape[:2] != input_shape[:2]:
            raise ShapeInferenceError(
                f"{self.kind} output batch/channels must match input, got {output_shape[:2]} vs {input_shape[:2]}"
            )
        if output_shape[2:] != grid_shape[1:-1]:
            raise ShapeInferenceError(
                f"{self.kind} output spatial dims must match grid dims {grid_shape[1:-1]}, got {output_shape[2:]}"
            )
        if grid_shape[-1] != spatial_rank:
            raise ShapeInferenceError(
                f"{self.kind} grid last dim must equal spatial rank {spatial_rank}, got {grid_shape[-1]}"
            )

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        grid_dtype = emitter.ctx_dtype(self.grid)
        input_param = _viewed_param(
            emitter, self, "input0", self.input0, c_type, with_dim_names=False
        )
        grid_param = _viewed_param(
            emitter, self, "grid", self.grid, grid_dtype.c_type, with_dim_names=False
        )
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        output_shape = emitter.ctx_shape(self.output)
        spatial_rank = len(input_shape) - 2
        input_spatial = input_shape[2:]
        output_spatial = output_shape[2:]
        output_suffix = emitter.param_array_suffix(output_shape)
        params = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                grid_param.decl_spec(),
                (self.output, c_type, output_suffix, False),
            ]
        )
        output_loop_vars = CEmitterCompat.loop_vars(output_shape)
        rendered = (
            state.templates["grid_sample"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=params,
                input_at=input_param.ref_at,
                grid_at=grid_param.ref_at,
                output=self.output,
                c_type=c_type,
                output_shape=output_shape,
                spatial_rank=spatial_rank,
                input_spatial=input_spatial,
                output_spatial=output_spatial,
                output_loop_vars=output_loop_vars,
                idx_vars=[f"idx{dim}" for dim in range(spatial_rank)],
                mode=self.mode,
                padding_mode=self.padding_mode,
                align_corners=self.align_corners,
                linear_offsets=tuple(itertools.product((0, 1), repeat=spatial_rank)),
                cubic_offsets=tuple(itertools.product(range(4), repeat=spatial_rank)),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class AffineGridOp(RenderableOpBase):
    __io_inputs__ = ("theta", "size")
    __io_outputs__ = ("grid",)
    theta: str
    size: str
    grid: str
    align_corners: bool
    spatial_rank: int  # 2 or 3

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # The kernel reads no element of `size`: the grid shape is static.
        return ("theta", "size")

    def infer_types(self, ctx: OpContext) -> None:
        theta_dtype = ctx.dtype(self.theta)
        if not theta_dtype.is_float:
            raise UnsupportedOpError(
                f"{self.kind} theta dtype must be float, got {theta_dtype.onnx_name}"
            )
        try:
            grid_dtype = ctx.dtype(self.grid)
        except ShapeInferenceError:
            ctx.set_dtype(self.grid, theta_dtype)
            grid_dtype = theta_dtype
        if grid_dtype != theta_dtype:
            raise UnsupportedOpError(
                f"{self.kind} grid dtype must match theta dtype {theta_dtype.onnx_name}, "
                f"got {grid_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        theta_shape = ctx.shape(self.theta)
        size_shape = ctx.shape(self.size)
        if len(theta_shape) != 3:
            raise ShapeInferenceError(
                f"{self.kind} theta must have rank 3, got {len(theta_shape)}"
            )
        if len(size_shape) != 1:
            raise ShapeInferenceError(
                f"{self.kind} size must have rank 1, got {len(size_shape)}"
            )
        n = theta_shape[0]
        spatial_rank = self.spatial_rank
        grid_shape = ctx.shape(self.grid)
        if len(grid_shape) != spatial_rank + 2:
            raise ShapeInferenceError(
                f"{self.kind} grid rank must be {spatial_rank + 2}, got {len(grid_shape)}"
            )
        if grid_shape[0] != n:
            raise ShapeInferenceError(
                f"{self.kind} grid batch dim must be {n}, got {grid_shape[0]}"
            )
        if grid_shape[-1] != spatial_rank:
            raise ShapeInferenceError(
                f"{self.kind} grid last dim must be {spatial_rank}, got {grid_shape[-1]}"
            )

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        acc_type = emitter.accumulation_dtype(output_dtype).c_type
        grid_shape = emitter.ctx_shape(self.grid)
        spatial_rank = self.spatial_rank
        n = grid_shape[0]
        spatial_dims = grid_shape[1:-1]  # (H, W) for 2D, (D, H, W) for 3D
        theta_param = _viewed_param(
            emitter, self, "theta", self.theta, c_type, with_dim_names=False
        )
        size_param = _viewed_param(
            emitter, self, "size", self.size, "int64_t", with_dim_names=False
        )
        grid_suffix = emitter.param_array_suffix(grid_shape)
        params = emitter.build_param_decls(
            [
                theta_param.decl_spec(),
                size_param.decl_spec(),
                (self.grid, c_type, grid_suffix, False),
            ]
        )
        rendered = (
            state.templates["affine_grid"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=params,
                theta_at=theta_param.ref_at,
                grid=self.grid,
                c_type=c_type,
                acc_type=acc_type,
                n=n,
                spatial_dims=spatial_dims,
                spatial_rank=spatial_rank,
                align_corners=self.align_corners,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ConstantOfShapeOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # generator: reads only the shape values
    __io_outputs__ = ("output",)
    input0: str
    output: str
    value: float | int | bool

    def extra_model_dtypes(self, ctx: OpContext) -> set["ScalarType"]:
        return {ctx.dtype(self.input0)}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_shape_raw = emitter.ctx_shape(self.output)
        input_shape = emitter.ctx_shape(self.input0)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        array_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        input_suffix = emitter.param_array_suffix(input_shape)
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], input_dtype.c_type, input_suffix, True),
                (params["output"], output_dtype.c_type, array_suffix, False),
            ]
        )
        rendered = (
            state.templates["constant_of_shape"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                c_type=output_dtype.c_type,
                input_suffix=input_suffix,
                array_suffix=array_suffix,
                loop_nest=loop_nest,
                value_literal=emitter.format_literal(output_dtype, self.value),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ShapeOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    start: int | None
    end: int | None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # Reads no element, only the shape the view gives.
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        view = input_views(emitter, self).get("input0")
        input_param = emitter.tensor_param(
            self, self.input0, params["input0"], is_output=False, view=view
        )
        input_shape = seen_shape(emitter.ctx_shape(self.input0), view)
        output_shape = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        input_dim_names = seen_dim_names(emitter.dim_names_for(self.input0), view)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        input_dims = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        rank = len(input_shape)
        start_index = 0 if self.start is None else self.start
        end_index = rank if self.end is None else self.end
        if start_index < 0:
            start_index += rank
        if end_index < 0:
            end_index += rank
        start_index = max(0, min(start_index, rank))
        end_index = max(0, min(end_index, rank))
        rendered = (
            state.templates["shape"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                c_type=output_dtype.c_type,
                output_suffix=output_suffix,
                values=[
                    (
                        emitter.format_literal(output_dtype, value)
                        if isinstance(value, int)
                        else f"({output_dtype.c_type})({value})"
                    )
                    for value in input_dims[start_index:end_index]
                ],
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class SizeOp(RenderableOpBase):
    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        view = input_views(emitter, self).get("input0")
        # The size of the tensor the op sees: a view can broadcast (Expand).
        input_shape = seen_shape(emitter.ctx_shape(self.input0), view)
        output_shape = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        input_param = emitter.tensor_param(
            self, self.input0, params["input0"], is_output=False, view=view
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["size"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                c_type=output_dtype.c_type,
                output_suffix=output_suffix,
                value=emitter.format_literal(
                    output_dtype, CEmitterCompat.element_count(input_shape)
                ),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # Reads no element, only the shape the view gives.
        return ("input0",)


@dataclass(frozen=True)
class OptionalHasElementOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # optional or sequence storage
    __io_outputs__ = ("output",)
    input0: str
    output: str
    input_is_optional: bool

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_shape = emitter.ctx_shape(self.input0)
        output_shape = emitter.ctx_shape(self.output)
        input_dim_names = emitter.dim_names_for(self.input0)
        output_dim_names = emitter.dim_names_for(self.output)
        input_suffix = emitter.param_array_suffix(input_shape, input_dim_names)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        optional_flags = emitter.optional_input_flag_map(model)
        input_flag = optional_flags.get(self.input0)
        param_defs: list[tuple[str, str, str, bool]] = [
            (params["input0"], input_dtype.c_type, input_suffix, True),
        ]
        input_present_expr = "1"
        if self.input_is_optional:
            if input_flag is None:
                raise CodegenError("OptionalHasElement expects an optional input flag.")
            param_defs.append((input_flag, "_Bool", "", True))
            input_present_expr = input_flag
        param_defs.append((params["output"], output_dtype.c_type, output_suffix, False))
        param_decls = emitter.build_param_decls(param_defs)
        rendered = (
            state.templates["optional_has_element"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                input_present=input_present_expr,
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                input_suffix=input_suffix,
                output_suffix=output_suffix,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def call_args(self) -> tuple[str, ...]:
        if self.input_is_optional:
            return (self.input0, f"{self.input0}_present", self.output)
        return (self.input0, self.output)

    def validate(self, ctx: OpContext) -> None:
        value = ctx.graph.find_value(self.input0)
        if value.type.is_optional != self.input_is_optional:
            raise UnsupportedOpError(
                f"{self.kind} optional input typing mismatch for {self.input0}."
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            return None
        if output_dtype != ScalarType.BOOL:
            raise UnsupportedOpError(
                f"{self.kind} expects bool output, got {output_dtype.onnx_name}"
            )
        return None

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, ScalarType.BOOL)
            return None
        if output_dtype != ScalarType.BOOL:
            raise UnsupportedOpError(
                f"{self.kind} expects bool output, got {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        try:
            output_shape = ctx.shape(self.output)
        except ShapeInferenceError:
            ctx.set_shape(self.output, ())
            return None
        if output_shape not in {(), (1,)}:
            raise UnsupportedOpError(
                f"{self.kind} expects scalar output, got shape {output_shape}"
            )


@dataclass(frozen=True)
class OptionalHasElementAbsentOp(RenderableOpBase):
    __io_inputs__ = ()
    __io_outputs__ = ("output",)
    output: str

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map([("output", self.output)])
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            f"EMX_NODE_FN void {op_name}({dim_args}{', '.join(param_decls)}) {{\n"
            f"    {params['output']}[0] = 0;\n"
            "}"
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def call_args(self) -> tuple[str, ...]:
        return (self.output,)

    def validate(self, ctx: OpContext) -> None:
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            return None
        if output_dtype != ScalarType.BOOL:
            raise UnsupportedOpError(
                f"{self.kind} expects bool output, got {output_dtype.onnx_name}"
            )


@dataclass(frozen=True)
class OptionalGetElementOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # optional or sequence storage
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shape_raw = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        output_dtype = emitter.ctx_dtype(self.output)
        output_suffix = emitter.param_array_suffix(
            output_shape_raw, output_dim_names, dtype=output_dtype
        )
        input_suffix = emitter.param_array_suffix(
            output_shape_raw, emitter.dim_names_for(self.input0), dtype=output_dtype
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["optional_get_element"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                input_suffix=input_suffix,
                output_suffix=output_suffix,
                shape=shape,
                loop_vars=loop_vars,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, input_dtype)
            return
        if output_dtype != input_dtype:
            raise UnsupportedOpError(
                f"{self.kind} expects matching input/output dtypes, "
                f"got {input_dtype.onnx_name} and {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        try:
            output_shape = ctx.shape(self.output)
        except ShapeInferenceError:
            ctx.set_shape(self.output, input_shape)
            return
        if output_shape != input_shape:
            raise UnsupportedOpError(
                f"{self.kind} expects matching input/output shapes, "
                f"got {input_shape} and {output_shape}"
            )


@dataclass(frozen=True)
class NonZeroOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape_raw = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        input_shape = CEmitterCompat.shape_dim_exprs(input_shape_raw, input_dim_names)
        loop_vars = CEmitterCompat.loop_vars(input_shape_raw)
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["nonzero"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                output=params["output"],
                params=param_decls,
                input_c_type=input_dtype.c_type,
                output_c_type=c_type,
                output_suffix=output_suffix,
                input_shape=input_shape,
                loop_vars=loop_vars,
                input_expr=input_param.ref_at(loop_vars),
                zero_literal=input_dtype.zero_literal,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def validate(self, ctx: OpContext) -> None:
        if len(ctx.shape(self.input0)) == 0:
            raise UnsupportedOpError(f"{self.kind} does not support scalar inputs")

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, ScalarType.I64)
            return
        if output_dtype != ScalarType.I64:
            raise UnsupportedOpError(
                f"{self.kind} output dtype must be int64, got {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        output_shape = ctx.shape(self.output)
        if len(output_shape) != 2:
            raise ShapeInferenceError(f"{self.kind} output must be 2D")
        if output_shape[0] != len(input_shape):
            raise ShapeInferenceError(
                f"{self.kind} output shape must be ({len(input_shape)}, N), got {output_shape}"
            )
        if output_shape[0] < 0 or output_shape[1] < 0:
            raise ShapeInferenceError(f"{self.kind} output shape must be non-negative")
        ctx.set_shape(self.output, output_shape)


@dataclass(frozen=True)
class UniqueOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # ONNX reads the input flat without axis
    __io_outputs__ = ("y", "indices", "inverse_indices", "counts")
    input0: str
    y: str
    indices: str | None
    inverse_indices: str
    counts: str
    axis: int | None
    sorted: bool
    # Y, indices and counts have a data-dependent length: they are sized to
    # the input length along the unique axis and the kernel reports the count.
    bounded_count: bool = False

    def infer_types(self, ctx: OpContext) -> None:
        input_dtype = ctx.dtype(self.input0)
        if input_dtype == ScalarType.STRING:
            raise UnsupportedOpError(f"{self.kind} does not support string input")
        y_dtype = ctx.dtype(self.y)
        if y_dtype != input_dtype:
            raise UnsupportedOpError(
                f"{self.kind} Y dtype must match input dtype {input_dtype.onnx_name}, got {y_dtype.onnx_name}"
            )
        for name in filter(None, (self.indices, self.inverse_indices, self.counts)):
            output_dtype = ctx.dtype(name)
            if output_dtype != ScalarType.I64:
                raise UnsupportedOpError(
                    f"{self.kind} output {name} must be int64, got {output_dtype.onnx_name}"
                )

    def runtime_output_dims(self) -> tuple[tuple[str, int], ...]:
        if not self.bounded_count:
            return ()
        unique_axis = 0 if self.axis is None else self.axis
        dims = [(self.y, unique_axis)]
        if self.indices is not None:
            dims.append((self.indices, 0))
        dims.append((self.counts, 0))
        return tuple(dims)

    def infer_shapes(self, ctx: OpContext) -> None:
        input_shape = ctx.shape(self.input0)
        if self.axis is None:
            source_length = _shape_product(input_shape)
        else:
            rank = len(input_shape)
            if self.axis < 0 or self.axis >= rank:
                raise ShapeInferenceError(
                    f"{self.kind} axis {self.axis} out of range for rank {rank}"
                )
            source_length = input_shape[self.axis]
        if any(dim < 0 for dim in input_shape):
            raise ShapeInferenceError(
                f"{self.kind} needs a static input shape, got {input_shape}. "
                "Hint: pin dynamic input dimensions with --input-dim."
            )
        unique_axis = 0 if self.axis is None else self.axis
        y_rank = 1 if self.axis is None else len(input_shape)
        declared = self._declared_unique_lengths(ctx, unique_axis, y_rank)
        if self.bounded_count:
            # The unique count is data dependent: size the outputs to the
            # upper bound, the kernel reports the valid extent at runtime.
            unique_length = source_length
        else:
            unique_length = declared[0]
        if any(length != unique_length for length in declared):
            raise ShapeInferenceError(
                f"{self.kind} Y/indices/counts lengths must match, got {declared}"
            )
        if unique_length > source_length:
            raise ShapeInferenceError(
                f"{self.kind} unique count {unique_length} exceeds the input "
                f"length {source_length}"
            )
        if self.axis is None:
            y_shape: tuple[int, ...] = (unique_length,)
        else:
            y_shape = (
                *input_shape[: self.axis],
                unique_length,
                *input_shape[self.axis + 1 :],
            )
        declared_y_shape = ctx.shape(self.y)
        for dim_index, (declared_dim, dim) in enumerate(zip(declared_y_shape, y_shape)):
            if dim_index != unique_axis and declared_dim >= 0 and declared_dim != dim:
                raise ShapeInferenceError(
                    f"{self.kind} Y output shape must match input outside axis "
                    f"{unique_axis}, got {declared_y_shape} for input {input_shape}"
                )
        inverse_shape = ctx.shape(self.inverse_indices)
        if len(inverse_shape) != 1 or inverse_shape[0] not in (-1, source_length):
            raise ShapeInferenceError(
                f"{self.kind} inverse_indices must have shape ({source_length},), "
                f"got {inverse_shape}"
            )
        ctx.set_shape(self.y, y_shape)
        if self.indices is not None:
            ctx.set_shape(self.indices, (unique_length,))
        ctx.set_shape(self.counts, (unique_length,))
        ctx.set_shape(self.inverse_indices, (source_length,))

    def _declared_unique_lengths(
        self, ctx: OpContext, unique_axis: int, y_rank: int
    ) -> tuple[int, ...]:
        """Static unique-axis lengths declared on Y, indices and counts."""
        y_shape = ctx.shape(self.y)
        if len(y_shape) != y_rank:
            raise ShapeInferenceError(
                f"{self.kind} Y output rank must be {y_rank}, got {len(y_shape)}"
            )
        lengths = [y_shape[unique_axis]]
        for name in filter(None, (self.indices, self.counts)):
            shape = ctx.shape(name)
            if len(shape) != 1:
                raise ShapeInferenceError(f"{self.kind} output {name} must be rank-1")
            lengths.append(shape[0])
        return tuple(length for length in lengths if length >= 0)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        param_name_pairs = [
            ("input0", self.input0),
            ("y", self.y),
            ("inverse_indices", self.inverse_indices),
            ("counts", self.counts),
        ]
        if self.indices is not None:
            param_name_pairs.insert(2, ("indices", self.indices))
        params = emitter.shared_param_map(param_name_pairs)
        input_shape = emitter.ctx_shape(self.input0)
        y_shape = emitter.ctx_shape(self.y)
        input_dtype = emitter.ctx_dtype(self.input0)
        y_dtype = emitter.ctx_dtype(self.y)
        inverse_dtype = emitter.ctx_dtype(self.inverse_indices)
        counts_dtype = emitter.ctx_dtype(self.counts)
        input_suffix = emitter.param_array_suffix(
            input_shape, emitter.dim_names_for(self.input0)
        )
        y_suffix = emitter.param_array_suffix(y_shape, emitter.dim_names_for(self.y))
        inverse_suffix = emitter.param_array_suffix(
            emitter.ctx_shape(self.inverse_indices),
            emitter.dim_names_for(self.inverse_indices),
        )
        counts_suffix = emitter.param_array_suffix(
            emitter.ctx_shape(self.counts), emitter.dim_names_for(self.counts)
        )
        param_decl_entries: list[tuple[str, str, str, bool]] = [
            (params["input0"], input_dtype.c_type, input_suffix, True),
            (params["y"], y_dtype.c_type, y_suffix, False),
        ]
        if self.indices is not None:
            indices_dtype = emitter.ctx_dtype(self.indices)
            indices_suffix = emitter.param_array_suffix(
                emitter.ctx_shape(self.indices), emitter.dim_names_for(self.indices)
            )
            param_decl_entries.append(
                (params["indices"], indices_dtype.c_type, indices_suffix, False)
            )
        param_decl_entries.extend(
            [
                (
                    params["inverse_indices"],
                    inverse_dtype.c_type,
                    inverse_suffix,
                    False,
                ),
                (params["counts"], counts_dtype.c_type, counts_suffix, False),
            ]
        )
        param_keys = {self.y: "y", self.indices: "indices", self.counts: "counts"}
        runtime_dims = [
            runtime_dim_name(params[param_keys[name]], axis)
            for name, axis in self.runtime_output_dims()
        ]
        param_decl_entries.extend(
            (runtime_dim, "idx_t *", "", False) for runtime_dim in runtime_dims
        )
        param_decls = emitter.build_param_decls(param_decl_entries)
        input_shape_exprs = CEmitterCompat.shape_dim_exprs(
            input_shape, emitter.dim_names_for(self.input0)
        )
        slice_vars = [f"d{index}" for index in range(len(input_shape))]
        rendered = (
            state.templates["unique"]
            .render(
                op_name=op_name,
                params=param_decls,
                dim_args=dim_args,
                input0=params["input0"],
                y=params["y"],
                indices=params.get("indices", ""),
                has_indices_output=self.indices is not None,
                inverse_indices=params["inverse_indices"],
                counts=params["counts"],
                input_shape=input_shape_exprs,
                slice_vars=slice_vars,
                slice_dims=[
                    (var, extent)
                    for index, (var, extent) in enumerate(
                        zip(slice_vars, input_shape_exprs)
                    )
                    if index != self.axis
                ],
                axis=-1 if self.axis is None else self.axis,
                flat_size=CEmitterCompat.element_count_expr(input_shape),
                axis_dim=(0 if self.axis is None else input_shape_exprs[self.axis]),
                y_axis_dim=(y_shape[0] if self.axis is None else y_shape[self.axis]),
                sorted_output=1 if self.sorted else 0,
                input_c_type=input_dtype.c_type,
                runtime_dims=runtime_dims,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        result: list[tuple[str, tuple[int, ...], "ScalarType"]] = [
            (self.y, emitter.ctx_shape(self.y), emitter.ctx_dtype(self.y)),
        ]
        if self.indices is not None:
            result.append(
                (
                    self.indices,
                    emitter.ctx_shape(self.indices),
                    emitter.ctx_dtype(self.indices),
                )
            )
        result.extend(
            [
                (
                    self.inverse_indices,
                    emitter.ctx_shape(self.inverse_indices),
                    emitter.ctx_dtype(self.inverse_indices),
                ),
                (
                    self.counts,
                    emitter.ctx_shape(self.counts),
                    emitter.ctx_dtype(self.counts),
                ),
            ]
        )
        return tuple(result)


@dataclass(frozen=True)
class NonMaxSuppressionOp(RenderableOpBase):
    __io_inputs__ = (
        "boxes",
        "scores",
        "max_output_boxes_per_class",
        "iou_threshold",
        "score_threshold",
    )
    __io_outputs__ = ("output",)
    boxes: str
    scores: str
    max_output_boxes_per_class: str | None
    iou_threshold: str | None
    score_threshold: str | None
    output: str
    center_point_box: int

    __scalar_rank0__ = True

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return (
            "boxes",
            "scores",
            "max_output_boxes_per_class",
            "iou_threshold",
            "score_threshold",
        )

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <limits.h>"}

    def _validate_scalar_input(
        self,
        ctx: OpContext,
        *,
        name: str,
        allowed_dtypes: set[ScalarType],
        label: str,
    ) -> None:
        dtype = ctx.dtype(name)
        if dtype not in allowed_dtypes:
            allowed = ", ".join(sorted(d.onnx_name for d in allowed_dtypes))
            raise UnsupportedOpError(
                f"{self.kind} {label} must be {allowed}, got {dtype.onnx_name}"
            )
        shape = ctx.shape(name)
        if shape not in {(), (1,)} and int(np.prod(shape, dtype=np.int64)) != 1:
            raise ShapeInferenceError(
                f"{self.kind} {label} must be a scalar tensor, got shape {shape}"
            )

    def validate(self, ctx: OpContext) -> None:
        boxes_shape = ctx.shape(self.boxes)
        scores_shape = ctx.shape(self.scores)
        if len(boxes_shape) != 3 or boxes_shape[2] != 4:
            raise ShapeInferenceError(
                f"{self.kind} boxes input must have shape "
                f"[num_batches, num_boxes, 4], got {boxes_shape}"
            )
        if len(scores_shape) != 3:
            raise ShapeInferenceError(
                f"{self.kind} scores input must have shape "
                f"[num_batches, num_classes, num_boxes], got {scores_shape}"
            )
        if boxes_shape[0] != scores_shape[0]:
            raise ShapeInferenceError(
                f"{self.kind} boxes/scores batch dims must match, "
                f"got {boxes_shape[0]} and {scores_shape[0]}"
            )
        if boxes_shape[1] != scores_shape[2]:
            raise ShapeInferenceError(
                f"{self.kind} boxes num_boxes dim {boxes_shape[1]} "
                f"must match scores num_boxes dim {scores_shape[2]}"
            )
        boxes_dtype = ctx.dtype(self.boxes)
        scores_dtype = ctx.dtype(self.scores)
        if boxes_dtype != scores_dtype or not boxes_dtype.is_float:
            raise UnsupportedOpError(
                f"{self.kind} boxes and scores must be the same float dtype, "
                f"got {boxes_dtype.onnx_name} and {scores_dtype.onnx_name}"
            )
        if self.max_output_boxes_per_class is not None:
            self._validate_scalar_input(
                ctx,
                name=self.max_output_boxes_per_class,
                allowed_dtypes={ScalarType.I32, ScalarType.I64},
                label="max_output_boxes_per_class input",
            )
        if self.iou_threshold is not None:
            self._validate_scalar_input(
                ctx,
                name=self.iou_threshold,
                allowed_dtypes={ScalarType.F32, ScalarType.F64},
                label="iou_threshold input",
            )
        if self.score_threshold is not None:
            self._validate_scalar_input(
                ctx,
                name=self.score_threshold,
                allowed_dtypes={ScalarType.F32, ScalarType.F64},
                label="score_threshold input",
            )
        if self.center_point_box not in {0, 1}:
            raise UnsupportedOpError(
                f"{self.kind} center_point_box must be 0 or 1, got {self.center_point_box}"
            )

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.boxes)
        ctx.dtype(self.scores)
        if self.max_output_boxes_per_class is not None:
            ctx.dtype(self.max_output_boxes_per_class)
        if self.iou_threshold is not None:
            ctx.dtype(self.iou_threshold)
        if self.score_threshold is not None:
            ctx.dtype(self.score_threshold)
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, ScalarType.I64)
            output_dtype = ScalarType.I64
        if output_dtype != ScalarType.I64:
            raise UnsupportedOpError(
                f"{self.kind} output dtype must be int64, got {output_dtype.onnx_name}"
            )

    def infer_shapes(self, ctx: OpContext) -> None:
        output_shape = ctx.shape(self.output)
        if len(output_shape) != 2 or output_shape[1] != 3:
            raise ShapeInferenceError(
                f"{self.kind} output must have shape [num_selected, 3], "
                f"got {output_shape}"
            )
        ctx.set_shape(self.output, output_shape)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        output_shape = emitter.ctx_shape(self.output)
        boxes_dtype = emitter.ctx_dtype(self.boxes)
        output_dtype = emitter.ctx_dtype(self.output)
        fields = (
            ("boxes", self.boxes),
            ("scores", self.scores),
            ("max_output_boxes_per_class", self.max_output_boxes_per_class),
            ("iou_threshold", self.iou_threshold),
            ("score_threshold", self.score_threshold),
        )
        params = emitter.shared_param_map([*fields, ("output", self.output)])
        views = input_views(emitter, self)
        inputs = {
            field: emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in fields
            if tensor is not None
        }
        # The optional scalars hold one element, whatever their shape.
        scalar_refs = {
            field: inputs[field].ref_at(["0"] * len(emitter.ctx_shape(tensor)))
            for field, tensor in fields[2:]
            if tensor is not None
        }
        boxes_shape = seen_shape(emitter.ctx_shape(self.boxes), inputs["boxes"].view)
        scores_shape = seen_shape(emitter.ctx_shape(self.scores), inputs["scores"].view)
        output_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output)
        )
        param_decls = emitter.build_param_decls(
            [
                *(
                    inputs[field].decl_spec()
                    if field in inputs
                    else (None, "", "", True)
                    for field, _ in fields
                ),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["nonmax_suppression"]
            .render(
                model_name=model.name,
                op_name=op_name,
                boxes_at=inputs["boxes"].ref_at,
                scores_at=inputs["scores"].ref_at,
                max_output_boxes_per_class=scalar_refs.get(
                    "max_output_boxes_per_class"
                ),
                iou_threshold=scalar_refs.get("iou_threshold"),
                score_threshold=scalar_refs.get("score_threshold"),
                output=params["output"],
                params=param_decls,
                input_c_type=boxes_dtype.c_type,
                output_c_type=output_dtype.c_type,
                compute_type=boxes_dtype.c_type,
                output_capacity=output_shape[0],
                num_batches=boxes_shape[0],
                num_boxes=boxes_shape[1],
                num_classes=scores_shape[1],
                center_point_box=self.center_point_box,
                compute_scalar_dtype=boxes_dtype,
                iou_threshold_default=boxes_dtype.zero_literal,
                score_threshold_default=boxes_dtype.zero_literal,
                score_threshold_enabled=self.score_threshold is not None,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.boxes, emitter.ctx_shape(self.boxes)),
            (self.scores, emitter.ctx_shape(self.scores)),
        ]
        if self.max_output_boxes_per_class is not None:
            inputs.append(
                (
                    self.max_output_boxes_per_class,
                    emitter.ctx_shape(self.max_output_boxes_per_class),
                )
            )
        if self.iou_threshold is not None:
            inputs.append((self.iou_threshold, emitter.ctx_shape(self.iou_threshold)))
        if self.score_threshold is not None:
            inputs.append(
                (self.score_threshold, emitter.ctx_shape(self.score_threshold))
            )
        return tuple(inputs)


@dataclass(frozen=True)
class ExpandOp(ShapeLikeOpBase):
    input0: str
    input_shape: str
    output: str

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        """The input broadcast to the output shape: an axis of extent 1 that is
        broadcast reads subscript 0, a new leading axis reads nothing."""
        input_shape = ctx.shape(self.input0)
        output_shape = ctx.shape(self.output)
        offset = len(output_shape) - len(input_shape)
        if offset < 0:
            return None
        source_axes: list[ViewAxis] = []
        followed: set[int] = set()
        for source, dim in enumerate(input_shape):
            axis = source + offset
            if same_dim(ctx, self.input0, source, self.output, axis):
                source_axes.append(ViewAxis(axis))
                followed.add(axis)
            elif dim == 1:
                source_axes.append(ViewAxis(None))
            else:
                return None
        extents: list[int | None] = []
        for axis, dim in enumerate(output_shape):
            if axis in followed:
                extents.append(None)
            elif dim < 0:
                return None
            else:
                extents.append(dim)
        return {self.output: ("input0", TensorView(tuple(source_axes), tuple(extents)))}

    def value_source_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    def _shape_data(self) -> str:
        return self.input0

    def _shape_output(self) -> str:
        return self.output

    def _shape_mode(self) -> str:
        return "expand"

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def _shape_spec(self, ctx: OpContext) -> tuple[int, ...]:
        initializer = ctx.initializer(self.input_shape)
        if initializer is not None:
            if initializer.type.dtype not in {ScalarType.I64, ScalarType.I32}:
                raise UnsupportedOpError(
                    f"{self.kind} shape input must be int64 or int32"
                )
            if len(initializer.type.shape) != 1:
                raise UnsupportedOpError(f"{self.kind} shape input must be a 1D tensor")
            values = np.array(initializer.data, dtype=np.int64).reshape(-1)
            if values.size == 0:
                raise ShapeInferenceError(f"{self.kind} shape input cannot be empty")
            return tuple(int(value) for value in values)
        dtype = ctx.dtype(self.input_shape)
        if dtype not in {ScalarType.I64, ScalarType.I32}:
            raise UnsupportedOpError(f"{self.kind} shape input must be int64 or int32")
        shape = ctx.shape(self.input_shape)
        if len(shape) != 1:
            raise UnsupportedOpError(f"{self.kind} shape input must be a 1D tensor")
        if shape[0] <= 0:
            raise ShapeInferenceError(f"{self.kind} shape input cannot be empty")
        output_shape = ctx.shape(self.output)
        if not output_shape:
            raise ShapeInferenceError(f"{self.kind} output shape must be specified")
        return output_shape


@dataclass(frozen=True)
class CumulativeOpBase(RenderableOpBase):
    """CumSum and CumProd: a running reduction along `axis`, written at every element."""

    __io_inputs__ = ("input0", "axis_input")
    __io_outputs__ = ("output",)
    input0: str
    axis_input: str | None
    axis: int | None
    output: str
    exclusive: bool
    reverse: bool

    # Subclasses set `__identity__` (the start value of the running reduction) and
    # `__accumulate_op__` (its C compound assignment)
    __scalar_rank0__ = True

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "axis_input")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.unique_param_map(
            [
                ("input0", self.input0),
                ("axis_input", self.axis_input),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        axis_param = (
            emitter.tensor_param(
                self,
                self.axis_input,
                params["axis_input"],
                is_output=False,
                view=views.get("axis_input"),
            )
            if self.axis_input is not None
            else None
        )
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        loop_vars = CEmitterCompat.loop_vars(input_shape)
        rendered = (
            state.templates["cumulative"]
            .render(
                model_name=model.name,
                op_name=op_name,
                input0=params["input0"],
                axis_input=params["axis_input"],
                axis_c_type=axis_param.c_type if axis_param else "int64_t",
                axis_suffix=axis_param.suffix if axis_param else "",
                axis_ref=(
                    axis_param.ref_at(["0"] * len(emitter.ctx_shape(self.axis_input)))
                    if axis_param
                    else ""
                ),
                axis_literal=self.axis,
                output=params["output"],
                c_type=c_type,
                identity=self.__identity__,
                accumulate_op=self.__accumulate_op__,
                input_suffix=input_param.suffix,
                output_suffix=emitter.param_array_suffix(input_shape, output_dim_names),
                input_shape=CEmitterCompat.shape_dim_exprs(
                    input_shape, input_dim_names
                ),
                input_ref=input_param.ref_at(loop_vars),
                loop_vars=loop_vars,
                rank=len(input_shape),
                exclusive=self.exclusive,
                reverse=self.reverse,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, emitter.ctx_shape(self.input0)),)


@dataclass(frozen=True)
class CumSumOp(CumulativeOpBase):
    __identity__ = 0
    __accumulate_op__ = "+="


@dataclass(frozen=True)
class CumProdOp(CumulativeOpBase):
    __identity__ = 1
    __accumulate_op__ = "*="


@dataclass(frozen=True)
class STFTOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("signal", "frame_step", "window", "frame_length_input")
    __io_outputs__ = ("output",)
    signal: str
    frame_step: str
    window: str | None
    frame_length_input: str | None
    output: str
    onesided: bool
    input_is_complex: bool
    fft_length: int
    window_length: int
    frame_length_literal: int
    use_runtime_frame_length: bool

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("signal", "frame_step", "window", "frame_length_input")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        views = input_views(emitter, self)
        signal_shape = seen_shape(emitter.ctx_shape(self.signal), views.get("signal"))
        output_shape = emitter.ctx_shape(self.output)
        stft_dtype = emitter.ctx_dtype(self.output)
        if stft_dtype != emitter.ctx_dtype(self.signal):
            raise CodegenError("STFT signal and output dtypes must match")
        if len(signal_shape) != 3 or len(output_shape) != 4:
            raise CodegenError("STFT expects signal rank 3 and output rank 4")
        if signal_shape[2] not in {1, 2}:
            raise CodegenError("STFT signal last dimension must be 1 or 2")
        if output_shape[3] != 2:
            raise CodegenError("STFT output last dimension must be 2")
        if self.onesided and self.input_is_complex:
            raise CodegenError("STFT onesided output is invalid for complex input")
        if self.fft_length <= 0:
            raise CodegenError("STFT frame_length must be > 0")
        if self.window_length <= 0:
            raise CodegenError("STFT window length must be > 0")

        frame_step_dtype = emitter.ctx_dtype(self.frame_step)
        if frame_step_dtype not in {ScalarType.I32, ScalarType.I64}:
            raise CodegenError("STFT frame_step must be int32 or int64")

        frame_length_c_type = frame_step_dtype.c_type
        if self.frame_length_input is not None:
            frame_length_dtype = emitter.ctx_dtype(self.frame_length_input)
            if frame_length_dtype not in {ScalarType.I32, ScalarType.I64}:
                raise CodegenError("STFT frame_length input must be int32 or int64")
            frame_length_c_type = frame_length_dtype.c_type

        params = emitter.unique_param_map(
            [
                ("signal", self.signal),
                ("frame_step", self.frame_step),
                ("window", self.window),
                ("frame_length_input", self.frame_length_input),
                ("output", self.output),
            ]
        )
        signal_param = emitter.tensor_param(
            self,
            self.signal,
            params["signal"],
            is_output=False,
            view=views.get("signal"),
        )
        window_param = (
            emitter.tensor_param(
                self,
                self.window,
                params["window"],
                is_output=False,
                view=views.get("window"),
            )
            if self.window is not None
            else None
        )
        frame_step_param = emitter.tensor_param(
            self, self.frame_step, params["frame_step"], is_output=False
        )
        frame_length_param = (
            emitter.tensor_param(
                self,
                self.frame_length_input,
                params["frame_length_input"],
                is_output=False,
            )
            if self.frame_length_input is not None
            else None
        )
        signal_dim_names = seen_dim_names(
            emitter.dim_names_for(self.signal), signal_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        signal_shape_expr = CEmitterCompat.shape_dim_exprs(
            signal_shape, signal_dim_names
        )
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )

        output_suffix = emitter.param_array_suffix(
            output_shape,
            output_dim_names,
            dtype=stft_dtype,
        )
        if self.window is not None:
            if emitter.ctx_dtype(self.window) != stft_dtype:
                raise CodegenError("STFT window dtype must match signal dtype")

        def scalar_ref(param: TensorParam | None, tensor: str | None) -> str | None:
            # frame_step and frame_length are scalars or of shape [1].
            if param is None or tensor is None:
                return None
            return param.ref_at(("0",) * len(emitter.ctx_shape(tensor)))

        param_decls = emitter.build_param_decls(
            [
                signal_param.decl_spec(),
                frame_step_param.decl_spec(),
                (
                    window_param.decl_spec()
                    if window_param is not None
                    else (None, "", "", True)
                ),
                (
                    frame_length_param.decl_spec()
                    if frame_length_param is not None
                    else (None, "", "", True)
                ),
                (params["output"], stft_dtype.c_type, output_suffix, False),
            ]
        )

        rendered = (
            state.templates["stft"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                signal_at=signal_param.ref_at,
                frame_step_ref=scalar_ref(frame_step_param, self.frame_step),
                window_at=window_param.ref_at if window_param is not None else None,
                frame_length_ref=scalar_ref(
                    frame_length_param, self.frame_length_input
                ),
                output=params["output"],
                c_type=stft_dtype.c_type,
                frame_step_c_type=frame_step_dtype.c_type,
                frame_length_c_type=frame_length_c_type,
                batch_expr=str(signal_shape_expr[0]),
                signal_length_expr=str(signal_shape_expr[1]),
                output_frames_expr=str(output_shape_expr[1]),
                output_bins_expr=str(output_shape_expr[2]),
                input_components=2 if self.input_is_complex else 1,
                fft_dtype=stft_dtype,
                fft_length=self.fft_length,
                window_length=self.window_length,
                frame_length_literal=self.frame_length_literal,
                use_runtime_frame_length=self.use_runtime_frame_length,
                use_window=self.window is not None,
                zero_literal=stft_dtype.zero_literal,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        inputs: list[tuple[str, tuple[int, ...]]] = [
            (self.signal, emitter.ctx_shape(self.signal)),
            (self.frame_step, ()),
        ]
        if self.window is not None:
            inputs.append((self.window, emitter.ctx_shape(self.window)))
        if self.frame_length_input is not None:
            inputs.append((self.frame_length_input, ()))
        return tuple(inputs)


@dataclass(frozen=True)
class LoopRangeOp(RenderableOpBase):
    __io_inputs__ = ("trip_count", "cond", "start", "delta")
    __reads_views__ = False  # control flow
    __io_outputs__ = ("final", "output")
    trip_count: str
    cond: str
    start: str
    delta: str
    final: str
    output: str
    add_table_data: tuple[float | int, ...] | None = None
    add_table_shape: tuple[int, ...] | None = None

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("trip_count", self.trip_count),
                ("cond", self.cond),
                ("start", self.start),
                ("delta", self.delta),
                ("final", self.final),
                ("output", self.output),
            ]
        )
        scalar_suffix = emitter.param_array_suffix(())
        output_shape = emitter.ctx_shape(self.output)
        output_suffix = emitter.param_array_suffix(output_shape)
        count_dtype = emitter.ctx_dtype(self.trip_count).c_type
        cond_dtype = emitter.ctx_dtype(self.cond).c_type
        param_decls = emitter.build_param_decls(
            [
                (params["trip_count"], count_dtype, scalar_suffix, True),
                (params["cond"], cond_dtype, scalar_suffix, True),
                (params["start"], c_type, scalar_suffix, True),
                (params["delta"], c_type, scalar_suffix, True),
                (params["final"], c_type, scalar_suffix, False),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        add_table_data = None
        state_size = 1
        if self.add_table_data is not None:
            add_table_data = [
                emitter.format_value(value, emitter.ctx_dtype(self.output))
                for value in self.add_table_data
            ]
            start_shape = emitter.ctx_shape(self.start)
            state_size = int(math.prod(start_shape)) if start_shape else 1
        rendered = (
            state.templates["loop_range"]
            .render(
                model_name=model.name,
                op_name=op_name,
                trip_count=params["trip_count"],
                cond=params["cond"],
                start=params["start"],
                delta=params["delta"],
                final=params["final"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                dim_args=dim_args,
                add_table_data=add_table_data,
                state_size=state_size,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            (self.trip_count, ()),
            (self.cond, ()),
            (self.start, ()),
            (self.delta, ()),
        )

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (self.final, emitter.ctx_shape(self.final), emitter.ctx_dtype(self.final)),
            (
                self.output,
                emitter.ctx_shape(self.output),
                emitter.ctx_dtype(self.output),
            ),
        )


@dataclass(frozen=True)
class LoopSequenceInsertOp(RenderableOpBase):
    __io_inputs__ = ("trip_count", "cond", "input_sequence")
    __reads_views__ = False  # control flow
    __io_outputs__ = ("output_sequence",)
    trip_count: str
    cond: str
    input_sequence: str
    output_sequence: str
    table_data: tuple[float | int, ...]
    table_shape: tuple[int, ...]
    elem_shape: tuple[int, ...]
    elem_dtype: ScalarType
    input_sequence_present: str | None = None
    # Name of the _Bool present flag passed to the C function. Set when
    # input_sequence is an Optional[Sequence]; None for plain Sequence inputs.
    default_sequence_data: tuple[float | int, ...] = ()
    # Initial sequence values used when input_sequence_present is False (absent).
    # Extracted from the then-branch SequenceConstruct in the loop body.
    prefix_slices: bool = False
    # When True, append x[:i+1] style slices from table_data instead of scalars.

    def call_args(self) -> tuple[str, ...]:
        args: list[str] = [
            self.trip_count,
            self.cond,
            self.input_sequence,
            f"{self.input_sequence}__count",
        ]
        if self.input_sequence_present is not None:
            args.append(self.input_sequence_present)
        args.extend(
            [
                self.output_sequence,
                f"{self.output_sequence}__count",
            ]
        )
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [
                ("trip_count", self.trip_count),
                ("cond", self.cond),
                ("input_sequence", self.input_sequence),
                ("input_sequence_present", self.input_sequence_present),
                ("output_sequence", self.output_sequence),
            ]
        )
        elem_shape = self.elem_shape
        elem_suffix = emitter.param_array_suffix(elem_shape)
        seq_dtype = self.elem_dtype
        scalar_suffix = emitter.param_array_suffix(())
        input_present_param = params.get("input_sequence_present")
        param_specs: list[tuple[str | None, str, str, bool]] = [
            (
                params["trip_count"],
                emitter.ctx_dtype(self.trip_count).c_type,
                scalar_suffix,
                True,
            ),
            (
                params["cond"],
                emitter.ctx_dtype(self.cond).c_type,
                scalar_suffix,
                True,
            ),
            (
                params["input_sequence"],
                seq_dtype.c_type,
                f"[EMX_SEQUENCE_MAX_LEN]{elem_suffix}",
                True,
            ),
            (f"{params['input_sequence']}__count", "idx_t", "", True),
        ]
        if input_present_param is not None:
            param_specs.append((input_present_param, "_Bool", "", True))
        output_dynamic_axes = emitter.sequence_dynamic_axes(self.output_sequence)
        param_specs.extend(
            [
                (
                    params["output_sequence"],
                    seq_dtype.c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{elem_suffix}",
                    False,
                ),
                (
                    f"{params['output_sequence']}__count",
                    "idx_t *",
                    "",
                    False,
                ),
                *[
                    (
                        emitter.sequence_dim_array_name(self.output_sequence, axis),
                        "idx_t",
                        "[EMX_SEQUENCE_MAX_LEN]",
                        False,
                    )
                    for axis in output_dynamic_axes
                ],
            ]
        )
        param_decls = emitter.build_param_decls(param_specs)
        table_data = [
            emitter.format_value(value, seq_dtype) for value in self.table_data
        ]
        default_data = [
            emitter.format_value(value, seq_dtype)
            for value in self.default_sequence_data
        ]
        rendered = (
            state.templates["loop_sequence_insert"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                trip_count=params["trip_count"],
                cond=params["cond"],
                input_sequence=params["input_sequence"],
                input_present=input_present_param,
                output_sequence=params["output_sequence"],
                table_data=table_data,
                table_len=self.table_shape[0],
                element_count=CEmitterCompat.element_count_expr(elem_shape),
                c_type=seq_dtype.c_type,
                default_data=default_data,
                default_count=len(self.default_sequence_data),
                prefix_slices=self.prefix_slices,
                output_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": emitter.sequence_dim_array_name(
                            self.output_sequence, axis
                        ),
                    }
                    for axis in output_dynamic_axes
                ),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        return self.elem_dtype

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.elem_shape

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return self.elem_dtype

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.trip_count, ()), (self.cond, ()))

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return ((self.output_sequence, self.elem_shape, self.elem_dtype),)


@dataclass(frozen=True)
class LoopSequenceMapOp(RenderableOpBase):
    __io_inputs__ = ("trip_count", "cond")
    __reads_views__ = False  # control flow
    __io_outputs__ = ("output_sequences",)
    __io_remap_extra__ = (
        "input_sequences",
        "input_tensors",
        "output_input0",
        "output_input1",
    )
    trip_count: str
    cond: str
    input_sequences: tuple[str, ...]
    input_tensors: tuple[str, ...]
    output_sequences: tuple[str, ...]
    output_kinds: tuple[str, ...]
    output_input0: tuple[str, ...]
    output_input1: tuple[str | None, ...]
    output_input0_is_sequence: tuple[bool, ...]
    output_input1_is_sequence: tuple[bool, ...]
    output_elem_shapes: tuple[tuple[int, ...], ...]
    output_elem_dtypes: tuple[ScalarType, ...]

    def call_args(self) -> tuple[str, ...]:
        args: list[str] = [self.trip_count, self.cond]
        for name in self.input_sequences:
            args.extend((name, f"{name}__count"))
        for name in self.input_tensors:
            args.append(name)
        for name in self.output_sequences:
            args.extend((name, f"{name}__count"))
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [
                ("trip_count", self.trip_count),
                ("cond", self.cond),
                *[
                    (f"input_sequence_{idx}", name)
                    for idx, name in enumerate(self.input_sequences)
                ],
                *[
                    (f"input_tensor_{idx}", name)
                    for idx, name in enumerate(self.input_tensors)
                ],
                *[
                    (f"output_sequence_{idx}", name)
                    for idx, name in enumerate(self.output_sequences)
                ],
            ]
        )
        scalar_suffix = emitter.param_array_suffix(())
        decls: list[tuple[str, str, str, bool]] = [
            (
                params["trip_count"],
                emitter.ctx_dtype(self.trip_count).c_type,
                scalar_suffix,
                True,
            ),
            (params["cond"], emitter.ctx_dtype(self.cond).c_type, scalar_suffix, True),
        ]
        seq_param_by_name = {
            name: params[f"input_sequence_{idx}"]
            for idx, name in enumerate(self.input_sequences)
        }
        tensor_param_by_name = {
            name: params[f"input_tensor_{idx}"]
            for idx, name in enumerate(self.input_tensors)
        }
        for idx, name in enumerate(self.input_sequences):
            seq_dtype = emitter.ctx_sequence_elem_type(name).dtype
            seq_shape = emitter.sequence_storage_shape(name)
            decls.append(
                (
                    params[f"input_sequence_{idx}"],
                    seq_dtype.c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{emitter.param_array_suffix(seq_shape)}",
                    True,
                )
            )
            decls.append(
                (f"{params[f'input_sequence_{idx}']}__count", "idx_t", "", True)
            )
            for axis in emitter.sequence_dynamic_axes(name):
                decls.append(
                    (
                        emitter.sequence_dim_array_name(name, axis),
                        "idx_t",
                        "[EMX_SEQUENCE_MAX_LEN]",
                        True,
                    )
                )
        for idx, name in enumerate(self.input_tensors):
            dtype = emitter.ctx_dtype(name)
            shape = emitter.ctx_shape(name)
            decls.append(
                (
                    params[f"input_tensor_{idx}"],
                    dtype.c_type,
                    emitter.param_array_suffix(shape),
                    True,
                )
            )
        for idx, name in enumerate(self.output_sequences):
            seq_dtype = emitter.ctx_sequence_elem_type(name).dtype
            seq_shape = emitter.sequence_storage_shape(name)
            decls.append(
                (
                    params[f"output_sequence_{idx}"],
                    seq_dtype.c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{emitter.param_array_suffix(seq_shape)}",
                    False,
                )
            )
            decls.append(
                (f"{params[f'output_sequence_{idx}']}__count", "idx_t *", "", False)
            )
            for axis in emitter.sequence_dynamic_axes(name):
                decls.append(
                    (
                        emitter.sequence_dim_array_name(name, axis),
                        "idx_t",
                        "[EMX_SEQUENCE_MAX_LEN]",
                        False,
                    )
                )
        param_decls = emitter.build_param_decls(decls)

        def _runtime_output_shape_exprs(
            sequence_name: str,
            output_elem_shape: tuple[int, ...],
        ) -> tuple[str | int, ...]:
            dynamic_axes = set(emitter.sequence_dynamic_axes(sequence_name))
            return tuple(
                (
                    f"{emitter.sequence_dim_array_name(sequence_name, axis)}[(idx_t)i]"
                    if axis in dynamic_axes
                    else dim
                )
                for axis, dim in enumerate(output_elem_shape)
            )

        lines = [f"void {op_name}({dim_args}{', '.join(param_decls)}) {{"]
        lines.append(
            f"    const int64_t trip_raw = (int64_t){params['trip_count']}[0];"
        )
        lines.append(f"    const bool enabled = {params['cond']}[0];")
        lines.append(
            "    int64_t iter_limit = (enabled && trip_raw > 0) ? trip_raw : 0;"
        )
        for idx, name in enumerate(self.input_sequences):
            lines.append(
                f"    if (iter_limit > (int64_t){params[f'input_sequence_{idx}']}__count) iter_limit = (int64_t){params[f'input_sequence_{idx}']}__count;"
            )
        lines.append(
            "    if (iter_limit > (int64_t)EMX_SEQUENCE_MAX_LEN) iter_limit = (int64_t)EMX_SEQUENCE_MAX_LEN;"
        )
        lines.append("    for (int64_t i = 0; i < iter_limit; ++i) {")
        for out_idx, out_name in enumerate(self.output_sequences):
            out_param = params[f"output_sequence_{out_idx}"]
            kind = self.output_kinds[out_idx]
            in0 = self.output_input0[out_idx]
            in1 = self.output_input1[out_idx]
            in0_seq = self.output_input0_is_sequence[out_idx]
            in1_seq = self.output_input1_is_sequence[out_idx]
            output_elem_shape = emitter.sequence_storage_shape(out_name)
            elem_count = CEmitterCompat.element_count_expr(
                _runtime_output_shape_exprs(out_name, output_elem_shape)
            )
            for axis in emitter.sequence_dynamic_axes(out_name):
                if kind == "shape":
                    if in0_seq:
                        lines.append(
                            f"        {emitter.sequence_dim_array_name(out_name, axis)}[(idx_t)i] = 1;"
                        )
                    else:
                        dim_ref = emitter.dim_names_for(in0).get(axis)
                        dim_expr = (
                            dim_ref.name
                            if dim_ref is not None
                            else emitter.ctx_shape(in0)[axis]
                        )
                        lines.append(
                            f"        {emitter.sequence_dim_array_name(out_name, axis)}[(idx_t)i] = {dim_expr};"
                        )
                elif in0_seq:
                    lines.append(
                        f"        {emitter.sequence_dim_array_name(out_name, axis)}[(idx_t)i] = "
                        f"{emitter.sequence_dim_array_name(in0, axis)}[(idx_t)i];"
                    )
                else:
                    dim_ref = emitter.dim_names_for(in0).get(axis)
                    dim_expr = (
                        dim_ref.name
                        if dim_ref is not None
                        else emitter.ctx_shape(in0)[axis]
                    )
                    lines.append(
                        f"        {emitter.sequence_dim_array_name(out_name, axis)}[(idx_t)i] = {dim_expr};"
                    )
            if kind == "shape":
                source_shape = (
                    CEmitterCompat.shape_dim_exprs(
                        emitter.sequence_storage_shape(in0),
                        {},
                    )
                    if in0_seq
                    else CEmitterCompat.shape_dim_exprs(
                        emitter.ctx_shape(in0),
                        emitter.dim_names_for(in0),
                    )
                )
                for dim_idx, dim in enumerate(source_shape):
                    if in0_seq and dim_idx in emitter.sequence_dynamic_axes(in0):
                        dim_expr = (
                            f"{emitter.sequence_dim_array_name(in0, dim_idx)}[(idx_t)i]"
                        )
                    else:
                        dim_expr = dim
                    lines.append(
                        f"        {out_param}[(idx_t)i][{dim_idx}] = {dim_expr};"
                    )
            elif kind == "identity":
                src_name = (
                    seq_param_by_name[in0] if in0_seq else tensor_param_by_name[in0]
                )
                src = f"{src_name}[(idx_t)i]" if in0_seq else src_name
                lines.append(
                    f"        for (idx_t e = 0; e < {elem_count}; ++e) {{ {out_param}[(idx_t)i][e] = {src}[e]; }}"
                )
            elif kind == "add" and in1 is not None:
                src0_name = (
                    seq_param_by_name[in0] if in0_seq else tensor_param_by_name[in0]
                )
                src1_name = (
                    seq_param_by_name[in1] if in1_seq else tensor_param_by_name[in1]
                )
                src0 = f"{src0_name}[(idx_t)i]" if in0_seq else src0_name
                src1 = f"{src1_name}[(idx_t)i]" if in1_seq else src1_name
                lines.append(
                    f"        for (idx_t e = 0; e < {elem_count}; ++e) {{ {out_param}[(idx_t)i][e] = {src0}[e] + {src1}[e]; }}"
                )
        lines.append("    }")
        for out_idx, _ in enumerate(self.output_sequences):
            lines.append(
                f"    *{params[f'output_sequence_{out_idx}']}__count = (idx_t)iter_limit;"
            )
        lines.append("}")
        return emitter.with_node_comment(model, ctx.op_index, "\n".join(lines))

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        return self.output_elem_dtypes[0]

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_elem_shapes[0]

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return self.output_elem_dtypes[0]

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.trip_count, ()), (self.cond, ()))

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return tuple(
            (
                output_name,
                emitter.sequence_storage_shape(output_name),
                output_dtype,
            )
            for output_name, output_dtype in zip(
                self.output_sequences, self.output_elem_dtypes
            )
        )


@dataclass(frozen=True)
class RangeOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("start", "limit", "delta")
    __reads_views__ = False  # generator: reads only scalar limits
    __io_outputs__ = ("output",)
    start: str
    limit: str
    delta: str
    output: str

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("start", self.start),
                ("limit", self.limit),
                ("delta", self.delta),
                ("output", self.output),
            ]
        )
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        loop_nest = ElementLoopNest.over(
            CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        )
        # The inputs are scalars; an export may give them the shape [1].
        scalars = {
            name: emitter.tensor_param(self, tensor, params[name], is_output=False)
            for name, tensor in (
                ("start", self.start),
                ("limit", self.limit),
                ("delta", self.delta),
            )
        }
        param_decls = emitter.build_param_decls(
            [
                *(param.decl_spec() for param in scalars.values()),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["range"]
            .render(
                model_name=model.name,
                op_name=op_name,
                start=scalars["start"].ref("[0]"),
                limit=params["limit"],
                delta=scalars["delta"].ref("[0]"),
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                loop_nest=loop_nest,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.start, ()), (self.limit, ()), (self.delta, ()))


def _signal_index(signal_rank: int, axis: int, axis_var: str) -> str:
    return "".join(
        f"[{axis_var}]" if dim == axis else f"[i{dim}]" for dim in range(signal_rank)
    )


@dataclass(frozen=True)
class DFTOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0", "axis_input")
    __io_outputs__ = ("output",)
    input0: str
    axis_input: str | None
    output: str
    axis: int | None
    dft_length: int | None
    axis_variants: tuple[int, ...]
    dft_lengths: tuple[int, ...]
    inverse: bool
    onesided: bool
    input_is_complex: bool
    fft_mode: str = "stockham_auto"

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "axis_input")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        views = input_views(emitter, self)
        input_shape = seen_shape(emitter.ctx_shape(self.input0), views.get("input0"))
        output_shape = emitter.ctx_shape(self.output)
        dft_dtype = emitter.ctx_dtype(self.output)
        if dft_dtype != emitter.ctx_dtype(self.input0):
            raise CodegenError("DFT input and output dtypes must match")
        if not self.axis_variants or len(self.axis_variants) != len(self.dft_lengths):
            raise CodegenError("DFT requires at least one valid axis variant")

        rank = len(input_shape)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("axis_input", self.axis_input),
                ("output", self.output),
            ]
        )
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        input_dim_names = seen_dim_names(
            emitter.dim_names_for(self.input0), input_param.view
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_shape_expr = CEmitterCompat.shape_dim_exprs(input_shape, input_dim_names)
        output_shape_expr = CEmitterCompat.shape_dim_exprs(
            output_shape, output_dim_names
        )
        if self.axis_input is not None and emitter.ctx_dtype(self.axis_input) not in {
            ScalarType.I32,
            ScalarType.I64,
        }:
            raise CodegenError("DFT axis input must be int32 or int64")
        axis_param = (
            emitter.tensor_param(
                self, self.axis_input, params["axis_input"], is_output=False
            )
            if self.axis_input is not None
            else None
        )
        # The axis input is a scalar or of shape [1].
        axis_ref = (
            axis_param.ref_at(("0",) * len(emitter.ctx_shape(self.axis_input)))
            if axis_param is not None and self.axis_input is not None
            else None
        )

        output_suffix = emitter.param_array_suffix(
            output_shape,
            output_dim_names,
            dtype=dft_dtype,
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    axis_param.decl_spec()
                    if axis_param is not None
                    else (None, "", "", True)
                ),
                (params["output"], dft_dtype.c_type, output_suffix, False),
            ]
        )
        axis_variants: list[dict[str, object]] = []
        signal_rank = rank - 1
        for axis, fft_length in zip(self.axis_variants, self.dft_lengths):
            if axis < 0 or axis >= signal_rank:
                raise CodegenError("DFT axis must target a signal dimension")
            if fft_length <= 0:
                raise CodegenError("DFT length must be > 0")
            stage_plan = emitter.dft_stockham_stage_plan(fft_length)
            use_fft = bool(stage_plan) and fft_length > 1
            twiddles = emitter.dft_twiddle_table(
                fft_length,
                inverse=self.inverse,
                dtype=dft_dtype,
            )
            batch_axes = tuple(dim for dim in range(signal_rank) if dim != axis)
            input_subscripts = tuple(
                "n" if dim == axis else f"i{dim}" for dim in range(signal_rank)
            )
            axis_variants.append(
                {
                    "axis": axis,
                    "loop_vars": tuple(f"i{dim}" for dim in batch_axes),
                    "loop_sizes": tuple(input_shape_expr[dim] for dim in batch_axes),
                    "input_re": input_param.ref_at((*input_subscripts, "0")),
                    "input_im": input_param.ref_at((*input_subscripts, "1")),
                    "output_index": _signal_index(signal_rank, axis, "k"),
                    "input_axis_expr": str(input_shape_expr[axis]),
                    "output_axis_expr": str(output_shape_expr[axis]),
                    "fft_length": fft_length,
                    "use_fft": use_fft,
                    "stage_data": [
                        {"kind": kind, "m": m, "l": stage_span}
                        for kind, m, stage_span in stage_plan
                    ],
                    "twiddle_re_values": [real for real, _ in twiddles],
                    "twiddle_im_values": [imag for _, imag in twiddles],
                    "twiddle_len": fft_length,
                    "inverse_scale": emitter.format_literal(
                        dft_dtype, 1.0 / float(fft_length)
                    ),
                }
            )

        if self.axis_input is None and len(axis_variants) != 1:
            raise CodegenError(
                "DFT with constant axis must lower to exactly one axis variant"
            )

        rendered = (
            state.templates["dft"]
            .render(
                model_name=model.name,
                op_name=op_name,
                params=param_decls,
                axis_ref=axis_ref,
                output=params["output"],
                c_type=dft_dtype.c_type,
                output_suffix=output_suffix,
                rank=rank,
                axis_variants=axis_variants,
                input_components=2 if self.input_is_complex else 1,
                output_components=1 if self.inverse and self.onesided else 2,
                inverse=self.inverse,
                onesided=self.onesided,
                zero_literal=dft_dtype.zero_literal,
                dim_args=dim_args,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, emitter.ctx_shape(self.input0)),)


@dataclass(frozen=True)
class HammingWindowOp(RenderableOpBase):
    __io_inputs__ = ("size",)
    __reads_views__ = False  # generator: reads only the window size
    __io_outputs__ = ("output",)
    size: str
    output: str
    periodic: bool

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("size", self.size),
                ("output", self.output),
            ]
        )
        scalar_suffix = emitter.param_array_suffix(())
        output_shape = emitter.ctx_shape(self.output)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["size"],
                    emitter.ctx_dtype(self.size).c_type,
                    scalar_suffix,
                    True,
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        output_dtype = emitter.ctx_dtype(self.output)
        compute_dtype = (
            ScalarType.F64 if output_dtype == ScalarType.F64 else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        rendered = (
            state.templates["hamming_window"]
            .render(
                model_name=model.name,
                op_name=op_name,
                size=params["size"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                length=output_shape[0],
                periodic_literal="1" if self.periodic else "0",
                compute_type=compute_type,
                one_literal=emitter.format_literal(compute_dtype, 1.0),
                two_literal=emitter.format_literal(compute_dtype, 2.0),
                alpha_literal=emitter.format_literal(compute_dtype, 25.0 / 46.0),
                beta_literal=emitter.format_literal(compute_dtype, 1.0 - (25.0 / 46.0)),
                pi_literal=emitter.format_literal(compute_dtype, math.pi),
                compute_scalar_dtype=compute_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.size, ()),)


@dataclass(frozen=True)
class BlackmanWindowOp(RenderableOpBase):
    __io_inputs__ = ("size",)
    __reads_views__ = False  # generator: reads only the window size
    __io_outputs__ = ("output",)
    size: str
    output: str
    periodic: bool

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("size", self.size),
                ("output", self.output),
            ]
        )
        scalar_suffix = emitter.param_array_suffix(())
        output_shape = emitter.ctx_shape(self.output)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["size"],
                    emitter.ctx_dtype(self.size).c_type,
                    scalar_suffix,
                    True,
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        output_dtype = emitter.ctx_dtype(self.output)
        compute_dtype = (
            ScalarType.F64 if output_dtype == ScalarType.F64 else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        rendered = (
            state.templates["blackman_window"]
            .render(
                model_name=model.name,
                op_name=op_name,
                size=params["size"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                length=output_shape[0],
                periodic_literal="1" if self.periodic else "0",
                compute_type=compute_type,
                one_literal=emitter.format_literal(compute_dtype, 1.0),
                two_literal=emitter.format_literal(compute_dtype, 2.0),
                c042_literal=emitter.format_literal(compute_dtype, 0.42),
                c05_literal=emitter.format_literal(compute_dtype, 0.5),
                c008_literal=emitter.format_literal(compute_dtype, 0.08),
                pi_literal=emitter.format_literal(compute_dtype, math.pi),
                compute_scalar_dtype=compute_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.size, ()),)


@dataclass(frozen=True)
class HannWindowOp(RenderableOpBase):
    __io_inputs__ = ("size",)
    __reads_views__ = False  # generator: reads only the window size
    __io_outputs__ = ("output",)
    size: str
    output: str
    periodic: bool

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("size", self.size),
                ("output", self.output),
            ]
        )
        scalar_suffix = emitter.param_array_suffix(())
        output_shape = emitter.ctx_shape(self.output)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["size"],
                    emitter.ctx_dtype(self.size).c_type,
                    scalar_suffix,
                    True,
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        output_dtype = emitter.ctx_dtype(self.output)
        compute_dtype = (
            ScalarType.F64 if output_dtype == ScalarType.F64 else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        rendered = (
            state.templates["hann_window"]
            .render(
                model_name=model.name,
                op_name=op_name,
                size=params["size"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                length=output_shape[0],
                periodic_literal="1" if self.periodic else "0",
                compute_type=compute_type,
                one_literal=emitter.format_literal(compute_dtype, 1.0),
                two_literal=emitter.format_literal(compute_dtype, 2.0),
                alpha_literal=emitter.format_literal(compute_dtype, 0.5),
                beta_literal=emitter.format_literal(compute_dtype, 0.5),
                pi_literal=emitter.format_literal(compute_dtype, math.pi),
                compute_scalar_dtype=compute_dtype,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.size, ()),)


@dataclass(frozen=True)
class MelWeightMatrixOp(RenderableOpBase):
    __io_inputs__ = (
        "num_mel_bins",
        "dft_length",
        "sample_rate",
        "lower_edge_hertz",
        "upper_edge_hertz",
    )
    __reads_views__ = False  # generator: reads only scalar parameters
    __io_outputs__ = ("output",)
    num_mel_bins: str
    dft_length: str
    sample_rate: str
    lower_edge_hertz: str
    upper_edge_hertz: str
    output: str
    values: tuple[float, ...]

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("num_mel_bins", self.num_mel_bins),
                ("dft_length", self.dft_length),
                ("sample_rate", self.sample_rate),
                ("lower_edge_hertz", self.lower_edge_hertz),
                ("upper_edge_hertz", self.upper_edge_hertz),
                ("output", self.output),
            ]
        )
        scalar_suffix = emitter.param_array_suffix(())
        output_shape = emitter.ctx_shape(self.output)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["num_mel_bins"],
                    emitter.ctx_dtype(self.num_mel_bins).c_type,
                    scalar_suffix,
                    True,
                ),
                (
                    params["dft_length"],
                    emitter.ctx_dtype(self.dft_length).c_type,
                    scalar_suffix,
                    True,
                ),
                (
                    params["sample_rate"],
                    emitter.ctx_dtype(self.sample_rate).c_type,
                    scalar_suffix,
                    True,
                ),
                (
                    params["lower_edge_hertz"],
                    emitter.ctx_dtype(self.lower_edge_hertz).c_type,
                    scalar_suffix,
                    True,
                ),
                (
                    params["upper_edge_hertz"],
                    emitter.ctx_dtype(self.upper_edge_hertz).c_type,
                    scalar_suffix,
                    True,
                ),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        output_dtype = emitter.ctx_dtype(self.output)
        compute_dtype = (
            ScalarType.F64 if output_dtype == ScalarType.F64 else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"
        rendered = (
            state.templates["mel_weight_matrix"]
            .render(
                model_name=model.name,
                op_name=op_name,
                num_mel_bins=params["num_mel_bins"],
                dft_length=params["dft_length"],
                sample_rate=params["sample_rate"],
                lower_edge_hertz=params["lower_edge_hertz"],
                upper_edge_hertz=params["upper_edge_hertz"],
                output=params["output"],
                params=param_decls,
                c_type=c_type,
                output_suffix=output_suffix,
                num_spectrogram_bins=output_shape[0],
                num_mel_bins_dim=output_shape[1],
                compute_type=compute_type,
                seven_hundred_literal=emitter.format_literal(compute_dtype, 700.0),
                mel_scale_literal=emitter.format_literal(compute_dtype, 2595.0),
                ten_literal=emitter.format_literal(compute_dtype, 10.0),
                one_literal=emitter.format_literal(compute_dtype, 1.0),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class OneHotOp(RenderableOpBase):
    __io_inputs__ = ("indices", "depth", "values")
    __io_outputs__ = ("output",)
    indices: str
    depth: str
    values: str
    output: str
    axis: int

    __scalar_rank0__ = True

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        # The kernel takes the depth from the output shape and does not read `depth`.
        return ("indices", "values")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        params = emitter.shared_param_map(
            [
                ("indices", self.indices),
                ("depth", self.depth),
                ("values", self.values),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape_raw = emitter.ctx_shape(self.output)
        output_shape = CEmitterCompat.codegen_shape(output_shape_raw)
        loop_vars = CEmitterCompat.loop_vars(output_shape)
        indices_indices = tuple(
            var for idx, var in enumerate(loop_vars) if idx != self.axis
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        views = input_views(emitter, self)
        indices_param, depth_param, values_param = (
            emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in (
                ("indices", self.indices),
                ("depth", self.depth),
                ("values", self.values),
            )
        )
        param_decls = emitter.build_param_decls(
            [
                indices_param.decl_spec(),
                depth_param.decl_spec(),
                values_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["one_hot"]
            .render(
                model_name=model.name,
                op_name=op_name,
                indices=params["indices"],
                depth=params["depth"],
                values=params["values"],
                output=params["output"],
                params=param_decls,
                output_suffix=output_suffix,
                output_shape=output_shape,
                loop_vars=loop_vars,
                indices_ref=indices_param.ref_at(indices_indices),
                off_value_ref=values_param.ref_at(["0"]),
                on_value_ref=values_param.ref_at(["1"]),
                axis_index=loop_vars[self.axis],
                depth_dim=output_shape_raw[self.axis],
                indices_c_type=emitter.ctx_dtype(self.indices).c_type,
                c_type=c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            (self.indices, emitter.ctx_shape(self.indices)),
            (self.depth, ()),
            (self.values, emitter.ctx_shape(self.values)),
        )


@dataclass(frozen=True)
class TfIdfVectorizerOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    min_gram_length: int
    max_gram_length: int
    max_skip_count: int
    mode: str
    ngram_counts: tuple[int, ...]
    ngram_indexes: tuple[int, ...]
    pool_int64s: tuple[int, ...]
    weights: tuple[float, ...] | None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def _ngrams_by_output(
        self, output_dim: int
    ) -> tuple[list[int], list[int], list[int]]:
        """The n-grams of the counted lengths, grouped by output index.

        Returns the start of each output's group (plus the end), and the
        length and pool offset of each n-gram. Grouping lets the kernel count
        one output at a time and write it once.
        """

        by_output: list[list[tuple[int, int]]] = [[] for _ in range(output_dim)]
        index = 0
        pool_size = len(self.pool_int64s)
        for gram_len in range(1, self.max_gram_length + 1):
            count_start = self.ngram_counts[gram_len - 1]
            count_end = (
                self.ngram_counts[gram_len]
                if gram_len < len(self.ngram_counts)
                else pool_size
            )
            for ngram in range((count_end - count_start) // gram_len):
                if gram_len >= self.min_gram_length:
                    by_output[self.ngram_indexes[index]].append(
                        (gram_len, count_start + ngram * gram_len)
                    )
                index += 1
        starts = [0]
        lengths: list[int] = []
        offsets: list[int] = []
        for ngrams in by_output:
            lengths.extend(gram_len for gram_len, _ in ngrams)
            offsets.extend(offset for _, offset in ngrams)
            starts.append(len(lengths))
        return starts, lengths, offsets

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        input_param = TensorParam(
            params["input0"],
            input_dtype.c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.input0), emitter.dim_names_for(self.input0)
            ),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        output_shape = emitter.ctx_shape(self.output)
        output_dtype = emitter.ctx_dtype(self.output)
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (
                    params["output"],
                    output_dtype.c_type,
                    output_suffix,
                    False,
                ),
            ]
        )
        output_dim = output_shape[-1] if output_shape else 0
        mode_id = {"TF": 0, "IDF": 1, "TFIDF": 2}[self.mode]
        pool_values = [
            emitter.format_literal(ScalarType.I64, value) for value in self.pool_int64s
        ]
        ngram_starts, ngram_lengths, ngram_offsets = self._ngrams_by_output(output_dim)
        weights_values = (
            [emitter.format_literal(output_dtype, value) for value in self.weights]
            if self.weights is not None
            else None
        )
        rendered = (
            state.templates["tfidf_vectorizer"]
            .render(
                model_name=model.name,
                op_name=op_name,
                dim_args=dim_args,
                output=params["output"],
                params=param_decls,
                output_suffix=output_suffix,
                input_shape=input_shape,
                output_shape=output_shape,
                input_rank=len(input_shape),
                output_dim=output_dim,
                min_gram_length=self.min_gram_length,
                max_gram_length=self.max_gram_length,
                max_skip_count=self.max_skip_count,
                mode_id=mode_id,
                pool_size=len(self.pool_int64s),
                pool_values=pool_values,
                ngram_starts=ngram_starts,
                ngram_lengths=ngram_lengths,
                ngram_offsets=ngram_offsets,
                batch_index="[b]" if len(input_shape) == 2 else "",
                token=input_param.ref_at(
                    [*(["b"] if len(input_shape) == 2 else []), "start + pos * stride"]
                ),
                weights_values=weights_values,
                zero_literal=output_dtype.zero_literal,
                one_literal=emitter.format_literal(output_dtype, 1.0),
                c_type=output_dtype.c_type,
                input_c_type=input_dtype.c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class StringConcatOp(RenderableOpBase):
    __io_inputs__ = ("input0", "input1")
    __io_outputs__ = ("output",)
    input0: str
    input1: str
    output: str

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <string.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input0_param, input1_param = (
            TensorParam(
                params[field],
                "char",
                emitter.param_array_suffix(
                    emitter.ctx_shape(tensor),
                    emitter.dim_names_for(tensor),
                    dtype=ScalarType.STRING,
                ),
                False,
                view=views.get(field),
            )
            for field, tensor in (("input0", self.input0), ("input1", self.input1))
        )
        output_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output), dtype=ScalarType.STRING
        )
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                input1_param.decl_spec(),
                (params["output"], "char", output_suffix, False),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        loop_vars = CEmitterCompat.loop_vars(output_shape)
        input0_expr, input1_expr = (
            param.ref_at(
                CEmitterCompat.broadcast_subscripts(
                    seen_shape(emitter.ctx_shape(tensor), param.view),
                    output_shape,
                    loop_vars,
                )
            )
            for param, tensor in (
                (input0_param, self.input0),
                (input1_param, self.input1),
            )
        )
        output_expr = CEmitterCompat.broadcast_index_expr(
            params["output"], output_shape, output_shape, loop_vars
        )
        rendered = (
            state.templates["string_concat"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                shape=shape,
                loop_vars=loop_vars,
                input0_expr=input0_expr,
                input1_expr=input1_expr,
                output_expr=output_expr,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return ScalarType.STRING


@dataclass(frozen=True)
class StringNormalizerOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # string kernel with its own storage
    __io_outputs__ = ("output",)
    input0: str
    output: str
    case_change_action: str
    is_case_sensitive: bool
    stopwords: tuple[str, ...]

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {
            "#include <string.h>",
            "#include <strings.h>",
            "#include <ctype.h>",
            "#include <stdbool.h>",
        }

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_shape = emitter.ctx_shape(self.input0)
        output_shape = emitter.ctx_shape(self.output)
        input_suffix = emitter.param_array_suffix(
            input_shape, emitter.dim_names_for(self.input0), dtype=ScalarType.STRING
        )
        output_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output), dtype=ScalarType.STRING
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], "char", input_suffix, True),
                (params["output"], "char", output_suffix, False),
            ]
        )
        compare_fn = "strcmp" if self.is_case_sensitive else "strcasecmp"
        stopword_checks = tuple(
            f"if ({compare_fn}(src, {emitter.format_c_string_literal(stopword)}) == 0) keep = false;"
            for stopword in self.stopwords
        )
        case_mode = {"NONE": 0, "LOWER": 1, "UPPER": 2}[self.case_change_action]
        rendered = (
            state.templates["string_normalizer"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                output=params["output"],
                input_count=CEmitterCompat.element_count_expr(input_shape),
                output_count=CEmitterCompat.element_count_expr(output_shape),
                stopword_checks=stopword_checks,
                case_mode=case_mode,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return ScalarType.STRING


@dataclass(frozen=True)
class LabelEncoderOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    keys_strings: tuple[str, ...]
    keys_int64s: tuple[int, ...]
    keys_floats: tuple[float, ...]
    values_strings: tuple[str, ...]
    values_int64s: tuple[int, ...]
    values_floats: tuple[float, ...]
    default_string: str
    default_int64: int
    default_float: float

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def required_includes(self, ctx: OpContext) -> set[str]:
        if self.keys_strings:
            return {"#include <string.h>"}
        return set()

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input0)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        shape = ctx.shape(self.input0)
        ctx.set_shape(self.output, shape)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        output_shape_raw = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_vars = CEmitterCompat.loop_vars(output_shape_raw)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        output_c_type = output_dtype.c_type
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_c_type, output_suffix, False),
            ]
        )
        if self.keys_strings:
            key_type = "string"
            key_c_type = "char"
            keys = tuple(emitter.format_c_string_literal(k) for k in self.keys_strings)
        elif self.keys_int64s:
            key_type = "int64"
            key_c_type = input_dtype.c_type
            keys = tuple(str(k) for k in self.keys_int64s)
        else:
            key_type = "float"
            key_c_type = input_dtype.c_type
            keys = tuple(
                emitter.format_literal(input_dtype, k) for k in self.keys_floats
            )
        if self.values_int64s:
            values = tuple(str(v) for v in self.values_int64s)
            default_value = str(self.default_int64)
        elif self.values_floats:
            values = tuple(
                emitter.format_literal(output_dtype, v) for v in self.values_floats
            )
            default_value = emitter.format_literal(output_dtype, self.default_float)
        else:
            values = tuple(
                emitter.format_c_string_literal(v) for v in self.values_strings
            )
            default_value = emitter.format_c_string_literal(self.default_string)
        rendered = (
            state.templates["label_encoder"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_expr=input_param.ref_at(loop_vars),
                output=params["output"],
                shape=shape,
                loop_vars=loop_vars,
                key_type=key_type,
                key_c_type=key_c_type,
                output_c_type=output_c_type,
                keys=keys,
                values=values,
                default_value=default_value,
                num_entries=len(keys),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class StringSplitOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # string kernel with its own storage
    __io_outputs__ = ("output_y", "output_z")
    input0: str
    output_y: str
    output_z: str
    delimiter: str
    maxsplit: int

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <string.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("output_y", self.output_y),
                ("output_z", self.output_z),
            ]
        )
        input_shape = emitter.ctx_shape(self.input0)
        output_y_shape = emitter.ctx_shape(self.output_y)
        output_z_shape = emitter.ctx_shape(self.output_z)
        input_suffix = emitter.param_array_suffix(
            input_shape, emitter.dim_names_for(self.input0), dtype=ScalarType.STRING
        )
        output_y_suffix = emitter.param_array_suffix(
            output_y_shape,
            emitter.dim_names_for(self.output_y),
            dtype=ScalarType.STRING,
        )
        output_z_suffix = emitter.param_array_suffix(
            output_z_shape, emitter.dim_names_for(self.output_z)
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], "char", input_suffix, True),
                (params["output_y"], "char", output_y_suffix, False),
                (params["output_z"], "int64_t", output_z_suffix, False),
            ]
        )
        is_whitespace = not self.delimiter
        max_count = output_y_shape[-1] if output_y_shape else 0
        rendered = (
            state.templates["string_split"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                output_y=params["output_y"],
                output_z=params["output_z"],
                input_count=CEmitterCompat.element_count_expr(input_shape),
                max_count=max_count,
                is_whitespace=is_whitespace,
                maxsplit=self.maxsplit,
                delimiter_literal=emitter.format_c_string_literal(self.delimiter),
                delimiter_len=len(self.delimiter),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        return ctx.dtype(self.output_z)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return ScalarType.STRING

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (self.output_y, emitter.ctx_shape(self.output_y), ScalarType.STRING),
            (
                self.output_z,
                emitter.ctx_shape(self.output_z),
                emitter.ctx_dtype(self.output_z),
            ),
        )


def _normalize_regex_fullmatch_pattern(pattern: str) -> str:
    """Strip word-boundary assertions that are redundant under fullmatch.

    Rewrites ``\\b`` adjacent to literal word characters where the boundary
    is implied by the surrounding context (e.g. ``\\b`` at pattern start/end
    next to a word character, or between a punctuation literal and a word
    character).  Used as a fallback: the original pattern is tried first;
    the normalised form is only attempted if the original is rejected.
    """

    normalized = pattern
    normalized = re.sub(r"\\([^\wds])\\b(?=[A-Za-z0-9_])", r"\\\1", normalized)
    normalized = re.sub(r"(?<=[A-Za-z0-9_])\\b\\([^\wds])", r"\\\1", normalized)
    normalized = re.sub(r"^\\b(?=[A-Za-z0-9_])", "", normalized)
    normalized = re.sub(r"(?<=[A-Za-z0-9_])\\b$", "", normalized)
    return normalized


def _compile_regex_fullmatch_codegen(pattern: str, *, prefix: str) -> tuple[str, str]:
    try:
        from emx_regex_cgen import PatternError
        from emx_regex_cgen import generate as generate_regex_c
    except ImportError as exc:  # pragma: no cover - dependency failure
        raise CodegenError(
            "RegexFullMatch requires the emx-regex-cgen package to be installed"
        ) from exc

    attempts = [pattern]
    normalized = _normalize_regex_fullmatch_pattern(pattern)
    if normalized != pattern:
        attempts.append(normalized)

    errors: list[str] = []
    for candidate in attempts:
        try:
            generated = generate_regex_c(candidate, prefix=prefix)
        # PatternError (syntax not supported) derives from re.error, not
        # ValueError (size/DFA limits), since emx-regex-cgen 0.4.0.
        except (PatternError, ValueError) as exc:
            errors.append(f"{candidate!r}: {exc}")
            continue
        match_function = generated.match_function.replace(
            f"bool {prefix}_match(",
            f"static inline bool {prefix}_match(",
            1,
        )
        return generated.globals.rstrip(), match_function.rstrip()

    raise UnsupportedOpError(
        "RegexFullMatch pattern is not supported by emx-regex-cgen: "
        + "; ".join(errors)
    )


@dataclass(frozen=True)
class RegexFullMatchOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # hands each string to the regex helper
    __io_outputs__ = ("output",)
    input0: str
    output: str
    pattern: str

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {
            "#include <stdbool.h>",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "#include <string.h>",
        }

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        matcher_prefix = f"{op_name}_regex"
        matcher_globals, matcher_function = _compile_regex_fullmatch_codegen(
            self.pattern,
            prefix=matcher_prefix,
        )
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_shape = emitter.ctx_shape(self.input0)
        input_suffix = emitter.param_array_suffix(
            input_shape, emitter.dim_names_for(self.input0), dtype=ScalarType.STRING
        )
        output_dtype = emitter.ctx_dtype(self.output)
        output_suffix = emitter.param_array_suffix(
            emitter.ctx_shape(self.output), emitter.dim_names_for(self.output)
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], "char", input_suffix, True),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        input_count = CEmitterCompat.element_count_expr(input_shape)
        lines = [
            matcher_globals,
            "",
            matcher_function,
            "",
            f"EMX_NODE_FN void {op_name}({dim_args}{', '.join(param_decls)}) {{",
            f"const char (*input_flat)[EMX_STRING_MAX_LEN] = (const char (*)[EMX_STRING_MAX_LEN]){params['input0']};",
            f"{output_dtype.c_type} *output_flat = ({output_dtype.c_type} *){params['output']};",
            f"for (idx_t i = 0; i < {input_count}; ++i) {{",
            f"    output_flat[i] = {matcher_prefix}_match(input_flat[i], strlen(input_flat[i]));",
            "}",
            "}",
        ]
        return emitter.with_node_comment(model, ctx.op_index, "\n".join(lines))

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return ScalarType.BOOL


_TOKENIZER_REGEX_META = re.compile(r"[.+*?|()\[\]{}^$\\]")


def _tokenizer_has_regex_meta(s: str) -> bool:
    return bool(_TOKENIZER_REGEX_META.search(s))


@dataclass(frozen=True)
class TokenizerOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # string kernel with its own storage
    __io_outputs__ = ("output",)
    input0: str
    output: str
    mark: int
    mincharnum: int
    pad_value: str
    separators: tuple[str, ...]
    tokenexp: str

    @property
    def _uses_regex(self) -> bool:
        if self.tokenexp:
            return True
        non_empty = [s for s in self.separators if s]
        return bool(non_empty) and any(_tokenizer_has_regex_meta(s) for s in non_empty)

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <string.h>"}
        if self._uses_regex:
            includes.add("#include <regex.h>")
        return includes

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_shape = emitter.ctx_shape(self.input0)
        output_shape = emitter.ctx_shape(self.output)
        input_suffix = emitter.param_array_suffix(
            input_shape, emitter.dim_names_for(self.input0), dtype=ScalarType.STRING
        )
        output_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output), dtype=ScalarType.STRING
        )
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], "char", input_suffix, True),
                (params["output"], "char", output_suffix, False),
            ]
        )

        non_empty_seps = [s for s in self.separators if s]

        if self.tokenexp:
            mode = "tokenexp"
            patterns: list[str] = [self.tokenexp]
        elif non_empty_seps:
            if any(_tokenizer_has_regex_meta(s) for s in non_empty_seps):
                mode = "sep_regex"
            else:
                mode = "sep_literal"
            patterns = non_empty_seps
        else:
            mode = "char_level"
            patterns = []

        max_tokens = output_shape[-1] if output_shape else 0
        buf_size = max(max_tokens + 32, 64)

        pattern_literals = [emitter.format_c_string_literal(p) for p in patterns]
        sep_lens = (
            [len(p.encode("utf-8")) for p in patterns] if mode == "sep_literal" else []
        )

        rendered = (
            state.templates["tokenizer"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                output=params["output"],
                input_count=CEmitterCompat.element_count_expr(input_shape),
                max_tokens=max_tokens,
                mode=mode,
                patterns=pattern_literals,
                sep_lens=sep_lens,
                mark=self.mark,
                mincharnum=self.mincharnum,
                pad_value_literal=emitter.format_c_string_literal(self.pad_value),
                buf_size=buf_size,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return ScalarType.STRING

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> "tuple[tuple[str, tuple[int, ...], ScalarType], ...]":
        return ((self.output, emitter.ctx_shape(self.output), ScalarType.STRING),)


@dataclass(frozen=True)
class TreeEnsembleClassifierOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("label", "probabilities")
    __io_remap_extra__ = ("output",)
    input0: str
    label: str
    probabilities: str
    output: str
    post_transform: str
    class_labels: tuple[int, ...]
    node_tree_ids: tuple[int, ...]
    node_node_ids: tuple[int, ...]
    node_feature_ids: tuple[int, ...]
    node_modes: tuple[int, ...]
    node_values: tuple[float, ...]
    node_true_ids: tuple[int, ...]
    node_false_ids: tuple[int, ...]
    class_tree_ids: tuple[int, ...]
    class_node_ids: tuple[int, ...]
    class_ids: tuple[int, ...]
    class_weights: tuple[float, ...]
    dtype: ScalarType = ScalarType.F32
    output_shape: tuple[int, ...] = ()

    @property
    def primary_output_name(self) -> str:
        return self.probabilities

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("label", self.label),
                ("probabilities", self.probabilities),
            ]
        )
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        label_shape = emitter.ctx_shape(self.label)
        prob_shape = emitter.ctx_shape(self.probabilities)
        input_dtype = emitter.ctx_dtype(self.input0)
        label_dtype = emitter.ctx_dtype(self.label)
        prob_dtype = emitter.ctx_dtype(self.probabilities)
        label_suffix = emitter.param_array_suffix(
            label_shape, emitter.dim_names_for(self.label)
        )
        prob_suffix = emitter.param_array_suffix(
            prob_shape, emitter.dim_names_for(self.probabilities)
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["label"], label_dtype.c_type, label_suffix, False),
                (params["probabilities"], prob_dtype.c_type, prob_suffix, False),
            ]
        )
        tree_ids = sorted(set(self.node_tree_ids))
        tree_id_literals = [
            emitter.format_literal(ScalarType.I64, value) for value in tree_ids
        ]
        rendered = (
            state.templates["tree_ensemble_classifier"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                feature_value=input_param.ref_at(["b", "node_feature_ids[node_index]"]),
                label=params["label"],
                probabilities=params["probabilities"],
                class_labels=[
                    emitter.format_literal(ScalarType.I64, v) for v in self.class_labels
                ],
                node_tree_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_tree_ids
                ],
                node_node_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_node_ids
                ],
                node_feature_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_feature_ids
                ],
                node_modes=[str(v) for v in self.node_modes],
                node_values=[
                    emitter.format_literal(input_dtype, v) for v in self.node_values
                ],
                node_true_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_true_ids
                ],
                node_false_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_false_ids
                ],
                class_tree_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.class_tree_ids
                ],
                class_node_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.class_node_ids
                ],
                class_ids=[
                    emitter.format_literal(ScalarType.I64, v) for v in self.class_ids
                ],
                class_weights=[
                    emitter.format_literal(ScalarType.F32, v)
                    for v in self.class_weights
                ],
                batch_size=input_shape[0],
                class_count=len(self.class_labels),
                node_count=len(self.node_node_ids),
                leaf_value_count=len(self.class_ids),
                tree_count=len(tree_ids),
                tree_ids=tree_id_literals,
                logistic=self.post_transform == "LOGISTIC",
                input_c_type=input_dtype.c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (self.label, emitter.ctx_shape(self.label), emitter.ctx_dtype(self.label)),
            (
                self.probabilities,
                emitter.ctx_shape(self.probabilities),
                emitter.ctx_dtype(self.probabilities),
            ),
        )


@dataclass(frozen=True)
class TreeEnsembleOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    aggregate_function: int
    post_transform: int
    tree_roots: tuple[int, ...]
    node_feature_ids: tuple[int, ...]
    node_modes: tuple[int, ...]
    node_splits: tuple[float, ...]
    node_true_ids: tuple[int, ...]
    node_true_leafs: tuple[int, ...]
    node_false_ids: tuple[int, ...]
    node_false_leafs: tuple[int, ...]
    membership_values: tuple[float, ...] | None
    member_range_starts: tuple[int, ...]
    member_range_ends: tuple[int, ...]
    leaf_target_ids: tuple[int, ...]
    leaf_weights: tuple[float, ...]
    n_targets: int

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        input_shape = seen_shape(emitter.ctx_shape(self.input0), input_param.view)
        output_shape = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        output_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output)
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["tree_ensemble"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                feature_value=input_param.ref_at(["b", "node_feature_ids[node_id]"]),
                output=params["output"],
                tree_roots=[
                    emitter.format_literal(ScalarType.I64, v) for v in self.tree_roots
                ],
                node_feature_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_feature_ids
                ],
                node_modes=[str(v) for v in self.node_modes],
                node_splits=[
                    emitter.format_literal(input_dtype, v) for v in self.node_splits
                ],
                node_true_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_true_ids
                ],
                node_true_leafs=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_true_leafs
                ],
                node_false_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_false_ids
                ],
                node_false_leafs=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.node_false_leafs
                ],
                membership_values=[
                    emitter.format_literal(input_dtype, v)
                    for v in (self.membership_values or ())
                ],
                member_range_starts=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.member_range_starts
                ],
                member_range_ends=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.member_range_ends
                ],
                leaf_target_ids=[
                    emitter.format_literal(ScalarType.I64, v)
                    for v in self.leaf_target_ids
                ],
                leaf_weights=[
                    emitter.format_literal(output_dtype, v) for v in self.leaf_weights
                ],
                batch_size=input_shape[0],
                tree_count=len(self.tree_roots),
                target_count=self.n_targets,
                node_count=len(self.node_modes),
                leaf_count=len(self.leaf_target_ids),
                zero_literal=output_dtype.zero_literal,
                input_c_type=input_dtype.c_type,
                output_c_type=output_dtype.c_type,
                # Many targets are summed one at a time instead of in a local
                # array on the stack (--large-temp-threshold).
                scores_in_local_array=self.n_targets > 0
                and emitter.fits_on_stack(
                    self.n_targets * output_dtype.np_dtype.itemsize
                ),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class SplitOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("outputs",)
    input0: str
    outputs: tuple[str, ...]
    axis: int
    split_sizes: tuple[int, ...]

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        """Every output is a view at its offset along the split axis."""
        input_shape = ctx.shape(self.input0)
        axis = self.axis % len(input_shape)
        if input_shape[axis] < 0 or 0 in self.split_sizes:
            return None
        views: dict[str, tuple[str, TensorView]] = {}
        offset = 0
        for output, size in zip(self.outputs, self.split_sizes, strict=True):
            views[output] = (
                "input0",
                TensorView(
                    tuple(
                        ViewAxis(source, offset if source == axis else 0)
                        for source in range(len(input_shape))
                    ),
                    tuple(
                        size if source == axis else None
                        for source in range(len(input_shape))
                    ),
                ),
            )
            offset += size
        return views

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shapes = tuple(emitter.ctx_shape(name) for name in self.outputs)
        output_params = [
            (f"output_{index}", name) for index, name in enumerate(self.outputs)
        ]
        params = emitter.shared_param_map([("input0", self.input0), *output_params])
        output_names = tuple(
            params[f"output_{index}"] for index in range(len(self.outputs))
        )
        # Dim names are looked up by the ONNX value names, not the C names.
        output_suffixes = tuple(
            emitter.param_array_suffix(shape, emitter.dim_names_for(name))
            for name, shape in zip(self.outputs, output_shapes)
        )
        parts = ConcatPart.along(
            self.axis,
            [
                CEmitterCompat.shape_dim_exprs(shape, emitter.dim_names_for(onnx_name))
                for shape, onnx_name in zip(output_shapes, self.outputs)
            ],
        )
        input_param = TensorParam(
            params["input0"],
            c_type,
            emitter.param_array_suffix(
                emitter.ctx_shape(self.input0), emitter.dim_names_for(self.input0)
            ),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        copies = tuple(
            {
                "part": part,
                "target": f"{name}{part.part_index}",
                "source": input_param.ref_at(part.whole_subscripts),
            }
            for name, part in zip(output_names, parts)
            if part is not None
        )
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                *(
                    (name, c_type, suffix, False)
                    for name, suffix in zip(output_names, output_suffixes)
                ),
            ]
        )
        rendered = (
            state.templates["part_copy"]
            .render(
                op_name=op_name,
                params=param_decls,
                copies=copies,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return tuple(
            (name, emitter.ctx_shape(name), emitter.ctx_dtype(name))
            for name in self.outputs
        )


def _without(values: tuple, index: int) -> tuple:
    return (*values[:index], *values[index + 1 :])


@dataclass(frozen=True)
class SplitToSequenceOp(RenderableOpBase):
    __io_inputs__ = ("input0", "split")
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output_sequence",)
    input0: str
    split: str | None
    output_sequence: str
    axis: int
    keepdims: bool
    split_sizes: tuple[int, ...] | None
    split_scalar: bool

    def call_args(self) -> tuple[str, ...]:
        args = [self.input0]
        if self.split is not None:
            args.append(self.split)
        args.extend(
            [
                self.output_sequence,
                f"{self.output_sequence}__count",
            ]
        )
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        input_shape = emitter.ctx_shape(self.input0)
        storage_shape = emitter.sequence_storage_shape(self.output_sequence)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("split", self.split),
                ("output_sequence", self.output_sequence),
            ]
        )
        input_suffix = emitter.param_array_suffix(
            input_shape, emitter.dim_names_for(self.input0)
        )
        output_suffix = emitter.param_array_suffix(
            storage_shape, emitter.dim_names_for(self.output_sequence)
        )
        input_shape_expr = CEmitterCompat.shape_dim_exprs(
            input_shape, emitter.dim_names_for(self.input0)
        )
        dynamic_output_axes = emitter.sequence_dynamic_axes(self.output_sequence)
        param_specs = [
            (params["input0"], c_type, input_suffix, True),
        ]
        if self.split is not None and params["split"] is not None:
            split_shape = emitter.ctx_shape(self.split)
            split_dtype = emitter.ctx_dtype(self.split)
            param_specs.append(
                (
                    params["split"],
                    split_dtype.c_type,
                    emitter.param_array_suffix(
                        split_shape, emitter.dim_names_for(self.split)
                    ),
                    True,
                )
            )
        param_specs.extend(
            [
                (
                    params["output_sequence"],
                    c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{output_suffix}",
                    False,
                ),
                (f"{params['output_sequence']}__count", "idx_t *", "", False),
                *[
                    (
                        emitter.sequence_dim_array_name(self.output_sequence, axis),
                        "idx_t",
                        "[EMX_SEQUENCE_MAX_LEN]",
                        False,
                    )
                    for axis in dynamic_output_axes
                ],
            ]
        )
        param_decls = emitter.build_param_decls(param_specs)
        # One loop per input axis; the split axis runs over the current chunk, which starts
        # at `axis_offset` in the input. Without keepdims, the chunk is one slice and the
        # element has no split axis.
        input_vars = tuple(f"i{axis}" for axis in range(len(input_shape)))
        axis_var = input_vars[self.axis]
        loop_vars = input_vars if self.keepdims else _without(input_vars, self.axis)
        loop_sizes = tuple(input_shape_expr[axis] for axis in range(len(input_shape)))
        loop_sizes = (
            (*loop_sizes[: self.axis], "chunk", *loop_sizes[self.axis + 1 :])
            if self.keepdims
            else _without(loop_sizes, self.axis)
        )
        input_index = "".join(
            (
                (f"[{axis_var} + axis_offset]" if self.keepdims else "[axis_offset]")
                if axis == self.axis
                else f"[{var}]"
            )
            for axis, var in enumerate(input_vars)
        )
        split_len = (
            emitter.ctx_shape(self.split)[0]
            if self.split is not None and len(emitter.ctx_shape(self.split)) == 1
            else 0
        )
        rendered = (
            state.templates["split_to_sequence"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                split=params["split"],
                split_dtype=(
                    emitter.ctx_dtype(self.split).c_type
                    if self.split is not None
                    else "int64_t"
                ),
                split_scalar=self.split_scalar,
                split_len=split_len,
                axis_sizes=self.split_sizes,
                output_sequence=params["output_sequence"],
                axis_total=input_shape_expr[self.axis],
                loop_vars=loop_vars,
                loop_sizes=loop_sizes,
                input_index=input_index,
                # A rank-0 element is stored as a one-element array
                output_index="".join(f"[{var}]" for var in loop_vars) or "[0]",
                output_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": emitter.sequence_dim_array_name(
                            self.output_sequence, axis
                        ),
                        "expr": (
                            "chunk"
                            if self.keepdims and axis == self.axis
                            else (
                                input_shape_expr[axis]
                                if self.keepdims
                                else input_shape_expr[
                                    axis if axis < self.axis else axis + 1
                                ]
                            )
                        ),
                    }
                    for axis in dynamic_output_axes
                ),
                c_type=c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        value = ctx.find_value(self.output_sequence)
        if isinstance(value.type, SequenceType):
            return value.type.elem.dtype
        raise CodegenError("SplitToSequence output must be a sequence")

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return emitter.sequence_storage_shape(self.output_sequence)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_sequence_elem_type(self.output_sequence).dtype

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        elem_type = emitter.ctx_sequence_elem_type(self.output_sequence)
        return (
            (
                self.output_sequence,
                emitter.sequence_storage_shape(self.output_sequence),
                elem_type.dtype,
            ),
        )


@dataclass(frozen=True)
class ReverseSequenceOp(RenderableOpBase):
    __io_inputs__ = ("input0", "sequence_lens")
    __io_outputs__ = ("output",)
    input0: str
    sequence_lens: str
    output: str
    batch_axis: int
    time_axis: int

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "sequence_lens")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shape = emitter.ctx_shape(self.output)
        output_dim_names = emitter.dim_names_for(self.output)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("sequence_lens", self.sequence_lens),
                ("output", self.output),
            ]
        )
        seq_dtype = emitter.ctx_dtype(self.sequence_lens)
        views = input_views(emitter, self)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=views.get("input0"),
        )
        sequence_lens_param = emitter.tensor_param(
            self,
            self.sequence_lens,
            params["sequence_lens"],
            is_output=False,
            view=views.get("sequence_lens"),
        )
        output_suffix = emitter.param_array_suffix(output_shape, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                sequence_lens_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        loop_vars = CEmitterCompat.loop_vars(output_shape)
        source_vars = list(loop_vars)
        source_vars[self.time_axis] = "source_time"
        rendered = (
            state.templates["reverse_sequence"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                sequence_lens=params["sequence_lens"],
                output=params["output"],
                loop_vars=loop_vars,
                dims=CEmitterCompat.shape_dim_exprs(
                    output_shape,
                    seen_dim_names(
                        emitter.dim_names_for(self.input0), input_param.view
                    ),
                ),
                input_ref=input_param.ref_at(source_vars),
                sequence_len_ref=sequence_lens_param.ref_at(
                    [loop_vars[self.batch_axis]]
                ),
                batch_axis=self.batch_axis,
                time_axis=self.time_axis,
                seq_c_type=seq_dtype.c_type,
                c_type=c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ConcatFromSequenceOp(RenderableOpBase):
    __io_inputs__ = ("input_sequence",)
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output",)
    input_sequence: str
    output: str
    axis: int
    new_axis: bool
    elem_shape: tuple[int, ...]

    def call_args(self) -> tuple[str, ...]:
        return (
            self.input_sequence,
            f"{self.input_sequence}__count",
            self.output,
        )

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        elem_shape = self.elem_shape
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [
                ("input_sequence", self.input_sequence),
                ("output", self.output),
            ]
        )
        elem_suffix = emitter.param_array_suffix(
            elem_shape, emitter.dim_names_for(self.input_sequence)
        )
        output_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output)
        )
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_sequence"],
                    c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{elem_suffix}",
                    True,
                ),
                (f"{params['input_sequence']}__count", "idx_t", "", True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        elem_sizes = CEmitterCompat.shape_dim_exprs(
            elem_shape, emitter.dim_names_for(self.input_sequence)
        )
        elem_vars = tuple(f"i{axis}" for axis in range(len(elem_shape)))
        if self.new_axis:
            # The sequence index becomes a new output axis at `axis`
            output_vars = (*elem_vars[: self.axis], "seq_idx", *elem_vars[self.axis :])
        else:
            # The elements are concatenated along `axis`
            output_vars = tuple(
                (f"seq_idx * {elem_sizes[axis]} + {var}" if axis == self.axis else var)
                for axis, var in enumerate(elem_vars)
            )
        rendered = (
            state.templates["concat_from_sequence"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_sequence=params["input_sequence"],
                output=params["output"],
                elem_vars=elem_vars,
                elem_sizes=elem_sizes,
                # A rank-0 element is stored as a one-element array
                elem_index="".join(f"[{var}]" for var in elem_vars) or "[0]",
                output_index="".join(f"[{var}]" for var in output_vars),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ()


@dataclass(frozen=True)
class SequenceAtOp(RenderableOpBase):
    __io_inputs__ = ("input_sequence", "position")
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output",)
    input_sequence: str
    position: str
    output: str

    def call_args(self) -> tuple[str, ...]:
        return (
            self.input_sequence,
            f"{self.input_sequence}__count",
            self.position,
            self.output,
        )

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [
                ("input_sequence", self.input_sequence),
                ("position", self.position),
                ("output", self.output),
            ]
        )
        position_dtype = emitter.ctx_dtype(self.position)
        tensor_suffix = emitter.param_array_suffix(
            output_shape, emitter.dim_names_for(self.output)
        )
        input_suffix = emitter.param_array_suffix(
            emitter.sequence_storage_shape(self.input_sequence),
            emitter.dim_names_for(self.input_sequence),
        )
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_sequence"],
                    c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{input_suffix}",
                    True,
                ),
                (f"{params['input_sequence']}__count", "idx_t", "", True),
                (
                    params["position"],
                    position_dtype.c_type,
                    emitter.param_array_suffix((1,)),
                    True,
                ),
                (params["output"], c_type, tensor_suffix, False),
            ]
        )
        rendered = (
            state.templates["sequence_at"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_sequence=params["input_sequence"],
                position=params["position"],
                output=params["output"],
                element_count=CEmitterCompat.element_count_expr(
                    CEmitterCompat.shape_dim_exprs(
                        output_shape, emitter.dim_names_for(self.output)
                    )
                ),
                c_type=c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ()


@dataclass(frozen=True)
class SequenceLengthOp(RenderableOpBase):
    __io_inputs__ = ("input_sequence",)
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output",)
    input_sequence: str
    output: str

    def call_args(self) -> tuple[str, ...]:
        return (
            self.input_sequence,
            f"{self.input_sequence}__count",
            self.output,
        )

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [
                ("input_sequence", self.input_sequence),
                ("output", self.output),
            ]
        )
        output_dtype = emitter.ctx_dtype(self.output)
        elem_type = emitter.ctx_sequence_elem_type(self.input_sequence)
        input_suffix = emitter.param_array_suffix(
            emitter.sequence_storage_shape(self.input_sequence),
            emitter.dim_names_for(self.input_sequence),
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (
                    params["input_sequence"],
                    elem_type.dtype.c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{input_suffix}",
                    True,
                ),
                (f"{params['input_sequence']}__count", "idx_t", "", True),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["sequence_length"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_sequence=params["input_sequence"],
                output=params["output"],
                c_type=output_dtype.c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ()


@dataclass(frozen=True)
class SequenceIdentityOp(RenderableOpBase):
    __io_inputs__ = ("input_sequence",)
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output_sequence",)
    __io_remap_extra__ = ("input_present", "output_present")
    input_sequence: str
    output_sequence: str
    input_present: str | None = None
    output_present: str | None = None

    def call_args(self) -> tuple[str, ...]:
        args = [
            self.input_sequence,
            f"{self.input_sequence}__count",
            self.output_sequence,
            f"{self.output_sequence}__count",
        ]
        if self.input_present is not None and self.output_present is not None:
            args.extend([self.input_present, self.output_present])
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        elem_type = emitter.ctx_sequence_elem_type(self.input_sequence)
        elem_shape = emitter.sequence_storage_shape(self.input_sequence)
        tensor_suffix = emitter.param_array_suffix(elem_shape)
        params = emitter.shared_param_map(
            [
                ("input_sequence", self.input_sequence),
                ("output_sequence", self.output_sequence),
                ("input_present", self.input_present),
                ("output_present", self.output_present),
                *[
                    (
                        f"input_sequence_dim_{axis}",
                        emitter.sequence_dim_array_name(self.input_sequence, axis),
                    )
                    for axis in emitter.sequence_dynamic_axes(self.input_sequence)
                ],
                *[
                    (
                        f"output_sequence_dim_{axis}",
                        emitter.sequence_dim_array_name(self.output_sequence, axis),
                    )
                    for axis in emitter.sequence_dynamic_axes(self.output_sequence)
                ],
            ]
        )
        param_specs = [
            (
                params["input_sequence"],
                elem_type.dtype.c_type,
                f"[EMX_SEQUENCE_MAX_LEN]{tensor_suffix}",
                True,
            ),
            (f"{params['input_sequence']}__count", "idx_t", "", True),
            (
                params["output_sequence"],
                elem_type.dtype.c_type,
                f"[EMX_SEQUENCE_MAX_LEN]{tensor_suffix}",
                False,
            ),
            (f"{params['output_sequence']}__count", "idx_t *", "", False),
            *[
                (
                    params[f"input_sequence_dim_{axis}"],
                    "idx_t",
                    "[EMX_SEQUENCE_MAX_LEN]",
                    True,
                )
                for axis in emitter.sequence_dynamic_axes(self.input_sequence)
            ],
            *[
                (
                    params[f"output_sequence_dim_{axis}"],
                    "idx_t",
                    "[EMX_SEQUENCE_MAX_LEN]",
                    False,
                )
                for axis in emitter.sequence_dynamic_axes(self.output_sequence)
            ],
        ]
        if params["input_present"] is not None and params["output_present"] is not None:
            param_specs.extend(
                [
                    (params["input_present"], "_Bool", "", True),
                    (params["output_present"], "_Bool *", "", False),
                ]
            )
        rendered = (
            state.templates["sequence_identity"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=emitter.build_param_decls(param_specs),
                input_sequence=params["input_sequence"],
                output_sequence=params["output_sequence"],
                input_present=params["input_present"],
                output_present=params["output_present"],
                input_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": params[f"input_sequence_dim_{axis}"],
                    }
                    for axis in emitter.sequence_dynamic_axes(self.input_sequence)
                ),
                output_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": params[f"output_sequence_dim_{axis}"],
                    }
                    for axis in emitter.sequence_dynamic_axes(self.output_sequence)
                ),
                element_count=CEmitterCompat.element_count_expr(elem_shape),
                c_type=elem_type.dtype.c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        value = ctx.find_value(self.output_sequence)
        if isinstance(value.type, SequenceType):
            return value.type.elem.dtype
        raise CodegenError("SequenceIdentity output must be a sequence")

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_sequence_elem_type(self.output_sequence).dtype

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (
                self.output_sequence,
                emitter.sequence_storage_shape(self.output_sequence),
                emitter.ctx_sequence_elem_type(self.output_sequence).dtype,
            ),
        )

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ()


@dataclass(frozen=True)
class SequenceInsertOp(RenderableOpBase):
    __io_inputs__ = ("input_sequence", "tensor", "position")
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output_sequence",)
    input_sequence: str
    tensor: str
    position: str | None
    output_sequence: str

    def call_args(self) -> tuple[str, ...]:
        args = [self.input_sequence, f"{self.input_sequence}__count", self.tensor]
        if self.position is not None:
            args.append(self.position)
        args.extend([self.output_sequence, f"{self.output_sequence}__count"])
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        tensor_shape = emitter.ctx_shape(self.tensor)
        params = emitter.shared_param_map(
            [
                ("input_sequence", self.input_sequence),
                ("tensor", self.tensor),
                ("position", self.position),
                ("output_sequence", self.output_sequence),
            ]
        )
        tensor_suffix = emitter.param_array_suffix(
            tensor_shape, emitter.dim_names_for(self.tensor)
        )
        input_sequence_shape = emitter.sequence_storage_shape(self.input_sequence)
        output_sequence_shape = emitter.sequence_storage_shape(self.output_sequence)
        sequence_suffix = emitter.param_array_suffix(
            input_sequence_shape,
        )
        output_sequence_suffix = emitter.param_array_suffix(
            output_sequence_shape,
        )
        position_dtype = (
            emitter.ctx_dtype(self.position)
            if self.position is not None
            else ScalarType.I64
        )
        dynamic_input_axes = emitter.sequence_dynamic_axes(self.input_sequence)
        dynamic_output_axes = emitter.sequence_dynamic_axes(self.output_sequence)
        param_specs = [
            (
                params["input_sequence"],
                c_type,
                f"[EMX_SEQUENCE_MAX_LEN]{sequence_suffix}",
                True,
            ),
            (f"{params['input_sequence']}__count", "idx_t", "", True),
            *[
                (
                    emitter.sequence_dim_array_name(self.input_sequence, axis),
                    "idx_t",
                    "[EMX_SEQUENCE_MAX_LEN]",
                    True,
                )
                for axis in dynamic_input_axes
            ],
            (params["tensor"], c_type, tensor_suffix, True),
        ]
        if params["position"] is not None:
            param_specs.append(
                (
                    params["position"],
                    position_dtype.c_type,
                    emitter.param_array_suffix((1,)),
                    True,
                )
            )
        param_specs.extend(
            [
                (
                    params["output_sequence"],
                    c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{output_sequence_suffix}",
                    False,
                ),
                (f"{params['output_sequence']}__count", "idx_t *", "", False),
                *[
                    (
                        emitter.sequence_dim_array_name(self.output_sequence, axis),
                        "idx_t",
                        "[EMX_SEQUENCE_MAX_LEN]",
                        False,
                    )
                    for axis in dynamic_output_axes
                ],
            ]
        )
        param_decls = emitter.build_param_decls(param_specs)
        rendered = (
            state.templates["sequence_insert"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_sequence=params["input_sequence"],
                tensor=params["tensor"],
                position=params["position"],
                output_sequence=params["output_sequence"],
                input_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": emitter.sequence_dim_array_name(
                            self.input_sequence, axis
                        ),
                    }
                    for axis in dynamic_input_axes
                ),
                output_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": emitter.sequence_dim_array_name(
                            self.output_sequence, axis
                        ),
                        "tensor_dim": (
                            emitter.dim_names_for(self.tensor).get(axis)
                            if axis < len(tensor_shape)
                            else None
                        ),
                        "tensor_shape": (
                            tensor_shape[axis] if axis < len(tensor_shape) else 1
                        ),
                    }
                    for axis in dynamic_output_axes
                ),
                sequence_element_count=CEmitterCompat.element_count_expr(
                    input_sequence_shape
                ),
                tensor_element_count=CEmitterCompat.element_count_expr(tensor_shape),
                c_type=c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        return ctx.dtype(self.tensor)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return emitter.sequence_storage_shape(self.output_sequence)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_sequence_elem_type(self.output_sequence).dtype

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (
                self.output_sequence,
                emitter.sequence_storage_shape(self.output_sequence),
                emitter.ctx_sequence_elem_type(self.output_sequence).dtype,
            ),
        )

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ()


@dataclass(frozen=True)
class IfOptionalSequenceConstOp(RenderableOpBase):
    __io_inputs__ = ("cond",)
    __reads_views__ = False  # optional or sequence storage
    __io_outputs__ = ("output_sequence", "output_present")
    cond: str
    output_sequence: str
    output_present: str | None
    true_present: bool
    false_present: bool
    true_values: tuple[float | int | bool, ...]
    false_values: tuple[float | int | bool, ...]

    def call_args(self) -> tuple[str, ...]:
        args = [self.cond, self.output_sequence]
        if self.output_present is not None:
            args.append(self.output_present)
        args.append(f"{self.output_sequence}__count")
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        elem_type = emitter.ctx_sequence_elem_type(self.output_sequence)
        elem_shape = CEmitterCompat.codegen_shape(elem_type.shape)
        true_has_values = len(self.true_values) > 0
        false_has_values = len(self.false_values) > 0
        sequence_suffix = emitter.param_array_suffix(
            emitter.sequence_storage_shape(self.output_sequence),
            emitter.dim_names_for(self.output_sequence),
        )
        cond_shape = CEmitterCompat.codegen_shape(emitter.ctx_shape(self.cond))
        params = emitter.shared_param_map(
            [
                ("cond", self.cond),
                ("output_sequence", self.output_sequence),
                ("output_present", self.output_present),
            ]
        )
        param_specs = [
            (
                params["cond"],
                ScalarType.BOOL.c_type,
                emitter.param_array_suffix(cond_shape),
                True,
            ),
            (
                params["output_sequence"],
                elem_type.dtype.c_type,
                f"[EMX_SEQUENCE_MAX_LEN]{sequence_suffix}",
                False,
            ),
        ]
        if params["output_present"] is not None:
            param_specs.append((params["output_present"], "_Bool *", "", False))
        param_specs.append(
            (f"{params['output_sequence']}__count", "idx_t *", "", False)
        )
        param_decls = emitter.build_param_decls(param_specs)
        true_values_name = f"{op_name}_true_values"
        false_values_name = f"{op_name}_false_values"
        elem_count = CEmitterCompat.element_count(elem_type.shape)
        lines = [f"void {op_name}({dim_args}{', '.join(param_decls)}) {{"]
        if true_has_values:
            true_literals = [
                emitter.format_literal(elem_type.dtype, value)
                for value in self.true_values
            ]
            lines.append(
                f"const {elem_type.dtype.c_type} {true_values_name}[{elem_count}] = {{"
            )
            lines.extend(emitter.emit_initializer_lines(true_literals, (elem_count,)))
            lines.append("};")
        if false_has_values:
            false_literals = [
                emitter.format_literal(elem_type.dtype, value)
                for value in self.false_values
            ]
            lines.append(
                f"const {elem_type.dtype.c_type} {false_values_name}[{elem_count}] = {{"
            )
            lines.extend(emitter.emit_initializer_lines(false_literals, (elem_count,)))
            lines.append("};")
        lines.append(f"if ({params['cond']}[0]) {{")
        if self.true_present:
            lines.append(
                f"    *{params['output_sequence']}__count = {1 if true_has_values else 0};"
            )
            if true_has_values:
                loop_vars = CEmitterCompat.loop_vars(elem_shape)
                for depth, var in enumerate(loop_vars):
                    lines.append(
                        f"    for (idx_t {var} = 0; {var} < {elem_shape[depth]}; ++{var}) {{"
                    )
                index_expr = emitter.index_expr(elem_shape, loop_vars)
                output_index = "".join(f"[{var}]" for var in loop_vars)
                lines.append(
                    f"        {params['output_sequence']}[0]{output_index} = {true_values_name}[{index_expr}];"
                )
                for _ in loop_vars:
                    lines.append("    }")
        else:
            lines.append(f"    *{params['output_sequence']}__count = 0;")
        if params["output_present"] is not None:
            lines.append(
                f"    *{params['output_present']} = {'1' if self.true_present else '0'};"
            )
        lines.append("} else {")
        if self.false_present:
            lines.append(
                f"    *{params['output_sequence']}__count = {1 if false_has_values else 0};"
            )
            if false_has_values:
                loop_vars = CEmitterCompat.loop_vars(elem_shape)
                for depth, var in enumerate(loop_vars):
                    lines.append(
                        f"    for (idx_t {var} = 0; {var} < {elem_shape[depth]}; ++{var}) {{"
                    )
                index_expr = emitter.index_expr(elem_shape, loop_vars)
                output_index = "".join(f"[{var}]" for var in loop_vars)
                lines.append(
                    f"        {params['output_sequence']}[0]{output_index} = {false_values_name}[{index_expr}];"
                )
                for _ in loop_vars:
                    lines.append("    }")
        else:
            lines.append(f"    *{params['output_sequence']}__count = 0;")
        if params["output_present"] is not None:
            lines.append(
                f"    *{params['output_present']} = {'1' if self.false_present else '0'};"
            )
        lines.append("}")
        lines.append("}")
        return emitter.with_node_comment(
            model, ctx.op_index, emitter.format_c_indentation("\n".join(lines))
        )

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        value = ctx.find_value(self.output_sequence)
        if isinstance(value.type, SequenceType):
            return value.type.elem.dtype
        raise CodegenError("IfOptionalSequenceConst output must be a sequence")

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return emitter.sequence_storage_shape(self.output_sequence)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_sequence_elem_type(self.output_sequence).dtype

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (
                self.output_sequence,
                emitter.sequence_storage_shape(self.output_sequence),
                emitter.ctx_sequence_elem_type(self.output_sequence).dtype,
            ),
        )


@dataclass(frozen=True)
class SequenceEraseOp(RenderableOpBase):
    __io_inputs__ = ("input_sequence", "position")
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output_sequence",)
    input_sequence: str
    position: str | None
    output_sequence: str

    def call_args(self) -> tuple[str, ...]:
        args = [self.input_sequence, f"{self.input_sequence}__count"]
        if self.position is not None:
            args.append(self.position)
        args.extend([self.output_sequence, f"{self.output_sequence}__count"])
        return tuple(args)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        elem_shape = emitter.sequence_storage_shape(self.input_sequence)
        params = emitter.shared_param_map(
            [
                ("input_sequence", self.input_sequence),
                ("position", self.position),
                ("output_sequence", self.output_sequence),
            ]
        )
        position_dtype = (
            emitter.ctx_dtype(self.position)
            if self.position is not None
            else ScalarType.I64
        )
        tensor_suffix = emitter.param_array_suffix(elem_shape)
        sequence_suffix = tensor_suffix
        dynamic_input_axes = emitter.sequence_dynamic_axes(self.input_sequence)
        dynamic_output_axes = emitter.sequence_dynamic_axes(self.output_sequence)
        param_specs = [
            (
                params["input_sequence"],
                c_type,
                f"[EMX_SEQUENCE_MAX_LEN]{tensor_suffix}",
                True,
            ),
            (f"{params['input_sequence']}__count", "idx_t", "", True),
            *[
                (
                    emitter.sequence_dim_array_name(self.input_sequence, axis),
                    "idx_t",
                    "[EMX_SEQUENCE_MAX_LEN]",
                    True,
                )
                for axis in dynamic_input_axes
            ],
        ]
        if params["position"] is not None:
            param_specs.append(
                (
                    params["position"],
                    position_dtype.c_type,
                    emitter.param_array_suffix((1,)),
                    True,
                )
            )
        param_specs.extend(
            [
                (
                    params["output_sequence"],
                    c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{sequence_suffix}",
                    False,
                ),
                (f"{params['output_sequence']}__count", "idx_t *", "", False),
                *[
                    (
                        emitter.sequence_dim_array_name(self.output_sequence, axis),
                        "idx_t",
                        "[EMX_SEQUENCE_MAX_LEN]",
                        False,
                    )
                    for axis in dynamic_output_axes
                ],
            ]
        )
        param_decls = emitter.build_param_decls(param_specs)
        rendered = (
            state.templates["sequence_erase"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_sequence=params["input_sequence"],
                position=params["position"],
                output_sequence=params["output_sequence"],
                input_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": emitter.sequence_dim_array_name(
                            self.input_sequence, axis
                        ),
                    }
                    for axis in dynamic_input_axes
                ),
                output_dim_arrays=tuple(
                    {
                        "axis": axis,
                        "name": emitter.sequence_dim_array_name(
                            self.output_sequence, axis
                        ),
                    }
                    for axis in dynamic_output_axes
                ),
                element_count=CEmitterCompat.element_count_expr(elem_shape),
                c_type=c_type,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        value = ctx.find_value(self.input_sequence)
        if isinstance(value.type, SequenceType):
            return value.type.elem.dtype
        raise CodegenError("SequenceErase input must be a sequence")

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return emitter.sequence_storage_shape(self.input_sequence)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_sequence_elem_type(self.input_sequence).dtype

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        elem_type = emitter.ctx_sequence_elem_type(self.input_sequence)
        return (
            (
                self.output_sequence,
                emitter.sequence_storage_shape(self.input_sequence),
                elem_type.dtype,
            ),
        )

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ()


@dataclass(frozen=True)
class SequenceConstructOp(RenderableOpBase):
    __io_inputs__ = ("inputs",)
    __reads_views__ = False  # sequence storage
    __io_outputs__ = ("output_sequence",)
    inputs: tuple[str, ...]
    output_sequence: str

    def call_args(self) -> tuple[str, ...]:
        return (*self.inputs, self.output_sequence, f"{self.output_sequence}__count")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        if not self.inputs:
            raise CodegenError("SequenceConstruct requires at least one input")
        elem_shape = emitter.ctx_shape(self.inputs[0])
        input_params = [
            (f"input_{index}", name) for index, name in enumerate(self.inputs)
        ]
        params = emitter.shared_param_map(
            [*input_params, ("output_sequence", self.output_sequence)]
        )
        tensor_suffix = emitter.param_array_suffix(
            elem_shape, emitter.dim_names_for(self.inputs[0])
        )
        param_specs = [
            (params[f"input_{index}"], c_type, tensor_suffix, True)
            for index in range(len(self.inputs))
        ]
        param_specs.extend(
            [
                (
                    params["output_sequence"],
                    c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{tensor_suffix}",
                    False,
                ),
                (f"{params['output_sequence']}__count", "idx_t *", "", False),
            ]
        )
        param_decls = emitter.build_param_decls(param_specs)
        rendered = (
            state.templates["sequence_construct"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                inputs=tuple(
                    params[f"input_{index}"] for index in range(len(self.inputs))
                ),
                output_sequence=params["output_sequence"],
                element_count=CEmitterCompat.element_count_expr(elem_shape),
                c_type=c_type,
                input_count=len(self.inputs),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        return ctx.dtype(self.inputs[0])

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_dtype(self.inputs[0])

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (
                self.output_sequence,
                emitter.ctx_shape(self.inputs[0]),
                emitter.ctx_dtype(self.inputs[0]),
            ),
        )


@dataclass(frozen=True)
class SequenceEmptyOp(RenderableOpBase):
    __io_inputs__ = ()
    __io_outputs__ = ("output_sequence",)
    output_sequence: str

    def call_args(self) -> tuple[str, ...]:
        return (self.output_sequence, f"{self.output_sequence}__count")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        emitter.op_output_dtype(self)
        elem_type = emitter.ctx_sequence_elem_type(self.output_sequence)
        tensor_suffix = emitter.param_array_suffix(
            emitter.sequence_storage_shape(self.output_sequence),
            emitter.dim_names_for(self.output_sequence),
        )
        params = emitter.shared_param_map([("output_sequence", self.output_sequence)])
        param_decls = emitter.build_param_decls(
            [
                (
                    params["output_sequence"],
                    elem_type.dtype.c_type,
                    f"[EMX_SEQUENCE_MAX_LEN]{tensor_suffix}",
                    False,
                ),
                (f"{params['output_sequence']}__count", "idx_t *", "", False),
            ]
        )
        rendered = (
            state.templates["sequence_empty"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                output_sequence=params["output_sequence"],
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def resolved_output_dtype(self, ctx: OpContext) -> ScalarType:
        value = ctx.find_value(self.output_sequence)
        if isinstance(value.type, SequenceType):
            return value.type.elem.dtype
        raise CodegenError("SequenceEmpty output must be a sequence")

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return emitter.sequence_storage_shape(self.output_sequence)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return emitter.ctx_sequence_elem_type(self.output_sequence).dtype

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        elem_type = emitter.ctx_sequence_elem_type(self.output_sequence)
        return (
            (
                self.output_sequence,
                emitter.sequence_storage_shape(self.output_sequence),
                elem_type.dtype,
            ),
        )


@dataclass(frozen=True)
class BifurcationDetectorOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("src_tokens", "cur_tokens", "match_idx_in", "pred_tokens")
    __io_outputs__ = ("tokens", "match_idx_out")
    src_tokens: str
    cur_tokens: str
    match_idx_in: str
    pred_tokens: str | None
    tokens: str
    match_idx_out: str
    src_len: int
    cur_len: int
    pred_len: int
    tokens_len: int
    min_ngram_size: int
    max_ngram_size: int

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("src_tokens", "cur_tokens", "match_idx_in", "pred_tokens")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The previous suffix match index offsets the reads of src_tokens.
        if self.pred_tokens is None:
            return {}
        return {self.match_idx_in: self.src_len + 1}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        param_name_pairs = [
            ("src_tokens", self.src_tokens),
            ("cur_tokens", self.cur_tokens),
            ("match_idx_in", self.match_idx_in),
            ("tokens", self.tokens),
            ("match_idx_out", self.match_idx_out),
        ]
        if self.pred_tokens is not None:
            param_name_pairs.insert(3, ("pred_tokens", self.pred_tokens))
        params = emitter.shared_param_map(param_name_pairs)
        views = input_views(emitter, self)
        inputs = {
            field: emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field in ("src_tokens", "cur_tokens", "match_idx_in", "pred_tokens")
            if (tensor := getattr(self, field)) is not None
        }
        outputs = {
            field: emitter.tensor_param(
                self, getattr(self, field), params[field], is_output=True
            )
            for field in ("tokens", "match_idx_out")
        }
        # The helper functions take the token inputs whole and read them through
        # the same views; their declarations have no runtime dim names.
        helpers = {
            name: dataclasses.replace(
                inputs[field],
                name=name,
                suffix=emitter.param_array_suffix(
                    emitter.ctx_shape(getattr(self, field))
                ),
            )
            for name, field in (
                ("haystack", "src_tokens"),
                ("cur", "cur_tokens"),
                ("pred", "pred_tokens"),
            )
            if field in inputs
        }
        match_idx_rank = len(
            seen_shape(
                emitter.ctx_shape(self.match_idx_in), inputs["match_idx_in"].view
            )
        )
        param_decls = emitter.build_param_decls(
            [param.decl_spec() for param in (*inputs.values(), *outputs.values())]
        )
        cur_len = f"(idx_t)({self.cur_len})"
        tokens_out = outputs["tokens"]
        rendered = (
            state.templates["bifurcation_detector"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                token_args=", ".join(
                    emitter.build_param_decls(
                        [
                            helpers[name].decl_spec()
                            for name in ("cur", "pred")
                            if name in helpers
                        ]
                    )
                ),
                haystack_decl=emitter.build_param_decls(
                    [helpers["haystack"].decl_spec()]
                )[0],
                helper_cur_token=helpers["cur"].ref_at(["t"]),
                helper_pred_token=(
                    helpers["pred"].ref_at([f"t - {cur_len}"])
                    if "pred" in helpers
                    else ""
                ),
                haystack_token=helpers["haystack"].ref_at(["i + j"]),
                src_tokens=params["src_tokens"],
                cur_tokens=params["cur_tokens"],
                pred_tokens=params.get("pred_tokens", ""),
                has_pred_tokens=self.pred_tokens is not None,
                cur_token=inputs["cur_tokens"].ref_at(["i"]),
                prev_match=inputs["match_idx_in"].ref_at(("0",) * match_idx_rank),
                pred_token=(
                    inputs["pred_tokens"].ref_at(["i"]) if "pred" in helpers else ""
                ),
                pred_bifur_token=(
                    inputs["pred_tokens"].ref_at(["pred_bifur_idx"])
                    if "pred" in helpers
                    else ""
                ),
                src_bifur_token=inputs["src_tokens"].ref_at(
                    ["pred_bifur_idx + (idx_t)prev_match"]
                ),
                token_out=tokens_out.ref_at(["i"]),
                pred_token_out=tokens_out.ref_at([f"{cur_len} + i"]),
                match_idx_out=outputs["match_idx_out"].ref_at(
                    ("0",) * len(emitter.ctx_shape(self.match_idx_out))
                ),
                src_len=self.src_len,
                cur_len=self.cur_len,
                pred_len=self.pred_len,
                tokens_len=self.tokens_len,
                min_ngram_size=self.min_ngram_size,
                max_ngram_size=self.max_ngram_size,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def c_op_outputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...], "ScalarType"], ...]:
        return (
            (self.tokens, emitter.ctx_shape(self.tokens), ScalarType.I64),
            (self.match_idx_out, emitter.ctx_shape(self.match_idx_out), ScalarType.I64),
        )


_MURMUR_HASH3_SUPPORTED_DTYPES: frozenset[ScalarType] = frozenset(
    {
        ScalarType.I8,
        ScalarType.I32,
        ScalarType.I64,
        ScalarType.F32,
        ScalarType.F64,
        ScalarType.STRING,
    }
)


@dataclass(frozen=True)
class MurmurHash3Op(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    seed: int
    input_dtype: ScalarType
    output_dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = {"#include <stdint.h>"}
        if self.input_dtype == ScalarType.STRING:
            includes.add("#include <string.h>")
        return includes

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_shape = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True
        )
        param_decls = emitter.build_param_decls(
            [input_param.decl_spec(), output_param.decl_spec()]
        )
        loop_nest = ElementLoopNest.over(
            CEmitterCompat.shape_dim_exprs(
                output_shape, emitter.dim_names_for(self.output)
            )
        )
        rendered = (
            state.templates["murmur_hash3"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                loop_nest=loop_nest,
                input_expr=input_param.ref_at(loop_nest.index_vars),
                output_expr=output_param.ref_at(loop_nest.index_vars),
                input_c_type=input_param.c_type,
                output_c_type=self.output_dtype.c_type,
                seed=self.seed,
                is_string=self.input_dtype == ScalarType.STRING,
                cast_to_int32=self.input_dtype == ScalarType.I8,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_dtype(self, emitter: "Emitter") -> "ScalarType":
        return self.output_dtype


@dataclass(frozen=True)
class ImageScalerOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)
    input0: str
    output: str
    shape: tuple[int, ...]
    channels: int
    scale: float
    bias: tuple[float, ...]
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = TensorParam(
            params["input0"],
            c_type,
            emitter.param_array_suffix(emitter.ctx_shape(self.input0)),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        output_suffix = emitter.param_array_suffix(shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        scale_literal = emitter.format_floating(self.scale, self.dtype)
        bias_literals = [emitter.format_floating(b, self.dtype) for b in self.bias]
        rendered = (
            state.templates["image_scaler"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_ref=input_param.ref_at(loop_vars),
                output=params["output"],
                c_type=c_type,
                channels=self.channels,
                scale_literal=scale_literal,
                bias_literals=bias_literals,
                shape=shape,
                loop_vars=loop_vars,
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
class FastGeluOp(RenderableOpBase):
    __scalar_rank0__ = True
    __io_inputs__ = ("input0", "bias")
    __io_outputs__ = ("output",)
    input0: str
    bias: str | None
    output: str
    shape: tuple[int, ...]
    last_dim: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "bias")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        c1_literal = emitter.format_floating(0.7978845608028654, self.dtype)
        c2_literal = emitter.format_floating(0.044715, self.dtype)
        half_literal = emitter.format_floating(0.5, self.dtype)
        one_literal = emitter.format_floating(1.0, self.dtype)
        tanh_fn = "tanhf" if self.dtype == ScalarType.F32 else "tanh"
        rendered = (
            state.templates["fast_gelu"]
            .render(
                **_gelu_kernel_args(emitter, self, ctx),
                c1_literal=c1_literal,
                c2_literal=c2_literal,
                half_literal=half_literal,
                one_literal=one_literal,
                tanh_fn=tanh_fn,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape


@dataclass(frozen=True)
class BiasGeluOp(RenderableOpBase):
    __io_inputs__ = ("input0", "bias")
    __io_outputs__ = ("output",)
    input0: str
    bias: str
    output: str
    shape: tuple[int, ...]
    last_dim: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "bias")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        inv_sqrt2_literal = emitter.format_floating(0.7071067811865475, self.dtype)
        half_literal = emitter.format_floating(0.5, self.dtype)
        one_literal = emitter.format_floating(1.0, self.dtype)
        erf_fn = "erff" if self.dtype == ScalarType.F32 else "erf"
        rendered = (
            state.templates["bias_gelu"]
            .render(
                **_gelu_kernel_args(emitter, self, ctx),
                inv_sqrt2_literal=inv_sqrt2_literal,
                half_literal=half_literal,
                one_literal=one_literal,
                erf_fn=erf_fn,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape


def _gelu_kernel_args(
    emitter: "Emitter", op: FastGeluOp | BiasGeluOp, ctx: "EmitContext"
) -> dict[str, object]:
    """Template arguments shared by FastGelu and BiasGelu: the loops over the
    output, the parameters and the references to the current elements (the
    bias along the last axis)."""
    model = emitter.require_emit_state().model
    params = emitter.shared_param_map(
        [("input0", op.input0), ("bias", op.bias), ("output", op.output)]
    )
    views = input_views(emitter, op)
    loop_nest = ElementLoopNest.over(
        CEmitterCompat.shape_dim_exprs(op.shape, emitter.dim_names_for(op.output))
    )
    input_param = emitter.tensor_param(
        op, op.input0, params["input0"], is_output=False, view=views.get("input0")
    )
    bias_param = (
        emitter.tensor_param(
            op, op.bias, params["bias"], is_output=False, view=views.get("bias")
        )
        if op.bias is not None
        else None
    )
    output_param = emitter.tensor_param(op, op.output, params["output"], is_output=True)
    subscripts = loop_nest.index_vars
    return {
        "op_name": emitter.op_function_name(model, ctx.op_index),
        "dim_args": emitter.dim_args_str(),
        "params": emitter.build_param_decls(
            [
                input_param.decl_spec(),
                bias_param.decl_spec()
                if bias_param is not None
                else (None, "", "", True),
                output_param.decl_spec(),
            ]
        ),
        "c_type": emitter.ctx_dtype(op.output).c_type,
        "loop_nest": loop_nest,
        "input_ref": input_param.ref_at(subscripts),
        "bias_ref": bias_param.ref_at(subscripts[-1:])
        if bias_param is not None
        else None,
        "output_ref": output_param.ref_at(subscripts),
    }


@dataclass(frozen=True)
class QLinearUnaryOp(RenderableOpBase):
    __io_inputs__ = ("input0", "x_scale", "x_zero_point", "y_scale", "y_zero_point")
    __io_outputs__ = ("output",)
    input0: str
    x_scale: str
    x_zero_point: str | None
    y_scale: str
    y_zero_point: str
    output: str
    shape: tuple[int, ...]
    op_kind: str  # "sigmoid" or "leaky_relu"
    alpha: float  # for leaky_relu
    dtype: ScalarType  # input/output quantized dtype

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        q_c_type = emitter.ctx_dtype(self.output).c_type
        io = [
            ("input0", self.input0),
            ("x_scale", self.x_scale),
            ("y_scale", self.y_scale),
            ("y_zero_point", self.y_zero_point),
            ("output", self.output),
        ]
        if self.x_zero_point is not None:
            io.append(("x_zero_point", self.x_zero_point))
        params_map = emitter.shared_param_map(io)
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        scalar_suffix = emitter.param_array_suffix(CEmitterCompat.codegen_shape(()))
        arr_suffix = emitter.param_array_suffix(shape)
        input_param = TensorParam(
            params_map["input0"],
            q_c_type,
            emitter.param_array_suffix(emitter.ctx_shape(self.input0)),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        param_decls_list = [
            input_param.decl_spec(),
            (params_map["x_scale"], "float", scalar_suffix, True),
        ]
        if self.x_zero_point is not None:
            param_decls_list.append(
                (params_map["x_zero_point"], q_c_type, scalar_suffix, True)
            )
        param_decls_list += [
            (params_map["y_scale"], "float", scalar_suffix, True),
            (params_map["y_zero_point"], q_c_type, scalar_suffix, True),
            (params_map["output"], q_c_type, arr_suffix, False),
        ]
        param_decls = emitter.build_param_decls(param_decls_list)
        qmin = 0 if self.dtype == ScalarType.U8 else -128
        qmax = 255 if self.dtype == ScalarType.U8 else 127
        alpha_literal = emitter.format_floating(self.alpha, ScalarType.F32)
        rendered = (
            state.templates["qlinear_unary"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_expr=input_param.ref_at(loop_vars),
                x_scale=params_map["x_scale"],
                x_zero_point=(
                    params_map["x_zero_point"]
                    if self.x_zero_point is not None
                    else None
                ),
                has_x_zero_point=self.x_zero_point is not None,
                y_scale=params_map["y_scale"],
                y_zero_point=params_map["y_zero_point"],
                output=params_map["output"],
                q_c_type=q_c_type,
                shape=shape,
                loop_vars=loop_vars,
                op_kind=self.op_kind,
                alpha_literal=alpha_literal,
                qmin=qmin,
                qmax=qmax,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        result = [(self.input0, emitter.ctx_shape(self.input0))]
        if self.x_zero_point is not None:
            result.append((self.x_zero_point, ()))
        result += [(self.x_scale, ()), (self.y_scale, ()), (self.y_zero_point, ())]
        return tuple(result)


@dataclass(frozen=True)
class NGramRepeatBlockOp(RenderableOpBase):
    """com.microsoft::NGramRepeatBlock — blocks token scores that would create repeated n-grams."""

    __io_inputs__ = ("input_ids", "scores")
    __io_outputs__ = ("output",)

    input_ids: str
    scores: str
    output: str
    ngram_size: int
    batch_size: int
    seq_len: int
    vocab_size: int

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input_ids", "scores")

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.scores)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        ctx.set_shape(self.output, (self.batch_size, self.vocab_size))

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_shape = emitter.ctx_shape(self.output)
        scores_dtype = emitter.ctx_dtype(self.scores)
        params = emitter.shared_param_map(
            [
                ("input_ids", self.input_ids),
                ("scores", self.scores),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        input_ids_param, scores_param = (
            emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in (
                ("input_ids", self.input_ids),
                ("scores", self.scores),
            )
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_ids_param.decl_spec(),
                scores_param.decl_spec(),
                (params["output"], scores_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["ngram_repeat_block"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_ids_at=input_ids_param.ref_at,
                scores_at=scores_param.ref_at,
                output=params["output"],
                batch_size=self.batch_size,
                seq_len=self.seq_len,
                vocab_size=self.vocab_size,
                ngram_size=self.ngram_size,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class SampleOp(RenderableOpBase):
    """com.microsoft::SampleOp — identity copy of input to output."""

    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)

    input0: str
    output: str
    shape: tuple[int, ...]
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        shape = CEmitterCompat.codegen_shape(self.shape)
        loop_vars = CEmitterCompat.loop_vars(shape)
        input_param = TensorParam(
            params["input0"],
            c_type,
            emitter.param_array_suffix(
                CEmitterCompat.codegen_shape(emitter.ctx_shape(self.input0))
            ),
            False,
            view=input_views(emitter, self).get("input0"),
        )
        output_suffix = emitter.param_array_suffix(shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["sample_op"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_expr=input_param.ref_at(loop_vars),
                output=params["output"],
                shape=shape,
                loop_vars=loop_vars,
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
class UnfoldTensorOp(RenderableOpBase):
    """com.microsoft::UnfoldTensor — sliding-window unfold along a dimension."""

    __io_inputs__ = ("input0",)
    __io_outputs__ = ("output",)

    input0: str
    output: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    dim: int
    size: int
    step: int
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        out_shape = CEmitterCompat.codegen_shape(self.output_shape)
        input_param = _viewed_param(
            emitter, self, "input0", params["input0"], c_type, with_dim_names=False
        )
        output_suffix = emitter.param_array_suffix(out_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        ndim_out = len(self.output_shape)
        ndim_in = len(self.input_shape)
        out_vars = [f"od{i}" for i in range(ndim_out)]
        # Input subscripts: axis `dim` reads window `od[dim]` at position
        # `od[ndim_in]` (the last output axis), every other axis `od[d]`.
        in_subscripts = [
            f"{out_vars[d]} * {self.step} + {out_vars[ndim_in]}"
            if d == self.dim
            else out_vars[d]
            for d in range(ndim_in)
        ]
        out_subscript = "".join(f"[{v}]" for v in out_vars)
        rendered = (
            state.templates["unfold_tensor_op"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_ref=input_param.ref_at(in_subscripts),
                output=params["output"],
                out_shape=out_shape,
                out_vars=out_vars,
                ndim_out=ndim_out,
                out_subscript=out_subscript,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, self.input_shape),)


@dataclass(frozen=True)
class MaxpoolWithMaskOp(RenderableOpBase):
    """com.microsoft::MaxpoolWithMask — MaxPool considering only unmasked positions."""

    __io_inputs__ = ("input0", "mask")
    __io_outputs__ = ("output",)

    input0: str
    mask: str
    output: str
    batch: int
    channels: int
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    kernel_shape: tuple[int, int]
    strides: tuple[int, int]
    pads: tuple[int, int, int, int]
    dilations: tuple[int, int]
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "mask")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("mask", self.mask),
                ("output", self.output),
            ]
        )
        output_shape = CEmitterCompat.codegen_shape(
            (self.batch, self.channels, self.out_h, self.out_w)
        )
        input_param = _viewed_param(
            emitter, self, "input0", params["input0"], c_type, with_dim_names=False
        )
        mask_param = _viewed_param(
            emitter, self, "mask", params["mask"], "int32_t", with_dim_names=False
        )
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                input_param.decl_spec(),
                mask_param.decl_spec(),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        min_literal = self.dtype.min_literal
        rendered = (
            state.templates["maxpool_with_mask_op"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input_at=input_param.ref_at,
                mask_at=mask_param.ref_at,
                output=params["output"],
                c_type=c_type,
                min_literal=min_literal,
                batch=self.batch,
                channels=self.channels,
                in_h=self.in_h,
                in_w=self.in_w,
                out_h=self.out_h,
                out_w=self.out_w,
                kernel_h=self.kernel_shape[0],
                kernel_w=self.kernel_shape[1],
                stride_h=self.strides[0],
                stride_w=self.strides[1],
                dilation_h=self.dilations[0],
                dilation_w=self.dilations[1],
                pad_h=self.pads[0],
                pad_w=self.pads[1],
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.channels, self.out_h, self.out_w)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        in_shape = (self.batch, self.channels, self.in_h, self.in_w)
        return ((self.input0, in_shape), (self.mask, in_shape))


@dataclass(frozen=True)
class ConvTransposeWithDynamicPadsOp(RenderableOpBase):
    """com.microsoft::ConvTransposeWithDynamicPads — ConvTranspose with pads as tensor input."""

    __io_inputs__ = ("input0", "weights", "pads_tensor")
    __io_outputs__ = ("output",)

    input0: str
    weights: str
    pads_tensor: str
    output: str
    batch: int
    in_channels: int
    out_channels: int
    spatial_rank: int
    in_spatial: tuple[int, ...]
    out_spatial: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    strides: tuple[int, ...]
    dilations: tuple[int, ...]
    output_padding: tuple[int, ...]
    group: int
    dtype: ScalarType

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "weights")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        c_type = emitter.ctx_dtype(self.output).c_type
        zero_literal = emitter.ctx_dtype(self.output).zero_literal
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("weights", self.weights),
                ("pads_tensor", self.pads_tensor),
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
        pads_shape = (2 * self.spatial_rank,)
        output_shape = (self.batch, self.out_channels, *self.out_spatial)
        in_indices = tuple(f"id{d}" for d in range(self.spatial_rank))
        kernel_indices = tuple(f"kd{d}" for d in range(self.spatial_rank))
        out_indices = tuple(f"od{d}" for d in range(self.spatial_rank))
        group_in_channels = self.in_channels // self.group
        group_out_channels = self.out_channels // self.group
        pads_suffix = emitter.param_array_suffix(
            CEmitterCompat.codegen_shape(pads_shape)
        )
        output_suffix = emitter.param_array_suffix(
            CEmitterCompat.codegen_shape(output_shape)
        )
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                weights_param.decl_spec(),
                (params["pads_tensor"], "int64_t", pads_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["conv_transpose_with_dynamic_pads_op"]
            .render(
                op_name=op_name,
                params=param_decls,
                input0=params["input0"],
                input_ref=input0_param.ref_at(
                    (
                        "n",
                        "ic_global",
                        *(
                            index if stride == 1 else f"({index} / {stride})"
                            for index, stride in zip(in_indices, self.strides)
                        ),
                    )
                ),
                weights=params["weights"],
                weight_ref=weights_param.ref_at(("ic_global", "oc", *kernel_indices)),
                pads_tensor=params["pads_tensor"],
                output=params["output"],
                c_type=c_type,
                zero_literal=zero_literal,
                batch=self.batch,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                spatial_rank=self.spatial_rank,
                in_spatial=self.in_spatial,
                out_spatial=self.out_spatial,
                kernel_shape=self.kernel_shape,
                strides=self.strides,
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

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.out_channels, *self.out_spatial)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        input_shape = (self.batch, self.in_channels, *self.in_spatial)
        weight_shape = (
            self.in_channels,
            self.out_channels // self.group,
            *self.kernel_shape,
        )
        pads_shape = (2 * self.spatial_rank,)
        return (
            (self.input0, input_shape),
            (self.weights, weight_shape),
            (self.pads_tensor, pads_shape),
        )


@dataclass(frozen=True)
class WordConvEmbeddingOp(RenderableOpBase):
    __io_inputs__ = ("sequence", "weights", "bias", "char_embedding")
    __io_outputs__ = ("output",)
    sequence: str
    weights: str
    bias: str
    char_embedding: str
    output: str
    batch: int
    max_word_len: int
    vocab_size: int
    char_emb_size: int
    conv_window: int
    num_filters: int
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("sequence", "weights", "bias", "char_embedding")

    def index_input_bounds(self, ctx: OpContext) -> dict[str, int]:
        # The character ids index the rows of the character embedding.
        return {self.sequence: self.vocab_size}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = self.dtype.c_type
        min_literal = self.dtype.min_literal
        out_shape = (self.batch, self.num_filters)
        params = emitter.shared_param_map(
            [
                ("sequence", self.sequence),
                ("weights", self.weights),
                ("bias", self.bias),
                ("char_embedding", self.char_embedding),
                ("output", self.output),
            ]
        )
        views = input_views(emitter, self)
        inputs = {
            field: TensorParam(
                params[field],
                param_c_type,
                emitter.param_array_suffix(
                    CEmitterCompat.codegen_shape(
                        emitter.ctx_shape(getattr(self, field))
                    )
                ),
                False,
                view=views.get(field),
            )
            for field, param_c_type in (
                ("sequence", "int32_t"),
                ("weights", c_type),
                ("bias", c_type),
                ("char_embedding", c_type),
            )
        }
        out_suffix = emitter.param_array_suffix(CEmitterCompat.codegen_shape(out_shape))
        tanh_fn = "tanhf" if self.dtype == ScalarType.F32 else "tanh"
        param_decls = emitter.build_param_decls(
            [
                *(param.decl_spec() for param in inputs.values()),
                (params["output"], c_type, out_suffix, False),
            ]
        )
        rendered = (
            state.templates["word_conv_embedding"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                char_id=inputs["sequence"].ref_at(["w", "p + k"]),
                weight=inputs["weights"].ref_at(["f", "0", "k", "j"]),
                bias=inputs["bias"].ref_at(["f"]),
                char_embedding=inputs["char_embedding"].ref_at(["char_idx", "j"]),
                output=params["output"],
                c_type=c_type,
                min_literal=min_literal,
                tanh_fn=tanh_fn,
                batch=self.batch,
                max_word_len=self.max_word_len,
                num_filters=self.num_filters,
                conv_window=self.conv_window,
                char_emb_size=self.char_emb_size,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return (self.batch, self.num_filters)

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            (self.sequence, (self.batch, self.max_word_len)),
            (self.weights, (self.num_filters, 1, self.conv_window, self.char_emb_size)),
            (self.bias, (self.num_filters,)),
            (self.char_embedding, (self.vocab_size, self.char_emb_size)),
        )


@dataclass(frozen=True)
class ImageDecoderOp(RenderableOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # hands the encoded bytes to a decoder library
    __io_outputs__ = ("output",)
    input0: str
    output: str
    input_length: int
    output_shape: tuple[int, ...]
    pixel_format: str
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        # Decoder library headers live in the image decoder support section;
        # the node function itself only needs malloc/free.
        return {"#include <stdlib.h>"}

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        c_type = emitter.ctx_dtype(self.output).c_type
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        input_shape = CEmitterCompat.codegen_shape((self.input_length,))
        output_shape = CEmitterCompat.codegen_shape(self.output_shape)
        input_suffix = emitter.param_array_suffix(input_shape)
        output_suffix = emitter.param_array_suffix(output_shape)
        param_decls = emitter.build_param_decls(
            [
                (params["input0"], c_type, input_suffix, True),
                (params["output"], c_type, output_suffix, False),
            ]
        )
        height, width, channels = self.output_shape
        rendered = (
            state.templates["image_decoder"]
            .render(
                op_name=op_name,
                dim_args=dim_args,
                params=param_decls,
                input0=params["input0"],
                output=params["output"],
                c_type=c_type,
                input_length=self.input_length,
                height=height,
                width=width,
                channels=channels,
                pixel_format=self.pixel_format,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape

    def c_op_inputs(
        self, emitter: "Emitter"
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return ((self.input0, (self.input_length,)),)
