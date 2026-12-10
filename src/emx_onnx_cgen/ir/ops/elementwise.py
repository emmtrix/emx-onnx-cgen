from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shared.scalar_functions import ScalarFunction
from shared.scalar_types import ScalarType

from ...ops import COMPARE_FUNCTIONS, OperatorKind, binary_op_symbol, unary_op_symbol
from ...errors import CodegenError, ShapeInferenceError, UnsupportedOpError
from ..op_base import (
    BroadcastingOpBase,
    OpBase,
    CEmitterCompat,
    ElementwiseOpBase,
    EmitContext,
    Emitter,
    RenderableOpBase,
    VariadicLikeOpBase,
    same_dim,
)
from ..axis_loops import ElementLoopNest
from ..helper_calls import Constant, HelperCall, InputElement, Larger
from ..tensor_param import TensorParam
from ..tensor_view import (
    TensorView,
    input_views,
    output_views,
    seen_dim_names,
    seen_shape,
    view_key,
)
from ..op_context import OpContext


def _broadcast_operand(
    emitter: Emitter,
    op: OpBase,
    field: str,
    tensor: str,
    param: str,
    seen_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    loop_vars: tuple[str, ...],
) -> tuple[str, str]:
    """`(array suffix, element expression)` of an input that is broadcast to
    the output and may be read through a view: declared with the shape of
    its tensor, subscripted in the shape the op sees (`seen_shape`)."""
    view = input_views(emitter, op).get(field)
    shape = seen_shape if view is None else emitter.ctx_shape(tensor)
    suffix = emitter.param_array_suffix(shape)
    operand = TensorParam(
        param, emitter.ctx_dtype(tensor).c_type, suffix, False, view=view
    )
    return suffix, operand.ref_at(
        CEmitterCompat.broadcast_subscripts(seen_shape, output_shape, loop_vars)
    )


@dataclass(frozen=True)
class BinaryOp(ElementwiseOpBase):
    __io_inputs__ = ("input0", "input1")
    __scalar_rank0__ = True
    input0: str
    input1: str
    output: str
    function: ScalarFunction
    operator_kind: OperatorKind

    _BINARY_MATH_OPS = frozenset({"fmaxf", "fminf", "fmodf", "powf"})

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = set()
        dtype = ctx.dtype(self.input0)
        if dtype == ScalarType.STRING:
            includes.add("#include <string.h>")
        op_spec = binary_op_symbol(self.function, dtype=dtype, validate_attrs=False)
        if op_spec is not None and op_spec.operator in self._BINARY_MATH_OPS:
            includes.add("#include <math.h>")
        return includes

    def _elementwise_inputs(self) -> tuple[str, ...]:
        return (self.input0, self.input1)

    def _elementwise_output(self) -> str:
        return self.output

    def _elementwise_compare(self) -> bool:
        return self.function in COMPARE_FUNCTIONS

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input1")

    def view_output_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("output",)

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        if self.function in COMPARE_FUNCTIONS:
            return ()
        return (
            HelperCall(
                self.function,
                emitter.ctx_dtype(self.input0),
                (InputElement((0,)), InputElement((1,))),
                "input 0 and input 1 of {op_type}",
            ),
        )

    def infer_shapes(self, ctx: OpContext) -> None:
        if self.function != ScalarFunction.PRELU:
            return super().infer_shapes(ctx)
        input_shape = ctx.shape(self.input0)
        slope_shape = ctx.shape(self.input1)
        output_name = self.output
        if BroadcastingOpBase.unidirectional_broadcastable(slope_shape, input_shape):
            ctx.set_shape(output_name, input_shape)
            return None
        channel_axis = BroadcastingOpBase.prelu_channel_axis(input_shape, slope_shape)
        if channel_axis is not None:
            ctx.set_shape(output_name, input_shape)
            ctx.set_derived(self, "prelu_slope_axis", channel_axis)
            return None
        raise ShapeInferenceError(
            "Broadcasting mismatch for shapes: "
            + ", ".join(str(shape) for shape in (input_shape, slope_shape))
        )

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype_obj = emitter.op_output_dtype(self)
        zero_literal = output_dtype_obj.zero_literal
        views = input_views(emitter, self)
        input0_view = views.get("input0")
        input1_view = views.get("input1")
        input0_shape = seen_shape(emitter.ctx_shape(self.input0), input0_view)
        input1_shape = seen_shape(emitter.ctx_shape(self.input1), input1_view)
        output_view = output_views(emitter, self).get("output")
        output_shape = seen_shape(emitter.ctx_shape(self.output), output_view)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input1", self.input1),
                ("output", self.output),
            ]
        )
        scalar_operator = None
        if self.function not in COMPARE_FUNCTIONS:
            scalar_operator = emitter.scalar_fn(self.function, input_dtype)
        op_spec = binary_op_symbol(
            self.function,
            dtype=input_dtype,
            validate_attrs=False,
        )
        if op_spec is None:
            raise CodegenError(
                f"Unsupported binary operator for rendering: {self.function.value}"
            )
        output_dim_names = seen_dim_names(
            emitter.dim_names_for(self.output), output_view
        )
        shape = CEmitterCompat.shape_dim_exprs(output_shape, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        index_vars = loop_nest.index_vars
        input0_param = emitter.tensor_param(
            self, self.input0, params["input0"], is_output=False, view=input0_view
        )
        input1_param = emitter.tensor_param(
            self, self.input1, params["input1"], is_output=False, view=input1_view
        )
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True, view=output_view
        )
        param_decls = emitter.build_param_decls(
            [
                input0_param.decl_spec(),
                input1_param.decl_spec(),
                output_param.decl_spec(),
            ]
        )
        common = {
            "model_name": model.name,
            "op_name": op_name,
            "element_count": CEmitterCompat.element_count_expr(shape),
            "shape": shape,
            "loop_nest": loop_nest,
            "output_expr": output_param.ref_at(index_vars),
            "input_c_type": input_dtype.c_type,
            "output_c_type": output_dtype.c_type,
            "zero_literal": zero_literal,
            "dim_args": dim_args,
            "params": param_decls,
        }
        left_expr = input0_param.ref_at(
            CEmitterCompat.broadcast_subscripts(input0_shape, output_shape, index_vars)
        )
        prelu_axis = None
        if self.function == ScalarFunction.PRELU:
            derived_axis = emitter.maybe_derived(self, "prelu_slope_axis")
            if isinstance(derived_axis, int):
                prelu_axis = derived_axis
        if prelu_axis is None:
            right_expr = input1_param.ref_at(
                CEmitterCompat.broadcast_subscripts(
                    input1_shape, output_shape, index_vars
                )
            )
        else:
            right_expr = input1_param.ref_at((index_vars[prelu_axis],))
        operator_expr = None
        operator = op_spec.operator
        operator_kind = self.operator_kind
        if scalar_operator is not None:
            operator = scalar_operator
            operator_kind = OperatorKind.FUNC
        if input_dtype == ScalarType.STRING:
            if self.function == ScalarFunction.EQ:
                operator_expr = f"(strcmp({left_expr}, {right_expr}) == 0)"
                operator_kind = OperatorKind.EXPR
            else:
                raise CodegenError(
                    "Unsupported string comparison for rendering: "
                    f"{self.function.value}"
                )
        if operator_kind == OperatorKind.EXPR:
            if operator_expr is None:
                operator_expr = op_spec.operator.format(
                    left=left_expr, right=right_expr
                )
        rendered = (
            state.templates["binary"]
            .render(
                **common,
                input0=params["input0"],
                input1=params["input1"],
                output=params["output"],
                operator=operator,
                operator_kind=operator_kind.value,
                left_expr=left_expr,
                right_expr=right_expr,
                operator_expr=operator_expr,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


_POW_BASE_DTYPES = {
    ScalarType.BF16,
    ScalarType.F16,
    ScalarType.F32,
    ScalarType.F64,
    ScalarType.I32,
    ScalarType.I64,
}
_POW_EXPONENT_DTYPES = {
    ScalarType.BF16,
    ScalarType.F16,
    ScalarType.F32,
    ScalarType.F64,
    ScalarType.I8,
    ScalarType.I16,
    ScalarType.I32,
    ScalarType.I64,
    ScalarType.U8,
    ScalarType.U16,
    ScalarType.U32,
    ScalarType.U64,
}


@dataclass(frozen=True)
class PowOp(BinaryOp):
    def validate(self, ctx: OpContext) -> None:
        base_dtype = ctx.dtype(self.input0)
        exponent_dtype = ctx.dtype(self.input1)
        if base_dtype not in _POW_BASE_DTYPES:
            raise UnsupportedOpError(
                "Pow base dtype must be one of "
                f"{', '.join(dtype.onnx_name for dtype in sorted(_POW_BASE_DTYPES, key=str))}, "
                f"got {base_dtype.onnx_name}"
            )
        if exponent_dtype not in _POW_EXPONENT_DTYPES:
            raise UnsupportedOpError(
                "Pow exponent dtype must be one of "
                f"{', '.join(dtype.onnx_name for dtype in sorted(_POW_EXPONENT_DTYPES, key=str))}, "
                f"got {exponent_dtype.onnx_name}"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            return None
        if output_dtype != base_dtype:
            raise UnsupportedOpError(
                "Pow expects output dtype "
                f"{base_dtype.onnx_name}, got {output_dtype.onnx_name}"
            )
        return None

    def infer_types(self, ctx: OpContext) -> None:
        base_dtype = ctx.dtype(self.input0)
        exponent_dtype = ctx.dtype(self.input1)
        if base_dtype not in _POW_BASE_DTYPES:
            raise UnsupportedOpError(
                "Pow base dtype must be one of "
                f"{', '.join(dtype.onnx_name for dtype in sorted(_POW_BASE_DTYPES, key=str))}, "
                f"got {base_dtype.onnx_name}"
            )
        if exponent_dtype not in _POW_EXPONENT_DTYPES:
            raise UnsupportedOpError(
                "Pow exponent dtype must be one of "
                f"{', '.join(dtype.onnx_name for dtype in sorted(_POW_EXPONENT_DTYPES, key=str))}, "
                f"got {exponent_dtype.onnx_name}"
            )
        try:
            output_dtype = ctx.dtype(self.output)
        except ShapeInferenceError:
            ctx.set_dtype(self.output, base_dtype)
            return None
        if output_dtype != base_dtype:
            raise UnsupportedOpError(
                "Pow expects output dtype "
                f"{base_dtype.onnx_name}, got {output_dtype.onnx_name}"
            )
        return None


@dataclass(frozen=True)
class VariadicOp(VariadicLikeOpBase):
    op_type: str
    inputs: tuple[str, ...]
    output: str
    function: ScalarFunction
    operator_kind: OperatorKind
    min_inputs: int = 2
    max_inputs: int | None = None

    def _variadic_inputs(self) -> tuple[str, ...]:
        return self.inputs

    def _variadic_output(self) -> str:
        return self.output

    def _variadic_kind(self) -> str:
        return self.op_type

    def _variadic_compare(self) -> bool:
        return self.function in COMPARE_FUNCTIONS

    def _variadic_min_inputs(self) -> int:
        return self.min_inputs

    def _variadic_max_inputs(self) -> int | None:
        return self.max_inputs

    def _variadic_supports_dtype(self, dtype: ScalarType) -> bool:
        return (
            binary_op_symbol(self.function, dtype=dtype, validate_attrs=False)
            is not None
        )

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("inputs",)


class MultiInputBinaryOp(VariadicOp):
    # Folds whose running result is one of the input elements.
    _SELECTING_FOLDS = frozenset({ScalarFunction.MAXIMUM, ScalarFunction.MINIMUM})

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        if self.function not in self._SELECTING_FOLDS:
            return ()
        # acc starts at an element of input 0 and keeps one of the inputs.
        element = InputElement(tuple(range(len(self.inputs))))
        return (
            HelperCall(
                self.function,
                emitter.ctx_dtype(self.inputs[0]),
                (element, element),
                "inputs of {op_type} and their running " + self.function.value,
            ),
        )

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype_obj = emitter.op_output_dtype(self)
        zero_literal = output_dtype_obj.zero_literal
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.inputs[0])
        output_dtype = emitter.ctx_dtype(self.output)
        params = emitter.shared_param_map(
            [
                *((f"input{idx}", name) for idx, name in enumerate(self.inputs)),
                ("output", self.output),
            ]
        )
        scalar_operator = None
        if (
            self.function not in COMPARE_FUNCTIONS
            and self.function != ScalarFunction.MEAN
        ):
            scalar_operator = emitter.scalar_fn(self.function, input_dtype)
        op_spec = binary_op_symbol(
            self.function,
            dtype=input_dtype,
            validate_attrs=False,
        )
        if op_spec is None:
            raise CodegenError(
                f"Unsupported multi-input operator for rendering: {self.function.value}"
            )
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        index_vars = loop_nest.index_vars
        output_array_suffix = emitter.param_array_suffix(
            output_shape_raw, output_dim_names, dtype=output_dtype
        )
        input_c_type = input_dtype.c_type
        output_c_type = output_dtype.c_type
        views = input_views(emitter, self)
        input_names = [params[f"input{idx}"] for idx in range(len(self.inputs))]
        input_params = [
            emitter.tensor_param(
                self,
                tensor,
                params[f"input{idx}"],
                is_output=False,
                view=views.get(view_key("inputs", idx)),
            )
            for idx, tensor in enumerate(self.inputs)
        ]
        param_decls = emitter.build_param_decls(
            [
                *(param.decl_spec() for param in input_params),
                (
                    params["output"],
                    output_c_type,
                    output_array_suffix,
                    False,
                ),
            ]
        )
        common = {
            "model_name": model.name,
            "op_name": op_name,
            "element_count": CEmitterCompat.element_count_expr(shape),
            "array_suffix": output_array_suffix,
            "shape": shape,
            "loop_nest": loop_nest,
            "input_c_type": input_c_type,
            "output_c_type": output_c_type,
            "zero_literal": zero_literal,
            "dim_args": dim_args,
            "params": param_decls,
        }
        input_exprs = [
            param.ref_at(
                CEmitterCompat.broadcast_subscripts(
                    seen_shape(emitter.ctx_shape(tensor), param.view),
                    output_shape_raw,
                    index_vars,
                )
            )
            for tensor, param in zip(self.inputs, input_params)
        ]
        output_expr = f"{params['output']}" + loop_nest.index
        operator = op_spec.operator
        operator_kind = self.operator_kind
        mean_scale = None
        if self.function == ScalarFunction.MEAN:
            operator = "+"
            operator_kind = OperatorKind.INFIX
            mean_scale = len(self.inputs)
        if scalar_operator is not None:
            operator = scalar_operator
            operator_kind = OperatorKind.FUNC
        if operator_kind == OperatorKind.EXPR:
            raise CodegenError(
                "Multi-input operators do not support expression operators."
            )
        rendered = (
            state.templates["multi_input"]
            .render(
                **common,
                inputs=input_names,
                input_exprs=input_exprs,
                output=params["output"],
                output_expr=output_expr,
                operator=operator,
                operator_kind=operator_kind.value,
                mean_scale=mean_scale,
                is_mean=self.function == ScalarFunction.MEAN,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class WhereOp(ElementwiseOpBase):
    __io_inputs__ = ("condition", "input_x", "input_y")
    __scalar_rank0__ = True
    condition: str
    input_x: str
    input_y: str
    output: str

    def _elementwise_inputs(self) -> tuple[str, ...]:
        return (self.condition, self.input_x, self.input_y)

    def _elementwise_output(self) -> str:
        return self.output

    def _elementwise_condition_inputs(self) -> tuple[str, ...]:
        return (self.condition,)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("condition", "input_x", "input_y")

    def view_output_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("output",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_view = output_views(emitter, self).get("output")
        output_shape_raw = seen_shape(emitter.ctx_shape(self.output), output_view)
        views = input_views(emitter, self)
        params = emitter.shared_param_map(
            [
                ("condition", self.condition),
                ("input_x", self.input_x),
                ("input_y", self.input_y),
                ("output", self.output),
            ]
        )
        output_dim_names = seen_dim_names(
            emitter.dim_names_for(self.output), output_view
        )
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_nest = ElementLoopNest.over(output_shape)
        index_vars = loop_nest.index_vars
        input_params: dict[str, TensorParam] = {}
        input_shapes: dict[str, tuple[int, ...]] = {}
        for field, tensor in (
            ("condition", self.condition),
            ("input_x", self.input_x),
            ("input_y", self.input_y),
        ):
            view = views.get(field)
            input_shapes[field] = seen_shape(emitter.ctx_shape(tensor), view)
            input_params[field] = emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=view
            )
        condition_param = input_params["condition"]
        x_param = input_params["input_x"]
        y_param = input_params["input_y"]
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True, view=output_view
        )

        def input_expr(field: str) -> str:
            return input_params[field].ref_at(
                CEmitterCompat.broadcast_subscripts(
                    input_shapes[field], output_shape_raw, index_vars
                )
            )

        param_decls = emitter.build_param_decls(
            [
                condition_param.decl_spec(),
                x_param.decl_spec(),
                y_param.decl_spec(),
                output_param.decl_spec(),
            ]
        )
        rendered = (
            state.templates["where"]
            .render(
                model_name=model.name,
                op_name=op_name,
                output_shape=output_shape,
                loop_nest=loop_nest,
                condition_expr=input_expr("condition"),
                x_expr=input_expr("input_x"),
                y_expr=input_expr("input_y"),
                output_expr=output_param.ref_at(index_vars),
                dim_args=dim_args,
                params=param_decls,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class UnaryOp(ElementwiseOpBase):
    __io_inputs__ = ("input0",)
    __scalar_rank0__ = True
    input0: str
    output: str
    function: ScalarFunction
    params: tuple[float, ...] = ()

    _MATH_OPS = frozenset(
        {
            "atanhf",
            "ceilf",
            "cosf",
            "expf",
            "fabsf",
            "floorf",
            "logf",
            "sinf",
            "sqrtf",
            "tanf",
            "tanhf",
        }
    )

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = set()
        if self.function in {ScalarFunction.ISINF, ScalarFunction.ISNAN}:
            includes.add("#include <math.h>")
        if self.function in {ScalarFunction.CELU, ScalarFunction.SWISH}:
            includes.add("#include <math.h>")
        output_dtype = ctx.dtype(self.output)
        symbol = unary_op_symbol(self.function, dtype=output_dtype)
        if symbol in self._MATH_OPS:
            includes.add("#include <math.h>")
        if symbol in {"abs", "llabs"}:
            includes.add("#include <stdlib.h>")
        return includes

    def _elementwise_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    def _elementwise_output(self) -> str:
        return self.output

    def validate(self, ctx: OpContext) -> None:
        super().validate(ctx)
        return None

    def _elementwise_compare(self) -> bool:
        return self.function in {ScalarFunction.ISINF, ScalarFunction.ISNAN}

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        return (
            HelperCall(
                self.function,
                emitter.ctx_dtype(self.input0),
                (InputElement((0,)),),
                "input 0 of {op_type}",
                self.params,
            ),
        )

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0",)

    def view_output_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("output",)

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype_obj = emitter.op_output_dtype(self)
        zero_literal = output_dtype_obj.zero_literal
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        output_view = output_views(emitter, self).get("output")
        output_shape_raw = seen_shape(emitter.ctx_shape(self.output), output_view)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        scalar_operator = None
        scalar_operator = emitter.scalar_fn(
            self.function, input_dtype, params=self.params
        )
        output_dim_names = seen_dim_names(
            emitter.dim_names_for(self.output), output_view
        )
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
        input_param = emitter.tensor_param(
            self,
            self.input0,
            params["input0"],
            is_output=False,
            view=input_views(emitter, self).get("input0"),
        )
        output_param = emitter.tensor_param(
            self, self.output, params["output"], is_output=True, view=output_view
        )
        param_decls = emitter.build_param_decls(
            [input_param.decl_spec(), output_param.decl_spec()]
        )
        operator_symbol = unary_op_symbol(self.function, dtype=output_dtype)
        if self.function == ScalarFunction.ISINF and len(self.params) == 2:
            detect_negative, detect_positive = self.params
            detect_negative = int(detect_negative)
            detect_positive = int(detect_positive)
            if detect_negative and detect_positive:
                operator_symbol = "isinf"
            elif detect_negative:
                operator_symbol = "isneginf"
            elif detect_positive:
                operator_symbol = "isposinf"
            else:
                operator_symbol = "zero"
        elif self.function in {ScalarFunction.ISINF, ScalarFunction.ISNAN}:
            operator_symbol = (
                "isinf" if self.function == ScalarFunction.ISINF else "isnan"
            )
        if operator_symbol is None and scalar_operator is None:
            raise CodegenError(
                f"Unsupported unary operator for rendering: {self.function.value}"
            )
        common = {
            "model_name": model.name,
            "op_name": op_name,
            "element_count": CEmitterCompat.element_count_expr(shape),
            "shape": shape,
            "loop_nest": loop_nest,
            "input_c_type": input_dtype.c_type,
            "output_c_type": output_dtype.c_type,
            "zero_literal": zero_literal,
            "dim_args": dim_args,
            "params": param_decls,
        }
        rendered = (
            state.templates["unary"]
            .render(
                **common,
                input_expr=input_param.ref_at(loop_nest.index_vars),
                output_expr=output_param.ref_at(loop_nest.index_vars),
                operator=scalar_operator or operator_symbol,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class SwiGLUOp(ElementwiseOpBase):
    """``Y = Swish_alpha(A) * B`` over two inputs of identical shape."""

    __io_inputs__ = ("input_a", "input_b")
    input_a: str
    input_b: str
    output: str
    alpha: float

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>"}

    def _elementwise_inputs(self) -> tuple[str, ...]:
        return (self.input_a, self.input_b)

    def _elementwise_output(self) -> str:
        return self.output

    def infer_shapes(self, ctx: OpContext) -> None:
        a_shape = ctx.shape(self.input_a)
        b_shape = ctx.shape(self.input_b)
        if a_shape != b_shape:
            raise ShapeInferenceError(
                f"SwiGLU requires inputs A and B to have identical shapes "
                f"(no broadcasting), got {a_shape} and {b_shape}"
            )
        ctx.set_shape(self.output, a_shape)
        return None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input_a", "input_b")

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        dtype = emitter.ctx_dtype(self.output)
        shape_raw = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [
                ("input_a", self.input_a),
                ("input_b", self.input_b),
                ("output", self.output),
            ]
        )
        dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(shape_raw, dim_names)
        loop_nest = ElementLoopNest.over(shape)
        array_suffix = emitter.param_array_suffix(shape_raw, dim_names)
        views = input_views(emitter, self)
        a_param, b_param = (
            emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=views.get(field)
            )
            for field, tensor in (
                ("input_a", self.input_a),
                ("input_b", self.input_b),
            )
        )
        param_decls = emitter.build_param_decls(
            [
                a_param.decl_spec(),
                b_param.decl_spec(),
                (params["output"], dtype.c_type, array_suffix, False),
            ]
        )
        index = loop_nest.index
        swish_fn = emitter.scalar_fn(ScalarFunction.SWISH, dtype, params=(self.alpha,))
        mul_fn = emitter.scalar_fn(ScalarFunction.MUL, dtype)
        operator_expr = (
            f"{mul_fn}({swish_fn}({a_param.ref_at(loop_nest.index_vars)}), "
            f"{b_param.ref_at(loop_nest.index_vars)})"
        )
        rendered = (
            state.templates["binary"]
            .render(
                op_name=emitter.op_function_name(model, ctx.op_index),
                dim_args=emitter.dim_args_str(),
                params=param_decls,
                shape=shape,
                loop_nest=loop_nest,
                output_expr=f"{params['output']}{index}",
                operator_kind=OperatorKind.EXPR.value,
                operator_expr=operator_expr,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class ClipOp(ElementwiseOpBase):
    __io_inputs__ = ("input0", "input_min", "input_max")
    input0: str
    input_min: str | None
    input_max: str | None
    output: str
    min_value: float | None = None
    max_value: float | None = None

    def required_includes(self, ctx: OpContext) -> set[str]:
        includes: set[str] = set()
        if self.input_min is None or self.input_max is None:
            output_dtype = ctx.dtype(self.output)
            if output_dtype.is_float:
                includes.add("#include <math.h>")
            if output_dtype.is_integer:
                includes.add("#include <limits.h>")
        return includes

    def _elementwise_inputs(self) -> tuple[str, ...]:
        inputs = [self.input0]
        if self.input_min is not None:
            inputs.append(self.input_min)
        if self.input_max is not None:
            inputs.append(self.input_max)
        return tuple(inputs)

    def _elementwise_output(self) -> str:
        return self.output

    def validate(self, ctx: OpContext) -> None:
        super().validate(ctx)
        return None

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("input0", "input_min", "input_max")

    def helper_calls(self, emitter: Emitter) -> tuple[HelperCall, ...]:
        dtype = emitter.ctx_dtype(self.input0)
        value = InputElement((0,))
        low = self._limit(1, self.input_min, self.min_value, dtype, lowest=True)
        high = self._limit(2, self.input_max, self.max_value, dtype, lowest=False)
        return (
            HelperCall(
                ScalarFunction.MAXIMUM,
                dtype,
                (value, low),
                "input 0 of {op_type} and its min",
            ),
            HelperCall(
                ScalarFunction.MINIMUM,
                dtype,
                (Larger(value, low), high),
                "max(input 0, min) of {op_type} and its max",
            ),
        )

    @staticmethod
    def _limit(
        index: int,
        tensor: str | None,
        value: float | None,
        dtype: ScalarType,
        *,
        lowest: bool,
    ) -> InputElement | Constant:
        """The min or max the kernel passes: the input, the attribute of
        opset < 11, or the limit of the type (infinite for floats)."""
        if tensor is not None:
            return InputElement((index,))
        if value is not None:
            return Constant(value)
        if dtype.is_float:
            return Constant(-np.inf if lowest else np.inf)
        info = np.iinfo(dtype.np_dtype)
        return Constant(float(info.min if lowest else info.max))

    def emit(self, emitter: Emitter, ctx: EmitContext) -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_shape_raw = emitter.ctx_shape(self.output)
        input_dtype = emitter.ctx_dtype(self.input0)
        output_dtype = emitter.ctx_dtype(self.output)
        params = emitter.shared_param_map(
            [
                ("input0", self.input0),
                ("input_min", self.input_min),
                ("input_max", self.input_max),
                ("output", self.output),
            ]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        output_shape = CEmitterCompat.shape_dim_exprs(
            output_shape_raw, output_dim_names
        )
        loop_nest = ElementLoopNest.over(output_shape)
        index_vars = loop_nest.index_vars
        views = input_views(emitter, self)
        input_params: dict[str, TensorParam] = {}
        input_exprs: dict[str, str] = {}
        for field, tensor in (
            ("input0", self.input0),
            ("input_min", self.input_min),
            ("input_max", self.input_max),
        ):
            if tensor is None:
                continue
            view = views.get(field)
            param = emitter.tensor_param(
                self, tensor, params[field], is_output=False, view=view
            )
            input_params[field] = param
            input_exprs[field] = param.ref_at(
                CEmitterCompat.broadcast_subscripts(
                    seen_shape(emitter.ctx_shape(tensor), view),
                    output_shape_raw,
                    index_vars,
                )
            )
        min_expr = input_exprs.get("input_min") or (
            emitter.format_literal(output_dtype, self.min_value)
            if self.min_value is not None
            else output_dtype.min_literal
        )
        max_expr = input_exprs.get("input_max") or (
            emitter.format_literal(output_dtype, self.max_value)
            if self.max_value is not None
            else output_dtype.max_literal
        )
        output_suffix = emitter.param_array_suffix(output_shape_raw, output_dim_names)
        param_decls = emitter.build_param_decls(
            [
                *(
                    (
                        input_params[field].decl_spec()
                        if field in input_params
                        else (None, "", "", True)
                    )
                    for field in ("input0", "input_min", "input_max")
                ),
                (params["output"], output_dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["clip"]
            .render(
                model_name=model.name,
                op_name=op_name,
                output=params["output"],
                params=param_decls,
                output_c_type=output_dtype.c_type,
                shape=output_shape,
                loop_nest=loop_nest,
                input_expr=input_exprs["input0"],
                min_expr=min_expr,
                max_expr=max_expr,
                dtype=input_dtype,
                dim_args=dim_args,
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
        if self.input_min is not None:
            inputs.append((self.input_min, emitter.ctx_shape(self.input_min)))
        if self.input_max is not None:
            inputs.append((self.input_max, emitter.ctx_shape(self.input_max)))
        return tuple(inputs)


@dataclass(frozen=True)
class IdentityOp(ElementwiseOpBase):
    __io_inputs__ = ("input0",)
    __reads_views__ = False  # to produce views (docs/plans/tensor-views.md)
    input0: str
    output: str

    def output_views(self, ctx: OpContext) -> dict[str, tuple[str, TensorView]] | None:
        rank = len(ctx.shape(self.input0))
        # The lowering accepts different dims on both sides (a runtime dim and
        # a static one); a reader of the source would see other extents.
        if self.input0 == self.output or not all(
            same_dim(ctx, self.input0, axis, self.output, axis) for axis in range(rank)
        ):
            return None
        return {self.output: ("input0", TensorView.identity(rank))}

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <string.h>"}

    def value_source_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    def elides_in_place(self) -> bool:
        return self.input0 == self.output

    def _elementwise_inputs(self) -> tuple[str, ...]:
        return (self.input0,)

    def _elementwise_output(self) -> str:
        return self.output

    def validate(self, ctx: OpContext) -> None:
        super().validate(ctx)
        return None

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        dim_args = emitter.dim_args_str()
        output_dtype = emitter.op_output_dtype(self)
        c_type = output_dtype.c_type
        output_shape_raw = emitter.ctx_shape(self.output)
        params = emitter.shared_param_map(
            [("input0", self.input0), ("output", self.output)]
        )
        output_dim_names = emitter.dim_names_for(self.output)
        shape = CEmitterCompat.shape_dim_exprs(output_shape_raw, output_dim_names)
        loop_nest = ElementLoopNest.over(shape)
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
        if c_type == "char":
            rendered = "\n".join(
                (
                    f"EMX_NODE_FN void {op_name}({dim_args}{', '.join(param_decls)}) {{",
                    f"    memcpy({params['output']}, {params['input0']}, sizeof(char) * {CEmitterCompat.element_count_expr(shape)} * EMX_STRING_MAX_LEN);",
                    "}",
                )
            )
        else:
            rendered = (
                state.templates["identity"]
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
                    loop_nest=loop_nest,
                )
                .rstrip()
            )
        return emitter.with_node_comment(model, ctx.op_index, rendered)


@dataclass(frozen=True)
class QLinearMulOp(RenderableOpBase):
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
    __io_outputs__ = ("output",)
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
        output_loop_vars = CEmitterCompat.loop_vars(self.output_shape)
        output_index_expr = f"{params['output']}" + "".join(
            f"[{var}]" for var in output_loop_vars
        )
        input0_suffix, input0_index_expr = _broadcast_operand(
            emitter,
            self,
            "input0",
            self.input0,
            params["input0"],
            self.input0_shape,
            self.output_shape,
            output_loop_vars,
        )
        input1_suffix, input1_index_expr = _broadcast_operand(
            emitter,
            self,
            "input1",
            self.input1,
            params["input1"],
            self.input1_shape,
            self.output_shape,
            output_loop_vars,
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
        compute_dtype = (
            ScalarType.F64
            if ScalarType.F64
            in {
                self.input0_scale_dtype,
                self.input1_scale_dtype,
                self.output_scale_dtype,
            }
            else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        scale_index = "0"
        rendered = (
            state.templates["qlinear_mul"]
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
                output_loop_vars=output_loop_vars,
                output_loop_bounds=output_shape,
                output_index_expr=output_index_expr,
                compute_dtype=compute_dtype,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class QLinearAddOp(RenderableOpBase):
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
    __io_outputs__ = ("output",)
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
        output_loop_vars = CEmitterCompat.loop_vars(output_shape)
        output_index_expr = f"{params['output']}" + "".join(
            f"[{var}]" for var in output_loop_vars
        )
        input0_suffix, input0_index_expr = _broadcast_operand(
            emitter,
            self,
            "input0",
            self.input0,
            params["input0"],
            self.input0_shape,
            self.output_shape,
            output_loop_vars,
        )
        input1_suffix, input1_index_expr = _broadcast_operand(
            emitter,
            self,
            "input1",
            self.input1,
            params["input1"],
            self.input1_shape,
            self.output_shape,
            output_loop_vars,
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
                (params["input0"], self.input0_dtype.c_type, input0_suffix, True),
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
                (params["input1"], self.input1_dtype.c_type, input1_suffix, True),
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
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )
        compute_dtype = (
            ScalarType.F64
            if ScalarType.F64
            in {
                self.input0_scale_dtype,
                self.input1_scale_dtype,
                self.output_scale_dtype,
            }
            else ScalarType.F32
        )
        compute_type = "double" if compute_dtype == ScalarType.F64 else "float"

        scale_index = "0"
        rendered = (
            state.templates["qlinear_add"]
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
                output_loop_vars=output_loop_vars,
                output_loop_bounds=output_shape,
                output_index_expr=output_index_expr,
                compute_dtype=compute_dtype,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
                dim_args=emitter.dim_args_str(),
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape


@dataclass(frozen=True)
class QLinearWhereOp(RenderableOpBase):
    """com.microsoft::QLinearWhere — quantized conditional select with dequantize/requantize."""

    __io_inputs__ = (
        "condition",
        "input_x",
        "x_scale",
        "x_zero_point",
        "input_y",
        "y_scale",
        "y_zero_point",
        "z_scale",
        "z_zero_point",
    )
    __io_outputs__ = ("output",)

    condition: str
    input_x: str
    x_scale: str
    x_zero_point: str
    input_y: str
    y_scale: str
    y_zero_point: str
    z_scale: str
    z_zero_point: str
    output: str
    condition_shape: tuple[int, ...]
    x_shape: tuple[int, ...]
    y_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    dtype: ScalarType

    def required_includes(self, ctx: OpContext) -> set[str]:
        return {"#include <math.h>", "#include <stdbool.h>"}

    def infer_types(self, ctx: OpContext) -> None:
        ctx.dtype(self.input_x)
        ctx.dtype(self.output)

    def infer_shapes(self, ctx: OpContext) -> None:
        ctx.set_shape(self.output, self.output_shape)

    def view_input_fields(self, ctx: OpContext) -> tuple[str, ...]:
        return ("condition", "input_x", "input_y")

    def emit(self, emitter: "Emitter", ctx: "EmitContext") -> str:
        state = emitter.require_emit_state()
        model = state.model
        op_name = emitter.op_function_name(model, ctx.op_index)
        params = emitter.shared_param_map(
            [
                ("condition", self.condition),
                ("input_x", self.input_x),
                ("x_scale", self.x_scale),
                ("x_zero_point", self.x_zero_point),
                ("input_y", self.input_y),
                ("y_scale", self.y_scale),
                ("y_zero_point", self.y_zero_point),
                ("z_scale", self.z_scale),
                ("z_zero_point", self.z_zero_point),
                ("output", self.output),
            ]
        )
        output_shape = CEmitterCompat.codegen_shape(self.output_shape)
        output_loop_vars = CEmitterCompat.loop_vars(self.output_shape)
        output_index_expr = params["output"] + "".join(
            f"[{v}]" for v in output_loop_vars
        )
        condition_suffix, condition_index_expr = _broadcast_operand(
            emitter,
            self,
            "condition",
            self.condition,
            params["condition"],
            self.condition_shape,
            self.output_shape,
            output_loop_vars,
        )
        x_suffix, x_index_expr = _broadcast_operand(
            emitter,
            self,
            "input_x",
            self.input_x,
            params["input_x"],
            self.x_shape,
            self.output_shape,
            output_loop_vars,
        )
        y_suffix, y_index_expr = _broadcast_operand(
            emitter,
            self,
            "input_y",
            self.input_y,
            params["input_y"],
            self.y_shape,
            self.output_shape,
            output_loop_vars,
        )
        scale_index = "0"
        scalar_suffix = emitter.param_array_suffix(())
        output_suffix = emitter.param_array_suffix(self.output_shape)
        param_decls = emitter.build_param_decls(
            [
                (params["condition"], "bool", condition_suffix, True),
                (params["input_x"], self.dtype.c_type, x_suffix, True),
                (params["x_scale"], "float", scalar_suffix, True),
                (params["x_zero_point"], self.dtype.c_type, scalar_suffix, True),
                (params["input_y"], self.dtype.c_type, y_suffix, True),
                (params["y_scale"], "float", scalar_suffix, True),
                (params["y_zero_point"], self.dtype.c_type, scalar_suffix, True),
                (params["z_scale"], "float", scalar_suffix, True),
                (params["z_zero_point"], self.dtype.c_type, scalar_suffix, True),
                (params["output"], self.dtype.c_type, output_suffix, False),
            ]
        )
        rendered = (
            state.templates["qlinear_where"]
            .render(
                op_name=op_name,
                dim_args=emitter.dim_args_str(),
                params=param_decls,
                x_scale_expr=f"{params['x_scale']}[{scale_index}]",
                x_zero_expr=f"{params['x_zero_point']}[{scale_index}]",
                y_scale_expr=f"{params['y_scale']}[{scale_index}]",
                y_zero_expr=f"{params['y_zero_point']}[{scale_index}]",
                z_scale_expr=f"{params['z_scale']}[{scale_index}]",
                z_zero_expr=f"{params['z_zero_point']}[{scale_index}]",
                condition_index_expr=condition_index_expr,
                x_index_expr=x_index_expr,
                y_index_expr=y_index_expr,
                output_index_expr=output_index_expr,
                output_loop_vars=output_loop_vars,
                output_loop_bounds=output_shape,
                output_c_type=self.dtype.c_type,
                min_literal=self.dtype.min_literal,
                max_literal=self.dtype.max_literal,
            )
            .rstrip()
        )
        return emitter.with_node_comment(model, ctx.op_index, rendered)

    def computed_output_shape(self, emitter: "Emitter") -> tuple[int, ...]:
        return self.output_shape
