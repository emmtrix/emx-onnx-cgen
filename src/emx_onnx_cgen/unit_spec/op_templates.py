"""The requirement templates of the first ops (see ``templates``)."""

from __future__ import annotations

from .templates import (
    RequirementText,
    TemplateInput,
    bounds_text,
    broadcast_indices,
    every_element,
    index_vars,
    literal,
    number,
    register_requirement_template,
    shapes_known,
    shapes_paragraph,
    subscript,
)

# ONNX ops that apply one function to every element, as a formula of ``{x}``.
_UNARY_FORMULAS = {
    "Abs": "|{x}|",
    "Ceil": "ceil({x})",
    "Cos": "cos({x})",
    "Erf": "erf({x})",
    "Exp": "exp({x})",
    "Floor": "floor({x})",
    "Log": "log({x})",
    "Neg": "-{x}",
    "Reciprocal": "1 / {x}",
    "Sigmoid": "1 / (1 + exp(-{x}))",
    "Sin": "sin({x})",
    "Sqrt": "sqrt({x})",
    "Tanh": "tanh({x})",
}
_BINARY_OPERATORS = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/"}

_FUNCTIONS_TEXT = (
    "exp, log (natural logarithm), sqrt, sin, cos, tanh, erf, floor and ceil "
    "are the real functions, evaluated in the element type with IEEE 754 "
    "special values (log(0) = -inf, sqrt(-1) = NaN)."
)


@register_requirement_template(*_UNARY_FORMULAS, attributes=())
def unary(data: TemplateInput) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y) or not (x.is_float and y.is_float):
        return None
    assert x is not None and y is not None and y.shape is not None
    variables = index_vars(len(y.shape))
    pattern = _UNARY_FORMULAS[data.node.op_type]
    term = pattern.format(x=subscript(x.ref, variables))
    formula = f"{subscript(y.ref, variables)} = {term}"
    paragraphs = [every_element(y, formula, variables), shapes_paragraph((x, y))]
    if "(" in pattern:
        paragraphs.append(_FUNCTIONS_TEXT)
    return RequirementText(tuple(paragraphs))


@register_requirement_template("Relu", attributes=())
def relu(data: TemplateInput) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y):
        return None
    assert x is not None and y is not None and y.shape is not None
    variables = index_vars(len(y.shape))
    formula = f"{subscript(y.ref, variables)} = max(0, {subscript(x.ref, variables)})"
    return RequirementText(
        (every_element(y, formula, variables), shapes_paragraph((x, y))),
        postcondition=f"every element of {y.ref} >= 0 or NaN",
    )


@register_requirement_template(*_BINARY_OPERATORS, attributes=())
def binary(data: TemplateInput) -> RequirementText | None:
    a, b, y = data.input(0), data.input(1), data.output(0)
    if not shapes_known(a, b, y) or not (a.is_float and b.is_float):
        return None
    assert a is not None and b is not None and y is not None
    assert a.shape is not None and b.shape is not None and y.shape is not None
    variables = index_vars(len(y.shape))
    operator = _BINARY_OPERATORS[data.node.op_type]
    a_indices = broadcast_indices(a.shape, y.shape, variables)
    b_indices = broadcast_indices(b.shape, y.shape, variables)
    if a_indices is None or b_indices is None:
        return None
    formula = (
        f"{subscript(y.ref, variables)} = {subscript(a.ref, a_indices)} "
        f"{operator} {subscript(b.ref, b_indices)}"
    )
    paragraphs = [every_element(y, formula, variables), shapes_paragraph((a, b, y))]
    if a.shape != y.shape or b.shape != y.shape:
        paragraphs.append(
            "The inputs are broadcast to the output shape as in numpy "
            "(multidirectional broadcasting): an axis of extent 1 is read "
            "at index 0, missing leading axes are not indexed."
        )
    paragraphs.append(
        f"The operator {literal(operator)} is the IEEE 754 operation in the "
        "element type "
        "(round to nearest even)."
    )
    return RequirementText(tuple(paragraphs))


@register_requirement_template(
    "Gemm", attributes=("alpha", "beta", "transA", "transB", "broadcast")
)
def gemm(data: TemplateInput) -> RequirementText | None:
    a, b, c, y = data.input(0), data.input(1), data.input(2), data.output(0)
    if not shapes_known(a, b, y) or not (a.is_float and b.is_float):
        return None
    assert a is not None and b is not None and y is not None and y.shape is not None
    assert a.shape is not None
    if len(a.shape) != 2 or len(y.shape) != 2:
        return None
    trans_a = bool(data.attribute("transA", 0))
    trans_b = bool(data.attribute("transB", 0))
    alpha = data.attribute("alpha", 1.0)
    beta = data.attribute("beta", 1.0)
    k_extent = a.shape[0] if trans_a else a.shape[1]
    a_term = subscript(a.ref, ["k", "i"] if trans_a else ["i", "k"])
    b_term = subscript(b.ref, ["j", "k"] if trans_b else ["k", "j"])
    product = f"sum(k = 0 .. {_last(k_extent)}) {a_term} * {b_term}"
    if alpha != 1:
        product = f"{number(alpha)} * {product}"
    formula = f"{subscript(y.ref, ['i', 'j'])} = {product}"
    if c is not None and beta != 0:
        if c.shape is None:
            return None
        c_indices = broadcast_indices(c.shape, y.shape, ["i", "j"])
        if c_indices is None:
            return None
        c_term = subscript(c.ref, c_indices)
        formula += f" + {c_term}" if beta == 1 else f" + {number(beta)} * {c_term}"
    paragraphs = [
        f"For every element of {y.text}, that is for "
        f"{bounds_text(['i', 'j'], y.shape)}: {literal(formula)}.",
        shapes_paragraph((a, b, c, y)),
        f"Attributes: transA = {int(trans_a)}, transB = {int(trans_b)}, "
        f"alpha = {number(alpha)}, beta = {number(beta)}"
        + (
            "; C is broadcast to the output shape as in numpy (unidirectional)."
            if c is not None and beta != 0
            else "; no C term."
        ),
    ]
    return RequirementText(tuple(paragraphs))


@register_requirement_template("MatMul", attributes=())
def matmul(data: TemplateInput) -> RequirementText | None:
    a, b, y = data.input(0), data.input(1), data.output(0)
    if not shapes_known(a, b, y):
        return None
    assert a is not None and b is not None and y is not None
    assert a.shape is not None and b.shape is not None and y.shape is not None
    # Integer MatMul would need a statement on overflow; generic for now.
    if not a.shape or not b.shape or not (a.is_float and b.is_float):
        return None
    k_extent = a.shape[-1]
    batch_rank = len(y.shape) - (len(a.shape) >= 2) - (len(b.shape) >= 2)
    if batch_rank < 0:
        return None
    batch = index_vars(batch_rank, "b")
    out_vars = list(batch)
    if len(a.shape) >= 2:
        out_vars.append("i")
    if len(b.shape) >= 2:
        out_vars.append("j")
    batch_shape = y.shape[:batch_rank]
    a_batch = broadcast_indices(a.shape[:-2], batch_shape, batch)
    b_batch = broadcast_indices(b.shape[:-2], batch_shape, batch)
    if a_batch is None or b_batch is None:
        return None
    a_term = subscript(a.ref, [*a_batch, "i", "k"] if len(a.shape) >= 2 else ["k"])
    b_term = subscript(b.ref, [*b_batch, "k", "j"] if len(b.shape) >= 2 else ["k"])
    formula = (
        f"{subscript(y.ref, out_vars)} = "
        f"sum(k = 0 .. {_last(k_extent)}) {a_term} * {b_term}"
    )
    paragraphs = [every_element(y, formula, out_vars), shapes_paragraph((a, b, y))]
    if batch_rank and (
        len(a.shape) != len(y.shape)
        or len(b.shape) != len(y.shape)
        or a.shape[:-2] != b.shape[:-2]
    ):
        paragraphs.append(
            "The batch axes (all but the last two) are broadcast as in numpy: "
            "an axis of extent 1 is read at index 0."
        )
    if len(a.shape) == 1 or len(b.shape) == 1:
        paragraphs.append(
            "A 1-D input is a vector as in numpy.matmul: its axis is the "
            "summed axis k and the output has no axis for it."
        )
    return RequirementText(tuple(paragraphs))


@register_requirement_template("Softmax", "LogSoftmax", attributes=("axis",))
def softmax(data: TemplateInput) -> RequirementText | None:
    x, y = data.input(0), data.output(0)
    if not shapes_known(x, y) or not (x.is_float and y.is_float):
        return None
    assert x is not None and y is not None and y.shape is not None
    rank = len(y.shape)
    if rank == 0:
        return None
    opset = data.node.opset or 13
    axis = int(data.attribute("axis", -1 if opset >= 13 else 1))
    axis = axis + rank if axis < 0 else axis
    # Before opset 13 the input is coerced to 2-D at axis: the reduction runs
    # over all axes from axis on.
    reduced = [axis] if opset >= 13 else list(range(axis, rank))
    variables = index_vars(rank)
    summed = [f"m{a}" if a in reduced else var for a, var in enumerate(variables)]
    sum_vars = ", ".join(f"m{a} = 0 .. {_last(y.shape[a])}" for a in reduced)
    total = f"sum({sum_vars}) exp({subscript(x.ref, summed)})"
    element = subscript(x.ref, variables)
    if data.node.op_type == "Softmax":
        formula = f"{subscript(y.ref, variables)} = exp({element}) / {total}"
        postcondition = (
            f"every element of {y.ref} in [0..1]; the sum over "
            f"{_axes_text(reduced)} is 1 within rounding"
        )
    else:
        formula = f"{subscript(y.ref, variables)} = {element} - log({total})"
        postcondition = f"every element of {y.ref} <= 0"
    paragraphs = [
        every_element(y, formula, variables),
        shapes_paragraph((x, y)),
        f"The sum runs over {_axes_text(reduced)} (attribute axis = "
        f"{data.attribute('axis', -1 if opset >= 13 else 1)}, opset {opset}"
        + ("; before opset 13 over all axes from axis on" if opset < 13 else "")
        + "). "
        + (
            "exp is the real function"
            if data.node.op_type == "Softmax"
            else "exp and log are the real functions"
        )
        + "; the result does not change when a constant (such as the maximum) "
        "is subtracted from every summed element first.",
    ]
    return RequirementText(
        tuple(paragraphs),
        precondition=f"every element of {x.ref} finite",
        postcondition=postcondition,
    )


def _last(extent: int | str) -> str:
    return str(extent - 1) if isinstance(extent, int) else f"{extent} - 1"


def _axes_text(axes: list[int]) -> str:
    if len(axes) == 1:
        return f"axis {axes[0]}"
    return "axes " + ", ".join(str(axis) for axis in axes)
