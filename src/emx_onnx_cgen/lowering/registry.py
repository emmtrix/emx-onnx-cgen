from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TypeVar

from ..ir.context import GraphContext
from ..ir.model import Graph, Node
from ..ir.op_base import OpBase
from ..errors import UnsupportedOpError

LoweredOp = TypeVar("LoweredOp")
Handler = TypeVar("Handler")

DEFAULT_DOMAIN = ""
MICROSOFT_DOMAIN = "com.microsoft"
ONNX_ML_DOMAIN = "ai.onnx.ml"
TRAINING_DOMAIN = "ai.onnx.preview.training"

# (normalized domain, op_type); "ai.onnx" is the default domain "".
LoweringKey = tuple[str, str]

_LOWERING_REGISTRY: dict[
    LoweringKey, Callable[[Graph | GraphContext, Node], OpBase]
] = {}


def normalize_domain(domain: str | None) -> str:
    return DEFAULT_DOMAIN if domain in (None, "", "ai.onnx") else domain


def lowering_key(op_type: str, domain: str | None = DEFAULT_DOMAIN) -> LoweringKey:
    return (normalize_domain(domain), op_type)


def register_lowering(
    op_type: str,
    *,
    domains: Iterable[str] = (DEFAULT_DOMAIN,),
) -> Callable[[Callable[[Graph, Node], LoweredOp]], Callable[[Graph, Node], LoweredOp]]:
    """Register the lowering of ``op_type`` in ``domains``.

    Ops of other domains with the same name are not covered: a contrib op
    that shares a name with an ONNX op can have different semantics.
    """

    keys = tuple(lowering_key(op_type, domain) for domain in domains)

    def decorator(
        func: Callable[[Graph | GraphContext, Node], LoweredOp],
    ) -> Callable[[Graph | GraphContext, Node], LoweredOp]:
        for key in keys:
            _LOWERING_REGISTRY[key] = func
        return func

    return decorator


def register_lowering_if_missing(
    op_type: str,
    *,
    domains: Iterable[str] = (DEFAULT_DOMAIN,),
) -> Callable[
    [Callable[[Graph | GraphContext, Node], LoweredOp]],
    Callable[[Graph | GraphContext, Node], LoweredOp],
]:
    keys = tuple(lowering_key(op_type, domain) for domain in domains)

    def decorator(
        func: Callable[[Graph | GraphContext, Node], LoweredOp],
    ) -> Callable[[Graph | GraphContext, Node], LoweredOp]:
        for key in keys:
            _LOWERING_REGISTRY.setdefault(key, func)
        return func

    return decorator


def get_lowering(
    op_type: str,
    domain: str | None = DEFAULT_DOMAIN,
) -> Callable[[Graph | GraphContext, Node], OpBase] | None:
    key = lowering_key(op_type, domain)
    lowering = _LOWERING_REGISTRY.get(key)
    if lowering is not None:
        return lowering
    from . import load_lowering_registry

    load_lowering_registry()
    return _LOWERING_REGISTRY.get(key)


def get_lowering_registry() -> (
    Mapping[LoweringKey, Callable[[Graph | GraphContext, Node], OpBase]]
):
    return _LOWERING_REGISTRY


def resolve_dispatch(
    op_type: str,
    registry: Mapping[str, Handler],
    *,
    binary_types: set[str],
    unary_types: set[str],
    binary_fallback: Callable[[], Handler],
    unary_fallback: Callable[[], Handler],
) -> Handler:
    handler = registry.get(op_type)
    if handler is not None:
        return handler
    if op_type in binary_types:
        return binary_fallback()
    if op_type in unary_types:
        return unary_fallback()
    raise UnsupportedOpError(f"Unsupported op {op_type}")
