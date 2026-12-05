from __future__ import annotations

import pytest
import sympy

from emx_onnx_cgen.dim_params import (
    dim_param_symbols,
    expression_symbols,
    parse_dim_param,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("n", "n"),
        ("past_sequence_length + 1", "past_sequence_length + 1"),
        ("2*(a + b) - 3", "2*a + 2*b - 3"),
    ],
)
def test_parse_dim_param(text: str, expected: str) -> None:
    assert str(sympy.expand(parse_dim_param(text))) == expected


@pytest.mark.parametrize("text", ["n/2", "1e3", "n+", "(n", "unk__3 ?"])
def test_parse_dim_param_rejects_other_syntax(text: str) -> None:
    assert parse_dim_param(text) is None


def test_expression_symbols_are_sorted_symbols() -> None:
    expression = parse_dim_param("seq * 2 + batch")
    assert expression is not None
    symbols = expression_symbols(expression)
    assert [symbol.name for symbol in symbols] == ["batch", "seq"]
    assert all(isinstance(symbol, sympy.Symbol) for symbol in symbols)
    assert expression_symbols(sympy.Integer(4)) == []


def test_dim_param_symbols_rejects_unparsable_text() -> None:
    assert [symbol.name for symbol in dim_param_symbols("past + 1")] == ["past"]
    with pytest.raises(ValueError, match="Invalid dim expression"):
        dim_param_symbols("n/2")
