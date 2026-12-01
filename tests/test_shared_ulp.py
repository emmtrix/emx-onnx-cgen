from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

from emx_onnx_cgen.verification import worst_ulp_diff
from shared.scalar_types import ScalarFunctionError
from shared.ulp import machine_eps, supports_ulp, ulp_intdiff_float


def _expected_same_sign_diff(f1: np.ndarray, f2: np.ndarray) -> int:
    uint_dtype = {
        np.dtype("float16"): np.dtype("uint16"),
        np.dtype("float32"): np.dtype("uint32"),
        np.dtype("float64"): np.dtype("uint64"),
    }[f1.dtype]
    i1 = f1.view(uint_dtype).item()
    i2 = f2.view(uint_dtype).item()
    return int(i1 - i2) if i1 > i2 else int(i2 - i1)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ulp_intdiff_same_sign_neighbors(dtype: np.dtype) -> None:
    base = np.array(1.0, dtype=dtype)
    next_val = np.nextafter(base, np.array(2.0, dtype=dtype))
    assert ulp_intdiff_float(base, next_val) == 1
    assert ulp_intdiff_float(base, base) == _expected_same_sign_diff(base, base) == 0


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ulp_intdiff_cross_sign(dtype: np.dtype) -> None:
    pos = np.array(1.0, dtype=dtype)
    neg = np.array(-1.0, dtype=dtype)
    zero = np.array(0.0, dtype=dtype)
    expected = (
        _expected_same_sign_diff(zero, np.abs(pos))
        + _expected_same_sign_diff(zero, np.abs(neg))
        + 1
    )
    assert ulp_intdiff_float(pos, neg) == expected


def test_ulp_intdiff_rejects_non_float() -> None:
    with pytest.raises(ScalarFunctionError):
        ulp_intdiff_float(np.array(1, dtype=np.int32), np.array(2, dtype=np.int32))


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ulp_intdiff_examples(dtype: np.dtype) -> None:
    dtype = np.dtype(dtype)
    finfo = np.finfo(dtype)
    eps = finfo.eps
    min_sub = np.nextafter(dtype.type(0.0), dtype.type(1.0))
    max_val = finfo.max
    if dtype == np.dtype("float16"):
        cases = [
            (dtype.type(np.nan), dtype.type(123.0), 65535),
            (dtype.type(123.0), dtype.type(np.nan), 65535),
            (dtype.type(np.nan), dtype.type(np.nan), 0),
            (dtype.type(-np.nan), dtype.type(np.nan), 0),
            (np.float16(1.0), np.float16(1.0) + eps, 1),
            (np.float16(1.0), np.float16(1.0) - eps, 2),
            (min_sub, np.float16(0.0), 1),
            (-min_sub, min_sub, 3),
            (np.float16(-1.0), np.float16(-1.0) - eps, 1),
            (np.float16(-1.0), np.float16(-1.0) + eps, 2),
            (np.float16(-0.0), np.float16(0.0), 1),
            (np.float16(0.0), np.float16(0.0), 0),
            (np.float16(max_val), np.float16(np.inf), 1),
            (np.float16(-max_val), np.float16(-np.inf), 1),
            (np.float16(1.0), np.float16(0.5), 1024),
            (np.float16(1.0), np.float16(2.0), 1024),
        ]
    elif dtype == np.dtype("float32"):
        cases = [
            (dtype.type(np.nan), dtype.type(123.0), 4294967295),
            (dtype.type(123.0), dtype.type(np.nan), 4294967295),
            (dtype.type(np.nan), dtype.type(np.nan), 0),
            (dtype.type(-np.nan), dtype.type(np.nan), 0),
            (np.float32(1.0), np.float32(1.0) + eps, 1),
            (np.float32(1.0), np.float32(1.0) - eps, 2),
            (min_sub, np.float32(0.0), 1),
            (-min_sub, min_sub, 3),
            (np.float32(-1.0), np.float32(-1.0) - eps, 1),
            (np.float32(-1.0), np.float32(-1.0) + eps, 2),
            (np.float32(-0.0), np.float32(0.0), 1),
            (np.float32(0.0), np.float32(0.0), 0),
            (np.float32(max_val), np.float32(np.inf), 1),
            (np.float32(-max_val), np.float32(-np.inf), 1),
            (np.float32(1.0), np.float32(0.5), 8388608),
            (np.float32(1.0), np.float32(2.0), 8388608),
        ]
    elif dtype == np.dtype("float64"):
        cases = [
            (dtype.type(np.nan), dtype.type(123.0), 18446744073709551615),
            (dtype.type(123.0), dtype.type(np.nan), 18446744073709551615),
            (dtype.type(np.nan), dtype.type(np.nan), 0),
            (dtype.type(-np.nan), dtype.type(np.nan), 0),
            (np.float64(1.0), np.float64(1.0) + eps, 1),
            (np.float64(1.0), np.float64(1.0) - eps, 2),
            (min_sub, np.float64(0.0), 1),
            (-min_sub, min_sub, 3),
            (np.float64(-1.0), np.float64(-1.0) - eps, 1),
            (np.float64(-1.0), np.float64(-1.0) + eps, 2),
            (np.float64(-0.0), np.float64(0.0), 1),
            (np.float64(0.0), np.float64(0.0), 0),
            (np.float64(max_val), np.float64(np.inf), 1),
            (np.float64(-max_val), np.float64(-np.inf), 1),
            (np.float64(1.0), np.float64(0.5), 4503599627370496),
            (np.float64(1.0), np.float64(2.0), 4503599627370496),
        ]
    else:
        raise AssertionError(f"unexpected dtype: {dtype}")

    for value1, value2, expected in cases:
        assert ulp_intdiff_float(value1, value2) == expected


BFLOAT16 = np.dtype(ml_dtypes.bfloat16)


@pytest.mark.parametrize(
    ("value1", "value2", "expected"),
    [
        (1.0, 1.0, 0),
        (1.0, 1.0078125, 1),  # 1 + 2^-7, the next bfloat16
        (1.0, 0.99609375, 1),  # 1 - 2^-8, the previous bfloat16
        (3.0, 3.5, 32),  # spacing 2^-6 in [2, 4)
        (1.0, 2.0, 128),
        (-0.0, 0.0, 1),
        (1.0, -1.0, 2 * 0x3F80 + 1),
        (np.nan, 1.0, 65535),
        (np.nan, np.nan, 0),
    ],
)
def test_ulp_intdiff_bfloat16(value1: float, value2: float, expected: int) -> None:
    f1 = np.array(value1, dtype=BFLOAT16)
    f2 = np.array(value2, dtype=BFLOAT16)
    assert ulp_intdiff_float(f1, f2) == expected


def test_bfloat16_is_ulp_comparable() -> None:
    assert supports_ulp(BFLOAT16)
    assert machine_eps(BFLOAT16) == 2.0**-7
    assert not supports_ulp(np.dtype(ml_dtypes.float8_e4m3fn))


def test_worst_ulp_diff_of_bfloat16_tensors() -> None:
    actual = np.array([1.0, 2.0, 3.0], BFLOAT16)
    expected = np.array([1.0, 2.015625, 3.5], BFLOAT16)
    assert worst_ulp_diff(actual, expected) == (32, ((2,), 3.0, 3.5))
    # Differences up to atol_eps * eps (2^-7) count as equal.
    near_zero = np.array([0.001], BFLOAT16), np.array([0.0], BFLOAT16)
    assert worst_ulp_diff(*near_zero) == (0, None)
