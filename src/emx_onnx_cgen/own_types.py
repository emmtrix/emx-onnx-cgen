"""Element types that the generated C file declares itself (float8, float4).

C has no such types; the code stores their bits in ``uint8_t``. The C file
and its API header (``--header-out``) both declare the types they use. A
guard macro keeps the second typedef out, since C99 does not allow a
typedef to be repeated.
"""

from __future__ import annotations

import re

from shared.scalar_types import ScalarType

OWN_TYPES: dict[ScalarType, str] = {
    ScalarType.F4E2M1: "emx_float4e2m1_t",
    ScalarType.F8E4M3FN: "emx_float8e4m3fn_t",
    ScalarType.F8E4M3FNUZ: "emx_float8e4m3fnuz_t",
    ScalarType.F8E5M2: "emx_float8e5m2_t",
    ScalarType.F8E5M2FNUZ: "emx_float8e5m2fnuz_t",
    ScalarType.F8E8M0FNU: "emx_float8e8m0fnu_t",
}
OWN_TYPE_RE = re.compile(r"\bemx_float\w*_t\b")


def own_type_definition(c_type: str) -> str:
    """The guarded typedef of one of ``OWN_TYPES``."""
    guard = f"{c_type.upper()}_DEFINED"
    return "\n".join(
        (
            f"#ifndef {guard}",
            f"#define {guard}",
            f"typedef uint8_t {c_type};",
            "#endif",
        )
    )


def own_type_definitions(dtypes: set[ScalarType]) -> str | None:
    """The typedefs of the own types among ``dtypes``, in a stable order."""
    c_types = [
        OWN_TYPES[dtype]
        for dtype in sorted(OWN_TYPES, key=lambda item: item.value)
        if dtype in dtypes
    ]
    if not c_types:
        return None
    return "\n\n".join(own_type_definition(c_type) for c_type in c_types)
