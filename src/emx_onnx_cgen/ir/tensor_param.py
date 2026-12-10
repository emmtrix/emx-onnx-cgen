"""How a kernel declares a tensor parameter and refers to its elements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .tensor_view import TensorView


@dataclass(frozen=True)
class TensorParam:
    """A tensor parameter of a kernel.

    A rank-0 tensor is a C scalar in kernels that opt in (`OpBase.__scalar_rank0__`):
    an input is passed by value (`const float scale`), an output through a pointer
    (`float *restrict output`, written as `*output`). Every other tensor is an array
    (`suffix`), indexed with one subscript per axis.

    An input with a `view` is declared with the shape of the view's source and
    read through the view (`ref_at`).
    """

    name: str
    c_type: str
    # Array declarator, e.g. `[restrict 1][896]`; empty for a scalar
    suffix: str
    is_output: bool
    restrict: bool = False
    view: TensorView | None = None

    @property
    def is_scalar(self) -> bool:
        return not self.suffix

    def ref(self, index: str) -> str:
        """The element at `index` (`[i0][0]`); the value itself for a scalar."""
        if not self.is_scalar:
            return f"{self.name}{index}"
        return f"*{self.name}" if self.is_output else self.name

    def ref_at(self, subscripts: Sequence[str]) -> str:
        """The element at `subscripts` (one per axis of the tensor the op sees)."""
        if self.is_scalar:
            return self.ref("")
        if self.view is not None:
            # Legacy kernels index a rank-0 tensor as `[1]` with subscript 0, on
            # either side of the view.
            if self.view.rank == 0 and tuple(subscripts) == ("0",):
                subscripts = ()
            subscripts = self.view.source_subscripts(subscripts) or ("0",)
        return self.ref("".join(f"[{subscript}]" for subscript in subscripts))

    def decl_spec(self) -> tuple[str, str, str, bool]:
        """`(name, c_type, suffix, is_const)` for `Emitter.build_param_decls`."""
        if self.is_scalar and self.is_output:
            pointer = "*restrict" if self.restrict else "*"
            return (self.name, f"{self.c_type} {pointer}", "", False)
        return (self.name, self.c_type, self.suffix, not self.is_output)
