"""Static placement of fixed-size temporaries in one heap pool.

``--large-temp-storage malloc-pool`` allocates a single pool once, in
``<model>_load()``, and points every large fixed-size temporary at a fixed
offset in it. Temporaries whose live ranges do not overlap share memory, so
the pool is the peak of the temporaries alive at the same time rather than
their sum.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

# Every offset is a multiple of this. malloc returns memory aligned for any
# scalar type, and no tensor element type needs more than 16 bytes.
POOL_ALIGNMENT = 16


@dataclass(frozen=True)
class LiveRange:
    """Indices of the first and the last op call that use a buffer."""

    first: int
    last: int

    def overlaps(self, other: LiveRange) -> bool:
        return self.first <= other.last and other.first <= self.last


@dataclass(frozen=True)
class PoolRequest:
    name: str
    size: int
    live: LiveRange


@dataclass(frozen=True)
class PoolPlan:
    size: int
    offsets: Mapping[str, int]
    # Bytes the temporaries would need without sharing memory.
    unshared_size: int = 0


def live_ranges(
    call_args: Iterable[Sequence[str]], names: Collection[str]
) -> dict[str, LiveRange]:
    """Live range of each buffer in ``names`` that some call uses.

    The ranges are inclusive: a call that reads one buffer and writes another
    keeps both alive, so they never share memory.
    """
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for index, args in enumerate(call_args):
        for arg in args:
            if arg in names:
                first.setdefault(arg, index)
                last[arg] = index
    return {name: LiveRange(first[name], last[name]) for name in first}


def _align(offset: int) -> int:
    return -(-offset // POOL_ALIGNMENT) * POOL_ALIGNMENT


def plan_temp_pool(requests: Sequence[PoolRequest]) -> PoolPlan:
    """Place each request at the lowest offset free during its live range.

    Larger buffers are placed first (greedy by size), ties in request order,
    so the plan is deterministic.
    """
    placed: list[tuple[int, int, LiveRange]] = []
    offsets: dict[str, int] = {}
    order = sorted(range(len(requests)), key=lambda i: (-requests[i].size, i))
    for index in order:
        request = requests[index]
        busy = sorted(
            (start, end) for start, end, live in placed if live.overlaps(request.live)
        )
        offset = 0
        for start, end in busy:
            if offset + request.size <= start:
                break
            offset = max(offset, _align(end))
        placed.append((offset, offset + request.size, request.live))
        offsets[request.name] = offset
    size = max((end for _, end, _ in placed), default=0)
    return PoolPlan(
        size=size,
        offsets={r.name: offsets[r.name] for r in requests},
        unshared_size=sum(r.size for r in requests),
    )
