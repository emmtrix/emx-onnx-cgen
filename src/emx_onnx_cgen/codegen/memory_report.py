"""Memory the generated code holds: weights, state and temporaries.

The C emitter fills a :class:`MemoryReport` while it decides the storage of
every buffer and writes it into the header comment of the C file; the CLI
prints the same lines. The lines derive from the generated code, so the
generated-code checksum leaves them out (:func:`without_memory_section`).
"""

from __future__ import annotations

from dataclasses import dataclass

MEMORY_TITLE = "Memory:"
_COMMENT_TITLE = f" * {MEMORY_TITLE}"
_COMMENT_ITEM = " *   "


# The static data a Windows executable can hold.
STATIC_DATA_LIMIT = 2 * 1024**3


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} bytes"
    if size < 1024**2:
        return f"{size / 1024:.1f} KiB"
    if size < 1024**3:
        return f"{size / 1024**2:.1f} MiB"
    return f"{size / 1024**3:.2f} GiB"


@dataclass(frozen=True)
class TemporaryMemory:
    """Temporaries of the model function by storage.

    ``heap_peak`` is the most heap memory held at once during a call and
    ``stack`` the stack temporaries (variable-length arrays below the
    threshold); either is ``None`` if a runtime-sized temporary has no upper
    bound. ``heap_pool`` is the
    ``malloc-pool`` pool that lives from ``<model>_load()`` to
    ``<model>_unload()``. ``runtime_sized`` tells that some sizes are taken
    at the upper bounds of ``--input-dim NAME<=N``.
    """

    stack: int | None = 0
    static: int = 0
    heap_peak: int | None = 0
    heap_pool: int = 0
    runtime_sized: bool = False


@dataclass(frozen=True)
class MemoryReport:
    """Bytes held by weights, state arrays and temporaries.

    Weights in ``<model>.bin`` are loaded into arrays of the C file, so they
    take memory like the weights written into the source. Buffers that the
    caller passes (inputs, outputs) and locals inside the kernels are not
    included.
    """

    weights_file: int
    weights_source: int
    state: int
    state_arrays: int
    state_on_heap: bool
    temporaries: TemporaryMemory
    weight_file_name: str
    weights_on_heap: bool = False

    @property
    def static_data(self) -> int:
        """Bytes of static data: the weights (also those loaded from the
        weight file into global arrays, unless they are on the heap), static
        temporaries and static state."""
        return (
            (0 if self.weights_on_heap else self.weights_file)
            + self.weights_source
            + self.temporaries.static
            + (0 if self.state_on_heap else self.state)
        )

    @property
    def total(self) -> int | None:
        temps = self.temporaries
        if temps.heap_peak is None or temps.stack is None:
            return None
        return (
            self.weights_file
            + self.weights_source
            + self.state
            + temps.stack
            + temps.static
            + temps.heap_peak
            + temps.heap_pool
        )

    def lines(self) -> list[str]:
        """The report, one line per kind of memory."""

        weights = format_bytes(self.weights_file + self.weights_source)
        parts = []
        if self.weights_file:
            heap = ", heap" if self.weights_on_heap else ""
            parts.append(
                f"{format_bytes(self.weights_file)} from {self.weight_file_name}{heap}"
            )
        if self.weights_source:
            parts.append(f"{format_bytes(self.weights_source)} in the C source")
        weight_line = f"weights: {weights}"
        if len(parts) > 1 or self.weights_file:
            weight_line += f" ({', '.join(parts)})"
        if self.state_arrays:
            storage = "heap" if self.state_on_heap else "static"
            state_line = (
                f"state: {format_bytes(self.state)} in {self.state_arrays} "
                f"{'array' if self.state_arrays == 1 else 'arrays'} ({storage})"
            )
        else:
            state_line = "state: none"
        temps = self.temporaries
        heap = (
            "unbounded (a runtime-sized temporary has no --input-dim NAME<=N)"
            if temps.heap_peak is None
            else format_bytes(temps.heap_peak)
        )
        temp_line = f"temporaries: heap peak {heap}"
        if temps.heap_pool:
            temp_line += f" + pool {format_bytes(temps.heap_pool)} (heap, from _load)"
        stack = "unbounded" if temps.stack is None else format_bytes(temps.stack)
        temp_line += f", static {format_bytes(temps.static)}, stack {stack}"
        total = self.total
        if total is None:
            total_line = "total: unbounded"
        else:
            total_line = f"total: {format_bytes(total)}"
            if temps.runtime_sized:
                total_line += " (runtime dims at their upper bounds)"
        lines = [weight_line, state_line, temp_line, total_line]
        static_data = self.static_data
        if static_data > STATIC_DATA_LIMIT:
            lines.append(
                f"note: {format_bytes(static_data)} of static data is more than "
                "a Windows executable can hold (2 GiB); --large-temp-storage "
                "malloc-scoped, --state-storage malloc and --weight-storage malloc "
                "move temporaries, state and weight-file weights to the heap"
            )
        return lines


def memory_section_lines(generated: str) -> list[str]:
    """The report lines in a generated C file's header comment."""

    found: list[str] = []
    in_section = False
    for line in generated.splitlines():
        if line == _COMMENT_TITLE:
            in_section = True
            continue
        if in_section:
            if not line.startswith(_COMMENT_ITEM):
                break
            found.append(line[len(_COMMENT_ITEM) :])
    return found


def without_memory_section(generated: str) -> str:
    """``generated`` without the memory section of its header comment."""

    kept: list[str] = []
    in_section = False
    for line in generated.split("\n"):
        if line == _COMMENT_TITLE:
            in_section = True
            continue
        if in_section and line.startswith(_COMMENT_ITEM):
            continue
        in_section = False
        kept.append(line)
    return "\n".join(kept)
