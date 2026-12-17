"""Real inputs as candidates of the reference vectors (``vectors --real``).

The file is a NumPy ``.npz`` archive with one array for the graph input (or
a ``.npy`` file with that array): the samples along the first axis. Format and use:
``docs/reference-vectors.md``.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import ReferenceVectorError
from .unit_spec.metadata import Interval


@dataclass(frozen=True)
class RealSample:
    # Position in the file, from 1.
    number: int
    values: np.ndarray


@dataclass(frozen=True)
class RealInputs:
    file: str
    sha256: str
    # Samples in the file, those outside the range (or not finite), and the
    # ones used: all inside the range, a seeded sample above the limit.
    samples: int
    outside: int
    used: tuple[RealSample, ...]

    def report(self) -> dict[str, object]:
        return {
            "file": self.file,
            "samples": self.samples,
            "outside": self.outside,
            "used": len(self.used),
        }


def load_real_inputs(
    path: Path,
    input_name: str,
    shape: tuple[int, ...],
    value_range: Interval,
    limit: int,
    seed: int,
) -> RealInputs:
    """The samples of ``path`` for the graph input ``input_name`` (static
    ``shape``) that lie inside ``value_range``; at most ``limit`` of them, a
    sample seeded with ``seed``, in the order of the file."""
    try:
        data = path.read_bytes()
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.ndarray):
            arrays = {input_name: loaded}
        else:
            with loaded as archive:
                arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ReferenceVectorError(
            f"Cannot read the real inputs {path}: {exc}. Hint: write them with "
            f"numpy.savez(path, {input_name}=samples)"
        ) from exc
    samples = _array(arrays, input_name, path)
    samples = _samples(samples, shape, input_name, path)
    # In float64: the bounds are decimal numbers, a float32 just above one
    # is outside.
    wide = samples.astype(np.float64)
    with np.errstate(invalid="ignore"):
        inside = np.all(
            np.isfinite(wide) & (wide >= value_range.low) & (wide <= value_range.high),
            axis=tuple(range(1, samples.ndim)),
        )
    positions = [int(i) for i in np.flatnonzero(inside)]
    if len(positions) > limit:
        rng = np.random.default_rng([seed, 3])
        positions = sorted(
            int(positions[i])
            for i in rng.choice(len(positions), size=limit, replace=False)
        )
    return RealInputs(
        file=path.name,
        sha256=hashlib.sha256(data).hexdigest(),
        samples=int(samples.shape[0]),
        outside=int(samples.shape[0] - np.count_nonzero(inside)),
        used=tuple(
            RealSample(position + 1, samples[position].reshape(shape))
            for position in positions
        ),
    )


def _array(arrays: dict[str, np.ndarray], input_name: str, path: Path) -> np.ndarray:
    if input_name in arrays:
        return arrays[input_name]
    if len(arrays) == 1:
        return next(iter(arrays.values()))
    raise ReferenceVectorError(
        f"The real inputs {path} have no array {input_name!r} (arrays: "
        f"{', '.join(sorted(arrays)) or 'none'}). Hint: name the array after "
        "the graph input"
    )


def _samples(
    array: np.ndarray, shape: tuple[int, ...], input_name: str, path: Path
) -> np.ndarray:
    if not (
        np.issubdtype(array.dtype, np.floating)
        or np.issubdtype(array.dtype, np.integer)
    ):
        raise ReferenceVectorError(
            f"The real inputs {path} hold {array.dtype} values for "
            f"{input_name!r}, not numbers"
        )
    # The samples along the first axis; a leading batch dimension of 1 may
    # be left out.
    accepted = [tuple(shape)]
    if shape and shape[0] == 1:
        accepted.append(tuple(shape[1:]))
    if array.ndim < 1 or tuple(array.shape[1:]) not in accepted:
        expected = " or ".join(str(("samples", *s)).replace("'", "") for s in accepted)
        raise ReferenceVectorError(
            f"The real inputs {path} for {input_name!r} have the shape "
            f"{tuple(array.shape)}, not {expected}"
        )
    return array.astype(np.float32).reshape((array.shape[0], *shape))
