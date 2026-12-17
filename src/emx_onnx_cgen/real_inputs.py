"""Real inputs as candidates of the reference vectors (``vectors --real``).

The samples come from a NumPy ``.npz`` archive with one array for the graph
input (or a ``.npy`` file with that array), an ONNX ``TensorProto`` file
(``.pb`` binary, ``.pbtxt`` text), the samples along the first axis; or from
a directory of ONNX test data sets (``test_data_set_*/input_0.pb``), one
sample per set. Formats and use: ``docs/reference-vectors.md``.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from google.protobuf import text_format
from google.protobuf.message import DecodeError
from onnx import numpy_helper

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
    if path.is_dir():
        samples, sha256 = _test_data_sets(path, input_name, shape)
    else:
        arrays, sha256 = _read_file(path, input_name)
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
        sha256=sha256,
        samples=int(samples.shape[0]),
        outside=int(samples.shape[0] - np.count_nonzero(inside)),
        used=tuple(
            RealSample(position + 1, samples[position].reshape(shape))
            for position in positions
        ),
    )


_TENSOR_SUFFIXES = (".pb", ".pbtxt")


def _read_file(path: Path, input_name: str) -> tuple[dict[str, np.ndarray], str]:
    if path.suffix in _TENSOR_SUFFIXES:
        name, array, data = _read_tensor(path)
        return {name or input_name: array}, hashlib.sha256(data).hexdigest()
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
            f"numpy.savez(path, {input_name}=samples), or as an ONNX tensor "
            "(.pb, .pbtxt)"
        ) from exc
    return arrays, hashlib.sha256(data).hexdigest()


def _read_tensor(path: Path) -> tuple[str, np.ndarray, bytes]:
    """The name, the values and the bytes of the ``TensorProto`` in ``path``:
    binary for ``.pb``, the protobuf text format for ``.pbtxt``."""
    tensor = onnx.TensorProto()
    try:
        data = path.read_bytes()
        if path.suffix == ".pbtxt":
            text_format.Parse(data.decode("utf-8"), tensor)
        else:
            tensor.ParseFromString(data)
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            # The SHA-256 of the report covers only the file itself.
            raise ValueError(
                "the values are in an external file; keep them in the tensor"
            )
        array = numpy_helper.to_array(tensor)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        DecodeError,
        text_format.ParseError,
    ) as exc:
        raise ReferenceVectorError(
            f"Cannot read the real inputs {path} as an ONNX tensor: {exc}. Hint: "
            "write them with onnx.numpy_helper.from_array(samples, name)"
        ) from exc
    return tensor.name, array, data


def _test_data_sets(
    path: Path, input_name: str, shape: tuple[int, ...]
) -> tuple[np.ndarray, str]:
    """The samples of a directory of ONNX test data sets, one per set (the
    directory itself if it holds the input files), and the SHA-256 over the
    relative paths and contents of the files read."""
    sets = sorted(path.glob("test_data_set_*"), key=_set_order)
    sets = [s for s in sets if s.is_dir()] or [path]
    digest = hashlib.sha256()
    samples = []
    for data_set in sets:
        files = sorted(
            f for f in data_set.glob("input_*") if f.suffix in _TENSOR_SUFFIXES
        )
        if not files:
            raise ReferenceVectorError(
                f"The real inputs {path} have no input_*.pb or input_*.pbtxt in "
                f"{data_set}. Hint: give a directory of test_data_set_* "
                "directories, as onnx backend tests have"
            )
        arrays = {}
        for file in files:
            name, array, data = _read_tensor(file)
            arrays[name or file.stem] = array
            digest.update(file.relative_to(path).as_posix().encode() + b"\0")
            digest.update(data)
        sample = _array(arrays, input_name, data_set)
        accepted = _sample_shapes(shape)
        if tuple(sample.shape) not in accepted:
            raise ReferenceVectorError(
                f"The real input {data_set} for {input_name!r} has the shape "
                f"{tuple(sample.shape)}, not "
                f"{' or '.join(str(s) for s in accepted)}: a test data set "
                "holds one sample"
            )
        samples.append(sample.reshape(shape))
    return np.stack(samples), digest.hexdigest()


def _sample_shapes(shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    # The shape of one sample; a leading batch dimension of 1 may be left out.
    accepted = [tuple(shape)]
    if shape and shape[0] == 1:
        accepted.append(tuple(shape[1:]))
    return accepted


def _set_order(data_set: Path) -> tuple[int, str]:
    number = data_set.name.removeprefix("test_data_set_")
    return (int(number) if number.isdigit() else 1 << 62, data_set.name)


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
    # The samples along the first axis.
    accepted = _sample_shapes(shape)
    if array.ndim < 1 or tuple(array.shape[1:]) not in accepted:
        expected = " or ".join(str(("samples", *s)).replace("'", "") for s in accepted)
        raise ReferenceVectorError(
            f"The real inputs {path} for {input_name!r} have the shape "
            f"{tuple(array.shape)}, not {expected}"
        )
    return array.astype(np.float32).reshape((array.shape[0], *shape))
