"""Real inputs as candidates of the reference vectors (``vectors --real``).

The samples come from a NumPy ``.npz`` archive with one array per graph
input, named after it (for one input also a ``.npy`` file or an ONNX
``TensorProto`` file, ``.pb`` binary or ``.pbtxt`` text), the samples along
the first axis; or from a directory of ONNX test data sets
(``test_data_set_*/input_<k>.pb``), one sample per set. Formats and use:
``docs/reference-vectors.md``.
"""

from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Sequence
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
class GraphInput:
    name: str
    # Static.
    shape: tuple[int, ...]
    value_range: Interval
    # float32 or an integer type.
    dtype: np.dtype = np.dtype(np.float32)


@dataclass(frozen=True)
class RealSample:
    # Position in the file, from 1.
    number: int
    # By graph input name.
    values: dict[str, np.ndarray]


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
    path: Path, inputs: Sequence[GraphInput], limit: int, seed: int
) -> RealInputs:
    """The samples of ``path`` for the graph ``inputs`` whose elements all
    lie inside the range of their input; at most ``limit`` of them, a sample
    seeded with ``seed``, in the order of the file."""
    if path.is_dir():
        samples, sha256 = _test_data_sets(path, inputs)
    else:
        arrays, sha256 = _read_file(path, inputs)
        samples = {
            graph_input.name: _samples(
                _array(arrays, graph_input.name, path, len(inputs) == 1),
                graph_input,
                path,
            )
            for graph_input in inputs
        }
    counts = {name: array.shape[0] for name, array in samples.items()}
    if len(set(counts.values())) > 1:
        listed = ", ".join(f"{name}: {count}" for name, count in counts.items())
        raise ReferenceVectorError(
            f"The real inputs {path} hold different numbers of samples per graph "
            f"input ({listed})"
        )
    count = next(iter(counts.values()))
    inside = np.ones(count, dtype=bool)
    for graph_input in inputs:
        # In float64: the bounds are decimal numbers, a float32 just above
        # one is outside.
        wide = samples[graph_input.name].astype(np.float64)
        low, high = graph_input.value_range.low, graph_input.value_range.high
        with np.errstate(invalid="ignore"):
            inside &= np.all(
                np.isfinite(wide) & (wide >= low) & (wide <= high),
                axis=tuple(range(1, wide.ndim)),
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
        samples=count,
        outside=int(count - np.count_nonzero(inside)),
        used=tuple(
            RealSample(
                position + 1,
                {
                    graph_input.name: samples[graph_input.name][position].astype(
                        graph_input.dtype
                    )
                    for graph_input in inputs
                },
            )
            for position in positions
        ),
    )


_TENSOR_SUFFIXES = (".pb", ".pbtxt")


def _read_file(
    path: Path, inputs: Sequence[GraphInput]
) -> tuple[dict[str, np.ndarray], str]:
    first = inputs[0].name
    if path.suffix in _TENSOR_SUFFIXES:
        name, array, data = _read_tensor(path)
        return {name or first: array}, hashlib.sha256(data).hexdigest()
    try:
        data = path.read_bytes()
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.ndarray):
            arrays = {first: loaded}
        else:
            with loaded as archive:
                arrays = {name: archive[name] for name in archive.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ReferenceVectorError(
            f"Cannot read the real inputs {path}: {exc}. Hint: write them with "
            f"numpy.savez(path, {first}=samples), or as an ONNX tensor "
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
    path: Path, inputs: Sequence[GraphInput]
) -> tuple[dict[str, np.ndarray], str]:
    """The samples of a directory of ONNX test data sets, one per set (the
    directory itself if it holds the input files), and the SHA-256 over the
    relative paths and contents of the files read. In a set, the tensor of
    a graph input is the one named after it, else the only one (for one
    input), else ``input_<k>`` for the ``k``-th graph input."""
    sets = sorted(path.glob("test_data_set_*"), key=_set_order)
    sets = [s for s in sets if s.is_dir()] or [path]
    digest = hashlib.sha256()
    samples: dict[str, list[np.ndarray]] = {item.name: [] for item in inputs}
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
        by_name: dict[str, np.ndarray] = {}
        by_stem: dict[str, np.ndarray] = {}
        for file in files:
            name, array, data = _read_tensor(file)
            by_name[name or file.stem] = array
            by_stem[file.stem] = array
            digest.update(file.relative_to(path).as_posix().encode() + b"\0")
            digest.update(data)
        for position, graph_input in enumerate(inputs):
            if graph_input.name in by_name:
                sample = by_name[graph_input.name]
            elif len(inputs) == 1 and len(files) == 1:
                sample = next(iter(by_stem.values()))
            elif f"input_{position}" in by_stem:
                sample = by_stem[f"input_{position}"]
            else:
                raise ReferenceVectorError(
                    f"The real inputs {path} have no tensor {graph_input.name!r} "
                    f"and no input_{position} in {data_set}"
                )
            accepted = _sample_shapes(graph_input.shape)
            if tuple(sample.shape) not in accepted:
                raise ReferenceVectorError(
                    f"The real input {data_set} for {graph_input.name!r} has the "
                    f"shape {tuple(sample.shape)}, not "
                    f"{' or '.join(str(s) for s in accepted)}: a test data set "
                    "holds one sample"
                )
            samples[graph_input.name].append(sample.reshape(graph_input.shape))
    return {
        graph_input.name: _samples(
            np.stack(samples[graph_input.name]), graph_input, path
        )
        for graph_input in inputs
    }, digest.hexdigest()


def _sample_shapes(shape: tuple[int, ...]) -> list[tuple[int, ...]]:
    # The shape of one sample; a leading batch dimension of 1 may be left out.
    accepted = [tuple(shape)]
    if shape and shape[0] == 1:
        accepted.append(tuple(shape[1:]))
    return accepted


def _set_order(data_set: Path) -> tuple[int, str]:
    number = data_set.name.removeprefix("test_data_set_")
    return (int(number) if number.isdigit() else 1 << 62, data_set.name)


def _array(
    arrays: dict[str, np.ndarray], input_name: str, path: Path, single: bool
) -> np.ndarray:
    if input_name in arrays:
        return arrays[input_name]
    if single and len(arrays) == 1:
        return next(iter(arrays.values()))
    raise ReferenceVectorError(
        f"The real inputs {path} have no array {input_name!r} (arrays: "
        f"{', '.join(sorted(arrays)) or 'none'}). Hint: name the array after "
        "the graph input; for several graph inputs, an .npz file with one array "
        "per input or a directory of test data sets"
    )


def _samples(array: np.ndarray, graph_input: GraphInput, path: Path) -> np.ndarray:
    input_name, shape = graph_input.name, graph_input.shape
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
    if np.issubdtype(graph_input.dtype, np.integer):
        # Kept as read: the range check drops what the type cannot hold.
        if np.issubdtype(array.dtype, np.floating):
            with np.errstate(invalid="ignore"):
                fraction = np.isfinite(array) & (array != np.floor(array))
            if fraction.any():
                raise ReferenceVectorError(
                    f"The real inputs {path} hold values with a fraction for "
                    f"{input_name!r}, which is {graph_input.dtype.name}"
                )
        return array.reshape((array.shape[0], *shape))
    return array.astype(np.float32).reshape((array.shape[0], *shape))
