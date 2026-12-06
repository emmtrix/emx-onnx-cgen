"""ONNX Runtime helpers shared by the tests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import numpy as np
import onnxruntime as ort


def run_ort(
    session: ort.InferenceSession, inputs: Mapping[str, object]
) -> list[np.ndarray]:
    """Run ``session`` on ``inputs`` and return its outputs, all of them tensors.

    ORT can also return sparse tensors, sequences and maps; the models of the
    callers only have tensor outputs.
    """
    outputs = session.run(None, dict(inputs))
    for output in outputs:
        assert isinstance(output, np.ndarray), type(output)
    return cast(list[np.ndarray], outputs)
