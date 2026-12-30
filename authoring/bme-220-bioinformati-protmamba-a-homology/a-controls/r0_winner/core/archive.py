"""Native search for the fixed-size recurrent activation archive."""

import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def _load_encoder():
    source = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="activation-archive-") as directory:
        library = Path(directory) / "archive.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-pthread", "-shared", "-fPIC",
             str(source), "-o", str(library)],
            check=True,
        )
        encoder = ctypes.CDLL(str(library)).encode_archive
    encoder.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
    ]
    encoder.restype = ctypes.c_int
    return encoder


_encode = _load_encoder()


def encode(signal, ids):
    # Bit 0 requests the readout that predicts the following residue.
    # Bit 1 marks the state passed to the next row.
    flags = np.zeros(len(ids), dtype=np.uint8)
    appended = False
    for index, token in enumerate(ids):
        if token == 0:
            appended = False
            if index:
                flags[index - 1] |= 2
        elif token == 2:
            appended = True
        elif appended and 4 <= token <= 28:
            flags[index - 1] |= 1
    flags[-1] |= 2
    archive = np.zeros(((len(ids) + 31) // 32, 12, 19), dtype=np.uint8)
    if not _encode(np.ascontiguousarray(signal, dtype=np.float64), flags, len(ids), archive):
        raise RuntimeError("No feasible activation path found")
    return archive.tobytes()
