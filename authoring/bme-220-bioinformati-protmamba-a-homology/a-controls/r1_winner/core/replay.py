"""Native CPU optimizer for the progressive archive."""
import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def _load():
    source = Path(__file__).with_name("replay.cpp")
    with tempfile.TemporaryDirectory(prefix="progressive-replay-") as directory:
        library = Path(directory) / "replay.so"
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
             str(source), "-o", str(library)],
            check=True,
        )
        return ctypes.CDLL(str(library))


_native = _load()
_native.archive.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS"),
    ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
]
_native.archive.restype = None


def archive(signal, ids):
    output = np.zeros(((len(ids) + 31) // 32, 12, 19), dtype=np.uint8)
    _native.archive(
        np.ascontiguousarray(signal, dtype=np.float64),
        np.ascontiguousarray(ids, dtype=np.int64),
        len(ids),
        output,
    )
    return output.tobytes()
