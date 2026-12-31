"""Prediction process. Only measurements cross the pipe."""
import io
import sys
from pathlib import Path
import numpy as np

src, out = sys.stdin.buffer, sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.insert(0, str(Path.cwd()))
from Dicoms_to_vtk import process
from threadpoolctl import threadpool_limits
# Avoid spinning a second BLAS thread on small systems.
threadpool_limits(limits=1, user_api="blas")

while size := src.read(8):
    buf = io.BytesIO(src.read(int.from_bytes(size,'little')))
    args = [np.load(buf, allow_pickle=False) for _ in range(7)]
    v = process(*args)
    if (type(v) is not np.ndarray or v.dtype not in (np.float32, np.float64)
            or v.shape != args[0].shape[1:]):
        raise ValueError("expected a floating velocity grid")
    out.write(v.astype('<f8', copy=False).tobytes())
    out.flush()
