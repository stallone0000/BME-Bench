"""Only the worker imports submitted extensions."""

import io
import sys
import resource

import numpy as np
import scipy.sparse as sp

resource.setrlimit(resource.RLIMIT_FSIZE, (16000000, 16000000))
result = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.insert(0, "/workspace")
from engine.factors import calibrate
from engine.optimization import Optimization


def emit(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf":
        raise ValueError(f"expected real numeric array of shape {shape}")
    result.write(np.ascontiguousarray(a, dtype="<f8").tobytes())


with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as batch:
    for k in range(int(sys.argv[2])):
        fields = {key.partition("/")[2]: batch[key] for key in batch if key.startswith(f"{k}/")}
        h, w = fields.pop("H"), fields.pop("W")
        s = sp.csr_matrix(
            tuple(fields.pop(key) for key in ("data", "indices", "indptr")),
            shape=(h.shape[0], w.shape[1]),
        )
        e = fields.pop("residual", None)
        case = {key: (v.item() if v.ndim == 0 else v) for key, v in fields.items()}
        case["shape"] = tuple(map(int, case["shape"]))
        if sys.argv[1] == "calibrate":
            dims = (s.data.shape, h.shape, w.shape)
            data, left, right = calibrate(case, s, h, w, e)
            for val, shape in zip((data, left, right), dims):
                emit(val, shape)
        else:
            dim = (s.shape[1],)
            emit(Optimization(case).plan(s, h, w), dim)
result.flush()
