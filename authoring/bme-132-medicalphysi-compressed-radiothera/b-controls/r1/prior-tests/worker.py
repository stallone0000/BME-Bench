import os
import pickle
import sys

import numpy as np

path, stage, fd = sys.argv[1:]
sys.path.insert(0, path)
from engine.factors import calibrate
from engine.optimization import Optimization

with os.fdopen(int(fd), "wb", buffering=0) as out:
    while True:
        try:
            c, S, H, W, res = pickle.load(sys.stdin.buffer)
        except EOFError:
            break
        shapes = [S.data.shape, H.shape, W.shape] if stage == "fit" else [(S.shape[1],)]
        val = (
            calibrate(c, S, H, W, res)
            if stage == "fit"
            else [Optimization(c).plan(S, H, W)]
        )
        if len(val) != len(shapes):
            raise ValueError("arity")
        arrays = []
        for a, shape in zip(val, shapes):
            a = np.asarray(a)
            if a.shape != shape or a.dtype.kind not in "iuf":
                raise ValueError("array")
            a = a.astype("<f8")
            if not np.isfinite(a).all():
                raise ValueError("finite")
            arrays.append(a.tobytes())
        data = memoryview(b"".join(arrays))
        while data:
            data = data[out.write(data) :]
