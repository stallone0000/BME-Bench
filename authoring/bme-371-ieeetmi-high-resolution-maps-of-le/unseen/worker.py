"""Stream one mesh at a time. Keep truth and grading in the parent."""

import contextlib
import io
import sys

import numpy as np

sys.path.insert(0, "/workspace")
with contextlib.redirect_stdout(sys.stderr):
    import mechanics

src, dst = sys.stdin.buffer, sys.stdout.buffer
while header := src.read(4):
    with np.load(
        io.BytesIO(src.read(int.from_bytes(header, "little"))), allow_pickle=False
    ) as f:
        case = dict(f)
    n, m = len(case["points"]), len(case["faces"])
    with contextlib.redirect_stdout(sys.stderr):
        out = mechanics.compute_strains(case)
    for key, shape in dict(
        x=(20, n, 3), strain=(20, m, 3, 3), distance=(20, m)
    ).items():
        a = np.asarray(out[key])
        if a.shape != shape or a.dtype.kind != "f":
            raise ValueError(key)
        dst.write(a.astype("<f8", copy=False).tobytes())
    dst.flush()
