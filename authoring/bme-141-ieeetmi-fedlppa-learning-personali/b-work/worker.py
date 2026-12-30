"""Candidate host process. Runs unprivileged on a read-only copy of the workspace.

Protocol: length-prefixed .npz frames on private pipes. Candidate prints go to stderr.
"""
import os
import sys
import io
import struct
import time
import traceback

_out = os.fdopen(os.dup(1), 'wb', buffering=0)
_in = os.fdopen(os.dup(0), 'rb', buffering=0)
os.dup2(2, 1)
_nul = os.open(os.devnull, os.O_RDONLY)
os.dup2(_nul, 0)
sys.stdout = sys.stderr

ws = sys.argv[1]
os.chdir(ws)
sys.path.insert(0, ws)

import numpy as np  # noqa: E402


def _read(n):
    buf = b''
    while len(buf) < n:
        chunk = _in.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def _send(**arrays):
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    data = bio.getvalue()
    _out.write(struct.pack('<Q', len(data)) + data)
    _out.flush()


def _valid(v, shape):
    return (type(v) is np.ndarray and v.dtype == np.float64 and v.shape == shape
            and bool(np.all(np.isfinite(v))))


def _same(case, pristine):
    if set(case.keys()) != set(pristine.keys()):
        return False
    for k, v in pristine.items():
        c = case[k]
        if type(c) is not np.ndarray or c.dtype != v.dtype or c.shape != v.shape:
            return False
        if not np.array_equal(c, v):
            return False
    return True


try:
    import torch  # noqa: E402
    torch.set_num_threads(1)
    import decoder  # noqa: E402
    ready = 1
except BaseException:
    traceback.print_exc()
    ready = 0

_send(ready=np.array([ready]))
if not ready:
    sys.exit(0)

while True:
    try:
        hdr = _read(8)
    except EOFError:
        break
    (n,) = struct.unpack('<Q', hdr)
    payload = _read(n)
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        case = {k: z[k] for k in z.files}
    pristine = {k: v.copy() for k, v in case.items()}
    N, A = case['base'].shape[:2]
    flags = np.zeros(6, dtype=np.int64)  # cal_ok, ref_ok, case_intact_cal, case_intact_ref, gates_intact, exception
    W = np.zeros((2, 2, 13))
    D = np.zeros((N, A, 2))
    t0 = time.process_time()
    try:
        w = decoder.calibrate(case)
        flags[0] = int(_valid(w, (2, 2, 13)))
        flags[2] = int(_same(case, pristine))
        case = {k: v.copy() for k, v in pristine.items()}
        if flags[0]:
            W = w.copy()
            d = decoder.refine(case, w)
            flags[1] = int(_valid(d, (N, A, 2)))
            flags[3] = int(_same(case, pristine))
            flags[4] = int(type(w) is np.ndarray and w.shape == W.shape and np.array_equal(w, W))
            if flags[1]:
                D = d.copy()
    except BaseException:
        traceback.print_exc()
        flags[5] = 1
    cpu = time.process_time() - t0
    _send(W=W, D=D, flags=flags, cpu=np.array([cpu]))
