import ctypes as ct
import numpy as np
from pathlib import Path

_run = ct.CDLL(str(Path(__file__).with_name('fluxlib.so'))).evolve
_run.restype = None
_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]


def evolve(p, state, t, u):
    p = np.ascontiguousarray(p, dtype=float)
    u = np.ascontiguousarray(u, dtype=float)
    out = np.empty(u.shape[:-1]+(13,))
    assert p.size == 7 and u.shape[-1] == 2
    if state is not None:
        state = np.ascontiguousarray(state, dtype=float)
        assert state.size == 13
    _run(p.ctypes.data, None if state is None else state.ctypes.data,
         t, u.shape[-2], u.size//(2*u.shape[-2]), u.ctypes.data, out.ctypes.data)
    return out
