"""In-process binding for the double precision wall kernels."""
import ctypes as ct
from pathlib import Path
import numpy as np

_lib = ct.CDLL(str(Path(__file__).resolve().with_name('libwall.so')))
_arr = np.ctypeslib.ndpointer(dtype='float64', flags='C_CONTIGUOUS')
_lib.sweep.argtypes = [ct.c_int, ct.c_double, ct.c_double, _arr, ct.c_int, _arr, _arr]
_lib.sweep.restype = ct.c_int


def sweep(case, material, pressure):
    n = int(case['n'])
    m = np.ascontiguousarray(material, dtype=float)
    p = np.ascontiguousarray(pressure, dtype=float)
    if p.ndim != 1 or m.shape != (8,) or n < 2 or n % 2:
        raise ValueError('bad dimensions')
    states = np.empty((p.size, n + 5))
    status = _lib.sweep(n, case['a0'], case['b0'], m, p.size, p, states)
    if status:
        raise ArithmeticError(f'failed at load {status}')
    return states
