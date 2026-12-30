"""Thin double precision binding. Record layout is documented in CONTRACT.md."""
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np

def compile_grid():
    root = Path(__file__).resolve().parent
    subprocess.run(['g++', '-std=c++17', '-fPIC', '-shared', '-O3',
                    'discretize_grid.cpp', '-o', 'grid.so'], cwd=root, check=True)
    lib = ct.CDLL(str(root / 'grid.so'))
    for name, count in [('render', 3), ('backward', 4)]:
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_int]*4 + [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")]*count
        fn.restype = None
    return lib

def render(lib, shape, spacing, records):
    out = np.zeros(shape)
    lib.render(len(records), *shape, spacing, records, out)
    return out

def backward(lib, spacing, records, cotangent):
    out = np.zeros((len(records), 13))
    lib.backward(len(records), *cotangent.shape, spacing, records, cotangent, out)
    return out
