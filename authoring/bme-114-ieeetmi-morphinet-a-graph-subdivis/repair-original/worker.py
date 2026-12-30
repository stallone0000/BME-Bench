import os, sys
sys.path.insert(0,os.getcwd())
output=sys.stdout.buffer
sys.stdout=sys.stderr
import numpy as np
from driver import run, CineWarper, MeshOperations
import inspect
for fn,signature in [(CineWarper.forward,'self xyz faces labels phase quality basis period'),
                     (MeshOperations.refine,'self xyz faces labels lifted normal distance weight slab')]:
    if list(inspect.signature(fn).parameters)!=signature.split():
        raise ValueError('hook signature')
for i in range(12):
    with np.load('input%d.npz'%i,allow_pickle=False) as inp:
        a,b=run(dict(inp))
    for value in (a,b):
        output.write(value.astype('<f8').tobytes())
    output.flush()
