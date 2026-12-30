import os
import pickle
import sys
import numpy as np

out = os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
sys.path.insert(0,os.getcwd())
if sys.argv[1]=='fit':
    from engine.factors import calibrate
else:
    from engine.optimization import Optimization

while True:
    try:
        args = pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    case,S,H,W = args[:4]
    if len(args)==5:
        shapes = [S.data.shape,H.shape,W.shape]
        arrays = calibrate(*args)
        if len(arrays)!=3:
            raise ValueError('triple')
    else:
        shapes = [(S.shape[1],)]
        arrays = [Optimization(case).plan(S,H,W)]
    for value,shape in zip(arrays,shapes,strict=True):
        arr = np.asarray(value)
        if arr.shape!=shape or arr.dtype.kind not in 'iuf':
            raise ValueError('invalid return')
        out.write(arr.astype('<f8').tobytes())
