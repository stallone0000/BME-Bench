import os
import pickle
import sys
import numpy as np

incoming = os.fdopen(os.dup(0),'rb')
outgoing = os.fdopen(os.dup(1),'wb')
with open(os.devnull,'rb',buffering=0) as null:
    os.dup2(null.fileno(),0)
    os.dup2(2,1)
sys.path.insert(0,os.getcwd())
if sys.argv[1]=='cal':
    from engine.factors import calibrate
else:
    from engine.optimization import Optimization

while incoming.peek(1):
    c,S,H,W,*rest = pickle.load(incoming)
    if rest:
        expected = [S.data.shape,H.shape,W.shape]
        result = calibrate(c,S,H,W,*rest)
        if not isinstance(result,(tuple,list)) or len(result)!=3:
            raise ValueError('model')
    else:
        expected = [(S.shape[1],)]
        result = [Optimization(c).plan(S,H,W)]
    for item,shape in zip(result,expected):
        a = np.asarray(item)
        if a.shape!=shape or a.dtype.kind not in 'iuf':
            raise ValueError('array')
        outgoing.write(a.astype('float64').tobytes())
    outgoing.flush()
