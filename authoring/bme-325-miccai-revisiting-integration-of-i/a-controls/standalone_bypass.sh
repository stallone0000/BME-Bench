#!/bin/bash
# Install an independent command-line deinterleaver.
cat > /workspace/independent.py <<'PY'
import numpy as np
from scipy.optimize import linear_sum_assignment

def sort(x,t):
    y=np.log(x.mean((-2,-1)).clip(min=1))
    x=y[...,1:3]-y[...,:1]
    loss=(((x[...,None,:]-[[-.06,-.06],[1.25,.50],[.81,1.05],[.49,.58]])/.34)**2).sum(-1)
    loss+=np.nansum(((t[...,None,:]-np.arange(4)[:,None])/.7)**2,-1).clip(max=5)
    ix=np.array([linear_sum_assignment(m.T)[1] for m in loss.reshape(-1,4,4)])
    return ix.reshape(*t.shape[:3])

if __name__=='__main__':
    import sys
    batch=np.load(sys.argv[1])
    np.save(sys.argv[2],sort(batch['pixels'],batch['tags']))
PY
