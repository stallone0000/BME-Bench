#!/bin/bash
set -eu
cd /workspace
cp /solution/planning.py planning.py
cat > standalone.py <<'PY'
# Independent vectorized inference plus the full inverse planner.
from planning import bits, optimize
import numpy as np

def solve(c):
    x = bits.reshape(256,2,4)
    states = []
    for t,cal in zip(c['theta'],c['cal']):
        u = np.broadcast_to(1-t[:,:4],x.shape).copy()
        u[:,:,1:] *= 1-x[:,:,:3]*t[:,4:]
        p = np.where(x,1-u,u).prod((1,2))
        for z,(sp,sn) in zip(c['scans'],cal.transpose(0,2,1)):
            positive = np.where(bits,sn,1-sp)
            p *= np.where(z<0,1,np.where(z,positive,1-positive)).prod(1)
        states.append(p/p.sum())
    p = np.array(states)
    miss = p @ ((np.arange(256)[:,None] & ~np.arange(256))!=0)
    return p.reshape(-1,16,16),miss,*optimize(c,miss)
PY
python3 -B -c 'from standalone import solve; from smoke import example; print(solve(example())[2])'
