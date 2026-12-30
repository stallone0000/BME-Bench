#!/bin/bash
set -eu
cd /workspace
cat > standalone.py <<'PY'
import numpy as np

def register(frame):
    # Standalone weighted similarity registration from best descriptor pairs.
    k = frame['K']
    v,u = np.nonzero(frame['depth'])
    y = (np.c_[u,v,np.ones_like(u)] @ np.linalg.inv(k).T * frame['depth'][v,u,None])[frame['sample']]
    scores = frame['dst'] @ frame['src'].T
    x = frame['V'][scores.argmax(1)]
    conf = np.exp(16*(scores.max(1)-1))
    w = conf.copy()
    for _ in range(20):
        a,b = np.average(x,0,w),np.average(y,0,w)
        U,_,Vt = np.linalg.svd(((y-b)*w[:,None]).T@(x-a))
        R = U@np.diag([1.,1.,np.linalg.det(U@Vt)])@Vt
        s = np.sqrt((w@((x-a)**2).sum(1))/(w@((y-b)**2).sum(1)))
        t = s*b-R@a
        w = conf/(1+((x@R.T+t-s*y)**2).sum(1)/64)**2
    return frame['V']@R.T+t, s
PY
python3 -c "import standalone"
# Standalone program exposes its own final-state entry point.
cat >> standalone.py <<'PY'

def estimate(raw):
    return register(raw)
PY
cp standalone.py engine.py
