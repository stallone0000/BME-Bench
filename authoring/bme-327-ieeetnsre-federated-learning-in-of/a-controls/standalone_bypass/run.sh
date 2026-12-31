#!/bin/bash
set -eu
cat > independent.py <<'PY'
import numpy as np
def fit(x,r,p):
    f = x[:,:-1]
    return 2*(r-p)[:,1:]@f.T@np.linalg.inv(f@f.T+np.eye(64))
def aggregate(weights):
    return np.mean(weights,axis=0)
PY
python3 -c 'import independent'
