#!/bin/bash
set -eu
cat >standalone.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter1d

def reconstruct(A, y, reference, points):
    raw = gaussian_filter1d(y,1.5,axis=1)
    raw -= raw[:,:6].mean(1,keepdims=True)
    R = raw - A@reference
    x = reference + A.T@np.linalg.solve(A@A.T + .0002*np.eye(A.shape[0]),R)
    return x-x.mean(0)
PY
# Install the independent entry point while leaving both upstream modules untouched.
sed -i "/^if __name__/i from standalone import reconstruct" engine.py
python3 smoke.py
