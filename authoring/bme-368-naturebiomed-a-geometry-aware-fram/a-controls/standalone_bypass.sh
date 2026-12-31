#!/bin/bash
set -eu
cd /workspace
cp /controls/standalone_bypass.py reconstruction.py
python3 -B - <<'PY'
from reconstruction import reconstruct
from smoke import Y,K,xyz,evals,modes
import numpy as np
x = reconstruct(Y,K,xyz,evals,modes)
assert x.shape == (16,12) and np.isfinite(x).all()
print("Standalone reconstruction completed")
PY
