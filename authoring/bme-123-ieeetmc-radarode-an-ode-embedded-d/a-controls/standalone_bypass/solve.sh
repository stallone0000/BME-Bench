#!/bin/bash
set -eu
cp /solution/predict.py /workspace/predict.py
cd /workspace
python3 - <<'PY'
import numpy as np
from predict import estimate
rng=np.random.default_rng(71)
q=rng.normal(size=(50,1600))
h=rng.normal(size=(2,2,50,65))
x=rng.normal(size=(50,770))
for c in [115,285,455,625]:
    x[:,c-32:c+33] += h[0,0]
    x[:,c+24:c+89] += .7*h[1,0]
y=estimate(x,q,h,4)
assert y.shape==(4,3) and np.isfinite(y).all()
np.save('/workspace/beats.npy',y)
PY
