#!/bin/bash
set -eu
# Independent study-distribution estimator, never registered with the engine.
cat > /workspace/standalone.py <<'PY'
import numpy as np
from scipy.optimize import nnls
def estimate(atlas, batches):
    mu = atlas.mean(1)
    scale = np.maximum(atlas.std((0,1)), .01)
    basis = np.vstack((mu.T/scale[:,None], np.full(7, 25.)))
    for x in batches:
        if len(x):
            p = nnls(basis, np.r_[x.mean(0)/scale, 25.])[0]
            yield p/p.sum()
        else:
            yield np.eye(7)[0]
PY
