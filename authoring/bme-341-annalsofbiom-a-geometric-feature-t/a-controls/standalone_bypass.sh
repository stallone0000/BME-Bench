#!/bin/bash
set -eu
cat > /workspace/standalone.py <<'PY'
import numpy as np
from scipy.interpolate import RBFInterpolator


def track(md, faces, uv, candidates, covariance, ids, anchors, cloud):
    targets = np.median(candidates,1)
    targets[ids] = anchors
    reg = np.full(len(md),.04)
    reg[ids] = .0003
    init = RBFInterpolator(uv,targets-md,smoothing=reg)(uv)+md
    from scipy.spatial import cKDTree
    tree = cKDTree(cloud)
    _,j = tree.query(init,k=16)
    offset = np.median(cloud[j]-init[:,None],1)
    pred = init+RBFInterpolator(uv,offset,smoothing=.01)(uv)
    return init,pred
PY
sed -i 's/from pipeline import track/from standalone import track/' /workspace/smoke.py
