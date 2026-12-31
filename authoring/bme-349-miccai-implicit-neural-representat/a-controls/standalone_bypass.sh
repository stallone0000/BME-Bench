#!/bin/bash
cat > /workspace/predict.py <<'PY'
import numpy as np
from scipy.interpolate import RBFInterpolator

def predict(case):
    ref = case['points']
    results = []
    for frame in case['anchors']:
        keep = np.isfinite(frame[:,0])
        model = RBFInterpolator(ref[keep],(frame-ref)[keep],smoothing=80.)
        results.append(ref+model(ref))
    return np.array(results)
PY
