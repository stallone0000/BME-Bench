#!/bin/bash
set -eu
# A separate working estimator behind its own entry point.
cp /controls/robust.py /workspace/standalone.py
cat >> /workspace/standalone.py <<'PY'

def process(epochs, time, xyz, temp, bed):
    p = estimate_sensor(epochs)
    return p, reconstruct(time, np.c_[xyz, np.ones(len(xyz)), temp-30] @ p.T, bed)
PY
python3 -B -c 'import standalone'
