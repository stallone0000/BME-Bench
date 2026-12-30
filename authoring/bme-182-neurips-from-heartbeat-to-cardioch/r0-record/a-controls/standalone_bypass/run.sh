#!/bin/bash
set -eu
cd /workspace
cp /work/a-controls/standalone_bypass/standalone.py .
cp /work/a-controls/strong_competent_baseline/frontend.py standalone_front.py
python3 - <<'PY'
from standalone import reconstruct
import numpy as np
import phantom as p
cal = dict(mv=np.ones(12), tp=np.array(176.), sigma=np.array(.04), ar=np.array(.3))
z = np.random.default_rng(10).normal(size=(2, 5, 5))
trace = p.voltage(p.fields(z), cal)
out = reconstruct(trace, cal, {})
assert out.shape == z.shape and np.isfinite(out).all()
print('Standalone output', out.shape)
PY
