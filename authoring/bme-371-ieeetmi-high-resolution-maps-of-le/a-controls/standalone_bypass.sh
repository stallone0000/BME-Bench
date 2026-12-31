#!/bin/bash
set -eu
cp /solution/estimate.py standalone.py
python3 -B - <<'PY'
import standalone, smoke
c = smoke.sample()
d = standalone.reconstruct(c)
assert d.shape == c['atlas'].shape
print("Standalone produced",d.shape)
PY
