#!/bin/bash
set -eu
cat > standalone.py <<'PY'
import numpy as np

def decode(record):
    projection = np.linalg.pinv(record['lead'][0])
    return (np.nan_to_num(record['y']) @ projection.T)[:,:8]
PY
python3 -B - <<'PY'
import numpy as np
from standalone import decode
g = np.random.default_rng(187)
a = g.normal(size=(64,10))
x = g.normal(size=(128,10))
y = x @ a.T
estimate = decode({'lead':a[None],'y':y})
assert np.allclose(estimate,x[:,:8])
print('Standalone inverse recovered a clean calibration strip.')
PY
