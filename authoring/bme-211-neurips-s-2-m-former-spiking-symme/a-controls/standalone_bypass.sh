#!/bin/bash
set -eu
cat > standalone.py <<'PY'
import numpy as np

def decode(record):
    projection = np.linalg.pinv(record['lead'])
    return (np.nan_to_num(record['y']) @ projection.T)[:,:8]
PY
