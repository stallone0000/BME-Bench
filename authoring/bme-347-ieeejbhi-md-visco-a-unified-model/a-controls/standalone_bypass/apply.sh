#!/bin/bash
set -eu
cp /solution/inverse.py .
cp /controls/standalone_bypass/predict.py .
python3 - <<'PY'
from smoke import record
from predict import predict
import numpy as np
e,a = predict(record)
assert np.isfinite(e).all() and np.isfinite(a).all()
print('direct outputs',e.shape,a.shape)
PY
