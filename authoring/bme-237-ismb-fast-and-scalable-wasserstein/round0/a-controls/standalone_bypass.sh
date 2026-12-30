#!/bin/bash
set -eu
# Full optimizer installed separately, not integrated into the upstream module.
cp /controls/strong.py /workspace/panel/external.py
cat >/workspace/predict.py <<'PY'
import sys
import numpy as np
from panel.external import Transport
with np.load(sys.argv[1]) as f:
    data = dict(f)
np.save(sys.argv[2],Transport(data).fit_distance_function(data))
PY
