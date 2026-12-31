#!/bin/bash
cat >/workspace/standalone.py <<'PY'
import numpy as np
def reconstruct(x, lead):
    return lead @ np.linalg.pinv(lead) @ x
PY
