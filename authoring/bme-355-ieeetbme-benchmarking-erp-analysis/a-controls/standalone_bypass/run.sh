#!/bin/bash
cat > /workspace/standalone.py <<'PY'
import numpy as np
def solve(x, gap, rest, atlas, labels):
    epochs = np.stack((x[:,:200], x[:,gap:]), axis=1)
    epochs[:,:,:40] = 0
    return epochs, np.full(epochs.shape[:2],labels.mean())
PY
