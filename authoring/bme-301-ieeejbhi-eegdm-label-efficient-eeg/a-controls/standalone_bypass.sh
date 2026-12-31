#!/bin/bash
cat > standalone.py <<'PY'
import numpy as np
from scipy.signal import wiener

def solve(eeg, maps, prototype):
    inv = np.linalg.pinv(maps)
    return np.array([[wiener(trace,5) for trace in inv@epoch] for epoch in eeg])
PY
