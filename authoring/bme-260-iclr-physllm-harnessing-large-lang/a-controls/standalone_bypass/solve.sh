#!/bin/bash
set -eu
cat > /workspace/separate.py <<'PY'
import numpy as np
from scipy.signal import butter,sosfiltfilt
def predict(regions, context):
    v = np.median(regions,0)
    v -= context.T @ np.linalg.lstsq(context.T,v,rcond=None)[0]
    y = sosfiltfilt(butter(3,[.7,4.8],fs=30,btype='bandpass',output='sos'),v)
    rates = []
    for c in range(90,len(v)-89,15):
        p = abs(np.fft.rfft(y[c-90:c+90]*np.hanning(180),1800))
        rates.append(42+np.argmax(p[42:181]))
    return (y-y.mean())/y.std(),np.array(rates,dtype=float)
PY
