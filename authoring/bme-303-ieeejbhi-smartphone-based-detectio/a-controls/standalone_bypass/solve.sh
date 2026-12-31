#!/bin/bash
set -eu
cd /workspace
cat > standalone.py <<'PY'
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly
from util.utils import features

def separate(phone, scope):
    x,r = resample_poly(phone.astype(float),1,12,axis=-1)
    D = np.lib.stride_tricks.sliding_window_view(np.pad(r,(11,0)),12)
    h = np.linalg.lstsq(D,x,rcond=None)[0]
    y = sosfiltfilt(butter(8,1000,fs=4000,output='sos'),x-D@h)
    z = features(y.copy())
    return y, (z.mean(0),np.sqrt(z.var(0,ddof=1)+1e-6))

if __name__ == '__main__':
    y, (m,s) = separate(np.random.default_rng(32).normal(0,.01,(2,144000)),np.zeros(12000))
    assert y.shape==(12000,) and m.shape==s.shape==(128,)
    print('standalone callable works')
PY
python3 standalone.py
