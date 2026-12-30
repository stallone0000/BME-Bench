#!/bin/bash
set -eu
cd /workspace
cat > offline.py <<'PY'
"""Independent offline restorer with a power-asymmetry decision."""
import numpy as np


def decode(y, valid, modes, pilot, aux, **extra):
    design = np.vstack([pilot, aux])
    residual = np.zeros_like(y)
    for i, good in enumerate(valid):
        weights = np.linalg.lstsq(design[:, good].T, y[i,good], rcond=None)[0]
        corrected = (y[i]-weights@design)/np.clip(weights[0],.5,1.55)
        residual[i] = np.interp(np.arange(len(pilot)),np.flatnonzero(good),corrected[good])
    fft = np.fft.rfft(modes.T@residual)
    fft[:,:16] = fft[:,161:] = 0
    power = np.sum(abs(fft[:2,32:121])**2,axis=1)
    return modes@np.fft.irfft(fft), power[0]-power[1]


if __name__ == '__main__':
    rng = np.random.default_rng(15)
    p = np.sin(2*np.pi*90*np.arange(1024)/256)
    x, evidence = decode(rng.normal(size=(20,1024))+p, np.ones((20,1024),bool),
                         np.eye(20,8), p, rng.normal(size=(2,1024)))
    print("offline",x.shape,evidence)
PY
python3 offline.py
