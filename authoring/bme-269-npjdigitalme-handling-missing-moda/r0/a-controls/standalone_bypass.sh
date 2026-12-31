#!/bin/bash
cat > /workspace/predict.py <<'PY'
import numpy as np

def predict(x, labels):
    from scipy.optimize import minimize_scalar
    s = np.nanmean(np.clip(x,-3,3),axis=(1,2))
    e,t=labels.T
    mass=lambda b: (t[None]>=t[:,None]) @ np.exp(s[:len(t)]*b)
    b=minimize_scalar(lambda b: e@(np.log(mass(b))-s[:len(t)]*b),bounds=(0,4),method="bounded").x
    h=np.array([(e/mass(b))[t<=u].sum() for u in (12,36,60)])
    return np.exp(-np.exp(s[len(t):,None]*b)*h)
PY
