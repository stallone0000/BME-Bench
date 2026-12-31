#!/bin/bash
set -eu
bash /controls/r0_winner.sh
cat > _bands.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter1d

def clean(case):
    # Robust conditional location on a half-millimeter grid in scanner space.
    residual = case['hu'] - case['blood'][...,None] - 45
    valid = np.isfinite(residual)
    residual = np.nan_to_num(residual)
    grid = np.clip(np.rint(case['ray']*2).astype(int)+60,0,119)
    grid += 120*np.arange(2)[None,:,None]
    pred = np.zeros_like(residual)
    def reduce(x):
        z = np.bincount(grid.ravel(), x.ravel(), minlength=240)
        return gaussian_filter1d(z.reshape(2,120),.95,axis=1).ravel()
    for step in range(5):
        z = (residual-pred)/(case['noise'][None,:,None]+5)
        w = valid if step==0 else valid/(1+(z/2.4)**2)*np.where(z< -2,.2,1.)
        pred = (reduce(w*residual)/(reduce(w)+.25))[grid]
    return dict(case, hu=case['hu']-pred, noise=np.hypot(case['noise'],8.))
PY
cat >>vn_g.py <<'PY'

from _bands import clean
_register = register

def register(case):
    return _register(clean(case))
PY
cat >>scores.py <<'PY'

from _bands import clean
_one = recover

def recover(case, shifts):
    c = clean(case)
    first = _one(c,shifts)
    rows = np.flatnonzero(first.max(1)>0)
    if rows.size:
        # Restore the contrast removed by the fitted dominant component.
        pred = np.stack([gaussian_filter1d(first[rows],s,axis=1,mode='constant')
                         for s in c['psf']],axis=1)
        residual = dict(c, blood=c['blood'][rows],
                        hu=c['hu'][rows]+c['blood'][rows,:,None]*pred)
        second = _one(residual, shifts[rows])
        separate = (maximum_filter1d(first[rows],3,axis=1)*second).max(1)==0
        first[rows[separate]] += second[separate]
    return first
PY
