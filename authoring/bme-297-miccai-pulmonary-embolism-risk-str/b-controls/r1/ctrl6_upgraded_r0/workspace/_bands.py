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
