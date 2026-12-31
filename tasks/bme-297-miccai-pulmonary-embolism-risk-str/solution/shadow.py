"""Robust simultaneous scanner profile and per-vessel background calibration."""
import numpy as np


def correct(case):
    y = case['hu'] - 45 - case['blood'][...,None]
    ok = np.isfinite(y)
    y = np.where(ok, y, 0.)
    # Linear splines on the signed ray axis, distinct curves per acquisition.
    x = (case['ray'] + 24).clip(0,47.9999)
    i = x.astype(int)
    f = x - i
    i += 49*np.arange(2)[None,:,None]
    def reduce(z):
        return np.bincount(i.ravel(),z.ravel(),minlength=98)
    def scatter(z):
        return reduce((1-f)*z) + np.roll(reduce(f*z),1)
    offset = np.zeros_like(y[:,:,:1])
    gain = np.ones_like(offset)
    pred = np.zeros_like(y)
    sigma = np.sqrt(case['noise'][None,:,None]**2 + 8.**2)
    for it in range(6):
        diff = (y-offset-gain*pred)/sigma
        # The broad lower tail is contaminated by both thrombus and flow.
        w = ok / (1 + (diff / (3.6 if not it else 2.2))**2)
        w *= np.where(diff < -1.5, .25, 1.)
        count = scatter(w*gain**2)
        rhs = scatter(w*gain*(y-offset-gain*pred))
        if it == 0:
            curve = np.zeros(98)
        curve = (curve*count + rhs)/(count+.22)
        pred = (1-f)*curve[i]+f*curve[i+1]
        # Joint ridge fit for local gain and enhancement residual.
        a = w.sum(-1,keepdims=True)+2.
        b = (w*pred).sum(-1,keepdims=True)
        c = (w*pred**2).sum(-1,keepdims=True) + (sigma/.09)**2
        residual = w*(y-pred)
        h = residual.sum(-1,keepdims=True)
        k = (residual*pred).sum(-1,keepdims=True)
        gain = 1+(a*k-b*h)/(a*c-b*b)
        offset = (c*h-b*k)/(a*c-b*b)
    return case['hu']-gain*pred
