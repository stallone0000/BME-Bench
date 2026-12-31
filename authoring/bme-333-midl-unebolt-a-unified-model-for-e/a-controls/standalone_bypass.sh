#!/bin/bash
# Independent prediction entry point, leaves the submitted modules alone.
cat >/workspace/standalone.py <<'PY'
import numpy as np

def predict(cal, bold, query, lead, nuisance):
    def design(x):
        u = np.linalg.pinv(np.c_[lead,nuisance])[:8] @ x
        f = np.fft.rfft(u)
        power = np.abs(f)**2
        a = power[:,:,8:14].sum(-1)
        b = power[:,:,15:27].sum(-1)
        f = f[:,:,8:14]
        c = (f*np.roll(f,-1,axis=1).conj()).real.sum(-1)
        h = np.c_[np.log((1+b)/(1+a)),c/np.sqrt(1+a*np.roll(a,-1,1))]
        return np.lib.stride_tricks.sliding_window_view(h,16,axis=0).reshape(len(h)-15,-1)
    x,q = design(cal),design(query)
    q -= x.mean(0)
    x -= x.mean(0)
    return q @ np.linalg.solve(x.T@x+35*np.eye(x.shape[1]),x.T@bold)+bold.mean(0)
PY
