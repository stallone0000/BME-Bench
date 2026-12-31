#!/bin/bash
cat > /workspace/telemetry.py <<'PY'
import numpy as np
from scipy.fft import dct
def pack(x):
    c = dct(x,norm="ortho")
    ix = np.argsort(-abs(c),axis=1)[:,:164]
    q = np.zeros_like(c,dtype=np.int16)
    np.put_along_axis(q,ix,np.rint(np.take_along_axis(c,ix,axis=1)*128).astype(np.int16),axis=1)
    return q
PY
