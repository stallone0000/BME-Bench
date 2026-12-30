#!/bin/sh
set -eu
cat > engine.py <<'PY'
import numpy as np
def reconstruct(train):
    x=np.fft.ifft2(np.fft.ifftshift(train['y'],axes=(1,2)),axes=(1,2),norm='ortho')
    return (x*train['sens'].conj()).sum(-1),np.zeros((*train['nav'].shape[:2],3))
PY
python3 -m py_compile engine.py
