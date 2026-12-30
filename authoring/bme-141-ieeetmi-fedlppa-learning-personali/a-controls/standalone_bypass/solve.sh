#!/bin/bash
set -eu
cat > /workspace/standalone.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter1d

def segment(image,mixing,base):
    data = image@np.linalg.inv(mixing).T
    r = np.arange(image.shape[2])+.5
    support = np.abs(r-base[...,None])<=5.
    slope = -gaussian_filter1d(data[...,:2],1.4,axis=2,order=1)
    edge = np.where(support,slope.swapaxes(-1,-2),-np.inf)
    return gaussian_filter1d(r[np.argmax(edge,axis=-1)],1.3,axis=1,mode='wrap')
PY
