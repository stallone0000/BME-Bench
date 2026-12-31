#!/bin/bash
cat > /workspace/predict.py <<'PY'
import numpy as np

def infer(scan, atlas, present, signature, noise, psf):
    delta = (scan-atlas)[present]
    z = signature[:,present,None,None,None] - delta
    lab = ((z/noise[present,None,None,None])**2).sum(1).argmin(0)
    return lab, atlas+np.moveaxis(signature[lab],-1,0)
PY
