#!/bin/bash
set -eu
cd /workspace
for file in layers/ERP_Feature.py models/ERPFeatures.py; do sed -i '/^# === editable extension ===/q' "$file"; done
cat >> layers/ERP_Feature.py <<'PY'
import numpy as np
def separate(x, gap, rest, atlas, labels):
    z = np.stack([x[:,:200],x[:,gap:]],1)
    d = np.stack([atlas[labels==k].mean(0) for k in (0,1)])
    w = d[1]-d[0]
    score = np.sum((z-d.mean(0))*w,axis=(2,3))
    sigma = np.var(np.sum(rest[:,:200]*w,axis=(1,2)))
    p = 1/(1+np.exp(.85-score*np.sum(w*w)/sigma))
    return d[0]+p[:,:,None,None]*w, p
PY
echo 'def readout(features, state): return state' >> models/ERPFeatures.py
