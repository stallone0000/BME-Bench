#!/bin/bash
# Supply a separate tracker and feed-forward controller using raw labels.
cat > /workspace/standalone.py <<'PY'
import numpy as np


def step(vol, frame):
    row, z, col = np.nonzero(vol == 1)
    intercept = np.median(6*z-8*col-12*abs(row-2))
    valid = abs(6*z-8*col-12*abs(row-2)-intercept) < 14
    x = np.percentile(8*col[valid]+10*abs(row[valid]-2),98)
    tip = intercept+x
    layers = []
    for label in (2,3):
        _,z,c = np.nonzero(vol==label)
        layers.append(np.median(z[abs(c*8-x)<100])*6)
    gap = layers[0]+frame.target*(layers[1]-layers[0])-tip-frame.pending*.115/np.sqrt(2)
    return x,tip,*layers,min(frame.vmax,gap*np.sqrt(2)/.115) if gap>10 else 0
PY
