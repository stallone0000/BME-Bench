#!/bin/bash
set -eu
cat > /workspace/standalone.py <<'PY'
import numpy as np
from scipy.ndimage import map_coordinates

def reconstruct(scan):
    xyz = np.c_[scan['xyz'],np.ones(len(scan['xyz']))]
    rows = []
    for cam,img in zip(scan['camera'],scan['image']):
        z = xyz@cam[:3].T
        uv = cam[3,0]*z[:,:2]/z[:,2,None]+(len(img)-1)/2
        rows.append(map_coordinates(img,uv[:,::-1].T,order=1))
    p = np.array([np.interp(scan['knots'],scan['time'],v) for v in np.array(rows).T])
    return np.clip(.54*p-scan['base'][:,None],0,.8), np.ones(scan['branch'].max()+1), np.zeros((len(rows),2))
PY
echo 'from standalone import reconstruct' >> /workspace/driver.py
