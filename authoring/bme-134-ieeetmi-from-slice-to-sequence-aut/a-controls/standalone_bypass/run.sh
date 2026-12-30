#!/bin/bash
set -eu
cat >/workspace/detect.py <<'PY'
import numpy as np
import sys
from scipy.ndimage import label,find_objects,gaussian_filter

def detect(volume):
    result = []
    mask,num = label(gaussian_filter(volume.astype(float),(.5,1,1))>20)
    for idx,(s,y,x) in enumerate(find_objects(mask)):
        if s.stop-s.start>=2:
            for z in range(s.start,s.stop):
                yy,xx = np.where(mask[z]==idx+1)
                result.append([idx+1,z,xx.min(),yy.min(),xx.max()+1,yy.max()+1])
    return np.asarray(result,float).reshape(-1,6)

if __name__=='__main__':
    np.save(sys.argv[2],detect(np.load(sys.argv[1])['vol']))
PY
