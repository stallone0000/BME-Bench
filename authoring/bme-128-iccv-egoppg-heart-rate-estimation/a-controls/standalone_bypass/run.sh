#!/bin/sh
set -eu
cp "$(dirname "$0")"/*.py /workspace/
python3 - <<'PY'
import numpy as np
from estimate import estimate
t=np.arange(600)/10
video=np.full((600,16,40),2000.)
video[:,:,np.arange(40)%20%19!=0]-=10*np.sin(2*np.pi*t*1.3)[:,None,None]
assert abs(estimate(video,10)[1].mean()-78)<.1
PY
