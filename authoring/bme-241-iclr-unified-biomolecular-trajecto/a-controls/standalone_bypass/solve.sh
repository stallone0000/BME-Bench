#!/bin/bash
set -eu
cp /solution/standalone.py /workspace/
# Exercise the offline CLI once on the public example.
python3 - <<'PY'
import numpy as np
a=np.arange(13)
h=np.stack([2.28*np.cos(a*1.745),2.28*np.sin(a*1.745),1.51*a],-1)
x=np.concatenate([h+[i,j,0] for i in (-6,6) for j in (-6,6)])
obs=np.tile(x,(4,1,1))
np.savez('/tmp/sample.npz',ref=x,bank=obs,y0=obs,yt=obs,t=np.full((4,1,1),.5),sigma=.6,mask=np.ones((4,52),bool))
PY
python3 standalone.py /tmp/sample.npz /tmp/result.npy
python3 -c 'import numpy as np; assert np.allclose(np.load("/tmp/result.npy"),np.load("/tmp/sample.npz")["yt"])'
