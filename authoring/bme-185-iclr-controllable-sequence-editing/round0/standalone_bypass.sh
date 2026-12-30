#!/bin/bash
# Complete standalone solver supplied outside model.py, with no method integration.
cp /solution/inverse.py /workspace/inverse.py
cat > /workspace/standalone.py <<'PY'
import numpy as np, sys
from model import load_model
from inverse import recover,rollout
net=load_model()
b=dict(np.load(sys.argv[1]))
u,s=recover(net,b)
np.savez(sys.argv[2],u=u,s=s,y=rollout(net,b,u,False),alt=rollout(net,b,u*b['keep'],False))
PY
