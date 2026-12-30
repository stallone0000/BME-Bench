#!/bin/bash
set -eu
cd /workspace
cp /controls/demons.py .
cat >standalone.py <<'PY'
import torch
from demons import register
from registration import VecInt

def solve(fixed,moving):
    engine = VecInt(fixed.shape[2:],7)
    v = register(engine,fixed,moving)
    return engine(torch.cat([v,-v]))
PY
# Private separate module for the standalone application. Starter stays intact.
mkdir standalone
cp standalone.py geometry.py registration.py demons.py standalone/
sed -i "s/align_corners=False/align_corners=True, padding_mode='border'/" standalone/geometry.py
cd standalone
python3 -c 'import torch,standalone; torch.manual_seed(1); x=torch.rand(1,1,20,24,18); x[:,:,:4]=0; x[:,:,16:]=0; print(standalone.solve(x,x.roll(1,2)).shape)'
