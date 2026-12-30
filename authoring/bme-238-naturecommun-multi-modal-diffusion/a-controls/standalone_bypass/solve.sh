#!/bin/bash
set -eu
cd /workspace
mkdir -p external
cp /solution/{calibration.py,cell.py,diffusion.py,paths.py,planner.cpp,replay.cpp} external/
cd external
g++ -O3 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -fPIC -shared -I/usr/include/eigen3 planner.cpp replay.cpp -o _planner.so
PYTHONPATH=/workspace python3 - <<'PY'
from diffusion import Profile
from cell import Cell
import torch
torch.manual_seed(53)
with torch.no_grad():
    p = Profile()
    block = Cell().double()
    x = torch.randn(128,2,24,dtype=torch.double)
    c = p.calibrate(x,x[:2],torch.tensor([.021,.024],dtype=x.dtype))
    steps = torch.tensor([830,640,450,220,10])
    a,b = [p.path(y,z,steps) for y,z in zip(x[2]-c.sum(0),x[3])]
    w = p.plan(block,a,b,8)
    out = block.sparse(a,b,w)
    print('external implementation', c.shape, w.shape, [t.shape for t in out])
PY
