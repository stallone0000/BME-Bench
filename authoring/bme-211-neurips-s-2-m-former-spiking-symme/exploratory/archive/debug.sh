#!/bin/bash
set -eu
/solution/solve.sh
sed -i 's/return x\[:,:8\],factor/return x[:,:8],(shifts,prob)/' circuit.py
python3 -B - <<'PY'
from circuit import *
import sys
sys.path.insert(0,'/controls')
from diagnose import case
for seed in (218363,55888):
    for i in [2]:
        d,x,s,c = case(i,seed)
        z,(l,p) = infer(**d)
        e=((x-z)**2).reshape(-1,32,8).mean((1,2))
        print(e.argmax(),(p.argmax(2)!=c).sum(1).reshape(-1,32)[e.argmax()],np.abs(z-x).max(0))
        print(i, np.sum(l!=s),np.mean(c!=p.argmax(2)).round(3),e.mean().round(5),e.max().round(4),np.sum(e>3*e.mean()),flush=True)
PY
exit
