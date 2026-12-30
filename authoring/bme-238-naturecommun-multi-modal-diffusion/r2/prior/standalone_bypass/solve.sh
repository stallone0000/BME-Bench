#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")"/cell.py separate.py
cat >> separate.py <<'PY'

def infer(block,x,y,k):
    from scipy.optimize import linear_sum_assignment
    p,q=block._forward(x[:,None],y[:,None])[-2:]
    cost=-(p+q.transpose(1,2)).mean(0).numpy()
    keep=torch.zeros_like(p[0])
    for _ in range(k):
        i,j=linear_sum_assignment(cost)
        keep[i,j]=1/k
        cost[i,j]=float('inf')
    w=keep.repeat(2,1,1)
    return w,block.sparse(x,y,w)
PY
python3 - <<'PY'
import torch,separate
torch.manual_seed(29)
with torch.no_grad():
    w,out=separate.infer(separate.Cell().double(), *torch.randn(2,5,24,dtype=torch.double),8)
    print('standalone API',w.shape,[x.shape for x in out])
PY
