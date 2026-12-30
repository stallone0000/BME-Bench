#!/bin/bash
set -eu
cd /workspace
cp /solution/calibration.py .
sed -i "s/return torch.zeros_like(monitors)/from calibration import calibrate\\n        return calibrate(history, monitors, sd)/" diffusion.py
sed -i '/        # Replace/,$d' diffusion.py
cat >> diffusion.py <<'PY'
        # Maximize time-averaged reciprocal attention with degree regularity.
        from scipy.optimize import linear_sum_assignment
        import torch
        _,_,_,_,p,q=block._forward(rna[:,None],atac[:,None])
        costs=-(p+q.transpose(-1,-2)).mean(0).detach().numpy()
        keep=torch.zeros_like(p[0])
        for _ in range(degree):
            i,j=linear_sum_assignment(costs)
            keep[i,j]=1/degree
            costs[i,j]=float('inf')
        return keep.repeat(2,1,1)
PY
cp "$(dirname "$0")"/cell.py .
python3 smoke.py
