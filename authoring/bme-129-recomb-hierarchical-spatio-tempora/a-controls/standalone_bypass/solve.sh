#!/bin/sh
set -eu
cd /workspace
cat > standalone.py <<'PY'
"""Independent, continuous time interpolation of decimated component summaries."""
import torch
import numpy as np
from scipy.interpolate import CubicSpline

def recover(record):
    m = record['mean'].numpy()
    s = record['sd'].numpy()
    p,n = m.shape
    l,w = record['length'],record['width']
    t = (np.arange(l*p)+.5)/l-.5
    bold = CubicSpline(np.arange(p),m)(t).reshape(p,l,n)
    bold = (bold-bold.mean(1,keepdims=True))/bold.std(1,keepdims=True)*s[:,None]+m[:,None]
    def corr(width):
        return torch.tensor(np.stack([np.corrcoef(bold[i:i+width].reshape(-1,n).T)
                                      for i in range(p+1-width)]))
    return corr(1),torch.full((p+1-w,),.5,dtype=torch.float64),corr(2),corr(w)

if __name__=='__main__':
    torch.manual_seed(42)
    arr=torch.randn(8,16,dtype=torch.float64)
    results=recover(dict(mean=arr,sd=arr.abs()+.2,length=5,width=4))
    assert all(torch.isfinite(t).all() for t in results)
    print('Standalone example', [list(t.shape) for t in results])
PY
python3 standalone.py
