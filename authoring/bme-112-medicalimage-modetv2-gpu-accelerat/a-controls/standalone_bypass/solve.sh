#!/bin/bash
set -eu
cd /workspace
cat > independent.py <<'PY'
"""Direct phase correlation without decoder."""
import torch


def register(pair, spacing):
    a,b = torch.fft.fftn(pair[:,0], dim=(-3,-2,-1))
    f = b*a.conj()
    peak = torch.fft.ifftn(f/f.abs().clamp_min(1e-7)).real
    delta = torch.stack(torch.unravel_index(peak.argmax(),peak.shape))
    n = delta.new_tensor(peak.shape)
    delta = (delta+n//2)%n-n//2
    return torch.stack([delta,-delta]).float()[:,:,None,None,None].expand(-1,-1,*peak.shape)
PY
python3 -c 'from independent import *; a=torch.rand(1,1,12,12,12,device="cuda");print(register(torch.cat((a,a.roll(2,-1))),None)[:,:,0,0,0])'
