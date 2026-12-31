"""Only observable arrays cross into the submission process."""
import os
import sys
import numpy as np
import torch

stream = os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
sys.path.insert(0,'/workspace')
from model import Decoder
from spectral import MSSEncoder

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def as_windows(x):
    return x.unfold(0,16,1).transpose(1,2).contiguous()


def check(x,n):
    assert isinstance(x,torch.Tensor) and x.device.type=='cpu'
    assert x.dtype==torch.float32 and torch.isfinite(x).all()
    assert x.ndim==2 and x.size(0)==n and 1<=x.size(1)<=256
    return x.detach().clone()


def infer(cal,bold,q,lead,nuisance):
    model = Decoder()
    enc = MSSEncoder()
    with torch.no_grad():
        x = check(enc(cal,lead,nuisance),len(cal))
    model.calibrate(as_windows(x),bold)
    with torch.no_grad():
        perm = torch.randperm(len(q))
        obs = check(enc(q[perm],lead,nuisance),len(q))[perm.argsort()]
        assert x.size(1)==obs.size(1)
        idx = torch.randperm(len(q))[:13]
        torch.testing.assert_close(check(enc(q[idx],lead,nuisance),13),obs[idx],atol=2e-4,rtol=2e-5)
        win = as_windows(obs)
        p = torch.randperm(len(win))
        def translate(w):
            out = model.translate(w)
            assert isinstance(out,torch.Tensor) and out.device.type=='cpu'
            assert out.dtype==torch.float32 and out.shape==(len(w),2,8)
            assert torch.isfinite(out).all() and out.abs().max()<=6
            return out.clone()
        out = translate(win[p])[p.argsort()]
        idx = torch.randperm(len(win))[:11]
        torch.testing.assert_close(translate(win[idx]),out[idx],atol=2e-4,rtol=2e-5)
        return out


while sys.stdin.buffer.read(1)==b'X':
    shapes = [(375,26,200),(360,32),(435,26,200),(26,8),(26,3)]
    args = [torch.frombuffer(bytearray(sys.stdin.buffer.read(4*np.prod(s))),dtype=torch.float32).view(*s) for s in shapes]
    torch.manual_seed(370)
    np.random.seed(370)
    stream.write(infer(*args).contiguous().numpy().tobytes())
