import os,sys,json
out = os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
import numpy as np
import torch
sys.path.insert(0,'/workspace')
from geometry import SpatialTransformer
from registration import VecInt

def emit(t,shape,dtype):
    assert type(t) is torch.Tensor and t.shape==shape and t.device.type=='cpu' and t.dtype==dtype
    out.write(t.detach().contiguous().numpy().tobytes())

def run(spec):
    kind,b,c,shape,prec = spec
    dtype = torch.float32 if prec==4 else torch.float64
    def get(ch):
        dims = (b,ch,*shape)
        raw = sys.stdin.buffer.read(int(np.prod(dims))*prec)
        return torch.from_numpy(np.frombuffer(raw,'f' if prec==4 else 'd').copy().reshape(dims))
    if kind=='pull':
        a,u,w = get(c),get(3),get(c)
        old = a.clone(),u.clone()
        y = SpatialTransformer(tuple(shape)).to(dtype)(a.requires_grad_(),u.requires_grad_())
        emit(y,a.shape,dtype)
        da,du = torch.autograd.grad(y,(a,u),w)
        emit(da,a.shape,dtype)
        emit(du,u.shape,dtype)
        assert torch.equal(a,old[0]) and torch.equal(u,old[1])
    else:
        model = VecInt(tuple(shape),7 if isinstance(kind,list) else kind).to(dtype)
        if isinstance(kind,list):
            f,m = get(1),get(1)
            old = f.clone(),m.clone()
            v = model.estimate(f,m,tuple(kind))
            assert torch.equal(f,old[0]) and torch.equal(m,old[1])
            emit(v,(1,3,*shape),dtype)
            u = torch.cat([v,-v])/torch.tensor(kind).view(1,3,1,1,1)
        else:
            u = get(3)
        old = u.clone()
        y = model(u)
        assert torch.equal(u,old)
        emit(y,u.shape,dtype)
    out.write(b'OK')
    out.flush()

for line in iter(sys.stdin.buffer.readline,b''):
    run(json.loads(line))
