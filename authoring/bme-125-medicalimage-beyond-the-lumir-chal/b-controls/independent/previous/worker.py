import os, sys
out = os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
import torch
import numpy as np
sys.path.insert(0,'/workspace')
from registration import VecInt
from geometry import SpatialTransformer
for cls in [VecInt,SpatialTransformer]:
    assert os.path.realpath(sys.modules[cls.__module__].__file__).startswith('/workspace/')

def read(shape,dtype):
    raw = sys.stdin.buffer.read(np.prod(shape)*torch.empty((),dtype=dtype).element_size())
    return torch.frombuffer(bytearray(raw),dtype=dtype).reshape(shape)

def emit(a,ref):
    assert a.device.type=='cpu' and a.shape==ref.shape and a.dtype==ref.dtype and torch.isfinite(a).all()
    out.write(a.detach().contiguous().numpy().tobytes())

def integrate(model,f):
    seen = []
    def hook(mod,args,res):
        seen.append(mod)
    handle = model.transformer.register_forward_hook(hook)
    orig = f.clone()
    u = model(f)
    handle.remove()
    assert len(seen)==model.nsteps and torch.equal(f,orig)
    emit(u,f)

if sys.argv[1]=='operator':
    for dtype in [torch.float32,torch.float64]:
        for b,c,shape,n in [(2,4,(7,13,56),0),(1,1,(19,8,11),3),(2,3,(12,21,9),7)]:
            src = read((b,c,*shape),dtype).requires_grad_()
            flow = read((b,3,*shape),dtype).requires_grad_()
            w = read(src.shape,dtype)
            old = src.clone(),flow.clone()
            y = SpatialTransformer(shape).to(dtype)(src,flow)
            emit(y,src)
            for g,r in zip(torch.autograd.grad((y*w).sum(),(src,flow)),(src,flow)):
                emit(g,r)
            assert torch.equal(src,old[0]) and torch.equal(flow,old[1])
            integrate(VecInt(shape,n).to(dtype),flow.detach())
else:
    shape = tuple(map(int,sys.argv[1:4]))
    spacing = tuple(map(float,sys.argv[4:]))
    a,b = [read((1,1,*shape),torch.float32) for _ in range(2)]
    model = VecInt(shape,7)
    v = model.estimate(a,b,spacing)
    emit(v,a.expand(1,3,*shape))
    integrate(model,torch.cat([v,-v])/torch.tensor(spacing).view(1,3,1,1,1))
out.close()
