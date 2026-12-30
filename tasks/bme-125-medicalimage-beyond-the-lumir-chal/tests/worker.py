import os, sys, torch, numpy as np
torch.set_num_threads(1)
data = np.load('inputs.npz',allow_pickle=False)
args = [torch.from_numpy(data[k]) for k in data.files]
original = [x.clone() for x in args]
sys.path.insert(0,'/workspace')
import geometry, registration
for mod in (geometry,registration):
    assert os.path.realpath(mod.__file__).startswith('/workspace/')
assert registration.SpatialTransformer is geometry.SpatialTransformer
shape = args[0].shape[-3:]
def check(x,sh,dtype):
    assert x.shape==sh and x.dtype==dtype and x.device.type=='cpu' and torch.isfinite(x).all()
if len(args)==3:
    a,b,s = args
    model = registration.VecInt(shape,7)
    v = model.estimate(a,b,tuple(s.tolist()))
    check(v,(1,3,*shape),torch.float32)
    flow = torch.cat((v,-v))/s.float().view(1,3,1,1,1)
    out = model(flow)
    check(out,(2,3,*shape),torch.float32)
    outputs = [v,out]
else:
    a,b,w,g = args
    a.requires_grad_()
    b.requires_grad_()
    y = geometry.SpatialTransformer(shape).to(a.dtype)(a,b)
    outputs = [y,*torch.autograd.grad((y*w).sum(),(a,b))]
    outputs.extend(registration.VecInt(shape,n).to(a.dtype)(g) for n in (0,3,7))
    for result,ref in zip(outputs,[a,a,b,g,g,g]):
        check(result,ref.shape,ref.dtype)
assert all(torch.equal(x,y) for x,y in zip(args,original))
with open('outputs','wb') as f:
    for y in outputs:
        y.detach().contiguous().numpy().tofile(f)
