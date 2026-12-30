"""Executed separately from the grader. Only image pairs and operator probes cross in."""
import os
import sys
import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, '/workspace')
from registration import VecInt
from geometry import SpatialTransformer

def emit(name, x, shape, dtype):
    if (type(x) != torch.Tensor or x.device.type != 'cpu' or
        x.dtype != dtype or tuple(x.shape) != shape or not torch.isfinite(x).all()):
        raise ValueError('invalid tensor: '+name)
    x.detach().contiguous().numpy().tofile(name)

for i in range(2):
    src,flow,weight = [torch.from_numpy(np.load(f'{k}{i}.npy')) for k in ('x','u','w')]
    src.requires_grad_()
    flow.requires_grad_()
    y = SpatialTransformer(src.shape[2:]).to(dtype=src.dtype)(src,flow)
    dx,du = torch.autograd.grad(y,(src,flow),weight)
    for key,t,shape in [('y',y,src.shape),('dx',dx,src.shape),('du',du,flow.shape)]:
        emit(key+str(i),t,shape,src.dtype)
    for n in (0,3,7):
        disp = VecInt(src.shape[2:], n).to(dtype=src.dtype)(flow*.2)
        emit(f'v{i}_{n}',disp,flow.shape,flow.dtype)

for name in sorted(os.listdir('.')):
    if not name.endswith('.pair'):
        continue
    with np.load(name) as pair:
        f,m = [torch.from_numpy(pair[k])[None,None] for k in ('f','m')]
        spacing = tuple(pair['s'].tolist())
    shape = tuple(f.shape[2:])
    model = VecInt(shape,7)
    v = model.estimate(f,m,spacing)
    emit(name+'.velocity',v,(1,3,*shape),torch.float32)
    with torch.no_grad():
        flow = model(torch.cat((v,-v))/f.new_tensor(spacing)[None,:,None,None,None])
    emit(name+'.fields',flow,(2,3,*shape),torch.float32)
