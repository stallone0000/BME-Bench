"""Numerical audit of the control's mixed-moment objective."""
from core import Fit, R, blocks, expnorm
from codec.reader import patches, read
from phantom import make
import numpy as np
import torch


rng = np.random.default_rng(409)
hu, sp, q, gates = make(7,15984)
x = patches(hu,sp).reshape(-1,8)
obj = Fit(x.numpy(),q.numpy(),gates.numpy(),[.008,.005,.005,.004])
nodes = x[rng.choice(len(x),24)].numpy()
m = rng.normal(size=42)
f, df, dm = obj.eval(nodes,m)
errors=[]
for i in range(32):
    a,b = rng.normal(size=nodes.shape),rng.normal(size=m.shape)
    exact = (df*a).sum() + dm@b
    h=1e-6
    numeric=(obj.eval(nodes+h*a,m+h*b)[0]-obj.eval(nodes-h*a,m-h*b)[0])/(2*h)
    errors.append(abs(exact-numeric)/(1+abs(exact)))
print('gradient scaled max error',max(errors))
assert max(errors)<1.e-7
p = torch.repeat_interleave(gates,torch.tensor([24,12,6]),1)*torch.from_numpy(
        np.concatenate([expnorm(m[b]) for b in blocks]))
q.requires_grad_()
v=torch.from_numpy(R@nodes)[None]
answers=[]
for value, prior in [(v,p),(x[None],torch.full((1,len(x)),1/len(x),dtype=x.dtype))]:
    z,y,_=read(value,q,prior)
    j=torch.stack([torch.autograd.grad(z1.sum(),q,retain_graph=True)[0]
                   for z1 in y.T],1)
    answers.append([z,y[:,:3],y[:,3:],j])
metrics=[(u-w).square().mean().sqrt().item() for u,w in zip(*answers)]
print('reader absolute max error',max(abs(metrics-obj.eval(nodes,m,True))))
assert np.allclose(metrics,obj.eval(nodes,m,True),atol=1.e-12,rtol=0)
