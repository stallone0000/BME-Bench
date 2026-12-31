import sys
sys.path.insert(0,'/workspace')
import torch
import numpy as np
from clinical_ts.models.s42 import cauchy_conj
from probe import frozen,measure
torch.manual_seed(1234)
v=torch.randn(3,2,24,4,dtype=torch.complex128)
w=-torch.rand(24,4,dtype=torch.float64)+1j*torch.rand(24,4,dtype=torch.float64)
z=1j*torch.linspace(-10.,10.,126,dtype=torch.float64)
ref=2*((z*v.real[...,None]-(v*w.conj()).real[...,None])/((z-w[...,None])*(z-w.conj()[...,None]))).sum(-2)
delta=(ref-cauchy_conj(v,z,w)).abs().max()
print('paired partial fraction error',float(delta))
assert torch.allclose(ref,cauchy_conj(v,z,w),atol=1e-10,rtol=1e-10)
net=frozen()
print('frozen parameter count',sum(x.numel() for x in net.parameters()))
print('trainable',sum(x.numel() for x in net.parameters() if x.requires_grad))
seen=[]
def trace(m,args,y):
    seen.append([m.__class__.__name__,list(args[0].shape)])
for m in net.modules():
    if m.__class__.__name__ in ('S4','LearnableQueryAttentionPool1d'):
        m.register_forward_hook(trace)
arr=np.random.default_rng(202).normal(0,.14,(2,1000,12))
results=measure(net,arr)
assert len(seen)==5 and results.shape==(2,5)
print('call sequence and input sizes',seen)
