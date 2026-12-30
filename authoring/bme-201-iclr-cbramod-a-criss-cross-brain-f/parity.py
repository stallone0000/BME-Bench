import sys
sys.path[:0]=['/workspace','/src']
import torch
from models.cbramod import CBraMod
from bench import sensor
torch.set_num_threads(1)
ours=sensor(540)
torch.manual_seed(540)
theirs=CBraMod(n_layer=2).eval().requires_grad_(False)
x=torch.randn(1,16,5,200,requires_grad=True)
mask=torch.rand(x.shape[:3])<.45
w=torch.randn_like(x)*mask[...,None]
def fg(model):
 y=model(x,mask)
 return y,torch.autograd.grad(y,x,w)[0]
print('max forward and input gradient errors',[(p-q).abs().max().item() for p,q in zip(fg(ours),fg(theirs))])
print('equal state',all(torch.equal(a,theirs.state_dict()[k]) for k,a in ours.state_dict().items()))
