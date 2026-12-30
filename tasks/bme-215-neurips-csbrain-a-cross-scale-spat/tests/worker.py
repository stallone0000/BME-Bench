"""Candidate process receives only measurement tensors and conformance probes."""
import os, sys
import torch
notify = sys.stdout
sys.stdout = sys.stderr

torch.set_num_threads(2)
torch.manual_seed(10)
sys.path.insert(0,'/workspace')
from recorder import calibrated
m=calibrated()

def run(request):
    kind,args=request
    if kind=='check':
        x,mask,v=args
        x.requires_grad_()
        out=m(x,mask)
        g=torch.autograd.grad((out*v).sum(),x)[0]
        return out,g
    calls=[]
    def observe(module,inputs,output):
        calls.append(id(module))
    path=[m,m.patch_embedding,m.TemEmbedEEGLayer,m.BrainEmbedEEGLayer,*m.encoder.layers,m.proj_out]
    hooks=[module.register_forward_hook(observe) for module in path]
    x,z=m.recover(*args)
    for h in hooks: h.remove()
    if set(calls)!={id(module) for module in path}:
        raise ValueError("Recorder path incomplete")
    return x,z

for line in sys.stdin:
    name=line.strip()
    result=run(torch.load(name,weights_only=True))
    torch.save(tuple(v.detach().clone() for v in result),name)
    print('done',flush=True,file=notify)
