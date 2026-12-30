import sys
sys.path.extend(['/tests','/workspace'])
import numpy as np
import torch
from model import Monitor
import verify_monitor as v

torch.manual_seed(0)
np.random.seed(0)
m = Monitor().eval()
f = m.fusion
route = f.encoder.ffn_layer
counts = {}
def hook(name):
    def tick(module, inputs, outputs):
        counts[name] = counts.get(name,0)+1
    return tick

for name, obj in [('embedding',f.encoder.embedding),('dispatch',route),('shared',route.shared_expert),('spectrum',f.img_encoder),('attention',f.cross_attn),('head',f.classifiers[0])]:
    obj.register_forward_hook(hook(name))
_,_,seed,cfg = v.REGIMES[0]
s,r,y,noise,*_ = v.generate_shift(cfg,seed+470000)
args = (y,r,noise)
with torch.inference_mode():
    x,a,d,p = m(*args)
    print(counts)
    assert all(counts[name]==1 for name in ('embedding','dispatch','shared','spectrum','attention','head'))
    A,D = v.ref_A(s),v.ref_D(s)
    print("shapes",x.shape,a.shape,d.shape,p.shape)
    for name,left,right in [('temporal',A,d),('spectral',a,D)]:
        q = f(torch.Tensor(left),torch.Tensor(right)).numpy()
        print(name,np.mean(abs(q-p)))
        assert np.mean(abs(q-p))>0
