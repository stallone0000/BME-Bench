import sys
sys.path.extend(['/tests','/workspace'])
import numpy as np
import torch
from model import Monitor
from phantom import generate
from reference import views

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
args, (s,_,_) = generate(1,820735)
with torch.inference_mode():
    x,a,d,p = m(*args)
    print(counts)
    assert all(counts[name]==1 for name in ('embedding','dispatch','shared','spectrum','attention','head'))
    A,D,P = views(s)
    print("shapes",x.shape,a.shape,d.shape,p.shape)
    for name,left,right in [('temporal',A,d),('spectral',a,D)]:
        q = f(torch.Tensor(left),torch.Tensor(right)).numpy()
        print(name,np.mean(abs(q-p)))
        assert np.mean(abs(q-p))>0
