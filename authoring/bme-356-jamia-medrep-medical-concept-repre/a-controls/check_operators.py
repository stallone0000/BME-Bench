"""Independent algebra and path checks, outside the grading run."""
import sys
from collections import Counter
sys.path[:0]=['/workspace','/tests']
import numpy as np
import torch
from phantom import sample
from pipeline import run,validate
from align import match,orders
from scipy.special import softmax
from graph_model import Model

rng = np.random.default_rng(128)
z = rng.normal(size=(3,10,10))
mask = np.zeros_like(z,dtype=bool)
mask[:,2:,1:9] = True
p = match(z,mask)
check = np.zeros_like(z)
for i in range(len(p)):
    seq = orders(8)+1
    prob = softmax(z[i,np.arange(2,10),seq].sum(1))
    for j,v in enumerate(seq.T):
        check[i,j+2] = np.bincount(v,weights=prob,minlength=10)
assert np.allclose(p,check,atol=1e-12,rtol=0)
print('assignment error',abs(p-check).max())

torch.manual_seed(9)
model = Model(dict(num_hidden=24,num_proj_hidden=24,tau=.5, activation='prelu',
                   base_model='GCNConv',num_layers=2)).double()
x,y = torch.randn(2,32,24,dtype=torch.float64)
assert torch.allclose(model.loss(x,y),model.loss(x,y,batch_size=7),atol=1e-12,rtol=0)
print('loss check',model.loss(x,y).item())
calls = Counter()
def profile(frame,event,arg):
    if event=='call' and frame.f_code.co_filename.startswith('/workspace/'):
        calls[frame.f_code.co_qualname] += 1

obs,truth=sample(89073,4)
sys.setprofile(profile)
prob = run(obs)
sys.setprofile(None)
validate(prob,obs['pins'])
for name in ('Encoder.forward','Model.loss','Model.kl_loss','EhrEmbeddings.forward','summarize','crosswalk'):
    print(name,calls[name])
    assert calls[name]>0
print('anchor check OK')
