import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import torch
import assay,phantom
from layers import compute_peak_gene_dist
from encoder import PanelGEXModel
h=6
world=np.arange(1,65).reshape(8,8)
for j in range(72):
    turn,step=divmod(j,9)
    y,x=divmod(step,3)
    r=np.rot90(world[y:y+h,x:x+h],(-turn)%4)
    if turn>=4:
        r=r[:,::-1]
    moved=assay.register(r,j)
    for u,v in np.ndindex(h,h):
        i,l=u+1-y,v+1-x
        expected=world[u+1,v+1] if 0<=i<h and 0<=l<h else 0
        assert moved[u,v]==expected
print("72 scan poses checked on 2592 coordinates")
d=compute_peak_gene_dist(*map(torch.tensor,([[1,1,2,1]],[[30,10,23,13]],[[40,20,27,18]],[1],[38],[[False,False,False,True]])))
assert d.ravel().tolist()==[2.,18.,float('inf'),float('inf')]
print("interior endpoint, distal, trans and pad distance verified")
model,data,*_=phantom.make(472,1,n=4)
calls=[]
for name,mod in model.named_modules():
    if mod.__class__.__name__ in ('GaussianRBF','PeakGeneDistanceBias','PeakSelfAttnLayer','PeakGeneLayer','CrossAttentionWithBias','PoissonCountHead'):
        mod.register_forward_hook(lambda m,i,o:calls.append(m.__class__.__name__))
a,r=assay.profiles(model,data['panel'])
print(calls)
assert calls.count('CrossAttentionWithBias')==4 and calls.count('PeakGeneLayer')==2
assert np.allclose(a.sum(1),1) and np.allclose(r.sum(1),1)
assert (a>0).all() and (r>0).all()
print("rates",a.shape,r.shape,"smallest gene SD",r.std(0).min())
