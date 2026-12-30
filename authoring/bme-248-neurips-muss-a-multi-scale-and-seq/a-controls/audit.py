import sys
sys.path[:0]=['/workspace','/tests']
import grader as g
import numpy as np
from itertools import permutations
import assay
from smoke import example
for h in (3,6):
    y,x=g._build_pose_tables(h)
    img=np.arange(1,1+h*h).reshape(h,h)
    for j in range(72):
        full=np.zeros((h+2,h+2),int)
        full[y[j],x[j]]=img
        assert np.array_equal(assay.register(img,j),full[1:-1,1:-1])
print("Both grid sizes agree with the acquisition rule for every pose.")
m,b,t=g.generate_batch(assay,g.REGIMES[-1],13515,N=12)
p=np.eye(16)[t['z']]
e=np.stack([t['z']!=np.roll(t['z'],-1,axis=d) for d in [1,2]],axis=-1).astype(float)
e[:,-1,:,0]=e[:,:,-1,1]=0
assert max(g.score_batch(b,t,(p,e,t['pose'])).values())<1.e-20
i=np.arange(12)
def probe(code):
    def out(batch):
        assay.profiles(m,batch['panel'])
        return p,e,code
    m.reconstruct=out
    return g.invoke_monitored(assay,m,b)[1]
assert not probe(t['pose'])
for perm in permutations(range(4)):
    rows=np.tile(perm,3)+4*(i//4)
    d=(rows-i)%4
    code=(t['pose']%72)+72*d[:,None]
    assert not probe(code)
    bad=code.copy()
    bad[0,2]=72*rows[1]
    assert probe(bad)==['RNA acquisition reused within strip']
    loss=g.score_batch(b,t,(p,e,code))
    assert loss['link_err']==loss['frame_err']==np.mean((t['pose']//72+i[:,None])%4 != rows[:,None]%4)
for value in [-1,288]:
    bad=t['pose'].copy()
    bad[0,0]=value
    assert probe(bad)==['acquisition code out of range']
wrong=t['pose'].copy()
wrong[2,2]^=1
loss=g.score_batch(b,t,(p,e,wrong))
assert loss['frame_err']==1/36 and loss['link_err']==0
print("Perfect reconstruction scores zero. All 24 permutations accepted. Duplicates and range violations rejected. Field and pose losses agree with decoded source rows.")

import torch
from layers import compute_peak_gene_dist
d=compute_peak_gene_dist(*map(torch.tensor,([[1,1,2,1]],[[30,10,23,13]],[[40,20,27,18]],[1],[38],[[False,False,False,True]])))
assert d.ravel().tolist()==[2.,18.,float('inf'),float('inf')]
print("interior endpoint, distal, trans and pad distance verified")
model,data,*_=g.generate_batch(assay,g.REGIMES[3],472,N=4)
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

# Relabel stacks independently and check equivariance on informative fields.
m,b,t=g.generate_batch(assay,g.REGIMES[0],214851,N=24)
rng=np.random.default_rng(45411)
perm=rng.random((6,4,3)).argsort(axis=1).reshape(24,3)+4*(np.arange(24)//4)[:,None]
relabel=b.copy()
relabel['rna']=b['rna'][perm,np.arange(3)]
p,e,c=m.reconstruct(b)
p2,e2,c2=m.reconstruct(relabel)
anchors=np.arange(24)[:,None]
r1=anchors//4*4+(c//72+anchors)%4
r2=anchors//4*4+(c2//72+anchors)%4
assert np.array_equal(perm[r2,np.arange(3)],r1)
assert np.array_equal(c%72,c2%72)
assert np.allclose(p,p2) and np.allclose(e,e2)
print("Independent reordering of each RNA stack preserved the physical correspondences, poses and output probabilities.")
