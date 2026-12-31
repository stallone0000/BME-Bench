import numpy as np
import torch
from recorder import LABELS
from metrics import scores

torch.set_num_threads(1)
r = np.random.default_rng(349)
ref = r.normal(size=(1,19,5,200)).astype('float32')
mask = r.random(ref.shape[:3]) < .6
est = ref.copy()
est[mask] += r.normal(size=est[mask].shape)*.1
target = ref[..., :16].copy()
z = target+r.normal(size=target.shape).astype('float32')*.05
measured = scores(*(torch.tensor(v) for v in (est,z,ref,target,mask)))

def projections(x,packet):
    x=x.astype(float)
    w=x[mask]
    d=w[:,1:]-w[:,:-1]
    basis=np.exp(2j*np.pi*np.outer(np.arange(200),np.arange(8,31))/200)
    s=abs(w@basis)
    pairs=[]
    for chain in ['Fp1 F7 T3 T5 O1','Fp2 F8 T4 T6 O2','Fp1 F3 C3 P3 O1','Fp2 F4 C4 P4 O2','Fz Cz Pz']:
        path=list(map(LABELS.index,chain.split()))
        for i,j in zip(path,path[1:]):
            for p in range(5):
                if mask[0,i,p] or mask[0,j,p]:
                    pairs.append(x[0,i,p]-x[0,j,p])
    return w,d,s,np.stack(pairs),packet.astype(float)
actual=[]
for k,(a,b) in enumerate(zip(projections(est,z),projections(ref,target))):
    actual.append((np.mean((a-b)**2)/np.mean(b**2))**(.5 if k in [1,4] else 1))
np.testing.assert_allclose(actual,measured,rtol=1e-11,atol=1e-13)
print('Independent metrics agree', actual)
