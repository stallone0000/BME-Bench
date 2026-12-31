import sys
sys.path[:0]=['/tests','/workspace']
from phantom_b import *
from estimator import prepare,estimate
from model import GaussianBranchDisentangler as Branch
import torch
for seed in [874187,391856]:
 d=generate_cohort(suite(seed-4)[4])
 x,m,cal,c,s=[d[k] for k in ['query_eeg','query_maps','cal','query_C','query_S']]
 out=prepare(x,m,cal)
 y,z=Branch(6,num_transition_components=2,remove_gate_init=6).eval().decode(*[torch.tensor(o,dtype=torch.float32) for o in out])
 error=y.numpy()-c
 mask=c<-.35
 a=np.where(mask,error,0)
 print(seed,mask.sum(),np.quantile(a[mask],[0,.001,.1,.5,.9,.99,.999,1]),np.sum(a*a),np.sum(a[a>.45]**2),flush=True)
 raw,v=estimate(x,m)
 for i,j,k in zip(*np.unravel_index(np.argsort(abs(a).ravel())[-6:],a.shape)):
    print(i,j,k, np.round([a[i,j,k],c[i,j,k],s[i,k],raw[i,j,k],v[i,j,k]],4))
