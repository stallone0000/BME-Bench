import sys
sys.path[:0] = ['/tests','/workspace']
from grade import LOW,HIGH
from phantom import trial, scores, PROFILES, L, K
from fmcg.fitting.inverse_solver import InverseSolver
from fmcg.fitting.field_model import ForwardModel
import numpy as np, torch
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
peak=np.zeros(4)
for g in range(len(PROFILES)):
    inputs,truth=trial(520641,g,0)
    s,mask,noise,field=inputs
    r,m,p,A=truth
    assert (r>=LOW).all() and (r<=HIGH).all()
    inv=InverseSolver(s,mask,noise)
    B=inv.lead(r)
    f=ForwardModel(torch.as_tensor(s/1000))
    C=f.forward_linear(torch.as_tensor(r/1000),as_numpy=True)*1.e-3
    clean = m.reshape(K,L,6) @ B.transpose(0,2,1)
    temporal = f.forward_temporal(torch.as_tensor(m.reshape(-1,2,3)*1.e-9),
                     torch.as_tensor(np.repeat(r,L,0)/1000)).numpy()[:,mask]*1.e6
    diff = [abs(B-A[:,mask.ravel()]).max(),abs(clean.reshape(temporal.shape)-temporal).max(),
            abs(inv.initialize_parameters(r,clean)-m.reshape(K,L,6)).max(),
            abs(scores(inputs,truth,r,m,C)).max()]
    peak=np.maximum(peak,diff)
    assert np.allclose(scores(inputs,truth,r,m*1.1,C)[[1,2,3,5]],.1)
    assert scores(inputs,truth,r,m[:,:,::-1],C)[1]>1.
print('max absolute errors',peak)
assert max(peak)<1.e-8
