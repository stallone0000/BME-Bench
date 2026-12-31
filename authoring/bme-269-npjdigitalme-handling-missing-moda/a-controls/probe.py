import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import torch
from backbone import MultimodalSurvivalLearner
from evaluate import audit,fit
from cohort import N,cohort
from survival import CoxLoss
torch.set_num_threads(2)
net=MultimodalSurvivalLearner()
data,x=cohort(379421,0,net)
s,drop=audit(net,x)
for m in range(3):
    z=x[N:].copy()
    z[:,m]=np.nan
    err=abs(net.scores(z)-drop[m]).max()
    print('withdrawal replay',m,err)
    assert err<1e-12
y=torch.from_numpy(x[:400,0])
y[:10,0]=torch.nan
capture=[]
hook=net.ms_models[0].mix.register_forward_hook(lambda m,i,o: capture.append(o[1]))
net.ms_models[0](y)
hook.remove()
A=capture[0]
mask=y.isnan()
assert (A[mask]==0).all() and (A.transpose(1,2)[mask]==0).all()
assert torch.allclose(A.sum(2)[~mask],torch.ones_like(A.sum(2)[~mask]))
print('bidirectional suppression',int(mask.sum()))
for m in range(3):
    old=net.ms_models[m].mix.linear_o.weight.data.clone()
    net.ms_models[m].mix.linear_o.weight.data.zero_()
    diff=abs(net.scores(x)-s).mean()
    print('mean index effect removing branch context',m,diff)
    assert diff>1e-3
    net.ms_models[m].mix.linear_o.weight.data.copy_(old)
b,h=fit(s[:N],data[-1])
c,k=CoxLoss().calibrate(s[:N],data[-1])
print('tied event calibration',abs(b-c),abs(h-k).max())
assert abs(b-c)<1e-6 and abs(h-k).max()<1e-6
