import sys, copy, torch,numpy as np
sys.path[:0]=['/workspace','/tests','/ctrl']
from cohorts import cohort
from truth import trajectory,score,models
from models.replay import ReplayEncoder
from dataset.replay import path
from dataset.snapshot import ReplayBank
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
for i in range(12):
    data=cohort(i)
    demo,x,y,d=data
    k=int(d.max())
    state,ref=trajectory(i,data)
    net=(ReplayEncoder(1,3,6,10).double().eval(),*models(k)[1:])
    for m,sd in zip(net,state):
        m.load_state_dict(sd)
    bank=ReplayBank(net[0].responses(*net[1:],*data),net,demo,x)
    err=ratio=0
    for t,(a,bs) in enumerate(path(bank,d.numpy(),y.numpy())):
        for b,r in zip(bs,ref[t][0]):
            err=max(err,abs(b-r).max())
            if t==0: ratio=max(ratio,(abs(b-r)/(2e-9+2e-8*abs(r))).max())
    print(i,len(d),err,ratio,flush=True)
