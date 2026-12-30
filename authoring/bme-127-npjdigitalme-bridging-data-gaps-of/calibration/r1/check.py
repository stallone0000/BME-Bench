import sys, copy
sys.path[:0]=['/workspace','/tests']
import bank, prefix
import torch
import numpy as np
from models.replay import ReplayEncoder
from dataset.snapshot import ReplayBank
from dataset.replay import path

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
for i in (0,4,8,11):
    _,_,data,nets=bank.cohort(i)
    a=prefix.trajectory(data,copy.deepcopy(nets))
    b=bank.trajectory(data,copy.deepcopy(nets))
    demo,x,y,d=data
    enc=ReplayEncoder(1,3,6,10).double().eval()
    enc.load_state_dict(nets[0].state_dict())
    obs=enc.responses(*nets[1:],*data)
    c=list(path(ReplayBank(obs,(enc,*nets[1:]),demo,x),d.numpy(),y.numpy()))
    for label,history in [('reference',a),('solution',c)]:
        errors=np.array([[np.max(np.abs(r-s)) for r,s in zip(v[1],u[1])] for u,v in zip(b,history)])
        assert errors.shape == (4,4) and errors.max()<2.e-9 and all(np.array_equal(u[0],v[0]) for u,v in zip(b,history))
        print(i,label,errors.max(1).tolist())
