import sys,time
sys.path[:0]=['/workspace','/tests']
import numpy as np, torch
from phantom import sample
from metrics import check
np.set_printoptions(precision=8,suppress=True)
torch.manual_seed(0)
torch.set_grad_enabled(False)
s=time.monotonic()
for seed in (34911,1889936109,1747798898):
    for i in range(12):
        group=[]
        for j in range(26,36):
            args,truth=sample(seed,i,j)
            group.append(check(truth[-1].recover(*args),args,truth))
        print(seed,i,np.sqrt(np.mean(group,0)),round(time.monotonic()-s,2),flush=True)
