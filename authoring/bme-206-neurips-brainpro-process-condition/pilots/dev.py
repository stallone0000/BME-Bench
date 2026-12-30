import sys, time, resource
sys.path[:0]=['/workspace','/tests']
import numpy as np, torch
from phantom import sample
from metrics import check
np.set_printoptions(precision=6,suppress=True)
torch.manual_seed(0)
torch.set_grad_enabled(False)
all_scores=[]
s=time.monotonic()
for i in range(12):
    group=[]
    for j in range(int(sys.argv[1])):
        args, truth = sample(34911,i,j)
        z = truth[-1].recover(*args)
        group.append(check(z,args,truth))
    all_scores.append(np.mean(group,0))
    print(i,np.sqrt(all_scores[-1]),round(time.monotonic()-s,2),flush=True)
print('pool',np.sqrt(np.mean(all_scores,0)),resource.getrusage(0).ru_maxrss)
