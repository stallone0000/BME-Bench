import sys,time
sys.path[:0]=['/workspace','/tests']
import numpy as np, torch
from acquire import sample,score
from prior import frozen
from diffusion import reconstruct
torch.set_num_threads(1)
import threadpoolctl
threadpoolctl.threadpool_limits(1)
net=frozen()
start=time.time()
for k in range(12):
    l=[]
    for j in range(int(sys.argv[1])):
        q,ref=sample(33119,k,j)
        vol,d=reconstruct(net,**{k:torch.from_numpy(v) for k,v in q.items()})
        l.append(score(ref,vol.numpy(),d.numpy()))
    print(k,np.array(l).mean(0),time.time()-start,flush=True)
