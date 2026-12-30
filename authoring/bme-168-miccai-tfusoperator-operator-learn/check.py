import numpy as np
import torch, time
import cases, bank
from inverse import recover
net=bank.load()
rng=np.random.default_rng(8581)
for j in range(36):
    t=time.time()
    c,args,K,d,a,v=cases.make(net,rng,j%12)
    b=time.time()
    u,w=recover(c,K)
    print(j,'time %.3f %.3f'%(b-t,time.time()-b), np.round([np.linalg.norm(d-u)/4,np.linalg.norm(w-a)/4],6),flush=True)
