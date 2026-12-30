import sys,time,resource
sys.path[:0]=['/workspace','/tests']
from phantom import make
from measure import measure
from run import reconstruct
import numpy as np
import torch
torch.set_num_threads(1)
seed,n=map(int,sys.argv[1:])
st=time.time()
allrows=[]
for j in range(12):
    rows=[]
    for i in range(n):
        args=make(seed,j,i)
        p=args[0]
        out=reconstruct(p)
        rows.append(measure(out,*args))
    allrows.append(np.mean(rows,axis=0))
    print(j,allrows[-1],round(time.time()-st,2),flush=True)
print("pooled",np.mean(allrows,axis=0),"max",np.max(allrows,axis=0),resource.getrusage(0).ru_maxrss)
