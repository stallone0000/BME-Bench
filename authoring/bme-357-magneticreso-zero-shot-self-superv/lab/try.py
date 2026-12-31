import sys,time
sys.path[:0]=['/workspace','/tests']
import numpy as np
from scans import scan
from measure import measures
from recon.pipeline import reconstruct,features
import torch
torch.set_num_threads(2)
scores=[]
for i in range(int(sys.argv[1])):
    args,truth=scan(i,1357)
    t=time.time()
    if len(sys.argv)>2:
        p,b=features(*args)
        res=(b[-1],p)
    else:
        res=reconstruct(*args)
    scores.append(measures(res,args,truth))
    print(i, np.round(scores[-1],5),round(time.time()-t,3),flush=True)
print(np.mean(scores,0),np.max(scores,0))
