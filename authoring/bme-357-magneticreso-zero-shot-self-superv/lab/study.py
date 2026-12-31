import sys, time
sys.path[:0]=['/workspace','/tests']
import numpy as np
from scans import scan,CONFIG
from recon.pipeline import reconstruct
from measure import measures
import torch
torch.set_num_threads(2)
scores=[]
for i in range(len(CONFIG)):
    group=[]
    for repeat in range(3):
        args,truth=scan(i,int(sys.argv[1])+repeat)
        out=reconstruct(*args)
        a,b=abs(out[0]),abs(truth[0])
        projection=np.maximum(a.max(2)-b.max(2),0)
        metrics=measures(out,args,truth)
        alt=[np.sqrt(np.mean(projection**2)),np.linalg.norm(projection)/np.linalg.norm(b.max(2))]
        group.append([*metrics,*alt])
    scores.append(np.mean(group,0))
    print(i+1,np.round(scores[-1],7),flush=True)
print(np.mean(scores,0),np.max(scores,0))
