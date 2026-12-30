import sys,resource,time
sys.path[:0]=['/workspace','/tests']
from pipeline import call
from phantom import sample, PANELS
from metrics import score,rates
import numpy as np
start=time.monotonic()
counts=[]
for i,p in enumerate(PANELS):
    data,truth,shared=sample(int(sys.argv[1])+i,p)
    ans=call(data)
    c=score(truth,shared,ans)
    counts.append(c)
    print(i,rates(c).round(5),c[:,1],round(time.monotonic()-start,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
print('pool',rates(np.sum(counts,axis=0)))
