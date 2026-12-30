import sys,time
sys.path[:0]=['/workspace','/tests']
from suite import *
from engine import reconstruct
import resource
start = time.time()
m = []
for i in range(len(CASES)):
    scan,truth = make(i)
    x,p = reconstruct(scan)
    a = metrics(scan,truth,x,p)
    m.append(a)
    print(i,a,abs(x).max(),round(time.time()-start,3),flush=True)
print(np.mean(m,0),np.max(m,0),resource.getrusage(0).ru_maxrss)
