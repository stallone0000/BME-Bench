import sys,time
sys.path.extend(['/tests','/workspace'])
import numpy as np
from phantom import case
from pipeline import solve,decode
from metrics import errors
t = time.time()
print('start')
np.set_printoptions(precision=5)
scores=[]
from threadpoolctl import threadpool_limits
import scipy.linalg, readout
threadpool_limits(limits=1)
for i in range(12):
    rows=[]
    for j in range(int(sys.argv[1])):
        data,ht,bt=case(2718,i,j)
        h,b=solve(data)
        rows.append(errors(data,h,b,ht,bt,decode))
    scores.append(np.mean(rows,0))
    print(i,scores[-1],round(time.time()-t,3),flush=True)
print('mean',np.mean(scores,0),'max',np.max(scores,0))
