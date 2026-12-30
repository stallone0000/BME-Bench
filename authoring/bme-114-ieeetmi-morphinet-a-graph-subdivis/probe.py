import time
import numpy as np
from metrics import *
from phantom import case, CASES
from driver import run
import sys
np.set_printoptions(precision=5, suppress=True)
start=time.time()
out=[]
for k in range(len(CASES)):
    data, truth=case(k)
    c,d=(truth[:,:n],truth) if 'truth' in sys.argv else run(data)
    a=safety(data['xyz'][:n],c,low)
    b=safety(data['xyz'],d,high)
    r=scores(data,truth,c,d)
    out.append(r)
    print(k, r, np.round([min(a[0],b[0]), max(a[1],b[1]),max(a[2],b[2])],4), flush=True)
print('mean', np.mean(out,0),'max',np.max(out,0),'seconds',time.time()-start)
