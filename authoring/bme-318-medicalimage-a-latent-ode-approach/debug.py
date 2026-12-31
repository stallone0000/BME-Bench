import sys,time,resource
import numpy as np
from cohort import cohort, COUNT
from assess import metrics
from estimate import recover
start=time.time()
np.set_printoptions(precision=6,suppress=True)
allrows=[]
for i,(case,clean,clock) in enumerate(cohort(int(sys.argv[1]))):
    z,pc=recover(case)
    row,ok=metrics(case,clean,clock,z,pc)
    if not ok: print('invalid',i,pc)
    allrows.append(row)
    if (i+1)%COUNT==0:
        print(i, np.mean(allrows[-COUNT:],0), time.time()-start,flush=True)
print('pool',np.mean(allrows,0),resource.getrusage(0).ru_maxrss)
