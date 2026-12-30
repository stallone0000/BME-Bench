import time,sys,numpy as np
from phantoms import *
from evaluate import score
from pipeline import analyze
rows=[]
t=time.time()
for i in range(len(REGIMES)):
    row=[]
    for j in range(int(sys.argv[1])):
        data=sample(i,j,8216)
        row.append(score(data,analyze(**data)))
    rows.append(np.mean(row,0))
    print(i,np.sqrt(rows[-1]),round(time.time()-t,3),flush=True)
print('all',np.sqrt(np.mean(rows,0)),flush=True)
