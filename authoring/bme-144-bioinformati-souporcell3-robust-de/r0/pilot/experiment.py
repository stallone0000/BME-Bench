import sys,time
sys.path[:0] = ['/tests','/workspace']
import numpy as np
from assay import generate,PANELS
from cluster import initialize
from bridge import project
from scipy.optimize import linear_sum_assignment
for i in range(len(PANELS)):
    t=time.monotonic()
    data,q,(g,x,y,*_) = generate(int(sys.argv[1]),i)
    guess=initialize(**data)
    z,stats=project(data,guess)
    k=len(g)
    table=np.zeros((k,k),int)
    np.add.at(table,(x[x==y],z[x==y]),1)
    p=linear_sum_assignment(-table)[1]
    recall=table[np.arange(k),p]/table.sum(1)
    print(i,round(time.monotonic()-t,2),round(recall.min(),3),round(recall.mean(),3),table.sum(0)[p],flush=True)
