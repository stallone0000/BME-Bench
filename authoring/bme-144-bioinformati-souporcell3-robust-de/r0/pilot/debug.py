import sys
sys.path[:0] = ['/tests','/workspace']
import numpy as np
from assay import generate,PANELS
from cluster import initialize
from bridge import project
from scipy.optimize import linear_sum_assignment
for seed in map(int,sys.argv[1:]):
 for i in range(len(PANELS)):
    data,q,(g,x,y,*_) = generate(seed,i)
    guess=initialize(**data)
    z,stats=project(data,guess)
    k=len(g)
    table=np.zeros((k,k),int)
    np.add.at(table,(x[x==y],z[x==y]),1)
    p=linear_sum_assignment(-table)[1]
    recall=table[np.arange(k),p]/table.sum(1)
    if min(recall)<.9:
        print(seed,i,min(recall),table.sum(0)[p],[(j,list(enumerate(row))) for j,row in enumerate(table[:,p]) if max(row)!=sum(row) or row[j]==0][:2],flush=True)
    else:
        print(seed,i,round(min(recall),3),flush=True)
