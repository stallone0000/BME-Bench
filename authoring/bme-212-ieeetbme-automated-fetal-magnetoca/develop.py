import numpy as np, sys, time
sys.path[:0]=['/workspace','/tests']
from phantom import *
from reconstruct import reconstruct
start=time.monotonic()
all=[]
for g in range(12):
    values=[]
    for j in range(int(sys.argv[1])):
        inp,truth=trial(int(sys.argv[2]),g,j)
        pos,vec=reconstruct(*inp)
        values.append(scores(inp,truth,pos,vec))
    print(g,np.round(np.mean(values,0),5),np.round(np.max(values,0),4),round(time.monotonic()-start,2),flush=True)
    all.append(values)
print("mean",np.mean(all,(0,1)), "max",np.mean(all,1).max(0))
