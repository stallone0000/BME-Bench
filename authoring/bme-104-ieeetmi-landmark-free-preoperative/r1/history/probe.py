import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np, acquire as a
records=[]
for i in range(a.COUNT//a.STEPS):
    frames=a.series(i)
    vals=np.array([diag for _,_,diag in frames])
    print(i,vals.min(0),flush=True)
    records.extend(vals)
print(np.min(records,0),np.max(records,0))
