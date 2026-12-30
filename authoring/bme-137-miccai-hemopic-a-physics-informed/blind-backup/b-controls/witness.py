from experiment import batch
from pipeline import report
import numpy as np
for i in (8,11):
    for j in range(5):
        d,(a,p,c,m)=batch(i,j)
        r=report(d)
        diff=r['parameters']-p
        error=d['dt']*abs(diff[...,4]+d['lag']*diff[...,5])
        k=np.unravel_index(error.argmax(),error.shape)
        print(i+1,j+1,float(error.mean()),float(error.max()),int((error>.5).sum()),float(error[error>.5].sum()/error.sum()),tuple(map(int,k)),int(d['lag'][k]),p[k][4:6].tolist(),r['parameters'][k][4:6].tolist())
