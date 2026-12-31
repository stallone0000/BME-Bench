import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.extend(['/tests','/solution'])
import inverse
import numpy as np
from grade import cohort,strain
for seed in [6485192,256973,1157819851,15261234,5432143]:
    rows=[]
    for i in range(12):
        a,u=cohort(seed,i)
        p=inverse.estimate(a)
        S,T,C=strain(a,p),strain(a,u),strain(a,a['meanU'])
        d=abs(T-C)
        e=abs(S-C)
        dat=[np.sqrt(np.mean(np.sum((p-u)**2,axis=2))),np.sqrt(np.mean((S-T)**2))]
        for mask,diff in [(d>=.075,d-e),(d>=.05,d-e),(d<=.02,e-d)]:
            ex=np.maximum(diff[mask],0)
            dat.extend([np.sqrt(np.mean(ex**2)),np.mean(ex)])
        rows.append(dat)
    print(seed, np.round(np.mean(rows,axis=0),7),np.round(np.max(rows,axis=0),7),flush=True)
