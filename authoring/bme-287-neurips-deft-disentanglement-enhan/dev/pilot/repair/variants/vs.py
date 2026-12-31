import sys,types
sys.path[:0]=['/solution','/tests']
import numpy as np, stress, estimator
from verify_b import _decode_and_score
src=open('/solution/estimator.py').read()
models=[]
for e in ['vs = 1/wr.sum(1)','vs = 1.5/wr.sum(1)','vs = (1+8*rvar.min(1))/wr.sum(1)','vs = (1+30*rvar.min(1))/wr.sum(1)','vs = (1+12*np.median(rvar,1))/wr.sum(1)']:
    mod=types.ModuleType('tmp')
    exec(src.replace('vs = 1/wr.sum(1)',e),mod.__dict__)
    models.append(mod)
for seed in [98432029,8192,98432027,98432028]:
 for ii in [6,11,10]:
    d=stress.generate_cohort(stress.specs(seed)[ii])
    x,y=d['query_C'],d['query_S']
    args=d['query_eeg'],d['query_maps'],d['cal']
    z,v=estimator.estimate(*args[:2])
    row=[]
    for mod in models:
        mod.estimate=lambda *a:(z,v)
        out=mod.prepare(*args)
        row.append(np.sqrt(np.mean((out[1]-y)**2)))
    print(seed,ii,np.round(row,5),flush=True)
