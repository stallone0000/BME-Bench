import sys,types
sys.path[:0]=['/solution','/tests']
import numpy as np, stress, estimator
from verify_b import _decode_and_score
src=open('/solution/estimator.py').read()
models=[]
for e in [
    'wr = 1/(rvar + .16*(r-s[:,None])**2)',
    'wr = 1/(rvar + 5*rvar**2 + .16*(r-s[:,None])**2)',
    'wr = 1/(rvar + 10*rvar**2 + .32*(r-s[:,None])**2)',
    'wr = 1/(rvar + 20*rvar**2 + .32*(r-s[:,None])**2)',
    'wr = 1/(rvar*np.exp(np.clip(2*(r-s[:,None]),-1,1)) + 5*rvar**2 + .16*(r-s[:,None])**2)',
    'wr = 1/(rvar*np.exp(np.clip(2*(r-s[:,None]),0,2)) + 5*rvar**2 + .16*(r-s[:,None])**2)',
    'wr = 1/(rvar + 5*rvar**2 + .16*(r-s[:,None])**2)\n        wr /= 1 + 3*np.maximum(0, r-s[:,None])**2'
]:
    mod=types.ModuleType('tmp')
    exec(src.replace('wr = 1/(rvar + .16*(r-s[:,None])**2)',e),mod.__dict__)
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
