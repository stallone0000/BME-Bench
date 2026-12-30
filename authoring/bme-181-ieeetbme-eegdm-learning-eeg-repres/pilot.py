import sys,time,os
sys.path[:0]=['/workspace','/tests']
import numpy as np
from engine import schedule, reverse
from model import PCAEmbedder
from regimes import sample_record,build_regime_spec,score_record,scored,REGIME_NAMES
proc = schedule()
codec = PCAEmbedder(200,512,20)
seed=int(os.environ['SUITE_SEED'])
t0=time.monotonic()
for r in range(len(REGIME_NAMES)):
    rng=np.random.default_rng(seed + r * 1009)
    res=[]
    for j in range(48):
        spec,t=scored(rng,r,j)
        y,x,truth=sample_record(rng,spec,proc,t)
        code=codec.encode_views(spec,y)
        eps,(S,L,H)=proc.condition(spec,code,x,t)
        z=reverse(proc,x,t,eps)
        res.append(list(score_record(spec,truth,z,eps,S,L,H).values()))
        if j%12==11: print(j,np.mean(res,axis=0)**[.5,.5,.5,.5,1],flush=True)
        if j==0: print('first',r,time.monotonic()-t0,H.sum((1,2)).min(),res[-1],flush=True)
    print(REGIME_NAMES[r],time.monotonic()-t0,np.mean(res,axis=0)**[.5,.5,.5,.5,1],flush=True)
