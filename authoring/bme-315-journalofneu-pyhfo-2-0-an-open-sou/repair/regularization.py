import sys
sys.path[:0]=['/workspace','/suite']
import numpy as np
import frontend,utils_feature
import phantom
from scipy.special import expit,logit
params=[(0,0),(.12,3),(.15,4),(.2,4),(.12,2),(.08,2.5),(.1,3.5)]
for seed in [317405,1120930608]:
    all_scores=[]
    for i in [11,9,1,3,8,7,0,4,5,6,10,2]:
        rng = np.random.default_rng([seed,i])
        rows = [phantom.block(rng,phantom.PROFILES[i]) for _ in range(8)]
        raw,band,real,spk,edges,target = map(np.concatenate,zip(*rows))
        f = frontend.detector().resolve(raw,band)
        a,b,c = f['contacts']
        out=utils_feature.review(f)
        inv=a.conj()/(abs(a)**2+4)
        adj,far=b*inv,c*inv
        mismatch=np.maximum(np.hypot(abs(adj+.32),abs(far))-.32,0)
        z=logit(out[:,0])-.12+3*mismatch
        scores=[]
        for offset,penalty in params:
            p=expit(z+offset-penalty*mismatch)
            scores.append([np.mean((1-p[real])**2)**.5,np.mean(p[~real]**2)**.5,.5*((p[real]<.5).mean()+(p[~real]>=.5).mean())])
        src=np.mean(np.minimum(1.5,np.linalg.norm(out[real,4:]-target[real],axis=1)/np.linalg.norm(target[real],axis=1)))
        all_scores.append((i,scores))
        print(seed,i,round(src,5),' '.join('/'.join(f'{x:.3f}' for x in row) for row in scores),flush=True)
    arr=np.array([x[1] for x in sorted(all_scores)])
    for k,v in enumerate(params):
        row=arr[:,k]
        print(seed,v,'rms/stdmax/stressmax',np.sqrt((row**2).mean(0)),row[[0,1,2,5,6,10]].max(0),row[[3,4,7,8,9,11]].max(0),flush=True)
