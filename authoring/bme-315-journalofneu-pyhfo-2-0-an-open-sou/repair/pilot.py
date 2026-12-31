import sys
sys.path[:0]=['/workspace','/suite']
import numpy as np
import frontend,utils_feature
import phantom
from scipy.special import expit,logit
for i in [11,9,1,3,8,7,0,4,5,6,10,2]:
    rng = np.random.default_rng([317405,i])
    rows = [phantom.block(rng,phantom.PROFILES[i]) for _ in range(8)]
    raw,band,real,spk,edges,target = map(np.concatenate,zip(*rows))
    f = frontend.detector().resolve(raw,band)
    m=f['center'].ravel()
    a,b,c = f['contacts']
    out=utils_feature.review(f)
    inv=a.conj()/(abs(a)**2+4)
    adj,far=b*inv,c*inv
    ratio=f['ratio'];width=f['width'].ravel()
    z=logit(out[:,0])
    # Account for uncertain waveform and weak phase evidence under interference
    discrepancy=np.hypot(adj.imag,far.imag)
    models=[z,z/(1+.7*discrepancy),z-.8*np.maximum(discrepancy-.12,0),z-2*np.maximum(abs(adj.imag)-.15,0),z-4*np.maximum(ratio-.95,0),z-2*np.maximum(abs(far)-.2,0),z-2*np.maximum(abs(adj+.32)-.22,0),z-3*np.maximum(abs(adj+ .32)-.2,0)+.2,z-2*np.maximum(abs(adj+ .32)-.25,0)+.1]
    scores=[]
    for v in models:
        p=expit(v)
        scores.append([np.mean((1-p[real])**2)**.5,np.mean(p[~real]**2)**.5,.5*((v[real]<0).mean()+(v[~real]>=0).mean())])
    print(i,' '.join('/'.join(f'{x:.3f}' for x in row) for row in scores),flush=True)
