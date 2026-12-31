import sys
sys.path[:0]=['/workspace','/suite']
import numpy as np
import frontend,utils_feature
import phantom
for i in [1,9,11,8,7,0,3,4,5,6,10,2]:
    rng = np.random.default_rng([317405,i])
    rows = [phantom.block(rng,phantom.PROFILES[i]) for _ in range(8)]
    raw,band,real,spk,edges,target = map(np.concatenate,zip(*rows))
    f = frontend.detector().resolve(raw[real],band[real])
    m = f['center']; width = f['width']
    a,b,c = f['contacts']
    out=utils_feature.review(f)
    truth=edges[real]
    def err(m,s):
        e=np.rint(256+m+s*np.array([-2,2]))
        return np.minimum(1,np.abs(e-truth).sum(1)/np.diff(truth).ravel()).mean()
    w=np.clip(width,18.5,41)
    # Robust shrinkage toward interior widths and trigger midpoint in uncertain fits.
    trials = [err(m,w),err(m*.9,w),err(m*.8,w),err(m,np.clip(width,19,40)),err(m,np.clip(width*.92+2,19,40)),err(m,w*.93+1.8),err(m*.9,w*.93+1.8),err(m*(1-.25*(1-out[:,0:1])),w)]
    print(i, ' '.join(f'{v:.5f}' for v in trials),flush=True)
