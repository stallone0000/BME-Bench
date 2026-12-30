import sys
sys.path[:0]=['/d/repeat','/workspace','/tests']
from leapCT import CTReconstructor
from sampler import Sampler
from scans import *
prior=Sampler()
for k in (5,4):
    n=PLAN[k][0]
    # Recreate the tissue after the channel bias draw.
    g=np.random.default_rng(843722+k)
    g.uniform(-.69,.69,PLAN[k][1])
    truth=tissue(g,n,k)
    for epoch,(a,x,d,c,H) in enumerate(exam(k)):
        if not epoch:
            ref,flat,m=np.zeros_like(x),np.zeros_like(c),np.ones((2,len(c)))
        a.update(reference=ref,flat=flat,memory=m)
        engine=CTReconstructor(a)
        z=np.zeros_like(x)
        for stage in range(4):
            z,D,b,t,u=engine.apply_data_consistency(z,stage)
            z=prior.advance(z,a['mask'],stage,t,u)
            err=z-x
            peak=np.unravel_index(np.argmax(abs(err)),err.shape)
            print(k,epoch,stage,'missed support',np.sum((truth[epoch]>.16)&(engine.material<=.16)),
                  'rms',np.sqrt(np.mean(err[:,a['mask']]**2)),'peak',tuple(map(int,peak)),err[peak],
                  'Dmax',np.max(abs(D-d)))
        ref,flat=z,b
        _,m,_=replay(a,z,D,b,m)
