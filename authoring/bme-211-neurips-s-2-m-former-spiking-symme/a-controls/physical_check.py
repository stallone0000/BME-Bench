"""Independent acquisition audit using development calibration only."""
import numpy as np
from workloads import generate_recording,REGIMES
from verify import _score_recording, FrozenDualBlock
import torch
torch.set_num_threads(2)
for i,r in enumerate(REGIMES):
    rec,tr=generate_recording(2538000+i*100,r)
    y=rec['y']
    n=len(y)
    t,c=np.indices(y.shape)
    b=c//16
    j=t//32
    g=tr['g'][j,b]
    route=tr['route'][j,b]
    k=t+tr['delta'][j,b]
    s=tr['S']
    alive=np.isfinite(y)
    assert np.all((k[alive]>=0)&(k[alive]<n))
    assert np.max(abs(tr['u'].reshape(2,4,16).mean(-1)-1))<1e-12
    assert np.all((tr['beta']>=.6)&(tr['beta']<=1.2))
    signal=np.einsum('ijk,ijk->ij',rec['lead'][s,c],tr['X'][np.clip(k,0,n-1)])
    d=np.array([0.,.48,-.22,-.26,-.31,-.24,-.29,-.35])
    error=((y-(tr['u'][route,c]+d[s]*tr['beta'][c])*tr['R'][t,b])/g-signal)/rec['sigma'][s]
    assert abs(np.nanstd(error)-1)<.02 and abs(np.nanmean(error))<.02
    print(r,'missing',round(1-alive.mean(),4),'switches',np.sum(np.diff(tr['route'],axis=0)!=0),'noise sd',round(np.nanstd(error),5))
    if i: continue
    truth=tr['X'][:,:8]
    p=np.random.default_rng(1405).uniform(size=s.shape)
    score=_score_recording(truth,p,np.stack([truth]*8),tr,rec['montage'],FrozenDualBlock())
    vals=[]
    for c in range(64):
        for t in range(1,n):
            if s[t-1,c]==0 and s[t,c]:
                for q in range(t,min(t+6,n)):
                    if s[q,c]==0: break
                    vals.append(p[q,c]**2)
    D=(p[s!=0]**2).mean()
    assert abs(score['M']-.5*(D+np.mean(vals)))<1.e-12
    assert abs(score['F']-.85*((1-p[s==0])**2).mean()-.15*D)<1.e-12
    assert all(score[k]==0 for k in 'CESU')
    print('Onset episode scan and clean-history scoring passed')
