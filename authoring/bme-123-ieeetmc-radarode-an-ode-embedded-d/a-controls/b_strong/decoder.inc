        return decode(self,radar,quiet,kernel,count)

import numpy as np
from scipy.signal import fftconvolve,find_peaks
from scipy.ndimage import maximum_filter1d,uniform_filter1d

def decode(model,x,q,K,count):
    # Estimate inverse noise covariance after removing low frequency drift.
    cal=q[:,:1200]
    cal=cal-uniform_filter1d(cal,41,axis=1)
    W=np.linalg.inv(np.linalg.cholesky(np.cov(cal)))
    x=W@(x-uniform_filter1d(x,41,axis=1))
    # Jointly regress the two gain/delay pairs on both pilot windows.
    D=(np.roll(K,1,-1)-np.roll(K,-1,-1))/2
    e=getattr(model,'epoch',0)
    model.epoch=e+1
    if not e: model.H=K.copy()
    for bank in [[0,1,2,3,4],[0,2],[1,3],[0,4]][e]:
        sl=slice(10*bank,10*bank+10)
        rows=[]
        obs=[]
        for c,sign in [(1280,1),(1480,-1)]:
            y=W@q[:,c-32:c+33]/1.2
            basis=np.stack([K[0,0],D[0,0],sign*K[1,0],sign*D[1,0]])
            # Whiten within each bank for a local pilot regression.
            R=np.linalg.inv(np.linalg.cholesky(np.cov(cal[sl])))
            rows.append((R@basis[:,sl]).reshape(4,-1).T)
            obs.append((R@q[sl,c-32:c+33]/1.2).ravel())
        M=np.vstack(rows)
        y=np.concatenate(obs)
        weight=np.ones(len(y))
        for _ in range(5):
            h=np.linalg.lstsq(M*weight[:,None],y*weight,rcond=None)[0]
            weight=np.minimum(1,1.6/(abs(y-M@h)+1e-6))**.5
        for b,(gain,delay) in enumerate(h.reshape(2,2)):
            gain=np.clip(gain,.68,1.32)
            model.H[b,:,sl]=gain*K[b,:,sl]+np.clip(delay,-.72*gain,.72*gain)*D[b,:,sl]
    H=W@(model.H-uniform_filter1d(model.H,41,axis=-1,mode='constant'))
    # Bound artifact leverage in the detector.
    x=np.clip(x,-9,9)
    dots=np.array([fftconvolve(x,h[0,:,::-1],axes=-1,mode='same').sum(0)/np.linalg.norm(h[0]) for h in H])
    n=x.shape[1]
    cand=find_peaks(dots[0],distance=6)[0]
    cand=cand[(cand>=75)&(cand<n-85)]
    scores=dots[0,cand]+maximum_filter1d(dots[1],37)[cand+56]
    gap=cand[:,None]-cand
    cost=np.where((gap>=90)&(gap<=255),0,-1e5)
    dp=scores-1e5*((cand<88)|(cand>165))
    back=[]
    for _ in range(count-1):
        choices=cost+dp
        back.append(choices.argmax(1))
        dp=scores+choices.max(1)
    p=(dp-1e5*((n-cand<94)|(n-cand>165))).argmax()
    path=[cand[p]]
    for parent in reversed(back):
        p=parent[p]
        path.append(cand[p])
    return x,H,path[::-1]
