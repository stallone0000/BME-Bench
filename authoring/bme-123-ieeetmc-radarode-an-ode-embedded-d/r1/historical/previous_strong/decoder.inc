        return analyze(radar,quiet,kernel,count)


import numpy as np
from scipy.signal import fftconvolve,find_peaks
from scipy.ndimage import maximum_filter1d,gaussian_filter1d


def analyze(x,q,h,k):
    # Shrinkage covariance and clipping of isolated high residuals.
    cov=np.cov(q)
    evals,evecs=np.linalg.eigh(cov)
    sub=evecs[:,evals>4*np.median(evals)]
    res=x-sub@(sub.T@x)
    scales=np.std(q-sub@(sub.T@q),axis=1,keepdims=True)
    x=x-res+np.clip(res,-4*scales,4*scales)
    prec=np.linalg.inv(cov+.08*np.median(evals)*np.eye(len(x)))
    z=prec@x
    angles=np.linspace(-1,1,41)
    banks=[]
    for pair in h:
        gram=np.einsum('ijk,ljk->il',prec@pair,pair)
        gram1=np.einsum('ijk,ljk->il',prec@pair[:,:,1:],pair[:,:,:-1])
        w=np.stack([np.ones_like(angles),angles],axis=1)
        scale=np.sqrt(((w@gram)*w).sum(1))
        adj=((w@gram1)*w).sum(1)/scale**2
        corr=np.array([fftconvolve(z,f[:,::-1],axes=1,mode='same').sum(0) for f in pair])
        banks.append(((w@corr)/scale[:,None],scale,adj))
    # Soft joint score for timing proposals, refractory constraint, dynamic
    # programming for the optimal chain with slowly changing intervals.
    n=x.shape[1]
    period=(n-235)/(k-1)
    primary,closure=[b[0].max(0) for b in banks]
    j=find_peaks(primary,distance=22)[0]
    j=j[(j>=65)&(j<n-85)]
    v=maximum_filter1d(closure,37)[j+56]
    score=np.minimum(17,primary[j])+np.minimum(v,12)*1.5
    rr=j[None,:]-j[:,None]
    cost=((rr-period)/25.)**2
    cost[(rr<93)|(rr>253)] = 1e5
    value=((j-128)/18)**2-score
    history=[]
    for _ in range(1,k):
        prev=value[:,None]+cost
        history.append(prev.argmin(axis=0))
        value=prev.min(0)-score
    chosen=[np.argmin(value+((n-j-125)/16)**2)]
    for link in reversed(history):
        chosen.append(link[chosen[-1]])
    u=j[chosen[::-1]]
    v=u+39+np.argmax(closure[u[:,None]+np.arange(39,74)],axis=1)
    # Combine posture likelihoods across both packets and neighbors.
    joint=0.
    for center,bank in zip([u,v],banks):
        joint=joint+bank[0][:,center[:,None]+np.arange(-3,4)].max(-1)**2
    p=gaussian_filter1d(angles[joint.argmax(0)],.95,mode='nearest')
    ai=np.rint((p+1)*20).astype(int).clip(0,40)
    out=[]
    for center,(bank,scale,adj) in zip([u,v],banks):
        m=bank[ai]
        row=np.arange(k)
        peak=center-3+m[row[:,None],center[:,None]+np.arange(-3,4)].argmax(1)
        y0,y1,y2=[m[row,peak+offset] for offset in (-1,0,1)]
        shift=(.5*(y2-y0)/np.maximum(2*y1-y0-y2,1e-6)).clip(-.5,.5)
        # Correct attenuation from fractional interpolation of the carrier.
        frac=abs(shift)
        norm=1-2*frac*(1-frac)*(1-adj[ai])
        amp=((1-frac)*y1+np.where(shift>0,y2,y0)*frac)/norm/scale[ai]
        out.append((peak+shift,amp))
    return out
