import numpy as np
from scipy.signal import fftconvolve,find_peaks
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.optimize import minimize_scalar

def track(x,q,h,m):
    # Remove the four dominant common modes before channelwise outlier clipping.
    cov=np.cov(q)
    vals,V=np.linalg.eigh(cov)
    U=V[:,-4:]
    res=x-U@(U.T@x)
    sigma=np.sqrt(np.diag(cov-(U*vals[-4:])@U.T))[:,None]
    x=x-res+np.clip(res,-6*sigma,6*sigma)
    W=np.linalg.inv(np.linalg.cholesky(cov))
    x=W@x
    h=W@h
    corr=np.array([[fftconvolve(x,v[:,::-1],mode='same',axes=1).sum(0)
                    for v in pair] for pair in h])
    score=np.array([c[0]/np.linalg.norm(v[0]) for c,v in zip(corr,h)])
    cand=find_peaks(score[0],distance=12,height=6)[0]
    value=score[0,cand]+maximum_filter1d(score[1],39)[np.minimum(cand+56,x.shape[1]-1)]
    gap=cand[:,None]-cand
    trans=np.where((gap>=91)&(gap<=249),0.,-np.inf)
    dp=np.where((cand>=96)&(cand<=160),value,-np.inf)
    parents=[]
    for i in range(1,m):
        table=trans+dp
        parents.append(table.argmax(1))
        dp=table.max(1)+value
    end=x.shape[1]-cand
    path=[np.where((end>=100)&(end<=155),dp,-np.inf).argmax()]
    for parent in parents[::-1]: path.append(parent[path[-1]])
    centers=cand[path[::-1]]
    # Local fractional template least squares with alternating echo cancellation.
    def fit(data,H,start,stop):
        Y=np.lib.stride_tricks.sliding_window_view(data,65,axis=1)[:,start:stop+2]
        dots=np.einsum('ctk,bck->tb',Y,H)
        gram=np.einsum('bct,dct->bd',H,H)
        cross=np.einsum('bct,dct->bd',H[:,:,1:],H[:,:,:-1])
        merit=np.sum((dots@np.linalg.inv(gram))*dots,1)
        merit[dots[:,0]<0]=0
        j=merit.argmax()
        def solve(z):
            f=z%1
            i=int(z)
            v=(1-f)*dots[i]+f*dots[i+1]
            G=((1-f)**2+f*f)*gram+f*(1-f)*(cross+cross.T)
            a=np.linalg.solve(G,v)
            return v@a,a
        z=minimize_scalar(lambda z:-solve(z)[0],bounds=(max(0,j-1),min(len(dots)-1,j+1)),method='bounded').x
        power,a=solve(z)
        pred=np.zeros_like(data)
        i=int(z)+start
        packet=np.einsum('b,bct->ct',a,H)
        pred[:,i:i+65]=(1-z%1)*packet
        pred[:,i+1:i+66]+=z%1*packet
        return start+z,a,pred,power
    data=np.pad(x,((0,0),(32,115)))
    def local(c,p=None):
        A,B=h if p is None else h[:,:1]+p*h[:,1:]
        block=data[:,c-5:c+155]
        r,a,primary,_=fit(block,A,2,7)
        rem=block-primary
        echo=0
        for _ in range(3):
            t,b,secondary,_=fit(rem-echo,B,42,79)
            _,e,echo,power=fit(rem-secondary,h[0],47,73)
            if power<45 or e[0]<.15: echo=0
        return c-5+r,t-r,a,b
    first=[local(c) for c in centers]
    angle=np.array([(a[0]*a[1]+b[0]*b[1])/(a[0]**2+b[0]**2) for _,_,a,b in first])
    smooth=np.clip(gaussian_filter1d(angle,.85),-1,1)
    return np.array([[r,t,a[0],b[0]] for r,t,a,b in
                     (local(c,p) for c,p in zip(centers,smooth))]).T
