import numpy as np

def calibrate(raw,network):
    y,n,p,te,g=raw
    z=te-te.mean(1,keepdims=True)
    slope=np.einsum('tve,te->tv',y,z)/(z*z).sum(1,keepdims=True)
    return (slope-p[:,None]*n)/g[network]

def reconstruct(signal,scan):
    B=scan['basis']
    x=B@np.linalg.lstsq(B,signal,rcond=None)[0]
    c=np.stack([np.corrcoef(a.T) for a in [x,*np.split(x,5)]])
    return x,c,c,np.tile(scan['library'].mean(0),(6,1,1))
