"""Independent rigid tracking by 3-D phase correlation with subvoxel peaks."""
import numpy as np
from scipy.ndimage import gaussian_filter

def fit(case, lib):
    frames=case['cine']
    valid=case['valid']
    x=gaussian_filter(np.maximum(0,frames),[0,.8,.8,.8])
    x/=gaussian_filter(valid.astype(float),[0,.8,.8,.8])+.03
    fft=np.fft.fftn(x,axes=(1,2,3))
    cross=fft*np.conj(fft[:1])
    corr=np.fft.ifftn(cross/(np.abs(cross)+1)**.6,axes=(1,2,3)).real
    d=np.zeros((len(x),len(case['nodes']),3))
    for j,v in enumerate(corr[1:],1):
        idx=np.unravel_index(v.argmax(),v.shape)
        for k,dim in enumerate(v.shape):
            a,b,c=[np.roll(v,q,k)[idx] for q in (1,0,-1)]
            frac=(a-c)*.5/(a+c-2*b-1e-10)
            shift=idx[k] if idx[k]<=dim//2 else idx[k]-dim
            d[j,:,k]=np.clip((shift+frac)*case['spacing'][k],-14,14)
    return d,np.ones_like(d),case['peak']
