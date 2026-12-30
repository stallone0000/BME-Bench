import numpy as np
def reconstruct(rgb,reference):
    a = rgb[:,~reference].astype(float)
    z = np.nanmedian(a/np.nanmean(a,0),1)
    s = z[:,0]+z[:,2]-2*z[:,1]
    good = np.flatnonzero(np.isfinite(s))
    return np.interp(np.arange(300),good,s[good])
