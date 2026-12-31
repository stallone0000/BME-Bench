import numpy as np

def run(samples,q,stamps,lab,forces):
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    a = Rotation.from_quat(q[:,0,[1,2,3,0]]).apply(samples[:,0,:3])
    t = np.arange(len(a))
    for col in a.T:
        ok = np.isfinite(col)
        col[:] = np.interp(t,t[ok],col[ok])
    ml = gaussian_filter1d(a[:,1],2)
    left = np.clip(.5-(ml-ml.mean())/(2*ml.std()),0,1)
    f = gaussian_filter1d(a[:,2]/9.80665,1.5).clip(.5,1.5)
    return t[:,None]+np.nanmedian(stamps-t[:,None],axis=0), f[:,None]*np.stack((left,1-left),1)
