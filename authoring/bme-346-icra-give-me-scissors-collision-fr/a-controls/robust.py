import numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d
from scipy.signal import savgol_filter

def track(reference,clouds,anchor):
    # Calibration and robust known-radius geometric sphere fit, independently
    # for each track and frame. Temporal completion and local polynomial filter.
    v=np.array([[1.,.1,.9],[-.45,1.,.85],[.05,-1.,.7]])
    v/=np.linalg.norm(v,axis=-1,keepdims=True)
    offset=gaussian_filter1d(median_filter(anchor,(5,1,1),mode='reflect'),1,axis=0)
    z=clouds-offset[:,None,:,None]
    valid=np.isfinite(z[...,0])
    count=valid.sum((2,3))
    c=np.nansum(z-.020*v[:,None,:],axis=(2,3))/np.maximum(1,count[...,None])
    z=np.nan_to_num(z)
    for s in [.012,.008,.005,.004,.0035,.0035,.0035,.0035]:
        d=c[:,:,None,None]-z
        r=np.maximum(np.linalg.norm(d,axis=-1),1e-9)
        J=(d/r[...,None]).reshape(*c.shape[:2],-1,3)
        e=(r-.030).reshape(*c.shape[:2],-1,1)
        W=valid.reshape(e.shape)/(1+(e/s)**2)
        L=np.swapaxes(J*W,-2,-1)
        c-=np.linalg.solve(L@J+.001*np.eye(3),L@e)[...,0]
    for a in range(2):
        keep=count[:,a]>=8
        for k in range(3):
            x=c[:,a,k]
            x[:]=np.interp(np.arange(len(x)),np.flatnonzero(keep),x[keep])
        y=c[:,a]
        smooth=savgol_filter(y,9,3,axis=0)
        keep &= np.linalg.norm(y-smooth,axis=1)<.007
        from scipy.interpolate import CubicSpline
        idx=np.flatnonzero(keep)
        smooth=savgol_filter(y,7,3,axis=0)
        y[:]=CubicSpline(idx,smooth[idx],bc_type='natural')(np.arange(len(y)).clip(idx.min(),idx.max()))
        y[:]=savgol_filter(y,9,3,axis=0)
    return c
