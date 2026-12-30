import numpy as np
from scipy.signal import savgol_filter

def solve(rgb,ref,response,lag):
    keep=np.isfinite(rgb[:,0,0,0])
    t=np.arange(300)
    D=-1000*np.log(rgb.reshape(300,64,3).astype(float))
    # Screen reflections with temporal deviations in optical density.
    valid=keep[:,None] & (np.max(abs(D-np.nanmedian(D,axis=0)),axis=2)<95)
    for j in range(64):
        for channel in D[:,j].T:
            m=valid[:,j]
            channel[:]=np.interp(t,t[m],channel[m])
    blood,color,_=(D@np.linalg.inv(np.array([response,[1,0,-1],[1,1,1]]))).transpose(2,0,1)
    r,c=np.mgrid[-1:1:8j,-1:1:8j].reshape(2,64)
    A=np.stack([r*0+1,r,c,r*c,r*r,c*c],axis=1)
    ref=ref.ravel()
    # Fit low frequency trends and per-site color coupling to recorded data.
    B=np.cos(np.pi*(t[:,None]+.5)*np.arange(9)/300)
    def project(x):
        return x-B@np.linalg.lstsq(B,x,rcond=None)[0]
    blood,color=map(project,(blood,color))
    def remove(x):
        return x-color*((x*color).sum(0)/((color**2).sum(0)+1e-9)).clip(-1,1)
    light=np.zeros_like(blood)
    signal=np.zeros_like(blood)
    for _ in range(6):
        clean=remove(blood-light-signal)+light+signal
        light=clean[:,ref]@np.linalg.pinv(A[ref]).T@A.T
        residual=clean-light
        residual[:,ref]=0
        if not signal.any():
            wave=np.median(residual[:,~ref],axis=1)
        else:
            wave=(residual@gain)/(gain@gain)
        wave=project(wave)
        wave/=wave.std()
        gain=np.maximum(wave@residual/300,0)
        signal=np.outer(wave,gain)
    raw=(wave-lag*np.roll(wave,1))/(1-lag)
    x=savgol_filter(raw,7,4)
    gain=np.clip(gain*x.std(),.001,11.999)
    return np.broadcast_to(x[:,None,None],(300,8,8)).copy(),np.log(gain/(12-gain)).reshape(8,8)
