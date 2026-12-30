import numpy as np
from scipy import signal,ndimage
from scipy.interpolate import CubicSpline

def recover(y,g,p,static=False):
    # Orthonormal contrasts remove local gray. Fit affine fields and
    # red + blue pulse simultaneously with a single weight per site.
    Q=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
    D=np.c_[np.ones(len(g)),p]
    X=np.concatenate([np.kron(D,np.eye(2)),
        np.stack([(g*v)@Q.T for v in ([1,0,0],[0,2,1])],axis=-1).reshape(-1,2)],axis=1)
    Y=(y.transpose(1,0,2)@Q.T).reshape(y.shape[1],-1)
    coef=Y@np.linalg.pinv(X).T
    if not static:
        for step in range(9):
            residual=Y-coef@X.T
            mag=np.linalg.norm(residual.reshape(len(Y),-1,2),axis=2)
            scale=np.maximum(.00045,np.median(mag,axis=1,keepdims=True))
            radius=mag/scale
            if step>3:
                radius=np.hypot(radius,ndimage.median_filter(mag,(9,1))/.0008)
            w=1/(1+(radius/2)**(2 if step<4 else 4))
            wx=X.T[None,:,:]*w.repeat(2,axis=1)[:,None,:]
            coef=np.linalg.solve(wx@X+1e-8*np.eye(8),wx@Y[:,:,None])[:,:,0]
    red,blue=coef[:,-2:].T
    t=np.arange(len(Y))
    ok=(np.abs(blue)<.010)&(np.abs(red)<.012)
    if not static:
        ok&=(w.sum(1)>8)
    red,blue=[np.interp(t,t[ok],v[ok]) for v in (red,blue)]
    def band(v,lo,hi):
        return signal.sosfiltfilt(signal.butter(4,[lo,hi],fs=30,btype='bandpass',output='sos'),v)
    freq,power=signal.welch(blue,fs=30,nperseg=240,nfft=2048)
    f=freq[np.argmax(power*((freq>.68)&(freq<3)))]
    b=band(blue,.48,min(10,3.65*f+.4))
    # Predict red from a slowly varying local regression.
    smooth=lambda x: ndimage.gaussian_filter1d(x,24)
    ratio=smooth(b*band(red,.48,min(10,3.65*f+.4)))/np.maximum(smooth(b*b),1e-10)
    return np.stack([np.clip(ratio,.4,1.6)*b,2*b,b])

def heads(rgb,a,c,fps):
    r,_,b=rgb
    p=signal.find_peaks(b,distance=9,prominence=.7*b.std())[0]
    events=p+.5*(b[p-1]-b[p+1])/(b[p-1]+b[p+1]-2*b[p])
    t=np.arange(len(b))
    clock=CubicSpline(events,np.arange(len(p)))
    hr=10*(clock(c+90)-clock(c-90))
    env=CubicSpline(events,b[p])(t)
    speed=clock(t,1)
    freqs=np.linspace(.15,.4,501)
    window=np.hanning(540)
    basis=window*np.exp(-2j*np.pi*freqs[:,None]*np.arange(540)/fps)
    sat=[]; rr=[]
    for center in c:
        sl=slice(center-60,center+60)
        ratio=(r[sl]@b[sl])/(b[sl]@b[sl])
        sat.append(np.interp(ratio,a[::-1],[100,80]))
        spec=0
        for v in (env,speed):
            x=signal.detrend(v[center-270:center+270])
            power=abs(basis@x)**2
            spec+=power/max(power.max(),1e-20)
        rr.append(freqs[spec.argmax()]*60)
    return events,np.clip(hr,38,180),np.array(rr),np.array(sat)
