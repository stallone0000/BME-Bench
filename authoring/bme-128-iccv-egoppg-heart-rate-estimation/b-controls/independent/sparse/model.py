import numpy as np
from scipy.signal import butter,sosfiltfilt

def forward(dc,weighted,support,quality,imu,fs):
    # Reconstruct calibrated intensity and divide out common illumination.
    d = weighted.astype(float)/quality[:,None,None]/support
    image = np.roll(np.cumsum(d,axis=0),1,axis=0)
    image += dc-image.mean(0)
    trim = np.zeros(dc.shape,bool)
    trim[:,[0,19,20,39]] = True
    gain = image[:,trim].mean(1)/dc[trim].mean()
    tissue = (~trim)&(dc>np.median(dc[~trim])*.80)
    X = image[:,tissue]/gain[:,None]
    s = np.std(X,axis=0)
    X = X[:,(s>.4*np.median(s))&(s<1.7*np.median(s))]
    # Robust spatial consensus with iterated Huber weights.
    y = np.median(X,axis=1)
    for i in range(3):
        err = X-y[:,None]
        scale = np.sqrt(np.mean(err**2,axis=0))
        k = np.median(scale)
        w = np.minimum(1,k*2/(abs(err)+1e-8))/(k**2+scale**2+1e-10)
        y += np.sum(w*err,axis=1)/w.sum(1)
    # Estimate the mechanical transfer outside the fundamental and apply
    # to the original signal. Include delayed interactions and drift.
    accel=imu-imu.mean(0)
    accel/=accel.std(0)
    t=np.linspace(-1,1,len(y))
    # Use a shared mechanical delay selected by high-frequency coherence.
    high=butter(6,3.15,fs=fs,btype='highpass',output='sos')
    def hp(v):
        return sosfiltfilt(high,v,axis=0)[fs:-fs]
    target=hp(y)
    best=np.inf
    for lag in range(int(np.floor(.15*fs))+1):
        A=np.roll(accel,lag,axis=0)
        H=hp(A)
        err=np.linalg.norm(target-H@np.linalg.lstsq(H,target,rcond=None)[0])
        if err<best:
            best=err
            a=A
    quad=np.column_stack([a[:,i]*a[:,j] for i in range(3) for j in range(i+1)])
    D=np.column_stack([a,quad,a*t[:,None],a*(t*t-.333)[:,None],a*np.sin(np.pi*t[:,None])])
    H=hp(D)
    penalty=np.repeat([.0001,.004,.005],[3,6,9])
    weights=np.ones(len(H))
    for _ in range(4):
        lhs=H.T*weights
        beta=np.linalg.solve(lhs@H+len(H)*np.diag(penalty),lhs@target)
        weights=np.minimum(1,2.5*np.median(abs(target-H@beta))/(abs(target-H@beta)+1e-10))
    return np.r_[np.diff(y-D@beta),0.]
