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
    features=[]
    for lag in range(int(np.ceil(.15*fs))+1):
        a=np.roll(accel,lag,axis=0)
        terms=[a[:,i]*a[:,j] for i in range(3) for j in range(i+1)]
        features.extend([a,a*t[:,None],a*(t*t-.333)[:,None],np.array(terms).T])
    D=np.column_stack(features)
    D-=D.mean(0)
    high=butter(6,3.05,fs=fs,btype='highpass',output='sos')
    def hp(v):
        return sosfiltfilt(high,v,axis=0)[fs:-fs]
    A=hp(D)
    target=hp(y)
    weights=np.ones(len(A))
    for _ in range(4):
        gram=A.T*weights
        beta=np.linalg.solve(gram@A+.002*len(A)*np.eye(A.shape[1]),gram@target)
        err=np.abs(target-A@beta)
        weights=np.minimum(1,2.5*np.median(err)/(err+1e-10))
    return np.r_[np.diff(y-D@beta),0.]
