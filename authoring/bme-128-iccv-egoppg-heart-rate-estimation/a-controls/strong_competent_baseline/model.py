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
    X = sosfiltfilt(butter(3,[.45,3.1],fs=fs,btype='bandpass',output='sos'),X,axis=0)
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
    return np.r_[np.diff(y),0.]
