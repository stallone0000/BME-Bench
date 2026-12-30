#!/bin/bash
set -eu
cd /workspace
cat > independent.py <<'PY'
"""Independent pulse and heart-rate estimator from a video array."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

def predict(rgb, reference, response, lag):
    t=np.arange(300)
    ok=np.isfinite(rgb[:,0,0,0])
    intensity=np.nanmedian(rgb[ok][:,~reference],axis=1)
    s=(intensity/np.median(intensity,axis=0)).T
    a,b=s[1]-s[2],s[1]+s[2]-2*s[0]
    y=np.interp(t,t[ok],-a-b*a.std()/(b.std()+1e-9))
    filt=butter(4,[.7,3.4],fs=30,btype='bandpass',output='sos')
    y=sosfiltfilt(filt,y)
    hz=np.argmax(abs(np.fft.rfft(y*np.hanning(300),n=3600)))*30/3600
    return y/y.std(),60*hz
PY
