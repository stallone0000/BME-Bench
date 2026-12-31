import numpy as np
from .registration import notch, precision
from scipy.signal import find_peaks,fftconvolve

def detect_and_cluster_spikes(x,aligned,sites):
    x=notch(x)
    p=precision(x)
    rows=[]
    for j,w in enumerate(aligned):
        kernel=w@p
        corr=fftconvolve(x,kernel[::-1],axes=0,mode="same").sum(1)/(kernel*w).sum()
        sd=np.median(abs(corr))/.7
        for t in find_peaks(corr,height=3.85*sd,distance=30)[0]:
            if 40<=t<len(x)-40:
                gain=(corr[t]+.93*(sd/.2)**2)/(1+(sd/.2)**2)
                rows.append((t,j,np.clip(gain,.2,2.)))
    return np.array(sorted(rows),float).reshape(-1,3)
