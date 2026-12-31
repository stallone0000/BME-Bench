"""Standalone raw-voltage matched filters. No arraycore imports."""
import numpy as np
from scipy.signal import find_peaks, fftconvolve
from scipy.ndimage import gaussian_filter1d, shift

def sort_epoch(raw, reference, sites):
    x = raw.astype(float)
    x -= np.median(x,axis=1,keepdims=True)
    x -= gaussian_filter1d(x,8,axis=0)
    peaks = find_peaks(-x.min(1),distance=20)[0]
    peaks = peaks[(peaks>40)&(peaks<len(x)-40)]
    v = x[peaks]
    v = v[np.argsort(v.min(1))[:150]]
    def match(d):
        bank = shift(reference.astype(float),(0,0,d/15),order=1,mode='nearest')
        shapes = bank[:,20]
        score = v@(shapes/np.linalg.norm(shapes,axis=1,keepdims=True)).T
        return np.max(score,1).sum(), d, bank
    _,d,bank = max(match(d) for d in range(-30,31,2))
    events = []
    for j,b in enumerate(bank):
        b -= b.mean(1,keepdims=True)
        b -= gaussian_filter1d(b,8,axis=0)
        corr = fftconvolve(x,b[::-1],axes=0,mode='same').sum(1)/(b*b).sum()
        for t in find_peaks(corr,height=5.9*np.median(abs(corr)),distance=30)[0]:
            if 40<=t<len(x)-40:
                events.append((t,j,np.clip(corr[t],.2,2)))
    return d,np.array(sorted(events),float).reshape(-1,3)

if __name__ == '__main__':
    ns={}
    exec(open("smoke.py").read().split("d, rows")[0].replace("from arraycore.pipeline import sort_epoch",""),ns)
    print(sort_epoch(ns['raw'],ns['ref'],ns['sites'])[1].shape)
