"""Independent scalar window/periodogram audit for the packaged scorer."""
import sys
sys.path.insert(0, '/tests')
from math import sqrt
import numpy as np
from verify import errors, metrics, features, windows, phantom, FeatureExtractWithProcess1

for fs in (100, 200):
    rng = np.random.default_rng(fs)
    x = rng.normal(size=(fs*21, 3))
    w = windows(x, fs)
    n = fs*3//2
    assert w.shape == (27, 3, n)
    assert np.array_equal(w[-1].T,x[-n:])
    r,c,p = features(x,fs)
    for j in range(27):
        s = x[j*n//2:j*n//2+n]
        z = s - np.mean(s,axis=0)
        gain = max([0] + [np.sum(z[:-k]*z[k:])/n for k in range(13*fs//100,30*fs//100+1)])
        assert abs(c[j]-sqrt(gain)) < 1e-12
        assert abs(r[j]-sqrt((s*s).sum()/n)) < 1e-12
        m = min(n,256)
        h = np.hanning(m+1)[:-1]
        a = s[:m]-s[:m].mean(axis=0)
        ft = np.fft.rfft(a*h[:,None],axis=0)
        keep = [k for k in range(len(ft)) if 3*m <= k*fs <= 8*m]
        power = 2*np.square(abs(ft[keep])).sum(axis=1)/(m*(h@h))
        assert np.max(abs(p[j]-np.sqrt(power))) < 1e-12
    _, raw, truth = phantom(9020, 1, int(fs==200))
    ref = np.stack([FeatureExtractWithProcess1(s,fs)[:,:3] for s in truth])
    val = metrics([errors(truth,ref,fs)])
    assert (val[[0,2,3,4]]==0).all() and 0<=val[1]<=.04
    for fault in (np.nan, np.inf, 2.001):
        y = ref.copy()
        y[0,0,1] = fault
        try:
            errors(truth,y,fs)
        except ValueError:
            continue
        raise AssertionError(fault)
    print(fs, 'Hz scalar rms/lag sums/one-sided power OK. Exact reference',val)
