import sys
sys.path.insert(0, '/workspace')
from series import PulseSeries
import numpy as np
import pywt, torch
from scipy.signal import lfilter
def branch(v):
    x=(v-v.mean())/(v.std()+1e-5)
    return lfilter([.8],[1,-.2],x,zi=[.2*x[0]])[0]
def expected(x):
    coeff=pywt.wavedec(x,'coif6','zero',level=3)
    return .8*branch(x)+.2*pywt.waverec([branch(v) for v in coeff],'coif6','zero')
rng=np.random.default_rng(243)
x=rng.normal(size=(6,1200))
x[0]=0
x[1]=1
x[2]=0
x[2,-1]=1
with torch.no_grad():
    m=PulseSeries(x.shape[-1])
    y=m(torch.tensor(x)).numpy()
    perm=m(torch.tensor(x[::-1].copy())).numpy()[::-1]
assert np.array_equal(y,perm)
err=abs(y-np.stack(list(map(expected,x)))).max()
print('max independent operator error',err,'row permutation exact')
assert err<1e-10
