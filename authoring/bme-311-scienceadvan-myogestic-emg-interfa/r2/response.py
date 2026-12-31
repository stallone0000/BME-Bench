import sys
sys.path[:0] = ["/workspace", "/tests"]
from pipeline import Session
from recipes.features import describe
from phantom_sim import generate_wearer_episode
import numpy as np

# Uncorrelated phases at all integer frequencies, averaged in power.
def passband(lo,hi):
    t = np.arange(360)/2000
    response = []
    for f in range(lo,hi+1):
        w = 2*np.pi*f*t
        window = np.tile([np.sin(w),np.cos(w)], (16,1))
        p = describe(window,np.sqrt(np.mean(window**2,axis=1)).astype(np.float32))
        response.append(p[0] + p[33])
    return np.sqrt(np.mean(response))
a,b = passband(20,180),passband(30,390)
print('RMS ratio 20-180 / 30-390',a/b,'relative attenuation %',100*(1-a/b),flush=True)
from scipy.signal import sosfilt
from recipes import features as f
if hasattr(f,'_sos'):
    x = np.random.default_rng(11).standard_normal((32,360))
    expected = sosfilt(f._sos, x-x[:,:1],axis=1)[:, -72:]
    actual = x[:, -72:] @ f._current + (x[:, :-72] @ f._history) @ f._response
    print('maximum filter error', np.max(abs(actual-expected)))
    assert np.allclose(expected,actual,rtol=0,atol=1e-11)
