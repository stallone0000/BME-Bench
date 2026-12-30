import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np, torch
from receiver import Receiver
from device import load_device, electrodes
from score import metrics
from phantom import window,REGIMES
net=load_device(Receiver)
def slow(z,h):
    return np.stack([sum(np.convolve(z[:,j],taps[j])[:200] for j in range(z.shape[1])) for taps in h])
count=0
for seed in (613388,37216413,52969057):
    rng=np.random.default_rng(seed)
    for name in REGIMES:
        for i in range(8):
            case,z=window(net,name,rng)
            pa=case['pad']
            keep=case['keep']
            assert (keep&case['blank']).sum()==0
            assert not keep[pa].any()
            assert not case['blank'][pa].any()
            assert not case['raw'][~keep.repeat_interleave(20,1)].any()
            assert not case['link'][pa].any()
            for m in [5,7]:
                ref=slow(z[:,:m].numpy(),case['taps'].numpy())
                np.testing.assert_allclose(ref,electrodes(z,case,m==5).numpy(),rtol=0,atol=2e-15)
            ratios=metrics(net,case,0.8*z,z)
            np.testing.assert_allclose(ratios[:4],[.2,.2,.36,.2],rtol=0,atol=1e-12)
            count+=1
print(count,'window checks passed')
