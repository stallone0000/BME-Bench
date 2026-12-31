import numpy as np
from arraycore import pipeline
from score import counts, metrics
from phantom import SITES, synthesize
import traceback
rng=np.random.default_rng(88)
x=rng.integers(-240,241,size=(20000,16),dtype='int16')
actual=pipeline.bandpass(x)
kernels=[]
for w in (5,9):
    h=np.ones(w)/w
    kernels.append(np.convolve(np.convolve(h,h),np.convolve(h,h)))
ref=np.stack([np.convolve(col,np.pad(kernels[0],8)-kernels[1],'same') for col in x.T],axis=1)
print('bandpass max err',np.max(abs(ref-actual)))
np.testing.assert_allclose(ref,actual,atol=.001)
bank=np.array(rng.normal(size=(8,40,16)),dtype='f')
for shift in [-30,-14.3,0,7.8,30]:
    ref=np.array([[np.interp(SITES[:,1]-shift,SITES[:,1],r) for r in w] for w in bank])
    np.testing.assert_allclose(pipeline.translate(bank,SITES,shift),ref,atol=.00001)
def check(x,w,y,p,z):
    assert len(p)==240
    assert (np.diff(p)>=16).all()
    assert np.array_equal(z,x[p[:,None]+np.arange(-20,20)])
    return -7.
pipeline.registration.register=check
pipeline._core.detect_and_cluster_spikes=lambda *args:np.empty((0,3))
pipeline.sort_epoch(x,bank.astype('int16'),SITES)
validate=lambda events:pipeline.validate(np.asarray(events),20000,8)
validate([[40.,0,.2],[40,1,2.],[70,0,.2],[19959,7,1.]])
for row in [[39,0,1],[19960,0,1],[40.1,2,1],[40,8,1],[40,1.1,1],[40,1,0],[40,1,2.1],[40,1,float('nan')],[40,0,1],[69,0,1]]:
    try: validate([[40.,0.,1.],row])
    except ValueError: continue
    raise AssertionError(row)
truth=np.array([[60,0,1],[70,1,.7],[105,0,.9]])
events=np.array([[50,0,.8],[81,1,.7],[115,0,.9]])
np.testing.assert_allclose(counts(2,truth,3,events),[3,3,2,2,1,1,1,.04])
np.testing.assert_allclose(metrics(counts(2,truth,3,events)),[1/3,1/3,1/2,1,.2/np.sqrt(2)])
np.testing.assert_allclose(metrics(counts(1,truth,1,truth)),np.zeros(5))
print('interpolation, snippet phase, output constraints and match boundary checks passed')
