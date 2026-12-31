import sys
sys.path.insert(0,'/tests')
import verifier_core as v
import numpy as np
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter

rng=np.random.default_rng(77538)
for k,d in [(.28,.026),(.21,.014),(.13,.13)]:
    def tissue(t):
        return quad(lambda s:np.exp(-k*s-d*(t-s)),0,t)[0]
    assert np.isclose(tissue(2),v._two_comp_at(k,d,2),rtol=1e-10)
    integral=quad(lambda t:tissue(t)*2**(-t/159.5),0,480)[0]
    assert np.isclose(integral,v._two_comp_integral(k,d),rtol=1e-10)

image=rng.normal(size=(56,40))
for r,c in [(.9,1.1),(2.05,1.8),(1.35,1.30)]:
    assert np.allclose(v.blur_separable(image,r,c),gaussian_filter(image,(r,c),mode='constant'))
assert np.all(v.shift_2d(image,-3,1)[:-3,1:] == image[3:,:-1])
assert not v.shift_2d(image,-3,1)[-3:].any()
assert not v.shift_2d(image,-3,1)[:,0].any()

for cfg in v.SITES:
    for proto in ['ref','dep']:
        for _ in range(32):
            gain=v.sensitivity(rng,cfg,proto)
            assert np.array_equal(gain,gain[::4,::4].repeat(4,0).repeat(4,1))
            assert np.all(gain>0) and np.log(gain).mean()<1e-12
    c=v.generate_cohort(cfg,108)
    b=c['batch']
    ct=b['ct']
    for w in c['idx_w']:
        assert np.array_equal(ct[w],ct[c['idx_s']])
    assert np.array_equal(*ct[c['idx_test']].transpose(1,0,2,3))
    indices=np.concatenate([c[k].ravel() for k in ['idx_lab','idx_w','idx_s','idx_test']])
    assert np.array_equal(np.sort(indices),np.arange(400))
    for chunk in np.split(ct,4):
        assert len(set(map(bytes,chunk)))==100
    for key,lo,hi in [('sigma',.8,2.1),('floor',2,8),('exposure',2.7,16)]:
        assert lo <= b[key].min() <= b[key].max() <= hi
    y=c['y_test']
    assert np.all(y>0)
    for a,d,expected in [(1.,1.,[0]*5),(.9,1.2,[15,15,65/6,30,0])]:
        losses=v.compute_cohort_metrics(np.stack([a*y,d*y],axis=1),y)
        assert np.allclose(list(losses.values()),expected)
    p=np.stack([y,y],axis=1)
    p[:,:,1]*=1.2
    assert np.isclose(v.compute_cohort_metrics(p,y)['balance'],100*np.log(1.2))
print('PASS quadrature, PSF, zero-padded motion, module geometry, correspondence, nominal bounds and losses')
