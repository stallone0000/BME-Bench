import numpy as np
import frontend
import utils_feature

t = np.arange(768) - 384
x = np.random.default_rng(5).normal(size=(1, 3, 768))
x[0, 0] += 10*np.exp(-.5*(t/30)**2)*np.cos(.62*t)
a,b,_,_ = frontend.acquire(x)
spectrum = utils_feature.compute_spectrum(a[0, 0], ps_FreqSeg=8)
assert spectrum.shape == (8, 512) and np.isfinite(spectrum).all()
out = utils_feature.review(frontend.detector().resolve(a,b))
assert out.shape == (1,516) and np.isfinite(out).all()
assert np.all((out[:, :2]>=0) & (out[:, :2]<=1))
l,r = out[0,2:4]
assert 0 <= l < r <= 512 and l.is_integer() and r.is_integer()
assert 20 <= r-l <= 300 and np.max(np.abs(out[:,4:])) <= 250
print('interface OK')
