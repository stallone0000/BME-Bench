"""Numerical check on a separate non-scored draw."""
import numpy as np
from codec.svr import Fit, K, L
from hidden_phantoms import build_scored_study
case = build_scored_study('low_snr_renal_excretory', 0, 31)
rng=np.random.default_rng(72)
f=Fit(case['x'].numpy().reshape(4,-1,8),case['questions'].numpy(),case['gates'].numpy())
a=f.x[rng.choice(len(f.x),K)]
m=rng.normal(size=L)
for penalty,eps,power in [(0.,0,1),(.9,.003,2),(5.,0.,9)]:
    f.penalty, f.eps, f.power = penalty,eps,power
    f.mult=rng.normal(size=16)
    val,da,dm=f.eval(a,m)
    d=rng.normal(size=a.shape)
    u=rng.normal(size=m.shape)
    h=1e-7
    observed=(f.eval(a+h*d,m+h*u)[0]-f.eval(a-h*d,m-h*u)[0])/(2*h)
    predicted=(da*d).sum()+dm@u
    print(penalty,eps,power,predicted,observed)
    np.testing.assert_allclose(predicted,observed,rtol=1e-6,atol=1e-6)
