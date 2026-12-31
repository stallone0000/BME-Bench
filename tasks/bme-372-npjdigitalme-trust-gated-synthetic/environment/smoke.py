"""Interface check with a single small array fixture."""
import numpy as np
import runner

r = np.random.default_rng(7)
x = r.normal(size=(4,2,10,128))
a = r.normal(size=(1,10,4))
s = runner.recover(x,a,np.zeros(4,dtype=int))
assert s.shape == (4,2,2,2,128) and np.isfinite(s).all()
p = runner.confidence(r.normal(size=s.shape),np.array([0,1,0,1]),s)
assert p.shape == (4,) and np.all((p>=0)&(p<=1))
assert runner.features(s).shape == (4,6)
print("Interface OK")
