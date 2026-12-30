import numpy as np
from pipeline import analyze

i = np.arange(8)
ref = np.stack([2.3*np.sin(i*1.75), 2.3*np.cos(i*1.75), 1.5*i], axis=1)
x = ref + np.random.default_rng(17).normal(0, .14, (1, 6, 8, 3))
out = analyze(ref, np.ones(8), x, 6.2, np.ones(6)/6,
              np.array([[1.]*6, [1.,1.,2.,2.,1.,1.]]), 3)
assert np.isfinite(out).all()
print("interface OK")
