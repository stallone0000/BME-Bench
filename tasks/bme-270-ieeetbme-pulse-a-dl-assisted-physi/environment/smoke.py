import numpy as np
from engine import reconstruct

rng = np.random.default_rng(3)
A = rng.normal(0, 0.001, (192, 490))
A -= A.mean(0)
A -= A.mean(1, keepdims=True)
ref = rng.normal(size=(490, 128))
ref[:, :25] = ref[:, -25:] = 0
ref -= ref.mean(0)
points = rng.normal(size=(490, 3))*20
x = reconstruct(A, A @ ref, ref, points)
assert x.shape == ref.shape and np.isfinite(x).all()
print('Interface OK')
