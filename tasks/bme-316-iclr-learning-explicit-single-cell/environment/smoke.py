import numpy as np
from lib.model import Encoder

rng = np.random.default_rng(28)
age = np.linspace(-1., 1., 32)
days = np.array([0., .35, .9, 1.4, 2.])
batch = rng.integers(0, 2, (32, 5))
cells = rng.normal(size=(32, 5, 8, 5))
query = np.array([-.2, .6])
A = Encoder().encode(age, days, batch, cells, query)
assert isinstance(A, np.ndarray) and A.dtype == np.float64
assert A.shape == (2, 5, 5) and np.isfinite(A).all()
assert (A[:, 0] == 0).all() and np.max(np.linalg.norm(A, axis=(1, 2))) <= 2
print("Encoder interface OK")
