import numpy as np
from pipeline import run

n = 128
x = np.zeros((n, 3, 6))
q = np.zeros((n, 3, 4))
q[..., 0] = 1
lab = np.zeros((1536, 3, 6))
x[..., 2] = 9.80665
clock = np.full((n, 2), np.nan)
clock[::20] = np.arange(0, n, 20)[:, None]
for a in run(x, q, clock, lab, np.full((1536, 2), .5)):
    assert a.shape == (n, 2) and np.isfinite(a).all()
print("Interface OK")
