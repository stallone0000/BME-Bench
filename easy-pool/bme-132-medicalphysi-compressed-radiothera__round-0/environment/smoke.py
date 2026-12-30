"""Interface check only. No dosimetric meaning."""

import numpy as np
from engine.factors import split, calibrate
from engine.optimization import Optimization

rng = np.random.default_rng(24)
case = dict(
    region=np.repeat(np.arange(4), 6),
    xyz=rng.normal(size=(24, 3)),
    cc=np.ones(24),
    shape=(2, 3, 3),
    fractions=2,
    rx=4.0,
    cap=3.0,
    max_gy=np.full(4, 6.0),
    mean_gy=np.full(2, 4.0),
    rank=3,
    threshold_perc=20.0,
)
A = 0.01 + rng.random((24, 18)) ** 4
S, H, W = split(A, case["threshold_perc"], case["rank"])
data, h, w = calibrate(case, S.copy(), H, W, A - S.toarray() - H @ W)
for arr, shape in zip((data, h, w), (S.data.shape, (24, 3), (3, 18))):
    assert np.shape(arr) == shape and np.isfinite(arr).all()
S.data = np.asarray(data, dtype=float)
x = Optimization(case).plan(S, h, w)
assert np.shape(x) == (18,) and np.isfinite(x).all()
print("Interface OK")
