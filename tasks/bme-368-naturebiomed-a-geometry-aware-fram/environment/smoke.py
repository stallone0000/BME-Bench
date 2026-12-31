"""Shape check on one artificial system."""

from types import SimpleNamespace
import numpy as np
from utils.simulation import prepare_sim_data
from utils.inverse import process_evoked_sim

rng = np.random.default_rng(13)
v, m, c, t = 8, 5, 6, 12
xyz = rng.normal(size=(2 * v, 3)) * 30
modes = np.array([np.linalg.qr(rng.normal(size=(v, m)))[0] for _ in range(2)])
evals = np.tile(np.linspace(0, 0.02, m), (2, 1))
K = rng.normal(size=(c, 2 * v))
K -= K.mean(0)
Y = rng.normal(size=(c, 2 * t))
Y -= Y.mean(0)
y, w, f = prepare_sim_data(Y, K, xyz, evals, modes)
assert (
    y.shape == (c, t)
    and w.shape == (c, c)
    and f.shape[0] == 2 * m
    and 1 <= f.shape[1] <= 2 * m
)
x, _ = process_evoked_sim(
    SimpleNamespace(data=y, nave=1),
    w,
    f,
    *evals,
    *modes,
    [dict(vertno=np.arange(v))] * 2,
    K,
)
assert x.shape == (2 * v, t) and np.isfinite(x).all()
print("Interface OK")
