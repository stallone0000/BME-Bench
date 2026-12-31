import numpy as np
from phantom import mechanics


def score(c, target, out):
    x = c["points"] * c["spacing"]
    f = c["faces"]
    y = out["x"]
    assert y.shape == target.shape and np.isfinite(y).all()
    assert np.max(abs(y[0] - x)) <= 1e-7
    assert np.max(abs((y - x).mean(axis=1))) <= 1e-6
    assert np.max(np.linalg.norm(y - x, axis=2)) <= 9
    E, p, A, J = mechanics(x, f, y)
    assert J.min() >= 0.35 and J.max() <= 2.3, (J.min(), J.max())
    D = abs(p - c["mean"]) / c["std"]
    for name, val in [("strain", E), ("distance", D)]:
        got = out[name]
        assert got.shape == val.shape and np.max(abs(got - val)) <= 1e-6, name
    Et, pt, _, _ = mechanics(x, f, target)
    Dt = abs(pt - c["mean"]) / c["std"]

    def rms(v, weights):
        return np.sqrt(np.average(v, weights=np.broadcast_to(weights, v.shape)))

    def xyz(v):
        return np.sqrt(np.mean((v**2).sum(-1)))

    err = y - target
    focus = Dt[1:] >= np.quantile(Dt[1:], 0.9)
    return np.array(
        [
            xyz(err[1:]),
            xyz(err - np.roll(err, 1, axis=0)),
            rms(((E[1:] - Et[1:]) ** 2).sum((-1, -2)), A),
            rms((p[1:] - pt[1:]) ** 2, A * focus),
            rms((D[1:] - Dt[1:]) ** 2, A),
        ]
    )
