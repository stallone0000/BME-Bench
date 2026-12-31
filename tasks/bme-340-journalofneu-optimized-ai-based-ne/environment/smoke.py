import numpy as np
from pipeline import solve, decode


def sample():
    rng = np.random.default_rng(0)
    return dict(bold=rng.normal(size=(2, 64, 12)), parcel=np.repeat(np.arange(2), 6),
                onset=np.array([[2, 9, 15, 24], [1, 7, 13, 20]]),
                event=np.array([[-1, 0, 1, 2], [2, 1, 0, -1]]),
                anchor=rng.normal(size=(1, 12)),
                local=rng.normal(size=(48, 12)), label=np.tile(np.arange(24), 2),
                structure=rng.normal(size=(24, 8)), tokens=rng.normal(size=(24, 2, 8)))


if __name__ == '__main__':
    data = sample()
    h, b = solve(data)
    assert h.shape == (2, 2, 30) and b.shape == (3, 12)
    assert np.isfinite(h).all() and np.isfinite(b).all()
    visual, context = decode(data, b)
    assert visual.shape == (3, 8) and context.shape == (3, 2, 8)
    print("Interface OK")
