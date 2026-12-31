"""Schema check only."""
import numpy as np
from pathway import Pathway

if __name__ == '__main__':
    m = Pathway()
    r = np.random.default_rng(13)
    x = r.normal(size=(32, 6, 4))
    p = np.ones((8, 6), bool)
    y = m.harmonize(x, x, x[:, :, 0], x[:8], x[:8, :, 0], p)
    assert y.shape == (8, 6, 4)
    states, z = m.evaluate(y, p, np.zeros((8, 2, 4)))
    ab = m.calibrate(z, np.arange(8), np.arange(8) % 2)
    assert ab.shape == (10, 2)
    print("Interface OK")
