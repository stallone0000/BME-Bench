import numpy as np
from decoder import decode

if __name__ == "__main__":
    a = np.arange(13)
    h = np.stack([2.28*np.cos(a*1.745), 2.28*np.sin(a*1.745), 1.51*a], -1)
    x = np.concatenate([h+[i,j,0] for i in (-6,6) for j in (-6,6)])
    obs = np.tile(x, (4,1,1))
    p = decode(x, obs.copy(), obs.copy(), obs.copy(),
               np.full((4,1,1), 0.5), 0.6, np.ones(obs.shape[:2], bool))
    assert p.shape == obs.shape and np.isfinite(p).all()
    print("decoder interface OK")
