"""One interface-only check."""
import numpy as np
from engine import load, run


def check():
    r = np.random.default_rng(19)
    panel = np.array([[3,7],[1,4]])
    batch = dict(start=r.random((1,3,24),dtype=np.float32),
                 finish=r.random((1,3,24),dtype=np.float32),
                 prior=np.full((1,3,22),1/22), initial=np.full(3,1/3),
                 step=np.full((2,3,22,22),1/22),
                 switch=np.tile(np.eye(3),(2,1,1)), panel=panel,
                 gain=np.ones((2,2)), background=np.ones((2,2)),
                 order=np.tile(np.arange(3),(2,1)), flow=np.ones((2,3,22,22,22)),
                 cut=np.array([0]), balance=np.array([0]),
                 reset=np.ones((1,1)), seal=np.ones((1,1,3)),
                 routing=np.ones((1,1)), window=np.ones(2,dtype=np.int64),
                 accept=np.ones((2,3,3,8)), signal=np.ones((2,3,3,3,2,8,2)),
                 pulse=np.ones((1,2,2),dtype=np.int64), meter=np.array([[-1,1]]),
                 mix=np.full((2,3,3),1/3), y=np.ones((1,2,2),dtype=np.int64))
    atlas, cell, cap = run(*load(),batch)
    for x, shape in [(atlas,(1,3,11,24)),(cell,(1,2,3,11,2)),(cap,(1,2,3))]:
        assert x.shape == shape and np.isfinite(x).all() and x.min()>=0
    assert np.allclose(cell.sum((-2,-1)),1) and np.allclose(cap.sum(-1),1)
    print('interface OK')


if __name__ == '__main__':
    check()
