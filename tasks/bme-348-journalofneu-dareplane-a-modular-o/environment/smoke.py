"""One schema check on a uniform display clock. No performance test."""
import numpy as np
from speller import Speller

rng = np.random.default_rng(23)
board = Speller(np.arange(63))
f = board.run(board.sequences,4.2,np.arange(252))
board.calibrate(np.repeat(f[None],10,axis=0), rng.normal(size=(10,504,8)),np.arange(10))
board.begin()
for step in range(1,43):
    p, m, z, a = board.observe(f[:,6*step-6:6*step].copy(),rng.normal(size=(12,8)))
    p = np.asarray(p)
    assert p.shape==(63,) and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
    assert abs(p.sum()-1)<=1e-6 and type(m) is int
    key = board.poll(m)
    if key is not None:
        assert step>=5 and m==p.argmax()
        assert np.shape(z)==(12*step,8) and np.isfinite(z).all()
        assert np.ndim(a)==0 and np.isfinite(a) and a>0
        print("Interface OK")
        break
    assert m==-1 and a is None and z is None
else:
    raise AssertionError("missing selection")
