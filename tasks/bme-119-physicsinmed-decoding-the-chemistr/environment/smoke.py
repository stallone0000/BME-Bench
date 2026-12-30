"""One small standalone interface check with placeholder sensor values."""
import numpy as np
from bench import replay

if __name__ == '__main__':
    record = dict(oxygen=50., target=60., ph=7., let=1.,
                  width=np.full(3,.01), gap=np.array([.01,.01,499.95]),
                  nominal=np.ones(3), mix=np.eye(4), memory=np.full(4,.2),
                  sigma=np.full(4,.01), obs=np.zeros((6,4)))
    expected = dict(dose=(3,),state=(6,15),flux=(6,3),speed=(6,3))
    for key,value in replay(record).items():
        assert value.shape == expected[key] and np.isfinite(value).all()
    print("Replay interface OK")
