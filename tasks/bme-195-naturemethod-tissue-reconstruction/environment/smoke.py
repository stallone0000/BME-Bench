import numpy as np
from models.engine import Section, inputs
from models.model import Model

rng = np.random.default_rng(51)
n, m = 20, 12
data = dict(x=rng.normal(size=(n, 16)), anchor=rng.uniform(-.3, .3, (m, 2)),
            kind=np.arange(n) % 4, lane=np.arange(n) % 2, noise=np.ones(n),
            scales=np.array([.22, .07]), warp=np.eye(2), amp=np.ones(4),
            seed=np.array(77), mix=np.eye(n), read=np.full(n,.1), focus=np.array(.1))
assay = dict(count=np.zeros((n-m, n-m), dtype=np.int64), efficiency=np.ones(n-m),
             radius=np.array(.12), rate=np.array(1.), ambient=np.array(.01),
             mix=np.eye(n-m), slip=np.array(.01), recoil=np.array(1.),
             bins=np.array(10), scan=np.zeros((24,2)), carry=np.array(0.),
             axis=np.tile([1.,0.],(n-m,1)), period=np.array(.2),
             fringe=np.zeros((n-m,2)), scatter=np.array(.2))
model = Model(data)
def predict(t, state):
    available = [] if t == 8 else ([assay] if t > 4 else [assay] * (2 if t > 1 else 3))
    return model(inputs(data, t, state, available))
trace, result = Section(data, predict).run()
assert len(trace) == 8 and result.shape == (n-m, 2) and np.isfinite(result).all()
print('Interface OK')
