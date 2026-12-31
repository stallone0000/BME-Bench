import torch
import numpy as np
from core.encoder import Encoder, Recovery
from core.probe import Readout

torch.set_num_threads(2)
rng = np.random.default_rng(17)
x = rng.normal(size=(8, 500, 96))
v = rng.normal(size=(8, 500, 2))
r = Recovery(x, 6)
p = Readout(x, v, 6)
obs = rng.normal(size=(6, 96))
obs[0, 2] = np.nan
y = r.step(obs)
assert y.shape == (6, 96) and np.isfinite(y).all()
z = Encoder.load().embed(y[:, None])[:, 0]
assert z.shape == (6, 256)
q = p.step(y)
assert q.shape == (6, 2) and np.isfinite(q).all()
print('One frame OK')
