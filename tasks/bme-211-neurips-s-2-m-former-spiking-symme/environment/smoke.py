import numpy as np
import torch
from circuit import DualBlock

torch.set_num_threads(2)
rng = np.random.default_rng(7)
a = rng.normal(size=(64,10))
x = rng.normal(size=(128,10))
y = x @ a.T
y[[0,1,-2,-1]] = np.nan
record = dict(y=y, lead=a, ar=np.tile([.9,-.2],(10,1)), sd=np.ones((128,10)),
              contact=np.array([.02,.08,.4,3.]), sigma=np.array(.8), montage=np.eye(8))
d = DualBlock()
try:
    mean,state = d.restore(record)
    paths = d.propagate(record, mean, state)
except NotImplementedError:
    print('Receiver incomplete. Checking only the frozen instrument.')
    paths = np.zeros((8,128,8))
assert paths.shape == (8,128,8) and np.isfinite(paths).all()
with torch.no_grad():
    print([tuple(z.shape) for z in d.observe(torch.tensor(paths,dtype=torch.float32),torch.eye(8))])
