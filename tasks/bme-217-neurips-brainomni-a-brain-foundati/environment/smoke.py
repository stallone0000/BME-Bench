import numpy as np
from run import run

p = dict(x=np.zeros((12, 32)), valid=np.ones((12, 32), bool),
         query=np.zeros((12, 34)), gain=np.ones(12), kind=np.arange(12) % 3,
         sigma=np.ones(12), tap=np.zeros(12), lag=np.ones(12, dtype=np.int64),
         psd=np.ones((16, 32)), budget=np.array(64))
z, w = run(p)
print(z.shape, w.shape)
