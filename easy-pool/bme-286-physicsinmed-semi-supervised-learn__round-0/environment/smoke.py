import numpy as np
from extract import extract

r, c = np.ogrid[:56, :40]
mask = np.stack([2.0 * ((r-i)**2+(c-20)**2 < 5) for i in range(8,49,8)])
batch = dict(ct=np.full((2,56,40), 12.), mask=np.stack([mask]*2),
             pet=np.full((2,56,40), 36.), exposure=np.ones(2)*4,
             sigma=np.ones((2,2)), floor=np.ones(2))
x = extract(batch)
assert 1 <= x.shape[2] <= 16 and np.isfinite(x).all()
print("Interface OK", x.shape)
