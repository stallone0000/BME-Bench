import numpy as np
from recon.pipeline import features

r = np.random.default_rng(42)
y = (r.normal(size=(3, 4, 16, 16))+1j*r.normal(size=(3, 4, 16, 16))).astype('complex64')
s = np.full_like(y, .5)
shot = np.arange(256).reshape(16, 16).astype('int32') % 4
p, bank = features(y, s, shot, .01)
print("Interface OK", p.shape, bank.shape)
