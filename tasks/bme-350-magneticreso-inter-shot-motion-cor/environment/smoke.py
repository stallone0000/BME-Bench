"""One interface-only fixture. No reconstruction quality checks."""
import numpy as np
from pipeline import process

rng = np.random.default_rng(42)
shape = (8,8,8)
maps = rng.normal(size=(8,*shape))+1j*rng.normal(size=(8,*shape))
maps /= np.linalg.norm(maps,axis=0)
idx = np.indices(shape)
mask = ((idx[2]-2*idx[1])[...,None]%4 == np.arange(8)%4)
condition = np.arange(8)//4
blob = np.exp(-((idx-3.5)**2).sum(0)/6.)
k = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(maps*blob,axes=(1,2,3)),
                                axes=(1,2,3),norm='ortho'),axes=(1,2,3))
shots = mask*k[...,None]
try:
    x,p,y = process(maps,mask,condition,.003,shots)
except NotImplementedError:
    raise SystemExit("Imports OK. ASL.reconstruct is unfinished.")
assert y.shape == shots.shape and np.isfinite(y).all()
print("Interface OK", x.shape, p.shape, y.shape)
