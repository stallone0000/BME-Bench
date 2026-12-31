"""One tiny shape check. No meaningful calibration or ground truth."""
import numpy as np
from model import Reconstruction

g = np.random.default_rng(7)
def sample(*shape):
    return g.random(shape,dtype=np.float32)

if __name__ == '__main__':
    m,n = 5,8
    f = np.arange(12)
    spectra = np.exp(-.5*(f[None,:]-np.arange(2,8)[:,None])**2).astype('f')
    atlas = sample(6,6,16,16)
    mask = np.ones(atlas.shape[1:],bool)
    a,b,v = Reconstruction()(sample(n,16,12,10), sample(16,6), spectra,
                             atlas, mask, sample(m,*mask.shape))
    for x, shape, limit in [(a,(n,6,10),2),(b,(n-m,6),4),(v,(n-m,6,16,16),np.inf)]:
        assert x.dtype in (np.float32,np.float64) and x.shape==shape
        assert np.isfinite(x).all() and abs(x).max()<=limit
    print("Interface OK")
