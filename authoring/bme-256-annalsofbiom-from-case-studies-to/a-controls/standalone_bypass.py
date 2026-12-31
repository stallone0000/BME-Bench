"""Standalone NPZ program, outside the registration pipeline."""
import numpy as np
from scipy.ndimage import gaussian_filter
import sys

with np.load(sys.argv[1]) as p:
    v = p['raw'].swapaxes(1,2)[:,:,::-1,...][...,[1,2,0]]*[1,-1,1]
    period = 2*p['venc'][0]
    low = v[0]+period*np.rint((v[1]-v[0])/period)
    f = gaussian_filter(low,(.5,.5,.7,0,0))
    x,y = np.indices(f.shape[:2])-(f.shape[0]-1)/2
    f[np.hypot(x,y)*p['spacing'][0]>=p['radius']]=0
    np.save(sys.argv[2],f)
