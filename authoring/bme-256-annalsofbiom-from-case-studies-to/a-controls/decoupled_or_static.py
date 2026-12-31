import numpy as np
from scipy.ndimage import gaussian_filter

def reconstruct(vel, mag, venc, spacing, dt, radius, sigma):
    v = gaussian_filter(vel[1],(.66,.66,.88,.41,0))
    x,y = np.indices(v.shape[:2])-(v.shape[0]-1)/2
    v[np.hypot(x,y)*spacing[0]>=radius] = 0
    return v
