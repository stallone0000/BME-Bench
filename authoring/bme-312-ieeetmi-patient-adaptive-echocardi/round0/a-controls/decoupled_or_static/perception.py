import numpy as np
from scipy.interpolate import CubicSpline


class Perception:
    def __init__(self, calibration):
        self.frame = calibration

    def posterior_sample(self, measurements, mask, previous, seed):
        lines = np.flatnonzero(mask[0,:,-1])
        grid = np.clip(np.arange(96), lines[0], lines[-1])
        y = measurements[:,lines,-1]
        spatial = CubicSpline(lines, y, axis=1, bc_type='natural')(grid)
        updated = self.frame+CubicSpline(lines,y-self.frame[:,lines],axis=1, bc_type='natural')(grid)
        self.frame = (.7*updated+.3*spatial).clip(0,1)
        p = np.stack([spatial,updated,self.frame,self.frame]).clip(0,1)
        p[:,:,lines] = y
        past = np.tile(measurements[None,...,:2],(4,1,1,1)) if previous is None else previous[...,1:]
        return np.concatenate([past,p[...,None]],axis=-1)
