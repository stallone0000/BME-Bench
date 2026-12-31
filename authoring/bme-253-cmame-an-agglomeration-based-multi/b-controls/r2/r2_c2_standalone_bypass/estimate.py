import numpy as np

def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    b = frames.shape[2]
    med = np.nanmedian(frames, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    return np.clip(med, 0.0, 0.8).astype(np.float64)
