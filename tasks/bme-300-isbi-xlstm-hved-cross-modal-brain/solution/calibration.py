"""Log receiver surface with robust exclusion and local variance estimation."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter as blur


def correct(scan, atlas, present, noise):
    xyz = np.indices(scan.shape[1:],dtype=float)
    xyz = xyz*2/(np.array(scan.shape[1:])[:,None,None,None]-1)-1
    x,y,z = xyz
    radius = (xyz**2).sum(0)
    B = np.array([1+0*x,x,y,z,x*y,y*z,z*x,x*x-y*y,y*y-z*z]).reshape(9,-1)
    mask = np.clip((radius-.56)*4,0,1).ravel()
    diff = torch.zeros_like(scan)
    sd = torch.ones_like(scan)
    for channel in np.flatnonzero(present.numpy()):
        a = atlas[channel].numpy()
        s = scan[channel].numpy()
        sigma = noise[channel].item()
        corrected = np.sqrt(np.maximum(.004,s*s-sigma**2))
        ratio = np.log(corrected/a).ravel()
        weights = mask
        for _ in range(5):
            U = B*weights
            fit = np.linalg.solve(U@B.T,U@ratio)
            field = B.T@fit
            err = ratio-field
            weights = mask / (1+(err/(sigma*3.5))**2)
        gain = np.exp(-field.reshape(a.shape))
        # Local residual log gain from inlier tissue, with ridge shrinkage
        # through regions where signal change and receive bias are confounded.
        confidence = weights.reshape(a.shape)
        drift = blur(err.reshape(a.shape)*confidence, 2.7)/(blur(confidence, 2.7)+.12)
        gain *= np.exp(-drift)
        delta = corrected*gain-a
        high = delta-blur(delta,.78)
        variation = np.sqrt(blur(high**2,1.6)) / .91
        adjusted = np.clip(variation,.72*gain*sigma,1.38*gain*sigma)
        diff[channel] = torch.from_numpy(delta)
        sd[channel] = torch.from_numpy(np.hypot(adjusted,.015))
    return diff.clamp(-1,1), sd.clamp(.01,1)
