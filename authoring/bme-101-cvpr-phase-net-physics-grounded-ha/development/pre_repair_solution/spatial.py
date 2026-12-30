import numpy as np
from torch import nn


class SpatialAttentionHead(nn.Module):
    """Robust photometric consensus with a memory of local deformation."""
    def __init__(self, in_channels):
        super().__init__()
        self.cast = np.zeros((8,8))
        self.G = np.broadcast_to(np.eye(2)*2., (8,8,2,2)).copy()
        self.rhs = np.full((8,8,2),.9)

    def forward(self, frame):
        live = frame[:,:,0]>0
        if not live.any():
            self.cast *= .85
            return np.zeros_like(self.cast)
        r,g,b = (-np.log(frame[:,:,:3].clip(1e-7)/frame[:,:,3:6])).transpose(2,0,1)
        k,s = frame[:,:,6],frame[:,:,7]
        value = (g-.5*(r+b))/k
        shade = (r+b)/.10
        tilt = (r-b)/.02
        # Two signed photometric references. Fit a separate nuisance
        # transfer at each region against a common pulsatile intercept.
        features = np.stack([shade,tilt],-1)*(.005/k)[...,None]
        beta = np.linalg.solve(self.G,self.rhs[...,None])[...,0]
        offset = np.sum(features*beta,axis=-1)
        estimate = value-offset
        uncertainty = np.sum(features**2,axis=-1)
        prec = live/(s*s+.03*uncertainty+.015)
        target = (prec*estimate).sum()/prec.sum()
        for _ in range(2):
            good = prec/(1+.21*((estimate-target)/s)**2)
            target = (good*estimate).sum()/good.sum()
        err = np.where(live,value-target,0.)
        reg = features*live[...,None]
        self.G += reg[...,None]*reg[...,None,:]
        self.rhs += reg*err[...,None]
        self.cast = .75*self.cast+.25*np.where(live,(estimate-target).clip(-1,1),0.)
        risk = offset + self.cast
        prior = live/(s**1.3*(1+.38*uncertainty))
        w = prior/(1+(risk/.235)**2)**1.6
        w /= w.sum()
        # Control residual bias in the aggregate under a convex mask.
        for _ in range(3):
            center = (w*value).sum()
            scale = (w*(value-center)**2).sum()+.018
            w *= np.exp(((target-center)*(value-center)/scale).clip(-1,1))
            w /= w.sum()
        for _ in range(8):
            w /= w.sum()
            if w.max() < .130:
                break
            w = np.minimum(w,.116)
        w /= w.sum()
        mix = min(1., (.128-1/live.sum())/max(1.e-8,w.max()-1/live.sum()))
        w = mix*w + (1-mix)*live/live.sum()
        return np.log(w.clip(1e-15))
