import torch
import torch.nn as nn
from geometry import SpatialTransformer


class VecInt(nn.Module):
    """
    Integrates a vector field via scaling and squaring.
    """

    def __init__(self, inshape, nsteps):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec

    def estimate(self, fixed, moving, spacing):
        """Return stationary physical velocity [1,3,D,H,W] in mm per unit time."""
        center = lambda t: (t[0,0]>0).nonzero().float().mean(0)
        v = (center(moving)-center(fixed)).reshape(1,3,1,1,1).expand(1,3,*fixed.shape[2:]).contiguous()
        import numpy as np
        from scipy.ndimage import gaussian_filter
        def smooth(a,width):
            sig = [width*4/h for h in spacing]
            return torch.from_numpy(gaussian_filter(a.numpy(),(0,0,*sig)))
        x = torch.cat([fixed,moving])
        mask = (x>0).float()
        mass = smooth(mask,3).clamp_min(.02)
        mean = smooth(x,3)/mass
        std = (smooth(x*x,3)/mass-mean.square()).clamp_min(.01).sqrt()
        desc = torch.cat([mask*((x-mean)/std).clamp(-3,3),1.6*mask],1)
        for scale,fluid,elastic,count in [(1.6,3,.65,18),(.8,2.4,.5,20),(.32,2,.36,22)]:
            channels = smooth(desc,scale)
            for _ in range(count):
                half = torch.cat([-v,v])/8
                for _ in range(2):
                    half += self.transformer(half,half)
                left,right = self.transformer(channels,half).chunk(2)
                g = torch.stack(torch.gradient((left+right)/2,dim=(2,3,4)),2)
                delta = (left-right).unsqueeze(2)
                w = 1/(1+delta.square())
                force = (w*g*delta).sum(1)
                norm = (w*(g.square().sum(2,keepdim=True)+delta.square())).sum(1)
                step = smooth(force,fluid)/(smooth(norm,fluid)+.003)
                v = smooth(v+step,elastic)
        v = smooth(v,1.5)
        return v*torch.tensor(spacing).reshape(1,3,1,1,1)
