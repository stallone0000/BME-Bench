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
        return v*torch.tensor(spacing).reshape(1,3,1,1,1)
