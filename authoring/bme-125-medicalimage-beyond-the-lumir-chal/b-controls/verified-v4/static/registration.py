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
        import numpy as np
        from scipy import ndimage as nd
        f,m=[x[0,0].numpy() for x in (fixed,moving)]
        step=np.asarray(spacing)
        shift=np.subtract(nd.center_of_mass(m>.12),nd.center_of_mass(f>.12))
        v=np.broadcast_to(shift[:,None,None,None],(3,*f.shape)).astype('f')
        return torch.tensor(v*step[:,None,None,None],dtype=torch.float32)[None]
