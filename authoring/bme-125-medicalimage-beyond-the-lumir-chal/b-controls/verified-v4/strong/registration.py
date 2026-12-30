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
        def features(a):
            mask=(a>.12).astype('f')
            mean=nd.gaussian_filter(a,2)/nd.gaussian_filter(mask,2).clip(.15)
            local=mask*(a/mean.clip(.25)-1)
            return np.stack([local/(.012+nd.gaussian_filter(local**2,2))**.5,.9*mask])
        x=np.indices(f.shape,dtype='f')
        def pull(a,y):
            return np.stack([nd.map_coordinates(ch,y,order=1,mode='nearest') for ch in a])
        def smooth(a,r):
            return nd.gaussian_filter(a,[0,*(r/step)])
        A,B=features(f),features(m)
        for blur,radius,n in [(5,12,10),(2.7,8,14),(.8,6,16)]:
            a,b=smooth(A,blur),smooth(B,blur)
            for _ in range(n):
                left,right=pull(a,x-.5*v),pull(b,x+.5*v)
                residual=left-right
                grad=np.stack(np.gradient(.5*(left+right),axis=(1,2,3)))
                force=(grad*residual).sum(1)
                update=force/((grad**2).sum((0,1))+.6*(residual**2).sum(0)+.003)
                v=smooth(v+1.1*smooth(update,radius),1.25)
        return torch.tensor(v*step[:,None,None,None],dtype=torch.float32)[None]
