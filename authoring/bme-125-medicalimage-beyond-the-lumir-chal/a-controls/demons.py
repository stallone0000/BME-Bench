"""Symmetric multi-resolution forces in a stationary velocity chart."""
import numpy as np
from scipy.ndimage import gaussian_filter as smooth
import torch
from torch.nn.functional import interpolate
from geometry import SpatialTransformer


def channels(x):
    x = x[0,0].numpy()
    mask = (x>0).astype('f')
    g = lambda a:smooth(a,2.7)
    mass = g(mask).clip(.01)
    mean = g(x)/mass
    variance = g(x*x)/mass-mean*mean
    local = mask*(x-mean)/np.sqrt(variance.clip(0)+(.10*mean)**2+.0001)
    return torch.tensor(np.stack([np.clip(local,-2.5,2.5),1.7*mask]))


def register(model, fixed, moving):
    images = torch.stack([channels(x) for x in (fixed,moving)])
    full = np.array(images.shape[2:])
    center = lambda x: torch.nonzero(x[0,0]).float().mean(0)
    v = (center(moving)-center(fixed))[:,None,None,None].expand(3,*full)
    prev = full
    for factor,n,fluid,diff in [(2.5,20,1.25,.62),(1.6,20,1.35,.55),(1.,30,1.55,.47)]:
        size = np.rint(full/factor).astype(int)
        resize = lambda x: interpolate(x,size=size.tolist(),mode='trilinear',align_corners=True)
        ratio = torch.tensor((size-1)/(prev-1)).float()[:,None,None,None]
        v = resize(v[None])[0]*ratio
        prev = size
        sigma = factor*.43
        pair = resize(torch.tensor(smooth(images.numpy(),[0,0,sigma,sigma,sigma])))
        warp = SpatialTransformer(size.tolist())
        for _ in range(n):
            half = torch.stack([-v,v])/8
            for step in range(2):
                half = half + warp(half,half)
            left,right = warp(pair,half)
            grad = torch.stack(torch.gradient((left+right)*.5,dim=(1,2,3)))
            residual = left-right
            denom = grad.square().sum(0) + residual.square() + .012
            force = (grad*(residual/denom)).sum(1)
            update = smooth(force.numpy(),(0,fluid,fluid,fluid))
            v = torch.from_numpy(smooth(v.numpy()+1.5*update,(0,diff,diff,diff)))
    # Bound the variation if the numerical integration shows a fold risk.
    for _ in range(5):
        fields = model(torch.stack([v,-v]))
        grads = torch.stack(torch.gradient(fields,dim=(2,3,4)),dim=-1)
        if torch.linalg.det(grads.movedim(1,-2)+torch.eye(3)).min()>.22:
            break
        v = torch.from_numpy(smooth(v.numpy(),(0,.8,.8,.8)))
    return torch.from_numpy(smooth(v.numpy(),(0,1.35,1.35,1.35)))[None]
