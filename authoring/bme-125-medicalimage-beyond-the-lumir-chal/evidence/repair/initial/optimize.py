import numpy as np
import torch
from scipy.ndimage import gaussian_filter as gaussian, distance_transform_edt
from scipy.fft import dctn, idctn


def features(img):
    mask = (img>0).astype('f')
    g = lambda a: gaussian(a, 2.5)
    mass = g(mask).clip(.01)
    avg = g(img)/mass
    detail = mask*(img/avg.clip(.1)-1)
    detail /= np.sqrt(g(detail**2)/mass+.006)
    dist = distance_transform_edt(mask)-distance_transform_edt(1-mask)
    return np.stack([detail,mask,np.tanh(dist/3.2)]).astype('f')


def align(model, fixed, moving, spacing):
    size = fixed.shape[2:]
    desc = np.stack([features(t[0,0].numpy()) for t in (fixed,moving)])
    center = lambda t: torch.nonzero(t[0,0]).float().mean(0)
    v = (center(moving)-center(fixed))[:,None,None,None].expand(3,*size).contiguous()
    warp = model.transformer
    # Neumann Laplacian in physical coordinates. Normalize to a 4 mm
    # reference step so the cutoff stays fixed across acquisition grids.
    frequencies = [(2 - 2*np.cos(np.pi*np.arange(n)/n)) * (4.0/h)**2
                   for n, h in zip(size, spacing)]
    freq = sum(np.ix_(*frequencies)).astype('f')
    for blur,steps,w,stiffness,tau in [
            (1.25,17,(1.,1.3,1.4),10.,.016),
            (.60,13,(1.,1.35,.50),30.,.07),
            (.15,20,(1.,1.25,.25),100.,.14)]:
        images = torch.from_numpy(gaussian(desc,(0,0,blur,blur,blur)))
        weight = torch.tensor(w)[:,None,None,None]
        reg = stiffness*freq*(freq**3+.003*freq+.0002)
        smooth = 1/(tau+reg)
        def solve(load):
            return torch.from_numpy(idctn(dctn(load.numpy(),axes=(1,2,3))*smooth,axes=(1,2,3)))
        for step in range(steps):
            half = torch.stack([-v,v])/8
            for _ in range(2):
                half = half + warp(half,half)
            left,right = warp(images,half)*weight
            grad = torch.stack(torch.gradient(.5*(left+right),dim=(1,2,3)))
            err = left-right
            robust = torch.rsqrt(1+err**2/.25)
            # Damped normal equations for the midpoint linearization.
            base = v
            for _ in range(4):
                residual = err - (grad*(v-base)[:,None]).sum(0)
                force = (grad*(residual*robust)).sum(1)
                delta = solve(tau*v + force) - v
                cost = ((grad*delta[:,None]).sum(0).square()*robust).sum()
                alpha = torch.clamp(tau*delta.square().sum()/(cost+1.e-10),.08,1.)
                v = v+alpha*delta
    return v[None]
