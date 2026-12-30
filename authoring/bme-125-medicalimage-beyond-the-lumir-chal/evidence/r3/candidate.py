import numpy as np
import torch
from scipy.ndimage import gaussian_filter as gaussian, distance_transform_edt, binary_erosion, laplace
from scipy.spatial.distance import cdist



def features(img):
    mask = (img>0).astype('f')
    g = lambda a: gaussian(a, 2.5)
    mass = g(mask).clip(.01)
    avg = g(img)/mass
    detail = mask*(img/avg.clip(.1)-1)
    detail /= np.sqrt(g(detail**2)/mass+.006)
    dist = distance_transform_edt(mask)-distance_transform_edt(1-mask)
    return np.stack([detail,mask,np.tanh(dist/3.2)]).astype('f')


def sharpness(img):
    # Interior high-frequency energy relative to foreground intensity.
    mask = img > 0
    return laplace(img)[binary_erosion(mask)].std() / img[mask].mean()


def align(model, fixed, moving, spacing):
    size = fixed.shape[2:]
    scans = [t[0,0].numpy() for t in (fixed,moving)]
    sharp = np.array([sharpness(img) for img in scans])
    mismatch = sharp.min() < .8 * sharp.max()
    if mismatch:
        # Match resolution before local contrast normalization.
        j = sharp.argmax()
        scans[j] = gaussian(scans[j], .5) * (scans[j] > 0)
    desc = np.stack([features(img) for img in scans])
    center = lambda t: torch.nonzero(t[0,0]).float().mean(0)
    v = (center(moving)-center(fixed))[:,None,None,None].expand(3,*size).contiguous()
    warp = model.transformer
    # Isotropic long-wavelength covariance, discretized by tensor quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    pts = np.stack(np.meshgrid(nodes,nodes,nodes,indexing='ij'),-1).reshape(-1,3)
    root = np.sqrt(np.einsum('i,j,k->ijk',weights,weights,weights).ravel()/8)
    radii = cdist(pts,pts)*np.mean(np.multiply(size,spacing))*.5
    wavelengths = [160,185,220,270,350] if mismatch else [115,125,140,165,200,260,340]
    kernel = .5 + np.mean([np.sinc(2*radii/w) for w in wavelengths],0)
    eig, modes = np.linalg.eigh(root[:,None]*kernel*root)
    keep = eig>1.e-8
    modes = modes[:,keep].astype('f')
    precision = (1/eig[keep]).astype('f')
    basis = []
    for n in size:
        x = (np.arange(n)+.5)*2/n-1
        b = np.polynomial.legendre.legvander(x,7)
        q = np.polynomial.legendre.legvander(nodes,7)
        basis.append((b@np.linalg.inv(q)/np.sqrt(weights*n/2)).astype('f'))
    def transform(x, inverse=False):
        for axis, q in enumerate(basis,1):
            x = np.moveaxis(np.moveaxis(x,axis,-1) @ (q.T if inverse else q),-1,axis)
        return x

    for blur,steps,w,stiffness,tau in [
            (1.25,9,(1.,1.3,1.4),10.,.016),
            (.60,8,(1.,.8,.3),30.,.07),
            (.15,12,(1.,.3,.1),24.,.08)]:
        images = torch.from_numpy(gaussian(desc,(0,0,blur,blur,blur)))
        weight = torch.tensor(w)[:,None,None,None]
        reg = stiffness*precision*(2e-7 if mismatch else 7e-7)
        smooth = 1/(tau+reg)
        def solve(load):
            coeff = transform(load.numpy()).reshape(3,-1) @ modes
            data = (coeff*smooth) @ modes.T
            return torch.from_numpy(transform(data.reshape(3,8,8,8), True))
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
            for _ in range(3):
                residual = err - (grad*(v-base)[:,None]).sum(0)
                force = (grad*(residual*robust)).sum(1)
                delta = solve(tau*v + force) - v
                cost = ((grad*delta[:,None]).sum(0).square()*robust).sum()
                alpha = torch.clamp(tau*delta.square().sum()/(cost+1.e-10),.08,1.)
                v = v+alpha*delta
    return v[None]
