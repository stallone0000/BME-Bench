import numpy as np
import torch
from scipy.ndimage import gaussian_filter as gaussian, distance_transform_edt



def features(img, fine=False):
    mask = (img>0).astype('f')
    g = lambda a: gaussian(a, 1.15 if fine else 2.5)
    mass = g(mask).clip(.01)
    avg = g(img)/mass
    detail = mask*(img/avg.clip(.1)-1)
    detail /= np.sqrt(g(detail**2)/mass+(.001 if fine else .006))
    dist = distance_transform_edt(mask)-distance_transform_edt(1-mask)
    return np.stack([detail,mask,np.tanh(dist/3.2)]).astype('f')


def rotation(v, spacing, support):
    """Fit the skew part of the physical velocity gradient over brain tissue."""
    axes = [(np.arange(n)-(n-1)/2)*h for n,h in zip(v.shape[1:],spacing)]
    xyz = np.stack(np.meshgrid(*axes,indexing='ij'),-1)
    a = xyz[support]
    b = v.numpy().transpose(1,2,3,0)[support]*spacing
    mat = np.linalg.lstsq(a-a.mean(0),b-b.mean(0),rcond=None)[0]
    spin = (mat-mat.T)*.5
    return torch.from_numpy(((xyz@spin)/spacing).transpose(3,0,1,2).astype('f'))


def align(model, fixed, moving, spacing):
    size = fixed.shape[2:]
    desc = np.stack([features(t[0,0].numpy()) for t in (fixed,moving)])
    center = lambda t: torch.nonzero(t[0,0]).float().mean(0)
    v = (center(moving)-center(fixed))[:,None,None,None].expand(3,*size).contiguous()
    warp = model.transformer
    # Separable covariance on the finite field of view.
    basis, spectra = [], []
    for n,h in zip(size,spacing):
        x = np.arange(n)*h/46.
        eig, q = np.linalg.eigh(np.exp(-.5*(x[:,None]-x)**2))
        keep = eig > eig[-1]*1.e-6
        basis.append(q[:,keep].astype('f'))
        spectra.append((eig[-1]/eig[keep]).astype('f'))
    a,b,c = np.ix_(*spectra)
    precision = a*b*c
    def transform(x, inverse=False):
        for axis, q in enumerate(basis,1):
            x = np.moveaxis(np.moveaxis(x,axis,-1) @ (q.T if inverse else q),-1,axis)
        return x
    fine = False
    for blur,steps,w,stiffness,tau in [
            (1.25,12,(1.,1.3,1.4),10.,.016),
            (.60,10,(1.,1.35,.50),30.,.07),
            (.15,16,(1.,1.25,.25),100.,.14)]:
        spin = 0.
        if blur < .3:
            texture = np.stack([features(t[0,0].numpy(), True) for t in (fixed,moving)])
            a,b = warp(torch.from_numpy(texture),torch.stack([-v,v])*.5)
            valid = (a[1]*b[1] > .95)
            corr = torch.cosine_similarity(a[0][valid], b[0][valid],dim=0)
            # Trust fine texture only when it is reproducible after coarse alignment.
            fine = corr > .88
            if fine:
                desc = texture
                w, stiffness, tau = (1.,.1,.05), 24., .08
                # Regularize the nonrigid residual without damping global pose.
                spin = rotation(v, spacing, desc[:,1].sum(0)>0)
        images = torch.from_numpy(gaussian(desc,(0,0,blur,blur,blur)))
        weight = torch.tensor(w)[:,None,None,None]
        reg = stiffness*precision*1.e-5
        smooth = 1/(tau+reg)
        def solve(load):
            return torch.from_numpy(transform(transform(load.numpy())*smooth, True))
        for step in range(steps):
            half = torch.stack([-v,v])/8
            for _ in range(2):
                half = half + warp(half,half)
            left,right = warp(images,half)*weight
            grad = torch.stack(torch.gradient(.5*(left+right),dim=(1,2,3)))
            err = left-right
            if fine:
                # Remove residual bias, then downweight locally inconsistent
                # texture and high-contrast tissue transitions.
                support = (left[1]*right[1]/weight[1].square()).clamp(0,1)
                g = lambda t: torch.from_numpy(gaussian(t.numpy(),2.5))
                err[0] -= g(support*err[0])/g(support).clamp_min(.05)
                avg = .5*(left[0]+right[0])
                scale = torch.sqrt(.08/(.01+g(err[0]**2))) * torch.rsqrt(1.+avg.square()*6)
                grad[:,0] *= scale
                err[0] *= scale
            robust = torch.rsqrt(1+err**2/(.03 if fine else .25))
            # Damped normal equations for the midpoint linearization.
            base = v
            for _ in range(3):
                residual = err - (grad*(v-base)[:,None]).sum(0)
                force = (grad*(residual*robust)).sum(1)
                delta = spin + solve(tau*(v-spin) + force) - v
                cost = ((grad*delta[:,None]).sum(0).square()*robust).sum()
                alpha = torch.clamp(tau*delta.square().sum()/(cost+1.e-10),.08,1.)
                v = v+alpha*delta
    return v[None]
