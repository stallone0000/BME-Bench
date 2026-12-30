#!/bin/bash
set -eu
cd /workspace
sed -i '/^def calibrate/,$d' decoder.py
cat >> decoder.py <<'PYCODE'
from scipy.special import expit, ndtr
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d


def radii(c, gates):
    coeff = personalize(*[torch.tensor(a) for a in (c['local'], c['remote'], gates)])
    return c['base'] + np.einsum('nak,hjk->hnaj', c['x'], coeff.numpy())


def calibrate(case):
    # Compute both detached teachers once, foreground in slot 1.
    l, u = case['local'], case['remote']
    endpoints = radii(case, np.ones_like(l))
    y = case['labels']
    r = np.arange(y.shape[-1])+.5
    probs = expit((endpoints[...,None]-r)*.8)
    distribution = torch.tensor(np.stack([1-probs,probs],axis=2))
    pseudo = proposal(*distribution, .78).numpy()
    known = y>=0
    mass = np.where(known,1./known.sum(),.055/case['base'].size)
    target_mass = (np.where(known,y,pseudo)*mass).sum(-1)
    X = case['x']
    def value_grad(flat):
        w = flat.reshape(l.shape)
        v = case['base'] + np.einsum('nak,hjk->hnaj',X,l+(u-l)*w)
        diff = v[0]-v[1]
        z = .8*(v[...,None]-r)
        # Sum over radial coordinates before projecting onto head coefficients.
        ez = np.exp(z)
        val = .5*((np.log1p(ez)*mass).sum() - .8*(v*target_mass).sum())
        grad = .4*((ez/(1+ez)*mass).sum(-1)-target_mass)
        grad[0] += .04*diff/diff.size
        grad[1] -= .04*diff/diff.size
        obj = val+.02*np.mean(diff**2)+.012*np.sum((w-.6)**2)
        dw = (u-l)*np.einsum('nak,hnaj->hjk',X,grad)+.024*(w-.6)
        return obj,dw.ravel()
    result = minimize(value_grad, np.full(l.size,.6), jac=True,method='L-BFGS-B',
                      bounds=[(0.,1.)]*l.size, options={'gtol':1.e-8,'ftol':1.e-15,'maxiter':300})
    return result.x.reshape(l.shape)


def bounds(case):
    y = case['labels']
    r = np.arange(y.shape[-1])+.5
    lower = np.where(y==1,r+.05,1.).max(-1)
    upper = np.where(y==0,r-.05,len(r)-1.).min(-1)
    return lower,upper


def feasible(case, p):
    lo,hi = bounds(case)
    p = np.clip(p,lo,hi)
    both = (p[...,0]+p[...,1]+2)*.5
    od = np.clip(both,np.maximum(lo[...,0],lo[...,1]+2),np.minimum(hi[...,0],hi[...,1]+2))
    return np.where((p[...,0]<p[...,1]+2)[...,None],np.stack([od,od-2],-1),p)


def motion_basis(c):
    # Site coefficient error, independent per-eye offsets, shared registration.
    X = c['x']
    n,a,f = X.shape
    basis = np.zeros((n,a,2,2*f+6*n))
    for k in range(2):
        basis[:,:,k,k*f:(k+1)*f] = X
    for i in range(n):
        s = 2*f+i*6
        basis[i,:,:,s:s+2] = np.eye(2)
        basis[i,:,:,s+2:s+6] = X[i,:,None,1:5]
    return basis.reshape(-1,basis.shape[-1])


def refine(case,gates):
    # Joint spectral inversion. Use a scale-matched derivative bank per tissue.
    a,b = radii(case,gates)
    center = .78*a+.22*b
    data = case['image'] @ np.linalg.inv(case['mixing']).T
    lo,hi = bounds(case)
    n,m,_ = a.shape
    size = data.shape[2]
    r = np.arange(size)+.5
    penalty = .23*(r[:,None]-r[None,:])**2
    result = np.empty_like(center)
    for k,s in enumerate(case['sigma']):
        coarse = center[...,k,None]
        f = gaussian_filter1d(data[...,k],.83,axis=1,mode='wrap')
        response = sum(-gaussian_filter1d(f,s*z,axis=2,order=1)*s*np.sqrt(2*np.pi*(1+z*z))
                       for z in (1.,1.55))/2
        # Score evidence under the decoder prior. Penalize annotation conflicts.
        unary = .5*((r-coarse)/1.85)**2 - 17*response
        unary += 5*(np.maximum(0,lo[...,k,None]-r)**2+np.maximum(0,r-hi[...,k,None])**2)
        cost = np.zeros((n,size))
        path = []
        for j in range(3*m):
            transition = cost[:,:,None]+penalty
            path.append(transition.argmin(1))
            cost = transition.min(1)+unary[:,j%m]
        idx = cost.argmin(1)
        pick = np.empty((n,m),int)
        for j in reversed(range(3*m)):
            if m<=j<2*m:
                pick[:,j-m] = idx
            idx = path[j][np.arange(n),idx]
        # Subpixel quadratic interpolation followed by periodic smoothing.
        left,mid,right = [np.take_along_axis(unary,np.clip(pick+o,0,size-1)[...,None],2)[...,0]
                          for o in (-1,0,1)]
        sub = np.clip(.5*(left-right)/np.maximum(.01,left+right-2*mid),-.8,.8)
        result[...,k] = r[pick]+sub
    # Huber regression of displacement from the edge traces, sharing motion.
    M = motion_basis(case)
    p = center.copy()
    for _ in range(12):
        w = np.minimum(1., .38/np.maximum(np.abs(p-result),1.e-6))
        left = M.T*w.ravel()
        coeff = np.linalg.solve(left@M + .28*np.eye(len(left)),left@(result-center).ravel())
        p = center + (M@coeff).reshape(center.shape)
    return feasible(case,p)-center
PYCODE
