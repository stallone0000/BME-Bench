#!/bin/bash
set -eu
cd /workspace
sed -i '/^def calibrate/,$d' decoder.py
cat >> decoder.py <<'PYCODE'
from scipy.special import expit, ndtr
from scipy.optimize import minimize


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
    a,b = radii(case,gates)
    center = .78*a+.22*b
    optical = case['image'] @ np.linalg.inv(case['mixing']).T
    data = optical[...,:2].swapaxes(-1,-2)
    r = np.arange(data.shape[-1])+.5
    s = case['sigma'][:,None]
    basis = motion_basis(case)
    # Bound the high-frequency energy of the inferred surface. A low weight
    # on the cup leaves room for localized rim defects.
    def high(x):
        f = np.fft.fftfreq(x.shape[1])*x.shape[1]
        filt = (np.abs(f)[:,None]>np.array([9,19]))*np.array([1.,.8])
        ext = filt.reshape((1,)+filt.shape+(1,)*(x.ndim-3))
        return np.fft.ifft(ext*np.fft.fft(x,axis=1),axis=1).real
    m = high(basis.reshape(*center.shape,-1)).reshape(basis.shape)
    reg = 24.*m.T@m+.15*np.eye(m.shape[1])
    offset = 24.*m.T@high(center).ravel()
    p = center.copy()
    for j in range(8):
        t = r-p[...,None]
        shape = ndtr(-t/s)
        edge = np.exp(-.5*(t/s)**2)/(s*np.sqrt(2*np.pi))
        window = np.exp(-.5*(t/(np.array([2.25,2.0])[:,None]*s))**2)
        crescent = np.exp(-.5*((t-4.0)/2.0)**2)
        crescent[...,1,:] = 0.
        design = np.stack([np.ones_like(t),shape,t,edge,crescent],-1)
        mat = design.swapaxes(-1,-2)*window[...,None,:]
        hess = mat@design+np.diag([.001,.03,24.,.003,.62])
        rhs = (mat@data[...,None])[...,0]+[0,.03,0,0,.022]
        fit = np.linalg.solve(hess,rhs[...,None])[...,0]
        change = fit[...,3]/np.clip(fit[...,1],.4,2.5)
        confidence = np.clip(fit[...,1],.18,1.35)**2
        confidence /= np.sqrt(1+(change/max(.55,2.-j*.4))**2)
        left = basis.T*confidence.ravel()
        target = (p-center+np.clip(change,-1.8,1.8)).ravel()
        coeff = np.linalg.solve(left@basis+reg,left@target-offset)
        p = center+(basis@coeff).reshape(center.shape)
    return feasible(case,p-.97*high(p))-center
PYCODE
