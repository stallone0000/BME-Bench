import numpy as np
from scipy.fft import fft
from scipy.linalg.lapack import dpotrf, dpotri
from core import Decoder, TIME, SCALE, L, P1, P2, N, basis, spline_matrix

B = basis().T.copy()
CROP = slice(P1-N//2, P2-N//2)
S = np.r_[SCALE, 1.]
FACTOR = np.stack((-2j*np.pi*TIME, -TIME, np.full(N, 1j)))


def spectra(x, derivative=True):
    f, d, p = x[:, 8:].T
    rot = np.exp((-2j*np.pi*f-d)[:,None]*TIME + 1j*p[:,None])
    fid = rot[:,None,:]*B
    if derivative:
        summed = (x[:,:8] @ B)*rot
        fid = np.concatenate((fid, summed[:,None,:]*FACTOR), axis=1)
    return fft(fid, overwrite_x=True)[:,:,CROP].real.copy()


def align(y, gain):
    # Search a joint shift and phase dictionary in the high-pass subspace.
    q = np.linalg.qr(spline_matrix(12))[0]
    def whiten(v):
        return v - (v@q)@q.T
    shifts = np.arange(-44,45,2)
    phases = np.linspace(-1.2,1.2,9)
    f,p = np.meshgrid(shifts, phases)
    rot = np.exp((-2j*np.pi*f.ravel()-35)[:,None]*TIME + 1j*p.reshape(-1,1))
    ref = whiten(fft(rot*(S@B))[:,CROP].real)
    ref /= np.linalg.norm(ref,axis=1,keepdims=True)
    hp = whiten(y/gain[:,None])
    index = np.argmax(np.clip(hp,-65,115)@ref.T, axis=1)
    return np.column_stack((gain[:,None]*S, f.ravel()[index], np.full(len(y),35.), p.ravel()[index]))


def bound(x):
    return np.clip(x,[.26]+[0]*7+[-48,4,-1.45],[5.95]*8+[48,100,1.45])


def equations(x, y, sigma, design, weights, ridge, jac=None):
    if jac is None:
        jac = spectra(x)
    pred = np.einsum('ij,ijk->ik',x[:,:8],jac[:,:8])
    r = y-pred
    a = np.concatenate((jac, np.broadcast_to(design.T, (len(y),)+design.T.shape)),axis=1)
    w = weights/sigma[:,None]**2
    gram = (a*w[:,None,:])@a.transpose(0,2,1)
    rhs = np.einsum('ijk,ik->ij',a,w*r)
    gram[:,11:,11:] += np.eye(design.shape[1])*ridge
    return gram, rhs, r, jac


def solve(g, b):
    return np.linalg.solve(g, b[...,None])[...,0]


def reweight(r, sigma, cutoff):
    return 1/(1+(r/(cutoff*sigma[:,None]))**6)


def initialize(y, gain, sigma):
    x = align(y,gain)
    w = np.ones_like(y)
    design = spline_matrix(12)
    inv = 1/np.r_[.37*S, 40, 24, .85]**2
    center = np.column_stack((gain[:,None]*S, x[:,8:]))
    for cutoff in (4.2,3.6,3.3,3.3,3.3):
        g,b,r,jac = equations(x,y,sigma,design,w,.004)
        g[:,:11,:11] += np.diag(inv)
        b[:,:11] += (center-x)*inv
        step = solve(g,b)
        x = bound(x+step[:,:11])
        resid = r-step[:,11:]@design.T-np.einsum('ij,ijk->ik',step[:,:11],jac)
        w = reweight(resid,sigma,cutoff)
    # Compare model complexity costs with the same robust sample weights.
    jac = spectra(x)
    scores = []
    for k in (3,6,9,12):
        d = spline_matrix(k)
        g,b,r,_ = equations(x,y,sigma,d,w,.0025,jac)
        g[:,:11,:11] += np.diag(inv)
        scores.append(-np.sum(b*solve(g,b))/len(y)+2.0*k)
    return x, w, (3,6,9,12)[np.argmin(scores)]


def baseline(x,y,sigma,design,w):
    a = spectra(x,False)
    r = y-np.einsum('ij,ijk->ik',x[:,:8],a)
    wd = design.T*(w/sigma[:,None]**2)[:,None,:]
    c = solve(wd@design+.002*np.eye(design.shape[1]),np.einsum('ijk,ik->ij',wd,r))
    return c,r-c@design.T


def kernels(tissue,gain):
    n = len(gain)
    m = int(np.sqrt(n))
    coord = np.indices((m,m)).reshape(2,n).T
    dist = ((coord[:,None]-coord)**2).sum(2)
    plane = (coord-(m-1)/2)/m
    spatial = lambda length: np.exp(-.5*dist/length**2)
    eye = np.eye(n)
    conc = (.13**2+.34**2*(tissue@tissue.T)+.066**2*spatial(2.85)+.023**2*eye)
    conc *= np.outer(gain,gain)
    affine = plane@plane.T
    shift = 750*affine+30+10*spatial(3.9)+.175**2*eye
    width = 140+42*spatial(4)+100*np.outer(tissue[:,1],tissue[:,1])+1.1**2*eye
    phase = .56*affine+.05+.019*spatial(4)+.023**2*eye
    return np.stack([conc*s*s for s in S]+[shift,width,phase])


def posterior(obs,cov,mu,prior):
    # Condition the entire patch. The block diagonal inverse by parameter
    # preconditions the system while retaining cross-parameter information.
    noise = cov.diagonal(axis1=1,axis2=2).T
    n = len(obs)
    mat = prior.copy()
    idx = np.arange(n)
    mat[:,idx,idx] += noise
    def invert(a):
        l,info = dpotrf(a)
        if info:
            raise ValueError('invalid covariance')
        u,info = dpotri(l)
        return u+np.triu(u,1).T
    inv = np.stack([invert(a) for a in mat])
    def apply(a,b):
        return np.einsum('ijk,ik->ij',a,b)
    r = (obs-mu).T.copy()
    v = apply(inv,r)
    prod = np.sum(r*v)
    result = np.zeros_like(r)
    for it in range(48):
        av = apply(prior,v)+apply(cov,v.T).T
        alpha = prod/np.sum(v*av)
        result += alpha*v
        r -= alpha*av
        z = apply(inv,r)
        new = np.sum(r*z)
        if new < 1e-7:
            break
        v = z+(new/prod)*v
        prod = new
    var = noise*(1-noise*inv.diagonal(axis1=1,axis2=2))
    return mu+apply(prior,result).T, var.T


class Encoder_Model(Decoder):
    def forward(self,y,tissue,gain,sigma,x,w):
        design = self.design.numpy()
        mu = np.column_stack((gain[:,None]*S,np.tile([0.,35.,0.],(len(y),1))))
        prior = kernels(tissue,gain)
        # Estimate the scale of spline variation without the exterior knot.
        c,_ = baseline(x,y,sigma,design,w)
        scale = np.clip(np.median(c[:,1:].std(0))/.77,5.,20.)
        n,k = c.shape
        xy = np.indices((int(np.sqrt(n)),)*2).reshape(2,n).T
        dist = ((xy[:,None]-xy)**2).sum(2)
        kernel = scale**2*(.24+.45*np.exp(-dist/17)+.16*np.eye(n))
        prior = np.concatenate([prior,np.repeat(kernel[None],k,axis=0)])
        mu = np.column_stack((mu,np.zeros_like(c)))
        for _ in range(3):
            g,b,r,jac = equations(x,y,sigma,design,w,0.)
            g += 1.e-7*np.eye(g.shape[-1])
            cov = np.linalg.inv(g)
            cov = .5*(cov+cov.transpose(0,2,1))
            obs = np.column_stack((x,np.zeros_like(c))) + np.einsum('ijk,ik->ij',cov,b)
            state,var = posterior(obs,cov,mu,prior)
            c = state[:,11:]
            updated = bound(state[:,:11])
            resid = r-c@design.T-np.einsum('ij,ijk->ik',updated-x,jac)
            w = reweight(resid,sigma,3.35)
            x = updated
        z = np.zeros((len(y),23))
        z[:,:8],z[:,-3:] = x[:,:8],x[:,8:]
        z[:,8:8+c.shape[1]] = np.clip(c,-300,300)
        return z,np.log(np.clip(var[:,:7],1.e-9,4.))
