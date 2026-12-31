"""Independent spatial nonlinear fitter, exposed outside the engine."""
import numpy as np
from scipy.fft import fft
from core import TIME, SCALE, L, P1, P2, N, basis, spline_matrix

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


def equations(x, y, sigma, design, weights, ridge):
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
    # Compare nested complexity costs with the same robust sample weights.
    scores = []
    for k in (3,6,9,12):
        d = spline_matrix(k)
        g,b,r,_ = equations(x,y,sigma,d,w,.0025)
        g[:,:11,:11] += np.diag(inv)
        scores.append(-np.sum(b*solve(g,b))/len(y)+2.0*k)
    return x, w, (3,6,9,12)[np.argmin(scores)]


def information(x,y,sigma,design,w):
    g,b,_,_ = equations(x,y,sigma,design,w,.00005)
    g[:,:11,:11] += np.eye(11)*1e-9
    cov = np.linalg.inv(g)
    obs = x + np.einsum('ijk,ik->ij',cov[:,:11],b)
    return obs,cov[:,:11,:11]


def baseline(x,y,sigma,design,w):
    a = spectra(x,False)
    r = y-np.einsum('ij,ijk->ik',x[:,:8],a)
    wd = design.T*(w/sigma[:,None]**2)[:,None,:]
    c = solve(wd@design+.002*np.eye(design.shape[1]),np.einsum('ijk,ik->ij',wd,r))
    return c,r-c@design.T


from scipy.ndimage import gaussian_filter


def regress(a,variance,features,radius,side):
    # Fit tissue contrasts and a linear spatial trend, then adapt the local
    # residual smoother to the relative signal and noise powers.
    w = 1/variance
    trend = features@np.linalg.lstsq(features*np.sqrt(w[:,None]),a*np.sqrt(w),rcond=None)[0]
    def smooth(v,scale):
        return gaussian_filter(v.reshape(side,side),scale,mode='reflect').ravel()
    r = a-trend
    local = smooth(r*w,radius)/smooth(w,radius)
    high = r-local
    power = smooth(high**2,2)
    signal = np.maximum(power-.93*smooth(variance,2),.0001*power)
    alpha = signal/(signal+variance)
    mean = trend+local+alpha*high
    # Effective sample count of a normalized Gaussian kernel.
    var = alpha*variance+(1-alpha)/(4*np.pi*radius**2*smooth(w,radius))
    return mean,var


class SeparateFit:
    def __init__(self,k):
        self.design = spline_matrix(k)
    def forward(self,y,tissue,gain,sigma,x,w):
        design = self.design
        scale = np.ones_like(x)
        scale[:,:8] = gain[:,None]*S
        side = int(np.sqrt(len(y)))
        xy = np.indices((side,side)).reshape(2,-1).T/side
        affine = np.column_stack((np.ones(len(x)),xy))
        anatomy = np.column_stack((affine,tissue))
        for _ in range(3):
            obs,cov = information(x,y,sigma,design,w)
            noise = cov.diagonal(axis1=1,axis2=2)
            mean,var = np.empty_like(x),np.empty_like(x)
            for j in range(11):
                # Less smoothing for well-resolved high-SNR peaks.
                s = scale[:,j]
                v = noise[:,j]/s**2
                radius = np.clip(.65+5*np.sqrt(np.median(v)),.7,1.9) if j<8 else [.75,1.15,.9][j-8]
                features = affine if j in (8,10) else anatomy
                m,u = regress(obs[:,j]/s,v,features,radius,side)
                mean[:,j],var[:,j] = s*m,s**2*u
            x = bound(mean)
            c,r = baseline(x,y,sigma,design,w)
            w = reweight(r,sigma,3.35)
        z = np.zeros((len(y),23))
        z[:,:8],z[:,-3:] = x[:,:8],x[:,8:]
        z[:,8:8+c.shape[1]] = np.clip(c,-300,300)
        return z,np.log(np.clip(var[:,:7],1.e-9,4.))

def fit(y,tissue,gain,sigma):
    x,w,k = initialize(y,gain,sigma)
    return [(1.,k,*SeparateFit(k).forward(y,tissue,gain,sigma,x,w))]
