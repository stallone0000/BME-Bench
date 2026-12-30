"""Sensor separation and registration in calibrated units."""
import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from scipy.sparse.linalg import splu


def diff(n, k):
    c = np.diff(np.eye(k+1),n=k,axis=0).ravel()
    return sp.diags(c,range(k+1),shape=(n-k,n),format='csr')


def rows(m,w):
    return m.multiply(w[:,None]).tocsr()


def prior(x):
    # Build a within-record morphology reference, with subsample alignment
    # at the steepest rise. No assumption of a fixed period.
    z = gaussian_filter1d(x,1.)
    up = np.gradient(z)
    pp = find_peaks(up, distance=24, height=.23)[0]
    if len(pp)<4:
        return np.zeros_like(x), sp.diags(np.zeros_like(x))
    pp = pp+(up[pp-1]-up[pp+1])/(2*(up[pp-1]+up[pp+1]-2*up[pp]))
    period = np.median(np.diff(pp))
    # Bridge short bilateral outages using neighboring inter-beat periods.
    extra = []
    for a,b in zip(pp,pp[1:]):
        if 1.65*period < b-a < 2.35*period:
            extra.append((a+b)/2)
    pp = np.sort(np.r_[pp,extra])
    lag = np.arange(-int(.39*period),int(.77*period))
    def at(a,t):
        return map_coordinates(a,[t],order=3,mode='nearest')
    def windows(tt):
        return at(x,tt[:,None]+lag)
    tt = pp
    for _ in range(3):
        blocks = windows(tt)
        template = np.median(blocks,axis=0)
        vel = np.gradient(template)
        # Fit translation and amplitude only to central waveform.
        center = (lag>=-7)&(lag<period*.55)
        design = np.column_stack((template,vel,np.ones_like(vel)))
        coeff = np.linalg.lstsq(design[center],blocks[:,center].T,rcond=None)[0].T
        tt = tt - np.clip(coeff[:,1],-1.,1.)
    amp = np.clip(coeff[:,0],.72,1.28)
    blocks = windows(tt)
    template = np.median(blocks/amp[:,None],axis=0)
    estimate = template[None,:]*amp[:,None]
    spread = np.median(abs(estimate-blocks),axis=0)
    width = np.median(abs(estimate[:,center]-blocks[:,center]),axis=1)
    error = .05+spread[None,:]+np.minimum(.12,width[:,None]*.7)
    weight = 1/error**2
    shift = np.arange(len(x))[None,:]-tt[:,None]-lag[0]
    def expand(values):
        return np.array([np.interp(v,np.arange(len(lag)),y,left=0,right=0)
                         for v,y in zip(shift,values)])
    w = expand(weight).sum(0)
    proto = expand(weight*estimate).sum(0)/(w+1e-9)
    mat = sp.diags(w)
    # Additional constraint on the local slope near stable landmarks.
    op = diff(len(x),1)
    mat = mat + op.T@sp.diags(np.minimum(w[:-1],w[1:])*9)@op
    return mat@proto, mat


def reconstruct(data):
    (event, evw), (color, cw) = data
    n = len(event)
    t = np.arange(0,n,2)
    grid = np.linspace(0,n-2,5)
    basis = np.stack([np.interp(t,grid,row) for row in np.eye(5)],axis=1)
    # Discrete optical response including endpoint extension.
    h = gaussian_filter1d(np.eye(21)[10],2.6)
    taps = np.clip(np.arange(n)[:,None]+np.arange(-10,11),0,n-1)
    H = sp.csr_matrix((np.tile(h,n),taps.ravel(),np.arange(n+1)*21),shape=(n,n))
    D,Q,J = (diff(n,k) for k in (1,2,3))
    reg = (Q.T@Q/.10**2 + J.T@J/.021**2 + .12*sp.eye(n)).tocsc()
    d = np.zeros(5)
    ewt = evw[1:]
    rwt = cw
    # Profile the pulse out of the clock update. Allow broad residuals
    # until timing is close enough to distinguish phase from corruption.
    ref = np.zeros(n)
    weight = sp.diags(ref)
    for it in range(14):
        if it in (7,10,12):
            ref, weight = prior(x)
        u = np.clip(t + basis@d,0,n-1.000001)
        left = u.astype(int)
        f = u-left
        R = rows(H[left],1-f) + rows(H[left+1],f)
        A = rows(D,ewt).T
        B = rows(R,rwt).T
        lu = splu((reg+weight+A@D+B@R).tocsc(),permc_spec='NATURAL')
        x = lu.solve(ref+A@event[1:]+B@color)
        er = event[1:]-D@x
        rr = color-R@x
        grad = ((H[left+1]-H[left])@x)[:,None]*basis
        grad[(u==0)|(u>=n-1.000001)] = 0
        cross = B@grad
        normal = grad.T@(rwt[:,None]*grad) - cross.T@lu.solve(cross)
        step = np.linalg.solve(normal+np.eye(5)*.3,grad.T@(rwt*rr)-.09*d)
        if it == 13:
            break
        d = np.clip(d+np.clip(step,-3,3),-5,5)
        if it>=2:
            ewt = evw[1:]/(1+(er**2*evw[1:]/16)**2)
            rwt = cw/(1+(rr**2*cw/16)**2)
    x = (x-x.mean())/x.std()
    return np.diff(x,prepend=x[0]), gaussian_filter1d(x,2.6,mode='nearest'), d
