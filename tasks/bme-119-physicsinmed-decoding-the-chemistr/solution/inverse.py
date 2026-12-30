# Water cell extension, 2026-12-30. LGPL-3.0-only.
import numpy as np
from water import N, initial, source
from ode_functions_solver import linearize
from scipy.optimize import least_squares

def observe(p, d):
    n = len(d)
    y = initial(p['oxygen'],p['ph'])
    tangent = np.zeros((N,n))
    obs = np.zeros((4,n+1))
    mem = p['memory'][:,None]
    out = []
    for i,(w,g) in enumerate(zip(p['width'],p['gap'])):
        for dt, rate in ((w,d[i]/w),(g,0.)):
            q = source(p['let'], rate)
            y,tangent = linearize(y,tangent,dt,q,i)
            values = [y[1],p['oxygen']-y[0],p['ph']-6+np.log10(y[2]),y[4]]
            deriv = np.array([tangent[1],-tangent[0],tangent[2]/(y[2]*np.log(10)),tangent[4]])
            obs = mem*obs + (1-mem)*(p['mix']@np.column_stack([values,deriv]))
            out.append(obs)
    return np.array(out)

def nuisance(n):
    idx = np.eye(4)[np.arange(8*n)%4]
    u = np.repeat(np.linspace(-1,1,2*n),4)
    return np.column_stack([1.5*idx,u[:,None]*idx])

def weights(r):
    return 1/np.sqrt(1+(r/2.35)**4)

def fit_free(A,b,D):
    n = A.shape[1]
    # Weak pulse-to-pulse regularization, smooth drift, intercept & trend
    u = np.linspace(-1,1,n)
    base = np.column_stack([.13*u,.11*u**2,.19*np.eye(n)])
    M = np.column_stack((A@base,D))
    w = np.ones(len(b))
    for _ in range(10):
        v = np.linalg.solve((M.T*w)@M+np.eye(M.shape[1]), (M.T*w)@b)
        w = weights(M@v-b)
    return base@v[:-8],w

def harmonic(t, f, sweep):
    a = (2*np.pi*t)*f+(np.pi*t*t/(len(t)-1))*sweep
    c,s = np.cos(a),np.sin(a)
    u = 2*t/(len(t)-1)
    return np.stack([.13*u,.11*u*u,.17*c,.17*s,.032*u*c,.032*u*s],axis=1)

def burst_adjustment(mask, J, residual):
    """Marginalize the six signed detector disturbances in the local fit."""
    # Form the residual precision after integrating out the local
    # pulse parameters, independent jitter and electronic drift.
    X = J[:len(residual)]
    precision = np.eye(len(residual)) - X @ np.linalg.solve(J.T @ J, X.T)
    indices = np.flatnonzero(mask)
    blocks = []
    log_location = []
    for length in range(1,4):
        starts = np.arange(4*(len(mask)-length+1))
        log_location.extend([-np.log(len(starts))]*len(starts))
        dt = indices[:,None]-starts
        blocks.append(((dt>=0)&(dt<4*length)&(dt%4==0)).astype(float))
    B = np.column_stack(blocks)
    proj = B.T @ precision
    gram = proj @ B
    var = np.maximum(gram.diagonal(),1e-12)
    score = B.T @ residual  # already projected, including prior rows
    # Fixed quadrature for a uniform shift of either sign. Sampling the
    # joint location and amplitude permits overlapping and missing blocks.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    shift = np.r_[9+4*nodes,-9-4*nodes]
    prior = (np.asarray(log_location)[:,None] + np.log(np.tile(weights,2))
             - .5*var[:,None]*shift**2)
    rng = np.random.default_rng(739)
    positions = np.zeros(6,int)
    heights = np.zeros(6)
    mean = np.zeros(len(residual))
    for sweep in range(96):
        for i in range(6):
            score += gram[:,positions[i]]*heights[i]
            logp = prior + score[:,None]*shift
            cdf = np.cumsum(np.exp(logp-logp.max()))
            sample = np.searchsorted(cdf,rng.random()*cdf[-1])
            j,k = divmod(sample,len(shift))
            positions[i], heights[i] = j,shift[k]
            score -= gram[:,j]*heights[i]
        if sweep>=24:
            mean += B[:,positions]@heights
    return mean/72

def fit_line(A,b,D,w,mask,refine):
    n = A.shape[1]
    t = np.arange(n)-(n-1)/2
    # Eliminate random effects before scanning the two nonlinear coordinates.
    Z = np.column_stack((.014*A,D))
    X = np.column_stack((A,b))
    F = (X.T*w)@Z
    G = (X.T*w)@X - F@np.linalg.solve((Z.T*w)@Z+np.eye(Z.shape[1]),F.T)
    best = np.inf
    for f in np.arange(.14,.356,.007):
        for drift in np.arange(-.12,.121,.024):
            H = harmonic(t,f,drift)
            rhs = H.T@G[:-1,-1]
            h = np.linalg.solve(H.T@G[:-1,:-1]@H+np.eye(6),rhs)
            loss = -rhs@h
            if loss < best:
                best = loss
                start = [f,drift,*h]
    # The same fractional envelope modulates both quadratures.
    v = np.r_[start[:6],0.,np.zeros(Z.shape[1])]
    u = 2*t/(n-1)
    def model(v):
        H = harmonic(t,*v[:2])
        return H[:,:2]@v[2:4]+(H[:,2:4]@v[4:6])*(1+.17*v[6]*u)
    reg = np.ones(len(v)-2)
    def residual(v):
        return np.r_[root*(A@model(v)+Z@v[7:]-b),reg*v[2:]]
    def grad(v):
        H = harmonic(t,*v[:2])
        amp = 1+.17*v[6]*u
        phase = (-H[:,3]*v[4]+H[:,2]*v[5])*amp
        P = np.column_stack((2*np.pi*t*phase,np.pi*t*t*phase/(n-1),
                             H[:,:2],amp[:,None]*H[:,2:4],.17*u*(H[:,2:4]@v[4:6])))
        J = np.zeros((len(b)+len(v)-2,len(v)))
        J[:len(b)] = root[:,None]*np.column_stack((A@P,Z))
        J[len(b):,2:] = np.diag(reg)
        return J
    for _ in range(6):
        root = np.sqrt(w)
        v = least_squares(residual,v,jac=grad,method='lm',max_nfev=24).x
        w = weights(A@model(v)+Z@v[7:]-b)
    if refine:
        root = np.ones_like(b)
        r = residual(v)
        J = grad(v)
        # Linearized model relative to the current iterate, including the
        # prior rows so the residual accounts for regularization.
        projected = (J@np.linalg.lstsq(J,r,rcond=None)[0]-r)[:len(b)]
        b = b - burst_adjustment(mask,J,projected)
        v = least_squares(residual,v,jac=grad,method='lm',max_nfev=24).x
    return model(v)+.014*v[7:7+n]

class UnitCell:
    def reconstruct(self, record):
        p = record
        nom = p['nominal']
        n = len(nom)
        mask = np.isfinite(p['obs'])
        D = nuisance(n)[mask.ravel()]
        x = np.zeros(n)
        for k in range(5):
            d = nom*np.exp(x)
            d *= nom.sum()/d.sum()
            obs = observe(p,d)
            residual = ((p['obs']-obs[:,:,0])/p['sigma'])[mask]
            A = (obs[:,:,1:]/p['sigma'][None,:,None])[mask]
            A -= A.sum(axis=1,keepdims=True)*(d/d.sum())
            b = residual+A@x
            update,w = fit_free(A,b,D)
            if k >= 1:
                update = fit_line(A,b,D,w,mask,k>=2 and mask.sum()>n+15)
            change = np.max(abs(x-update))
            x = update.clip(-1.,1.)
            if k>=2 and change<.00025:
                break
        d = nom*np.exp(x)
        return d*(nom.sum()/d.sum())
