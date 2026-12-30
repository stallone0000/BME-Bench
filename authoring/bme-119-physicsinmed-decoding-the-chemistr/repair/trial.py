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

def despike(z,mask,score=False):
    # Sum over contiguous corruption intervals in each optical channel.
    # Evidence for a block is integrated over a common signed displacement.
    from scipy.special import ndtr
    r = np.zeros_like(mask,float)
    r[mask] = z
    count = np.vstack([np.zeros(4),np.cumsum(mask,axis=0)])
    totals = np.vstack([np.zeros(4),np.cumsum(r,axis=0)])
    n = len(mask)
    odds = []
    for length in range(1,4):
        size = np.maximum(1,count[length:]-count[:-length])
        center = abs(totals[length:]-totals[:-length])/size
        scale = np.sqrt(size)
        evidence = ndtr((center-4.)*scale)-ndtr((center-14.)*scale)
        odds.append(.5/n*.125*evidence/scale*np.exp(np.minimum(400,.5*size*center**2)))
    front = np.ones((n+1,4))
    back = np.ones_like(front)
    for j in range(1,n+1):
        front[j] = front[j-1]
        back[n-j] = back[n-j+1]
        for m in range(1,min(j,3)+1):
            front[j] += front[j-m]*odds[m-1][j-m]
            back[n-j] += back[n-j+m]*odds[m-1][n-j]
    if score:
        return z@z - 2*np.log(front[-1]).sum()
    return (front[:-1]*back[1:]/front[-1])[mask]

def burst_adjustment(mask, J, residual):
    """Marginalize the six signed detector disturbances in the local fit."""
    from scipy.special import ndtr, ndtri
    # Whiten with the residual precision after integrating out the local
    # pulse parameters, independent jitter and electronic drift.
    X = J[:len(residual)]
    precision = np.eye(len(residual)) - X @ np.linalg.solve(J.T @ J, X.T)
    indices = np.flatnonzero(mask)
    blocks = []
    for length in range(1,4):
        starts = np.arange(4*(len(mask)-length+1))
        dt = indices[:,None]-starts
        blocks.append(((dt>=0)&(dt<4*length)&(dt%4==0)).astype(float))
    B = np.column_stack(blocks)
    proj = B.T @ precision
    gram = proj @ B
    var = np.maximum(gram.diagonal(),1e-12)
    root = np.sqrt(var)
    score = proj @ residual
    # Conditional draws integrate the uniform magnitude on [5,13] for
    # both polarities. A missing interval has unit likelihood.
    rng = np.random.default_rng(739)
    positions = np.zeros(6,int)
    heights = np.zeros(6)
    mean = np.zeros(len(residual))
    for sweep in range(48):
        for i in range(6):
            score += gram[:,positions[i]]*heights[i]
            z = abs(score)/root
            lo, hi = 5*root-z, 13*root-z
            tail = lo>0
            mass = np.where(tail,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
            mass += ndtr(-5*root-z)-ndtr(-13*root-z)
            logp = .5*z*z+np.log(np.maximum(mass,1e-300)/root)
            cdf = np.cumsum(np.exp(logp-logp.max()))
            j = positions[i] = np.searchsorted(cdf,rng.random()*cdf[-1])
            # Draw a truncated normal conditional on the selected block.
            a = ndtr(-5*root[j]-z[j])-ndtr(-13*root[j]-z[j])
            if rng.random()*mass[j] < a:
                left,right = -13.,-5.
            else:
                left,right = 5.,13.
            sign = -1 if left*root[j]>z[j] else 1
            p,q = ndtr(sign*(np.array([left,right])*root[j]-z[j]))
            quant = ndtri(np.clip(p+(q-p)*rng.random(),1e-300,1-1e-15))
            heights[i] = np.copysign(1.,score[j])*np.clip((z[j]+sign*quant)/root[j],left,right)
            score -= gram[:,j]*heights[i]
        if sweep>=12:
            mean += B[:,positions]@heights
    return mean/36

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
    fits = []
    base = v.copy()
    initial_weights = w.copy()
    # Compare alternate explanations of coherent shifts at the ends of
    # the trace, where dose and readout drift are weakly identifiable.
    for strength in (1.,5.,20.):
        w = initial_weights.copy()
        v = base.copy()
        reg = np.ones(len(v)-2)
        reg[-8:] *= strength
        for it in range(9):
            if it==4:
                reg[:] = 1.
            root = np.sqrt(w)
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
            v = least_squares(residual,v,jac=grad,method='lm',max_nfev=24).x
            r = A@model(v)+Z@v[7:]-b
            w = weights(r) if it<3 else despike(r,mask)
        fits.append((despike(r,mask,True)+v[2:]@v[2:],v))
    v = min(fits,key=lambda fit: fit[0])[1]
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
                update = fit_line(A,b,D,w,mask,k>=2 and n>=24)
            change = np.max(abs(x-update))
            x = update.clip(-1.,1.)
            if k>=2 and change<.00025:
                break
        d = nom*np.exp(x)
        return d*(nom.sum()/d.sum())
