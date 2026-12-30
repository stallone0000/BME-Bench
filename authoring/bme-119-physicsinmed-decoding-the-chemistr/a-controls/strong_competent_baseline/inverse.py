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

def fit_line(A,b,D,w):
    n = A.shape[1]
    t = np.arange(n)-(n-1)/2
    # Profile the linear random effects at each carrier frequency.
    Z = np.column_stack((.065*A,D))
    X = np.column_stack((A,b))
    F = (X.T*w)@Z
    G = (X.T*w)@X - F@np.linalg.solve((Z.T*w)@Z+np.eye(Z.shape[1]),F.T)
    best = np.inf
    # Continuous single-frequency ripple with independent amplitude
    # and phase slopes and a regularized per-pulse departure.
    for f in np.arange(.10,.411,.004):
        H = harmonic(t,f,0.)
        rhs = H.T@G[:-1,-1]
        h = np.linalg.solve(H.T@G[:-1,:-1]@H+np.eye(6),rhs)
        loss = -rhs@h
        if loss < best:
            best = loss
            start = [f,*h]
    v = np.r_[start,np.zeros(Z.shape[1])]
    def model(v):
        return harmonic(t,v[0],0.)@v[1:7]
    for _ in range(5):
        root = np.sqrt(w)
        def residual(v):
            return np.r_[root*(A@model(v)+Z@v[7:]-b),v[1:]]
        def grad(v):
            H = harmonic(t,v[0],0.)
            phase = H[:,3]*v[3]*-1+H[:,2]*v[4]-H[:,5]*v[5]+H[:,4]*v[6]
            P = np.column_stack((2*np.pi*t*phase,H))
            J = np.zeros((len(b)+len(v)-1,len(v)))
            J[:len(b)] = root[:,None]*np.column_stack((A@P,Z))
            J[len(b):,1:] = np.eye(len(v)-1)
            return J
        v = least_squares(residual,v,jac=grad,method='lm',max_nfev=24).x
        w = weights(A@model(v)+Z@v[7:]-b)
    return model(v)+.065*v[7:7+n]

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
                update = fit_line(A,b,D,w)
            change = np.max(abs(x-update))
            x = update.clip(-1.,1.)
            if k>=2 and change<.00025:
                break
        d = nom*np.exp(x)
        return d*(nom.sum()/d.sum())
