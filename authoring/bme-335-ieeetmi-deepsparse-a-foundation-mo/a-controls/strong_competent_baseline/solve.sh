#!/bin/bash
set -eu
cd /workspace
sed -i "/^    # Extension/,$ d" encoder.py point_decoder.py
cat >>encoder.py <<'PY'
    def calibrate(self, scan):
        mask,A = system(scan)
        view = np.zeros_like(scan.ref)
        x = np.zeros(A.shape[1],np.float32)
        for i in range(3):
            S,y = register(scan,view,True)
            state = [mask,A,S,y,x]
            volume,view = optimize(scan,state,85,.00125,7.,cap=.023 if i==0 else .036,redescend=i>0)
            x = state[-1]
        return view,state
import numpy as np
from scipy import sparse, ndimage

def footprint(p, shape):
    """Interpolation from a zero extended stack to arbitrary indices."""
    m,n = p.shape[:2]
    q = np.floor(p).astype(int)
    f = p-q
    shape2 = (m*n, m*shape**2)
    rows, cols, weights = [], [], []
    for i in (0,1):
        for j in (0,1):
            a,b = (q+[i,j]).transpose(2,0,1)
            ok = (a>=0)&(a<shape)&(b>=0)&(b<shape)
            rows.append(np.flatnonzero(ok))
            cols.append(((np.arange(m)[:,None]*shape+a)*shape+b)[ok])
            weights.append(((f[:,:,0] if i else 1-f[:,:,0])*
                            (f[:,:,1] if j else 1-f[:,:,1]))[ok])
    return sparse.csr_matrix((np.concatenate(weights).astype('f'),
            (np.concatenate(rows),np.concatenate(cols))), shape=shape2)


def system(scan):
    m,d,_ = scan.log.shape
    n = scan.n
    grid = np.indices((n,)*3).reshape(3,-1).T-(n-1)/2
    mask = (grid**2).sum(1)<9.65**2
    p = (scan.coordinates()[:,mask]+1)*((d-1)/2)
    pull = footprint(p,d).tocoo()
    npts = mask.sum()
    A = sparse.csr_matrix((pull.data*scan.spacing,(pull.col,pull.row%npts)),
                          shape=(m*d*d,npts))
    return mask, A


def register(scan, extra, robust):
    """Separable detector response and damped subpixel refinement."""
    m,d,_ = scan.log.shape
    uv = np.indices((d,d)).reshape(2,-1).T
    basis = np.column_stack((np.ones(len(uv)), uv*(2/(d-1))-1))
    offsets = []
    predicted = []
    deriv = []
    for b,obs,x in zip(scan.ref,scan.log,extra):
        image = np.pad(b+x,3)
        y = obs.ravel()
        def sample(delta):
            a,h = np.floor(-delta).astype(int)
            s,t = -delta-[a,h]
            a+=3
            h+=3
            z00 = image[a:a+d,h:h+d]
            z10 = image[a+1:a+d+1,h:h+d]
            z01 = image[a:a+d,h+1:h+d+1]
            z11 = image[a+1:a+d+1,h+1:h+d+1]
            u = z00-z10
            v = z00-z01
            cross = z11-z01+u
            return (z00-s*u-t*v+s*t*cross).ravel(), (u-t*cross).ravel(), (v-s*cross).ravel()
        scores = []
        for i in range(-2,3):
            for j in range(-2,3):
                z = sample(np.array([i,j]))[0]
                scores.append((np.mean(np.abs(z-y)),i,j))
        _,i,j = min(scores)
        delta = np.array([i,j],float)
        beta = np.array([1.,-.02,0,0,0])
        for scale in [.12,.07,.04,.025,.017,.013,.012,.012,.012,.012]:
            z,du,dv = sample(delta)
            J = np.column_stack((z,z*z,basis))
            diff = y-J@beta
            g = beta[0]+2*beta[1]*z
            D = np.column_stack((J,du*g,dv*g))
            w = 1/np.sqrt(1+(diff/scale)**2)
            if robust:
                w *= np.where(diff>0, 1/np.sqrt(1+(diff/scale)**2),1)
            M = D.T*w
            step = np.linalg.solve(M@D+1.e-6*np.eye(7),M@diff)
            beta += step[:5]
            delta = np.clip(delta+step[5:],-1.8,1.8)
        z = sample(delta)[0]
        bg = ndimage.shift(b,delta,order=1,mode='grid-constant').ravel()
        predicted.append(bg*(beta[0]+beta[1]*bg)+basis@beta[2:])
        deriv.append(beta[0]+beta[1]*(bg+z))
        offsets.append(delta)
    S = footprint(uv[None]-np.array(offsets)[:,None,:],d)
    residual = scan.log.ravel()-np.ravel(predicted)
    return S, (residual/np.ravel(deriv)).astype('f')


def optimize(scan, state, rounds, lam, smooth, prior=None, blur=0, cap=.023, redescend=False):
    mask,A,S,y,x = state
    AT,ST = A.T.tocsr(),S.T.tocsr()
    def forward(z):
        return S@(A@z)
    def backward(r):
        return AT@(ST@r)
    m = len(scan.log)
    n = scan.n
    a = np.zeros((n,)*3,np.float32)
    if blur:
        def B(u):
            a.flat[mask] = u
            return ndimage.gaussian_filter(a,blur,mode='constant',radius=2).ravel()[mask]
    else:
        def B(u):
            return u
    penalty = m*4*lam*(1 if prior is None else prior)
    v = np.ones_like(x)
    for i in range(4):
        w = B(backward(forward(B(v))))
        L = np.linalg.norm(w)
        v = w/L
    step = 1/(L*1.02+12*smooth)
    z = x.copy()
    for it in range(rounds):
        r = forward(B(z))-y
        grad = B(backward(r.clip(-cap,cap) if not redescend else r * (1./(1+(r/cap)**4))))+penalty
        if smooth:
            a.flat[mask] = z
            grad -= smooth*tv_div(a).ravel()[mask]
        new = np.clip(z-step*grad,0,.026)
        z = new + it/(it+3)*(new-x)
        x = new
    state[-1] = x
    a.flat[mask] = B(x)
    return a, (A@a.ravel()[mask]).reshape(scan.log.shape)
PY
cat >>point_decoder.py <<'PY'
    def reconstruct(self, scan, views, response, state):
        from encoder import register, optimize
        import numpy as np
        mask,A,S,y,x = state
        S,y = register(scan,views,True)
        weights = np.clip(1.3-5*response.ravel()[mask],.7,1.25)
        volume, _ = optimize(scan,[mask,A,S,y,x],110,.0011,8.,weights,cap=.035,redescend=True)
        return volume
PY
cat >>encoder.py <<'PY'
def tv_div(a):
    divergence = np.zeros_like(a)
    for axis in range(a.ndim):
        u = np.swapaxes(a,0,axis)
        v = np.swapaxes(divergence,0,axis)
        diff = np.diff(u,axis=0)
        diff /= np.maximum(1,np.abs(diff)/.002)
        v[:-1] += diff
        v[1:] -= diff
    return divergence
PY
