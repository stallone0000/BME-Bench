#!/bin/sh
set -eu
cd /workspace
cat > inversion.py <<'PY'
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.linalg import solve


def project(s):
    # Fit each camera in its own exposure coordinates. Simultaneously estimate
    # a common highlight mask on the registered surface.
    shape = s['video'].shape
    sigma = s['sigma']
    y = -1000 * np.log(np.maximum(s['video'], 1e-12) / s['flat'])
    design = np.eye(4)[s['zone']][:,:,None,:] * s['sensitivity'][...,None]
    cameras = []
    for c in (slice(0,3), slice(3,4)):
        b = s['modes'][:,:,c].reshape(-1, s['modes'].shape[-1])
        d = np.column_stack((design[:,:,c].reshape(-1,4), b[:,np.any(b,axis=0)]))
        cameras.append((c,d,y[...,c].reshape(160,-1)))
    precision = np.divide(1,sigma,out=np.zeros_like(sigma),where=sigma>0)
    w = precision**2
    residual = np.empty(shape)
    mass = gaussian_filter((sigma>0).sum(-1).astype(float),(0,.85,.85))
    estimates, roots = [], []
    iterations = 10
    for it in range(iterations):
        for c,d,obs in cameras:
            xtw = d.T * w[...,c].reshape(160,1,-1)
            gram = xtw@d + 1.e-7*np.eye(d.shape[1])
            params = np.linalg.solve(gram, xtw@obs[:,:,None])[:,:,0]
            if it == iterations - 1:
                # Profile out illumination, retaining the full regional precision.
                cov = np.linalg.inv(gram)[:,:4,:4]
                roots.append(np.linalg.cholesky(np.linalg.inv(cov)).transpose(0,2,1))
                estimates.append(params[:,:4])
            else:
                residual[...,c] = (obs - params@d.T).reshape(residual[...,c].shape)
        if it == iterations - 1:
            break
        res = residual*precision
        if it in (0,2,4,7):
            # Spatial evidence only. Temporal smoothing would smear moving edges.
            score = gaussian_filter(np.clip(-res,-6,6).sum(-1),(0,.85,.85))
            bright = np.clip(score / (.2+mass)**.5 - 1.1,0,1)
            edge = gaussian_filter(bright,(0,.85,.85))
            support = 1/(1+(edge[...,None]/.15)**6)
        w = support * precision**2 / (1+((res/3.8)**2)**3)
    return np.array(estimates),np.array(roots)


def initial(z,R,H):
    # Penalized joint inversion of the staggered integration windows.
    M = np.zeros((640,640))
    b = np.zeros(640)
    for v,r,h in zip(z,R,H):
        op = np.kron(h,np.eye(4))
        D = (r@op.reshape(160,4,-1)).reshape(640,-1)
        M += D.T@D
        b += D.T@(r@v[...,None]).ravel()
    diff = np.diff(np.eye(160),n=3,axis=0)
    M += np.kron(95*(diff.T@diff),np.eye(4)) + np.eye(640)*1.e-4
    return solve(M,b,assume_a='pos').reshape(160,4)


def fit(start,z,R,H):
    # Represent phase by a quadratic trend and integrated band-limited
    # rate fluctuations. Compress nearly collinear frequencies on this short
    # interval, retaining a ridge prior in the original rate coordinates.
    T = np.arange(160)/30
    t = T - T.mean()
    omega = 2*np.pi*np.linspace(.025,.45,18)
    scale = (4*2*np.pi/60)/np.sqrt(len(omega))

    def features(x, derivative=False):
        x = x[...,None]
        a = x*omega
        if derivative:
            return np.concatenate((0*x,0*x+15,.5*x,
                                   scale*np.cos(a),-scale*np.sin(a)),axis=-1)
        return np.concatenate((0*x+5,15*x,.25*x*x,
                               scale*np.sin(a)/omega,scale*np.cos(a)/omega),axis=-1)

    U, singular, vh = np.linalg.svd(features(t),full_matrices=False)
    n = np.count_nonzero(singular > 1.e-5)
    transform = vh[:n].T / singular[:n]
    V = features(t,True)@transform
    knots_a = np.linspace(T[0],T[-1],9)
    A = CubicSpline(knots_a,np.eye(len(knots_a)),bc_type='natural')(T)
    m = len(knots_a)
    num = n+4*m+4+16
    ph_reg = np.diag(1/singular[:n])
    amp_reg = np.diff(np.eye(m),2,axis=0)
    # Initial phase from the fundamental, suppress higher pulse harmonics.
    wave = start.mean(1)
    peak = np.argmax(abs(np.fft.rfft(wave*np.hanning(160),1800))[40:201])+40
    f = peak/60
    smooth = np.exp(-.5*((T[:,None]-T[None,:])*f/.45)**2)
    carrier = T*2*np.pi*f
    phi = carrier + np.unwrap(np.angle(smooth@(wave*np.exp(-1j*carrier)))) + np.pi/2
    coeff = U[:,:n].T@phi
    amp = np.log(np.clip(start.std(0)*1.36,.5,1.6))
    theta = np.r_[coeff,np.tile(amp,m),np.zeros(20)]
    k = np.arange(1,4)
    # Jacobian of the regularization terms.
    E = np.eye(num)
    Ea = E[n:n+4*m]
    Ed = E[n+4*m:n+4*m+4]
    # The weaker third harmonic is poorly resolved through wide shutters.
    # Regularize both quadratures equally to avoid imposing a phase.
    harmonic_penalty = np.tile([6,22,6,22],4)[:,None]
    reg = np.vstack([ph_reg@E[:n],
                     np.kron(amp_reg,np.eye(4))@Ea*10,
                     np.kron(np.diff(np.eye(m),axis=0),np.eye(4)-.25)@Ea*34,
                     Ed*10,Ed.mean(0)*2000,E[-16:]*harmonic_penalty])
    def synth(v, jac=False):
        p = v[:n]
        a = np.exp(A@v[n:n+4*m].reshape(m,4))
        lag = v[-20:-16]
        shifted = t[:,None]-lag
        P = features(shifted)@transform
        angle = P@p
        s,c = np.sin(angle[...,None]*k),np.cos(angle[...,None]*k)
        ab = v[-16:].reshape(4,4)
        u = np.column_stack((np.ones(4),ab[:,:2]))
        w = np.column_stack((np.zeros(4),ab[:,2:]))
        out = a*np.sum(s*u+c*w,axis=2)
        if not jac:
            return out
        g = a*np.sum((c*u-s*w)*k,axis=2)
        J = np.zeros((160,4,num))
        J[:,:,:n] = g[...,None]*P
        J[:,:,n:n+4*m] = (out[:,:,None,None]*A[:,None,:,None]*np.eye(4)[:,None,:]).reshape(160,4,-1)
        velocity = features(shifted,True)@(transform@p)
        for j in range(4):
            J[:,j,-20+j] = -g[:,j]*velocity[:,j]
            J[:,j,num-16+j*4:num-12+j*4] = a[:,j,None]*np.c_[s[:,j,1:],c[:,j,1:]]
        return J

    def residual(v):
        e = (R@((H@synth(v)-z)[...,None])).ravel()
        return np.r_[e,reg@v]

    def jacobian(v):
        J = synth(v,True)
        bank = (H@J.reshape(160,-1)).reshape(len(H),160,4,num)
        return np.vstack(((R@bank).reshape(-1,num),reg))
    sol = least_squares(residual,theta,jac=jacobian,method='lm',max_nfev=26,ftol=2e-7)
    return synth(sol.x), (V@sol.x[:n])*60/(2*np.pi)


def recover(s):
    z,R = project(s)
    H = s['shutter']
    p0 = initial(z,R,H)
    return fit(p0,z,R,H)[0]


def read_rate(pulse):
    h = np.eye(160)[None]
    root = (np.eye(4)*500)[None,None]
    return np.clip(fit(pulse,pulse[None],root,h)[1][20:140],40.,200.)
PY
python3 - <<'PY'
from pathlib import Path
changes = [
    ('loader.py','    return np.zeros((160, 4), dtype=np.float64)', '''    from inversion import recover
    if np.all(sample['video'] == sample['flat']):
        return np.zeros((160,4))
    return recover(sample)'''),
    ('reader.py','        return np.full(120, 75., dtype=np.float64)', '''        from inversion import read_rate
        if pulse.std() < 1.e-10:
            return np.full(120,75.)
        return read_rate(pulse)''')]
for name, old, new in changes:
    path = Path(name)
    source = path.read_text()
    assert old in source or new in source
    path.write_text(source.replace(old,new))
PY
