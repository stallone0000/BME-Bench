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
    # Eliminate illumination in the normal equations before combining sensors.
    y = -1000 * np.log(np.maximum(s['video'], 1e-12) / s['flat'])
    design = np.eye(4)[s['zone']][:,:,None,:] * s['sensitivity'][...,None]
    estimates, roots = [], []
    for c in (slice(0,3), slice(3,4)):
        b = s['modes'][:,:,c].reshape(-1, s['modes'].shape[-1])
        d = np.column_stack((design[:,:,c].reshape(-1,4), b[:,np.any(b,axis=0)]))
        obs = y[...,c].reshape(160,-1)
        sigma = s['sigma'][...,c].reshape(obs.shape)
        precision = np.divide(1,sigma,out=np.zeros_like(sigma),where=sigma>0)
        w = precision**2
        support = 1.
        for it in range(11):
            xtw = d.T * w[:,None,:]
            gram = xtw@d + 1.e-7*np.eye(d.shape[1])
            params = np.linalg.solve(gram, xtw@obs[:,:,None])[:,:,0]
            res = (obs - params@d.T)*precision
            # Scale the influence function from a high-breakdown residual statistic.
            scale = np.maximum(1,np.median(abs(res),axis=1)*1.48)
            if it in (4,7):
                # Detect spatially coherent negative residuals from moving highlights.
                cube = np.clip(res,-8,8).reshape(160,16,16,-1)
                count = (sigma>0).reshape(cube.shape).sum(-1)
                score = gaussian_filter(cube.sum(-1),(.5,.9,.9))
                mass = gaussian_filter(count.astype(float),(.5,.9,.9))
                bright = np.maximum(-score / (.2+mass)**.5 - 1.10,0)
                edge = gaussian_filter(np.minimum(bright,1),(.25,1.30,1.30))
                support = 1/(1+(edge/.11)**5)
                support = np.repeat(support.reshape(160,-1),cube.shape[-1],axis=1)
            w = support * precision**2 / (1+(res/(4.5*scale[:,None]))**2)**1.25
        cov = np.linalg.inv(gram)[:,:4,:4]
        information = np.linalg.inv(cov)
        roots.append(np.linalg.cholesky(information).transpose(0,2,1))
        estimates.append(params[:,:4])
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
    # Joint harmonic motion with a smooth phase and a slowly changing
    # log-amplitude in each bed. Use the time derivative of the common phase
    # to approximate the effect of regional transit time.
    T = np.arange(160)/30
    knots = np.linspace(T[0],T[-1],16)
    basis = CubicSpline(knots,np.eye(len(knots)),bc_type='natural')
    P, V = basis(T),basis(T,1)
    knots_a = np.linspace(T[0],T[-1],9)
    A = CubicSpline(knots_a,np.eye(len(knots_a)),bc_type='natural')(T)
    n,m = len(knots), len(knots_a)
    num = n+4*m+4+16
    ph_reg = np.diff(np.eye(n),3,axis=0)
    amp_reg = np.diff(np.eye(m),2,axis=0)
    # Initial phase from the fundamental, suppress higher pulse harmonics.
    wave = start.mean(1)
    peak = np.argmax(abs(np.fft.rfft(wave*np.hanning(160),1800))[40:201])+40
    f = peak/60
    smooth = np.exp(-.5*((T[:,None]-T[None,:])*f/.45)**2)
    carrier = T*2*np.pi*f
    phi = carrier + np.unwrap(np.angle(smooth@(wave*np.exp(-1j*carrier)))) + np.pi/2
    coeff = np.interp(knots,T,phi)
    amp = np.log(np.clip(start.std(0)*1.36,.5,1.6))
    theta = np.r_[coeff,np.tile(amp,m),np.zeros(20)]
    k = np.arange(1,4)
    # Jacobian of the regularization terms.
    E = np.eye(num)
    Ea = E[n:n+4*m]
    Ed = E[n+4*m:n+4*m+4]
    reg = np.vstack([ph_reg@E[:n]*9,
                     np.kron(amp_reg,np.eye(4))@Ea*16,
                     np.kron(np.diff(np.eye(m),axis=0),np.eye(4)-.25)@Ea*65,
                     Ed*21,Ed.mean(0)*2000,E[-16:]*5])
    def synth(v, jac=False):
        p = v[:n]
        a = np.exp(A@v[n:n+4*m].reshape(m,4))
        lag = v[-20:-16]
        angle = (P@p)[:,None] - (V@p)[:,None]*lag
        s,c = np.sin(angle[...,None]*k),np.cos(angle[...,None]*k)
        ab = v[-16:].reshape(4,4)
        u = np.column_stack((np.ones(4),ab[:,:2]))
        w = np.column_stack((np.zeros(4),ab[:,2:]))
        out = a*np.sum(s*u+c*w,axis=2)
        if not jac:
            return out
        g = a*np.sum((c*u-s*w)*k,axis=2)
        J = np.zeros((160,4,num))
        J[:,:,:n] = g[...,None]*(P[:,None,:]-lag[None,:,None]*V[:,None,:])
        J[:,:,n:n+4*m] = (out[:,:,None,None]*A[:,None,:,None]*np.eye(4)[:,None,:]).reshape(160,4,-1)
        for j in range(4):
            J[:,j,-20+j] = -g[:,j]*(V@p)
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
    root = (np.eye(4)*12)[None,None]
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
