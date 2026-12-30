#!/bin/bash
set -euo pipefail
cd /workspace
sed -i 's/return x_fused, out/return x_temporal, attn_weights.squeeze(-1), out/' decoder.py
sed -i '/^def recover(/,$d' alignment.py
cat >> alignment.py <<'PY'
from scipy.ndimage import uniform_filter1d

sites = np.array([(i,j) for i in range(3) for j in range(7) if (i,j)!=(0,3)])
a,b = np.where(np.triu(np.sum(abs(sites[:,None]-sites),2)==1))
E = np.eye(20)[a]-np.eye(20)[b]
tags = (np.arange(1024)%512 < 128)*9*np.sin(2*np.pi*(76+2*np.arange(20)[:,None])*np.arange(1024)/256)
f = np.arange(513)/4
power = (1800/(1+f)**1.7 + 1500*np.exp(-.5*((f-10.5)/2.2)**2)
         + 460*np.exp(-.5*((f-22)/4.6)**2))
band = (f>=4)&(f<=40)


def project(x, filt=band):
    return np.fft.irfft(np.fft.rfft(x)*filt)


def lag(x):
    y = x.copy()
    y[...,0] = 0
    y[...,1:] = x[...,:-1]
    return y-x


def calibrate(y, valid, pilot, pickup):
    from scipy.optimize import least_squares
    frequencies = np.r_[64,76+2*np.arange(20)]
    phase = 2*np.pi*frequencies[:,None]*np.arange(1024)/256
    amp = np.r_[2.8,np.full(20,9.)][:,None]*(np.arange(1024)%512 < 128)
    design = np.vstack([amp*np.sin(phase),amp*np.cos(phase),pickup])
    X = np.diff(design,2)
    obs = np.diff(y,2)
    good = valid[:,2:] & valid[:,1:-1] & valid[:,:-2]
    coef = np.zeros((20,len(X)))
    for k in [8.,5.,3.,2.,1.8,1.8,1.8,1.8]:
        r = obs-coef@X
        weights = good/(1+(r/k)**2)
        R = X*weights[:,None,:]
        coef = np.linalg.solve(R@X.T+np.eye(len(X)),R@obs[:,:,None])[:,:,0]
    response = coef[:,:21]+1j*coef[:,21:42]
    # Shared carrier is conserved by the bridge. Its phase isolates delay.
    z = response[:,0:1]
    level = (z.real-z.imag).clip(.45,1.6)
    d = (-z.imag/level).clip(.03,.42)
    angles = 2*np.pi*frequencies[1:]/256
    F = level*(1-d+d*np.exp(-1j*angles))
    def residual(h):
        return (F*np.linalg.inv(np.eye(20)+(E.T*h)@E)-response[:,1:]).view(float).ravel()
    def jac(h):
        V = np.linalg.solve(np.eye(20)+(E.T*h)@E,E.T).T.copy()
        out = -F*(V[:,:,None]*V[:,None,:])
        return out.view(float).reshape(len(E),-1).T
    h = least_squares(residual,np.full(len(E),.15),jac=jac,bounds=(0,.62)).x
    return h,d,level


class Stream:
    def __init__(self):
        self.n = 0
        self.R = np.zeros((20,20))

    def step(self, packet):
        x,g = self.recover(**packet)
        self.R = EA_online(x,self.R,self.n)
        self.n += 1
        d,q = np.linalg.eigh(self.R+np.eye(20))
        return x,g,((q/np.sqrt(d))@q.T)@x

    def recover(self, y, valid, modes, pilot, aux, basis, sigma):
        probe = pilot.any()
        if probe:
            self.h,self.d,level = calibrate(y,valid,pilot,(aux[:,None]*basis).reshape(18,-1))
            self.b = level.clip(.82,1.23)
            self.last = np.zeros((20,1))
        transfer = np.linalg.inv(np.eye(20)+(E.T*self.h)@E)
        L = transfer@modes
        pickup = (aux[:,None]*basis).reshape(18,-1)
        raw = transfer@(pilot+tags) if probe else np.zeros_like(y)
        base = raw+self.d*lag(raw)
        base[:,0] += (self.d*self.last)[:,0]
        s = np.zeros((8,1024))
        c = np.zeros((20,18))
        for scale in [8.,4.,2.,1.,.8,.6,.5,.45,.4,.4,.4,.4,.4,.4,.4]:
            field = L@s
            u = field+self.d*lag(field)
            target = y/self.b-base
            r = target-u-c@pickup
            w = valid/(1+(r/(2.8*scale))**2)
            X = pickup*w[:,None]
            c = np.linalg.solve(X@pickup.T+np.eye(18)*4,X@(target-u)[:,:,None])[:,:,0]
            for _ in range(6):
                field = L@s
                err = w*(target-c@pickup-field-self.d*lag(field))
                grad = (1-self.d)*err
                grad[:,:-1] += self.d*err[:,1:]
                s += project(L.T@grad)
        self.last = (raw+L@s)[:,-1:]
        x = modes@s
        return x*min(1.,99./max(1.,abs(x).max())),np.broadcast_to(self.b,x.shape).copy()
PY
