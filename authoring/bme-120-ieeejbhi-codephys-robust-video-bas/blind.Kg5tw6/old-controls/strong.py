import numpy as np
from scipy.signal import butter,sosfiltfilt
from scipy.interpolate import PchipInterpolator

def measure(rgb,reference,response,lag):
    ref = reference.flatten()
    basis = np.array([response,[1,0,-1],[1,1,1]])
    a,z,common = (-1000*np.log(rgb.astype(float).reshape(300,64,3)) @ np.linalg.inv(basis)).transpose(2,0,1)
    t = np.arange(300)
    ok = (abs(a-np.nanmedian(a,0))<40)&(abs(z-np.nanmedian(z,0))<23)&(abs(common-np.nanmedian(common,0))<65)
    for x in [a,z]:
        for i in range(64):
            q = ok[:,i]
            x[:,i] = PchipInterpolator(t[q],x[q,i],extrapolate=False)(t)
            x[:,i] = np.interp(t,t[q|np.isfinite(x[:,i])],x[q|np.isfinite(x[:,i]),i])
        x[1:] = (x[1:]-lag[1:,None]*x[:-1])/(1-lag[1:,None])
        x[:] = sosfiltfilt(butter(4,[.48,6.9],fs=30,btype='bandpass',output='sos'),x,axis=0,padlen=65)
    u,v = np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
    H = np.stack([u**0,u,v,u*v,u*u,v*v],1)
    weight = ok*.98+.02
    pulse = np.zeros_like(a)
    b = np.zeros(64)
    for iteration in range(15):
        # Start with reference-only illumination. Refine with fitted tissue.
        W = weight*(ref+(~ref)*min(.25,iteration*.022))
        A = H.T[None]*W[:,None]
        field = np.linalg.solve(A@H+.003*np.eye(6),(A@(a-z*b-pulse)[...,None]))[...,0]@H.T
        r = a-field
        b = np.clip((weight*z*(r-pulse)).sum(0)/((weight*z*z).sum(0)+1),-1,1)
        clean = r-z*b
        if iteration==0:
            p = np.median(clean[:,~ref],1)
        for _ in range(3):
            p = (p-p.mean())/p.std()
            g = np.clip((p@(weight*clean))/(p**2@weight),.001,11.999)
            g[ref] = 0
            pulse = np.outer(p,g)
            weight = (.04+.96*ok)/np.sqrt(1+((clean-pulse)/1.3)**2)
            p = ((weight*clean)@g)/(weight@(g*g))
    g[ref] = .001
    return clean.reshape(300,8,8),np.log(g/(12-g)).reshape(8,8)

def estimate(traces,gain,lag):
    g = gain.ravel()
    r = traces.reshape(300,64)
    p = np.median(r[:,g>2]/g[g>2],1)
    for _ in range(6):
        w = 1/(1+((r-np.outer(p,g))/2)**2)
        p = ((w*r)@g)/(w@(g*g))
    return sosfiltfilt(butter(4,6.2,fs=30,output='sos'),p)
