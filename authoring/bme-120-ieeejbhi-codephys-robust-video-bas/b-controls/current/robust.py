import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

def recover(v,lag,good):
    t = np.arange(len(v))
    u = CubicSpline(t[good],v[good])(t)
    u[1:] = (u[1:]-lag[1:]*u[:-1])/(1-lag[1:])
    u = savgol_filter(u,7,4)
    return (u-u.mean())/u.std()

def measure(rgb,reference,response,lag):
    ref = reference.ravel()
    d = -1000*np.log(rgb.reshape(300,64,3).astype(float))
    d -= np.nanmedian(d,axis=0)
    s,z,a = (d@np.linalg.inv([response,[1,0,-1],[1,1,1]])).transpose(2,0,1)
    ok = (abs(a)<54)&(abs(s)<85)&(abs(z)<39)
    s,z = [np.where(ok,x,0) for x in (s,z)]
    x,y = np.mgrid[-1:1:8j,-1:1:8j].reshape(2,-1)
    H = np.stack([x**0,x,y,x*y,x*x,y*y],1)
    D = np.cos(np.pi*(np.arange(300)[:,None]+.5)*np.arange(8)/300)
    W = ok.astype(float)
    pulse = noise = np.zeros_like(s)
    good = ok.sum(1)>10
    for it in range(28):
        w = W*(ref+min(.35,it*.035)*(~ref))
        M = H.T*w[:,None,:]
        field = (np.linalg.solve(M@H+1e-5*np.eye(6),M@(s-pulse-noise)[...,None]))[...,0]@H.T
        clean = s-field-noise
        if it==0:
            v = np.median(clean[:,~ref],1)
        else:
            v = ((W*clean)@g)/np.maximum(W@(g*g),.001)
        v -= D@np.linalg.lstsq(D[good],v[good],rcond=None)[0]
        p = recover(v,lag,good)
        v = p.copy()
        for i in range(1,300):
            v[i] += lag[i]*(v[i-1]-v[i])
        design = np.concatenate([np.tile(D,(64,1,1)),z.T[...,None],np.tile(v,(64,1))[...,None]],2)
        design[ref,:,-1] = 0
        A = design.transpose(0,2,1)*W.T[:,None]
        beta = np.linalg.solve(A@design+.001*np.eye(10),A@(s-field).T[...,None])[...,0]
        g = np.clip(beta[:,-1],0,11.9999)
        pulse = np.outer(v,g)
        noise = D@beta[:,:8].T+z*np.clip(beta[:,8],-1,1)
        W = ok/np.sqrt(1+((s-field-noise-pulse)/.7)**2)
    g = g.clip(.0001)
    return np.where(ok,s-field-noise,0.).reshape(300,8,8),np.log(g/(12-g)).reshape(8,8)

def estimate(traces,gain,lag):
    y,g = traces.reshape(300,64),gain.ravel()
    w = (y!=0).astype(float)
    for _ in range(6):
        v = ((w*y)@g)/np.maximum(w@(g*g),.001)
        w = (y!=0)/(1+((y-np.outer(v,g))/.9)**2)
    return recover(v,lag,(y!=0).sum(1)>10)
