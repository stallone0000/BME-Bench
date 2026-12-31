import numpy as np
from scipy.ndimage import gaussian_filter1d as sm


def calibrate(tokens):
    """Sliding robust nonlinear tile regression with reference and local nuisance."""
    d = -1000*tokens.reshape(len(tokens),24,3)
    d -= np.median(d,axis=0)
    card = d[:,[0,1,2,3,20,21,22,23]].mean(1,keepdims=True)
    r,g,b = (d[:,4:20]-card).transpose(2,0,1)
    m = .5*(r-b)
    m -= np.median(m,0)
    target = g-.5*(r+b)
    l = card[:,:,1]-.5*(card[:,:,0]+card[:,:,2])
    l = np.broadcast_to(l,m.shape)
    X = np.stack([m,l,m*m,np.ones_like(m)],2)
    out = np.zeros_like(m)
    weight = np.zeros_like(m)
    for i in range(0,len(m)+1,60):
        idx = np.arange(max(0,i-120),min(len(m),i+120))
        base = (.5+.5*np.cos(np.pi*(idx-i)/120))[:,None]
        w = base*np.ones((1,16))
        a,y = X[idx],target[idx]
        for _ in range(4):
            G = np.einsum('tij,tik->ijk',a,w[:,:,None]*a)
            G += np.diag([500,1400,1.2e5,2])
            rhs = np.einsum('tij,ti->ij',a,w*y)
            coef = np.linalg.solve(G,rhs[:,:,None])[:,:,0]
            e = y-np.sum(a*coef[None],2)
            w = base*np.minimum(1,6/(np.abs(e)+1e-6))
        out[idx] += base*e
        weight[idx] += base
    out /= weight
    median = np.median(out,axis=1,keepdims=True)
    err = out-median
    variance = sm(np.minimum(err**2,500),6,axis=0)
    att = np.clip(16/(variance+5)/(1+(err/7)**4),.001,1)
    out = median+np.clip(err,-7,7)
    return np.stack([np.clip(out,-70,70),att],2).reshape(len(m),4,4,2)
