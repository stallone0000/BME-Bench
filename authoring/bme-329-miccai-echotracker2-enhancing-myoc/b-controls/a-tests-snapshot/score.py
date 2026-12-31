import numpy as np
from operators import _compute_gls_curve


def lengths(p):
    return np.linalg.norm(np.diff(p,axis=1),axis=-1)


def gls(p):
    return _compute_gls_curve(p.transpose(1,0,2)/128.,128,128)


def regional(p):
    d = lengths(p)
    length = sum(d[:,i:i+26] for i in range(5))
    return 100*(length/length[:1]-1)


def metrics(p,y,q):
    mask = np.arange(len(y)) != q
    e = 2*abs(p-y).sum(2)[mask]
    vel = np.linalg.norm(np.diff(p-y,axis=0),axis=-1)
    g,h = gls(p),gls(y)
    curves = [(gls(p[:,start:start+11]), gls(y[:,start:start+11])) for start in (0,10,20)]
    rms = lambda a: np.sqrt(np.mean(a*a))
    return np.array([e.mean(), (e[...,None] >= [1,2,4]).mean(),
                     rms(vel), rms(regional(p)-regional(y)),
                     .25*rms(g-h)+.25*abs(g.min()-h.min())+.5*rms(np.array([a.min()-b.min() for a,b in curves])), (len(p)-1)*rms(np.diff(g-h))])


def bounds(p,q):
    edges = np.diff(p,axis=1)
    ratio = lengths(p)/lengths(p)[q]
    return np.array([ratio.min(),ratio.max(),np.linalg.norm(np.diff(p,axis=0),axis=-1).max(),
                     ((edges*edges[q]).sum(2)/lengths(p)[q]**2).min()])


def safe(b):
    return b[0]>=.48 and b[1]<=1.85 and b[2]<=7 and b[3]>=.42
