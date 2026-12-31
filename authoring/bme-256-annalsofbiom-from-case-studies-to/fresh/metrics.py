import numpy as np


def score(p, truth, est):
    dx,_,dz = p['spacing']
    n = truth.shape[0]
    x,y = (np.indices((n,n))-(n-1)/2)*dx
    r = np.hypot(x,y)
    mask = r < p['radius']
    if (est.shape != truth.shape or est.dtype not in (np.float32,np.float64)
            or not np.isfinite(est).all() or np.any(est[~mask] != 0)
            or np.max(np.linalg.norm(est.astype(float),axis=-1)) > 3000):
        raise ValueError('field invariant')
    err = est.astype(float)-truth
    def rms(a):
        return np.sqrt(np.mean(a*a))
    def vnorm(a):
        return np.mean(np.linalg.norm(a,axis=-1))
    jet = truth[...,2] >= np.quantile(truth[mask][...,2],.95)
    q = err[mask][...,2].sum(axis=0)*dx**2/1000
    rim = mask & (r >= p['radius']-.9*dx)
    normal = np.stack((x[rim],y[rim],np.zeros(rim.sum())),axis=-1)/r[rim,None]
    def wall(v):
        v = v[rim].astype(float)
        h = np.maximum(p['radius']-r[rim],.12*dx)
        tang = v-(v*normal[:,None,None]).sum(-1,keepdims=True)*normal[:,None,None]
        tau = tang*(.004/h[:,None,None,None])
        taw = np.linalg.norm(tau,axis=-1).mean(2)
        osi = .5*(1-np.linalg.norm(tau.mean(2),axis=-1)/np.maximum(taw,1e-12))
        return taw,osi
    ta,os = wall(est)
    tb,ot = wall(truth)
    div = sum(np.gradient(err[...,i],step,axis=i) for i,step in enumerate((dx,dx,dz)))
    return np.array([vnorm(err[mask]),rms(q),vnorm(err[jet]),rms(ta-tb),rms(os-ot),
                     rms(div[r < p['radius']-dx][:,1:-1,:])])
