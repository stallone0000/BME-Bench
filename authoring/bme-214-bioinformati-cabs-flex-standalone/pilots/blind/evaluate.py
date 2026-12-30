import numpy as np

def observables(x, c, w):
    mean = np.einsum('sf,fij->sij', w,x)
    dx = x[None] - mean[:,None]
    mag = np.einsum('sf,sfi->si',w,np.linalg.norm(dx,axis=3))
    cov = np.einsum('sf,sfij,sfkj->sik',w,dx,dx,optimize=True)
    return mean,mag,cov,w@c

def aligned(data):
    r = data['reference']
    n = len(r)
    x = data['coordinates'].reshape(-1,n,3)
    w = data['confidence']/data['confidence'].sum()
    x = x - (w@x)[:,None]
    u,_,v = np.linalg.svd(x.transpose(0,2,1) @ (w[:,None]*(r-w@r)))
    u[:,:,-1] *= np.sign(np.linalg.det(u@v))[:,None]
    x = x @ (u@v) + w@r
    i,j = np.triu_indices(n,4)
    c = (np.linalg.norm(x[:,i]-x[:,j],axis=2)<data['cutoff']).astype(float)
    return x,c

def score(data, out):
    k = data['k']
    assert np.isfinite(out).all()
    ids = out[:k].astype(int)
    u = out[k:2*k]
    assert np.array_equal(ids,out[:k]) and len(set(ids))==k
    assert min(ids)>=0 and max(ids)<len(data['base'])
    assert min(u)>0 and abs(sum(u)-1) <= 1e-9
    x,c = aligned(data)
    p = data['bias']*data['base']
    q = data['bias'][:,ids]*u
    truth = observables(x,c,p/p.sum(1,keepdims=True))
    est = observables(x[ids],c[ids],q/q.sum(1,keepdims=True))
    cert = np.concatenate([a.ravel() for a in est])
    assert np.max(abs(cert-out[2*k:])) <= 1e-7
    tr = np.trace(truth[2],axis1=1,axis2=2)
    scales = [tr,tr,tr**2,(truth[3]*(1-truth[3])).sum(1)]
    return np.array([np.mean(np.sum((a-b).reshape(len(a),-1)**2,1)/d)
                     for a,b,d in zip(truth,est,scales)])
