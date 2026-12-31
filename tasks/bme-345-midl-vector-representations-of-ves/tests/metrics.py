import numpy as np

def metrics(result,p,c):
    incidence,b = result
    n = len(p)
    assert incidence.shape==(n,n) and b.shape==(n-1,17,4) and np.isfinite(b).all()
    assert (abs(b[:,:,:3])<=80).all() and (b[:,:,3]>=.075).all() and (b[:,:,3]<=4).all()
    assert np.max(abs(b[p[1:]==0,0]-c[p[1:]==0,0]))<1e-6
    parent = np.argmax(incidence[1:],axis=1)
    assert np.array_equal(np.sort(parent),np.sort(p[1:]))
    # Evaluate geometry as unordered outgoing sets. Evaluate parent identity separately.
    for q in np.unique(parent):
        rows = np.where(parent==q)[0]
        cols = np.where(p[1:]==q)[0]
        if len(rows)==2:
            cost = lambda r: np.sum((b[r,-1,:3]-c[cols,-1,:3])**2)
            if cost(rows[::-1])<cost(rows):
                rows=rows[::-1]
        if q==0:
            a=np.empty_like(c)
        a[cols]=b[rows]
    xyz = np.linalg.norm(a[:,:,:3]-c[:,:,:3],axis=2)
    def tangent(x):
        d=x[:,2:,:3]-x[:,:-2,:3]
        return d/np.maximum(np.linalg.norm(d,axis=2,keepdims=True),1e-9)
    cos = (tangent(a)*tangent(c)).sum(-1)
    angles = np.degrees(np.arccos(np.clip(cos,-1,1)))
    return np.array([xyz.mean(),xyz[:,-1].mean(),angles.mean(),abs(a[:,:,3]-c[:,:,3]).mean(),
                 abs(a[:,:,3].min(1)-c[:,:,3].min(1)).mean(),np.mean(parent!=p[1:])])
