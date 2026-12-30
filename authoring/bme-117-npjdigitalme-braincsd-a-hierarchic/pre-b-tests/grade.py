import numpy as np


def fc(x):
    return np.stack([np.corrcoef(window.T) for window in [x,*np.split(x,5)]])


def metrics(x,s,z,raw,c,repeat,reference):
    if any(type(a)!=np.ndarray or a.dtype!=np.float64 or a.shape!=shape or
           not np.isfinite(a).all() for a,shape in [(z,x.shape),(raw,(6,160,160)),(c,(6,160,160)),(repeat,(6,160,160))]):
        raise ValueError('invalid arrays')
    if not np.allclose(raw,fc(z),rtol=0,atol=1e-7):
        raise ValueError('preliminary correlation')
    both = np.concatenate([c,repeat])
    if (np.abs(z).max()>10 or np.abs(both).max()>1+1e-7 or
        np.abs(both-both.transpose(0,2,1)).max()>1e-7 or
        np.abs(both.diagonal(axis1=1,axis2=2)-1).max()>1e-7 or
        np.linalg.eigvalsh(both).min() < -1e-7):
        raise ValueError('invalid signal or correlation geometry')
    mask=s['valid']
    diff=c-fc(x)
    tri=np.triu_indices(len(s['network']),1)
    edges=diff[:,tri[0],tri[1]]
    a=np.eye(6)[s['network']]
    a/=a.sum(0)
    change=a.T@np.diff(diff[1:],axis=0)@a
    def rms(v):
        return np.sqrt(np.mean(v**2))
    return [rms((z-x)[mask]),rms((z-x)[~mask]),rms(edges[0]),rms(edges[1:]),rms(change),
            rms((repeat-reference)[:,tri[0],tri[1]])]
