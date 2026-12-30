import numpy as np

AXES = ('inheritance','crossover','event','call_error','rate')
LIMITS = {
    'assembly': (0.201, 0.163, 0.116, 0.082, 0.0235),
    'gaps': (0.241, 0.161, 0.087, 0.064, 0.0197),
    'stutter': (0.181, 0.151, 0.152, 0.106, 0.027),
    'overlap': (0.235, 0.203, 0.122, 0.091, 0.0235),
    'pooled': (0.212, 0.168, 0.117, 0.084, 0.0231),
}

def evaluate(raw,truth,out):
    y,z,c=truth
    u,x,p=out
    assert u.shape==x.shape==y.shape and p.shape==c.shape+(13,)
    for arr in out:
        assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1
    assert not x[0].any()
    assert (x[1:]>=np.abs(np.diff(u,axis=0))-1e-7).all()
    assert (x[1:]<=1-np.abs(u[:-1]+u[1:]-1)+1e-7).all()
    assert np.max(np.abs(p.sum(-1)-1))<=1e-7
    v=raw['valid']
    assert (p[~v]==np.eye(13)[0]).all()
    best=p[...,1:].argmax(-1)+1
    calls=v & (p[...,1:].max(-1)>=.5)
    hits=(calls & (best==c)).sum()
    events=v & (c!=0)
    rate=0.
    for group in np.split(np.arange(1,11),[2,6]):
        mask=v & np.isin(raw['unit'],group)[:,None]
        counts=mask.sum(0)
        delta=((1-p[...,0])*mask).sum(0)-(events & mask).sum(0)
        rate+=(delta**2/(4*np.maximum(1,counts))).sum()
    return np.array([(((y-u)**2).sum(),y.size),(((z[1:]-x[1:])**2).sum(),z[1:].size),
                     (((np.eye(13)[c[v]]-p[v])**2).sum(),v.sum()),
                     (calls.sum()+events.sum()-2*hits,v.sum()),(rate,v.sum())])

def summary(stats,name):
    totals=np.sum(stats,axis=0)
    result={}
    for key,limit,(num,den) in zip(AXES,LIMITS[name],totals):
        loss=float(num/den) if den else None
        if loss is not None and key in ('inheritance','crossover','rate'):
            loss=loss**0.5
        result[key]=dict(loss=loss,limit=limit,passed=loss is not None and loss<=limit)
    return result
