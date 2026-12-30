import numpy as np

LIMITS = dict(inheritance=(.00167,.00290),crossover=(.00311,.00515),
              event=(.102,.140),false_discovery=(.155,.248),
              miss=(.425,.655),rate=(.00540,.00770))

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
        rate+=abs((1-p[mask,0]).sum()-events[mask].sum())
    return np.array([(((y-u)**2).sum(),y.size),(((z[1:]-x[1:])**2).sum(),z[1:].size),
                     (((np.eye(13)[c[v]]-p[v])**2).sum(),v.sum()),
                     (calls.sum()-hits,calls.sum()),(events.sum()-hits,events.sum()),(rate,2*v.sum())])

def summary(stats,index):
    totals=np.sum(stats,axis=0)
    result={}
    for (key,limits),(num,den) in zip(LIMITS.items(),totals):
        loss=float(num/den) if den else None
        result[key]=dict(loss=loss,limit=limits[index],passed=loss is not None and loss<=limits[index])
    return result
