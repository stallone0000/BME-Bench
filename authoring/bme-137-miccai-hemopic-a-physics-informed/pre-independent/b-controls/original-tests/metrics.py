import numpy as np
from phantom import simulate

NAMES = ['passage','transit','storage','arrival','response','flow']


def score(data, truth, out):
    B,R,_,T = data['scan'].shape
    expected = dict(arterial=(B,T), parameters=(B,R,7), states=(B,R,3,T), maps=(B,R,3))
    if set(out) != set(expected):
        raise ValueError('fields')
    a,p,c,m = [out[k] for k in expected]
    for k,v in zip(expected,[a,p,c,m]):
        if v.dtype != np.float64 or v.shape != expected[k] or not np.isfinite(v).all():
            raise ValueError('invalid '+k)
    if a.min()<0 or abs(a[:,0]).max()>1e-10 or abs(a.max(1)-1).max()>1e-10:
        raise ValueError('proxy')
    if np.any(p<[3,.18,2,.25,0,0,0]) or np.any(p>[140,13,40,2.5,7,1,.4]):
        raise ValueError('parameters')
    if c.min()<0 or m.min()<=0:
        raise ValueError('positivity')
    cc,mm,_ = simulate(data,a,p)
    if abs(c-cc).max()>1e-8 or abs(m-mm).max()>1e-8:
        raise ValueError('forward consistency')
    if abs(m[...,2]*m[...,0]-60*m[...,1]).max()>1e-8:
        raise ValueError('central volume')
    art,ref,state,maps = truth
    weight = .2+.8*art[:,None,None]
    err = np.sqrt((weight*(c-state)**2).sum(-1)/(weight*state**2).sum(-1))
    response = c[:,:,2]-c[:,:,0]
    target = state[:,:,2]-state[:,:,0]
    delta = np.linalg.norm(response-target,axis=-1)/np.linalg.norm(target,axis=-1)
    transit = abs(np.log(m[...,2]/maps[...,2]))
    storage = abs(np.log(p[...,2]/ref[...,2]))
    def arrival(x):
        return data['dt']*(x[...,4]+data['lag']*x[...,5])
    flow = abs(np.log(m[...,0]/maps[...,0]))
    return np.array([err[...,:2].mean(),transit.mean(),storage.mean(),
                     abs(arrival(p)-arrival(ref)).mean(),delta.mean(),flow.mean()])
