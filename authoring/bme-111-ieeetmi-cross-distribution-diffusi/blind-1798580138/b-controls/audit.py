import numpy as np
from scans import scan, response, project
rng = np.random.default_rng(1836)
for i in range(12):
    data,x,d,c,clean = scan(i)
    u = rng.normal(size=x.shape)
    v = rng.normal(size=clean.shape)
    at = np.array([m.T@g.ravel() for m,g in zip(data['rays'], response(v,d,True))])
    diff = abs(np.vdot(response(project(data,u),d),v)-np.vdot(u,at))
    assert diff < 1e-8
    assert np.all(x[:,~data['mask']]==0) and 0<=x.min()<=x.max()<=2.5
    print(i,x.shape[-1],*v.shape[1:],diff)
