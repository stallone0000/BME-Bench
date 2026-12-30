import numpy as np
from bridge import project, validate, retain
from cluster import initialize
from consensus import resolve

rng = np.random.default_rng(81)
data = dict(k=2, alt=rng.integers(0,2,(10,6),dtype='u1'),
            ref=rng.integers(0,2,(10,6),dtype='u1'), freq=np.full(6,.4),
            het=np.full(6,.5),ambient=np.full(6,.45),rho=.1,rate=0.)
_, stats = project(data, initialize(**data))
stats = {key: np.hstack((x[:,3:], np.zeros_like(x[:,:3]))) for key,x in stats.items()}
query = dict(data, **stats, burst=.3,minor=.22,prior=.2)
g, prob = validate(query, resolve(**query))
query.update(retain(query, g, prob)[0])
validate(query, resolve(**query))
print("Interface OK")
