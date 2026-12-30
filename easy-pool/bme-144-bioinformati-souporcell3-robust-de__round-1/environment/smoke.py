import numpy as np
from bridge import project, validate, transfer
from cluster import initialize
from consensus import resolve

rng = np.random.default_rng(81)
data = dict(k=2, alt=rng.integers(0,2,(8,6),dtype='u1'),
            ref=rng.integers(0,2,(8,6),dtype='u1'), freq=np.full(6,.4),
            het=np.full(6,.5),ambient=np.full(6,.45),rho=.1,rate=0.)
_, stats = project(data, initialize(**data))
query = dict(data, **stats, burst=.2,minor=.35,prior=.2)
_, prob = validate(query, resolve(**query))
query.update(transfer(query, prob))
validate(query, resolve(**query))
print("Interface OK")
