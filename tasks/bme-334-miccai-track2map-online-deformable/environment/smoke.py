import numpy as np
from session import Session

shape = (9, 11)
y, x = np.indices(shape).reshape(2,-1)
p = np.column_stack([x-5., y-4., np.full(x.size,60.)])
s = Session(p, shape, np.array([420.,420.,319.5,239.5,5.]))
tracks = np.column_stack([7*p[:,:2]+[319.5,239.5],p[:,2],np.ones(x.size)])
for shift in (0., 0.2):
    xi, d = s.step(tracks+[shift,0,0,0], None)
    print('increment', xi.shape, 'controls', d.shape, 'means', s.surface.shape)
