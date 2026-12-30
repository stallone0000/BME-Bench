import numpy as np
from unittest.mock import patch
from engine.optimization import Optimization
from scipy.sparse import csr_matrix
u=2.3
F=7
c=dict(fractions=F,rx=F*u,cap=1.65*u,shape=(2,2,2),region=np.arange(4))
q=np.full((1,8),c['cap']*F/c['rx'])
assert q[0,0]*(c['rx']/F)==np.nextafter(c['cap'],np.inf)
with patch('engine.course.schedule',return_value=q):
    x=Optimization(c).plan(csr_matrix((4,8)),np.zeros((4,1)),np.zeros((1,8)))
assert (x==c['cap']).all()
print('rescaled',q[0,0]*(c['rx']/F),'returned',x[0],'cap',c['cap'])
