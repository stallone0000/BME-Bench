import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from pipeline import deposit
from b_metrics import oriented_cells,mass_reference,jacobian_det
h = np.array([3.,5.,6.])
g = np.zeros((6,6,6,3))
assert oriented_cells(g,h)
# A local reversal along one axis can have positive central differences.
g[2,:,:,0] = 3.3
assert jacobian_det(g,h).min()>.3 and not oriented_cells(g,h)
print('interior cell reversal detected, central minimum', jacobian_det(g,h).min())
l = np.zeros(g.shape[:3],np.uint8)
l[0,0,0],l[1,0,0],l[3,1,4]=3,3,1
g[0,0,0],g[1,0,0],g[3,1,4]=[-1,-2,0],[-3,0,0],[1.5,-2.5,3.]
r = mass_reference(l,g,h)
assert r[0,0,0,0]==2 and r[1].sum()==3
assert (r[1]==.125).sum()==8
for m,v in zip((l==3,l>0),r):
    np.testing.assert_allclose(deposit(m,g,h),v,rtol=0,atol=1e-14)
print('conservative edge clamp, collisions and 8-way splitting verified')
