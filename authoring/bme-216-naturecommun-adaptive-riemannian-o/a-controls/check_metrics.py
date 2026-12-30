import sys
sys.path.insert(0, '/tests')
import verify as m
import numpy as np
s=np.array([.1625,.1625,.4])
z,y,x=np.indices((13,17,21),dtype=float)
q=np.stack((x,y,z),axis=-1)
zero=q*0
for u in [zero,q*.2, np.stack((y*.2,x*-.3,z*.1),-1)]:
    expected=np.eye(3) if u is zero else None
    print('jacobian range',m.check_cells(u))
assert np.allclose(m.check_cells(q*.2),1.2**3)
assert np.allclose(m.check_cells(np.stack((y*.2,x*-.3,z*.1),-1)),1.06*1.1)
assert np.allclose(m.check_cells(q*[-2.,0,0]),-1)
assert np.allclose(m.metrics(zero,zero,zero,s)[0],0)
d=zero+[0,1.,-1.]
a=np.linalg.norm(s*[0,1.,-1.])
assert np.allclose(m.metrics(d,-d,zero,s)[0],[a,a,0,0,0])
assert np.allclose(m.metrics(d,zero,zero,s)[0],[a,a,0,0,a])
assert np.allclose(m.metrics(q*.1,zero,zero,s)[0][2:4],[3*np.log(1.1),np.sqrt(3)*.105])
print('analytic fields passed')
