"""Independent analytical cylinders plus a brute-force noncircular surface."""
import numpy as np
from scipy.spatial.distance import cdist
from pipeline import features, validate

rng = np.random.default_rng(9901)
Z,A = 20,72
r0 = np.full((Z,A),55.)
fx=np.array([1,3,5,8,10])
c=dict(plan=r0,target=r0-2.,mask=r0+2.,jaw=np.array([[0.,-35.,48.]]),
       fx=fx,hu=np.zeros((5,Z,A,33)))
yy = r0 - .4*fx[:,None,None]
ptv,gaps,area,trend = features(yy,c)
assert ptv.shape[1]==Z-8 and area.shape[1]==13
np.testing.assert_allclose(ptv, np.broadcast_to(2-.4*fx[:,None,None],ptv.shape),atol=1e-12)
np.testing.assert_allclose(gaps, np.broadcast_to(2+.4*fx[:,None],gaps.shape),atol=1e-12)
p = 100*((55-.4*fx)/55)**2-100
np.testing.assert_allclose(area, np.broadcast_to(p[:,None],area.shape),atol=1e-12)
np.testing.assert_allclose(trend,10*np.polyfit(np.r_[0,fx],np.r_[0,p],1)[0],atol=1e-12)
for invalid in (yy[0], yy*0., yy.astype(int), yy*np.nan):
    try:
        validate(invalid,c)
        raise AssertionError("invalid return accepted")
    except (TypeError,ValueError):
        pass
yy = yy + rng.normal(0,2.,size=yy.shape)
ptv,gaps,area,trend = features(yy,c)
theta=2*np.pi*np.arange(A)/A
def pts(arr, planes):
    return np.array([[v*np.cos(theta[j]),v*np.sin(theta[j]),i*3.]
                     for i in planes for j,v in enumerate(arr[i])])
for t,b in enumerate(yy):
    cuts=range(4,Z-4)
    d=cdist(pts(c['target'],cuts),pts(b,cuts)).min(1).reshape(-1,A)
    d *= np.sign(b[4:-4]-c['target'][4:-4])
    np.testing.assert_allclose(ptv[t],d[:,abs(np.cos(theta))>.60],atol=1e-12)
    cuts=range(3,16)
    dm=cdist(pts(c['mask'],cuts),pts(b,cuts)).min(1)
    np.testing.assert_allclose(gaps[t],dm.reshape(-1,8,A//8).max(axis=(0,2)),atol=1e-12)
    p=100*((b[3:16]*np.roll(b[3:16],1,1)).mean(1)/55**2-1.)
    np.testing.assert_allclose(area[t],p,atol=1e-12)
print("Cylinder, signed contact, brute-force clearance and gaps, delta, trend, and invalid outputs passed.")
