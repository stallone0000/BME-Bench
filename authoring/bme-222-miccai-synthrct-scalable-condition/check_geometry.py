import sys
sys.path[:0] = ['/workspace','/tests']
import numpy as np
from scipy.ndimage import map_coordinates
import pipeline, check
from fusion import Decoder

check.integrity()
shape=(17,10,11)
sp=np.array([2.9,2.1,1.6],'f')
grid=np.indices(shape)
ct=(19*grid[0]+5*grid[1]-3*grid[2]).astype('f')
v=np.broadcast_to(np.array([1.2,-.5,.34],'f')[None,:,None,None,None],(5,3,*shape)).copy()
d,im=pipeline.render(ct,v,sp)
np.testing.assert_allclose(d,v,atol=2.e-6)
expected=map_coordinates(ct,grid+v[0]/sp[:,None,None,None],mode='nearest',order=1)
np.testing.assert_allclose(im[0],expected,atol=.0001)
np.testing.assert_allclose(check.jac(d,sp),1.,atol=1.e-6)
for jfac in (-.25,.75,1.,1.42,4.1):
    field=d.copy()
    field[:,0]=(jfac-1)*grid[0]*sp[0]
    np.testing.assert_allclose(check.jac(field,sp),jfac,atol=.00001)
print('Anisotropic constant translation, independent interpolation, determinant and fold checks passed.')
rng=np.random.default_rng(552)
for L in (8,12,14):
    for n in range(2,7):
        for pad in range(L//2):
            D=(n+1)*L//2-pad
            plain=rng.normal(size=(8,3,D,9,11)).astype('f')
            raw=np.stack([np.pad(plain,((0,0),(0,0),(0,pad),(0,0),(0,0)))[:,:,s:s+L] for s in range(0,n*L//2,L//2)])
            scan=dict(raw=raw,ct=np.zeros((D,9,11),'f'),lung=None,code=None,query=np.zeros((5,3)),spacing=sp)
            class Identity(Decoder):
                def calibrate(self,scan):
                    return scan['raw']
                def predict(self,merged,*_):
                    np.testing.assert_array_equal(merged,plain)
                    return merged[:5]
            pipeline.Decoder=Identity
            np.testing.assert_array_equal(pipeline.decode(scan),plain[:5])
print('All 85 cropped and uncropped half-overlap identity checks passed.')
