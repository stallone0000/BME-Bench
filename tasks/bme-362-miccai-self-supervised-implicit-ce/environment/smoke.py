"""One interface check. No accuracy assertions."""
import numpy as np
from networks import INR

m = np.zeros((12,14))
m[3:9,3:11] = 1.
f = np.array([-50.,-10.,-8.,-4.5,-4.,-3.5,-3.,-2.5,-1.,-.5,0.,
              .5,1.,2.5,3.,3.5,4.,4.5,8.,10.,50.])
raw = m[None]*(1-.65/(1+(f[:,None,None]/.7)**2))
nav = np.zeros((len(f),2))
cal = np.array([[3.5,3.5],[-3.5,4.5],[-1.,27.]])
answer = INR.fit_scan(raw=raw, valid=np.ones_like(raw,dtype=bool), m0=m,
                      offsets=f, navigator=nav, calibration=cal, sigma=.005)
assert isinstance(answer,tuple) and len(answer)==2
for a, shape in zip(answer, (m.shape+(6,),nav.shape)):
    assert isinstance(a,np.ndarray) and a.shape == shape and a.dtype.kind == 'f'
    assert np.isfinite(a).all()
print('interface OK')
