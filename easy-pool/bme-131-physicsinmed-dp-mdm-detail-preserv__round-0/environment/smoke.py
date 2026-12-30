import numpy as np
from engine import reconstruct

h, w, c = 16, 18, 4
s = np.ones((h,w,c),np.complex64)/np.float32(2.)
shot = np.full((h,w),-1,np.int16)
shot[::3] = 1
shot[4:13,5:14] = 0
y = np.zeros_like(s)
y[8,9] = 1.
nav = np.stack([y[6:11,7:12]]*2)
x, p = reconstruct(dict(shot=shot, y=y, sens=s, nav=nav,
                        noise=np.full(c,.003), nav_noise=.02))
assert x.shape == (h,w) and p.shape == (2,3)
assert np.isfinite(x).all() and np.isfinite(p).all()
print('interface OK')
