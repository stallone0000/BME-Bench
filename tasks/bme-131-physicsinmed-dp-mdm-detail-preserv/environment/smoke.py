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
x, p = reconstruct(dict(shot=np.stack([shot]*4), y=np.stack([y]*4), sens=s,
                        nav=np.stack([nav]*4), times=np.array([0.,.75,1.5,2.])/220,
                        noise=np.full((4,c),.003), nav_noise=np.full(4,.02)))
assert x.shape == (4,h,w) and p.shape == (4,2,3)
assert np.isfinite(x).all() and np.isfinite(p).all()
print('interface OK')
