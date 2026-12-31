import numpy as np
import model
net=model.load()
c=np.array([58.,0.,70.,169.])
y=np.full((24,260,3),np.nan)
y[0,0]=[0.,0.,-45.]
try:
    z,d=net.recover(c,y)
except NotImplementedError:
    print('Decoder loaded. Inverse still missing.')
else:
    assert z.shape==(7,) and d.shape==y.shape
    assert np.isfinite(z).all() and np.isfinite(d).all()
    print('Shape and finiteness OK')
