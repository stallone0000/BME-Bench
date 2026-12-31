import numpy as np
from prepare import reconstruct

c = dict(depth=np.full((3,80,96), 35., np.float32),
         mask=np.zeros((3,80,96), np.uint8), tip=np.tile([46.,40.],(3,1)),
         shaft=np.tile([16.,40.],(3,1)), anchors=np.tile([53.,42.],(3,8,1)),
         ranges=np.full((3,8), 2.), gauge=np.full(3,9.20))
c['mask'][:,37:44,16:47] = 1
z = reconstruct(c)
assert z.shape == (3,12) and np.isfinite(z).all()
print("Interface OK")
