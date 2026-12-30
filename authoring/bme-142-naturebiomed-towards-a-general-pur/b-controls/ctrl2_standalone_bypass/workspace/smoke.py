import numpy as np
from run import reconstruct

shape = (4,4,4,8)
rng = np.random.default_rng(1)
packet = dict(shape=np.array(shape),
              tokens=rng.normal(size=(3,2,32,8)),
              shift=np.array([[0]*4,[1,1,1,2],[0]*4]),
              maps=rng.normal(size=(4,*shape[:3]))*.1,
              coil=np.ones((1,4,4,4)),drift=np.ones((1,8))*.1,
              split=np.array(2), te=np.array([12.,30.,48.]),
              delta=np.zeros((8,3)), timing=np.zeros(4),
              tr=np.array(.8), sd=np.full(3,.2),
              design=rng.normal(size=(4,8,3))*.2,
              tau=np.ones(4), amp=np.full(4,.5))
packet['tokens'][:,0,0] = np.nan
print('output shape', reconstruct(packet).shape)
