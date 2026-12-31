import numpy as np
from syn import pipenet, getGradPGSE

xyz = np.array([[0.,.04,.04,.08],[0.,.02,-.03,0.],[0.,0.,0.,0.]])
r = np.full((4,4),np.nan)
r[0,1:3] = r[1:3,0] = [.004,.005]
r[3,1:3] = r[1:3,3] = [.004,.005]
net = pipenet(xyz,r,.0004,0,3)
walk,h = net.GetTrajUniformSeed(201,16,.0005,42)
G = np.array([getGradPGSE(20,.02,.05,np.array([1.,0.,0.]),.0005,201)[:3]])
try:
    a = net.encode(walk,G,.0005)
    assert np.shape(a) == (1,)
    ans = net.reconstruct(np.ones((4,8,3)),np.array([0.,20.,500.]),np.linspace(-1,1,4),
                          .01,np.full((1,2,1),a[0]), np.tile([.0004,*net.calcMicroPar(),h],(1,2,1)))
    assert [np.shape(v) for v in ans] == [(4,),(4,),(4,8,1,2),(4,8,3)]
except NotImplementedError:
    print("extension incomplete")
else:
    print("interface OK")
