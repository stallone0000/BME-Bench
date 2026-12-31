import numpy as np
from arm import HOME, camera
from solverSimulator import Replay

def smoke():
    T = camera(HOME)
    p = T[:3,3]+.11*T[:3,2]
    tool = np.eye(4)
    tool[:3,:3] = T[:3,[0,2,1]] * [1,-1,1]
    tool[:3,3] = p-.033*tool[:3,2]
    obs = dict(tool=np.tile(tool,(6,1,1)), fix=np.tile(np.r_[p,-T[:3,2]],(6,1)),
               box=np.array([[-.02,-.035,-.08],[.02,.08,.02]]))
    q = np.asarray(Replay().stepSimulator(obs))
    assert q.shape == (6,6) and np.isfinite(q).all()
    print('interface OK')

if __name__ == '__main__':
    smoke()
