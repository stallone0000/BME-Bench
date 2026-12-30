"""Interface check only."""
import numpy as np
from arm.tdcr_robot import TDCRRobot
from arm.traj_optimizer import TrajOptimizer

def smoke():
    n = 5
    c = dict(
        start=np.zeros((4,2)), goal=np.zeros((4,2)),
        gain=np.tile(np.eye(2),(3,n,4,1,1)),
        lag=np.full((3,n,4),.2), bias=np.zeros((3,n,4,2)),
        position=np.tile([0.,0.,140.],(n,1)),
        rotation=np.tile(np.eye(3),(n,1,1)),
        centers=np.tile([(18.,0.,z) if i==0 else (-9.,i*16.,z)
                         for z in (35.,105.) for i in (0,-1,1)],(n,1,1)),
        radii=np.full(6,5.))
    for value in c.values():
        value.flags.writeable = False
    u = TrajOptimizer(c).optimize_tip_traj_follow()
    q = TDCRRobot.respond(u,c)
    for result, shape in [(u,(n,4,2)), (q,(3,n,4,2))]:
        assert result.shape == shape and result.dtype == np.float64
        assert np.isfinite(result).all()
    print('Interface OK')

if __name__ == '__main__':
    smoke()
