"""Modified trajectory interface for fixed-base, fixed-length NumPy states."""
import numpy as np
from .tdcr_robot import TDCRRobot


class TrajOptimizer:
    def __init__(self, case):
        self.case = case
        self.robot = TDCRRobot()
        self.timesteps = len(case['position'])

    def find_path(self, start_state, end_state):
        return np.linspace(start_state, end_state, self.timesteps)

    def optimize_tip_traj_follow(self):
        """Return a command history [time,section,xy]."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        c = self.case
        x = self.find_path(c['start'], c['goal'])
        for k in range(1,len(x)-1):
            def error(u):
                b = u.reshape(4,2)
                drive = b + c['lag'][1,k,:,None]*(x[k-1]-b)
                state = (c['gain'][1,k]@drive[...,None])[...,0]+c['bias'][1,k]
                pose = self.robot.forward_kinematics(state)[-1]
                rot = Rotation.from_matrix(c['rotation'][k].T@pose[:3,:3])
                return np.r_[pose[:3,3]-c['position'][k],50*rot.as_rotvec(),
                             .1*(b-x[k-1]).ravel()]
            x[k] = least_squares(error,x[k-1].ravel(),method='lm',
                                 max_nfev=40).x.reshape(4,2)
        return x
