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
        # TODO implement constrained tracking.
        return self.find_path(self.case['start'], self.case['goal'])
