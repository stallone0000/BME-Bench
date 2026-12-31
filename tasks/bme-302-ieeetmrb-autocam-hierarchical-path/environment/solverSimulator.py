import numpy as np
from arm import BASE, HOME, PICKUP
from geometry import orient_camera
from costComputation import TrackingCost

class Replay:
    def stepSimulator(self, obs):
        n = len(obs['tool'])
        estimate = np.asarray(TrackingCost().estimate(obs), dtype=float)
        if estimate.shape != (n,6) or not np.isfinite(estimate).all():
            raise ValueError('expected finite N by 6')
        costs = []
        for row in estimate:
            normal = row[3:]
            if abs(np.linalg.norm(normal)-1) > 1e-6 or abs(normal[2]) >= .9999:
                raise ValueError('invalid normal')
            target = np.eye(4)
            target[:3,3], target[:3,1] = row[:3], normal
            desired = orient_camera(target)
            target[:3,0] = desired[:3,0]
            target[:3,2] = np.cross(target[:3,0],normal)
            cost = TrackingCost()
            cost.initializeConditions(HOME, desired, target, np.eye(4), np.zeros(3),
                BASE, PICKUP, distanceReg=25., orientationReg=30.,
                positionReg=15., desiredDistance=.11)
            costs.append(cost)
        return self.solve_joints(costs, obs)

    # Begin editable section
    def solve_joints(self, costs, obs):
        """Return N by 6 absolute joints, in sample order."""
        raise NotImplementedError
