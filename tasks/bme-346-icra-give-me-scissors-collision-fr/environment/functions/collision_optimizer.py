import numpy as np

class BoundsCalculator:
    def __init__(self, cycletime):
        """
        Initialize BoundsCalculator class.

        :param cycletime: cycle time
        """
        self.joint_max_position = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
        self.joint_min_position = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
        self.jerk_limit = np.array([7500, 3750, 5000, 6250, 7500, 10000, 10000], dtype=np.float64)
        self.acc_limit = np.array([15, 7.5, 10, 12.5, 15, 20, 20], dtype=np.float64)
        self.vel_limit = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100], dtype=np.float64)
        self.cycletime = cycletime

        # Adjust limits based on cycle time
        self.vel_limit *= cycletime * 0.001  # rad/tick
        self.acc_limit *= cycletime * cycletime * 0.001 * 0.001  # rad/tick^2
        self.jerk_limit *= cycletime * cycletime * cycletime * 0.001 * 0.001 * 0.001  # rad/tick^3

class CollisionOptimizeSolver(object):

    def objective_function(self, x):
        delta_joint_robot1 = x[:7]
        delta_joint_robot2 = x[7:]
        delta_joint_item = np.dot(x.T, x)

        reference_joint_error = self.Current_state + x - self.reference_joint
        reference_joint_item = np.dot(reference_joint_error.T, reference_joint_error)

        joint_error_robot1 = self.desired_joint_velocity_robot1 - delta_joint_robot1
        joint_error_robot2 = self.desired_joint_velocity_robot2 - delta_joint_robot2
        joint_error_robot1 = np.dot(joint_error_robot1.T, joint_error_robot1)
        joint_error_robot2 = np.dot(joint_error_robot2.T, joint_error_robot2)

        return joint_error_robot1 + joint_error_robot2 + delta_joint_item + reference_joint_item * 5

    def solve(self, reference, centres):
        """Return the executable two-arm path."""
        raise NotImplementedError
 
    def set_target(self, jacobians, errors):
        self.Jacobian_robot1, self.Jacobian_robot2 = jacobians
        pose_error_robot1, pose_error_robot2 = errors
        self.Jacobian_robot1_pinv = np.linalg.pinv(self.Jacobian_robot1)
        self.Jacobian_robot2_pinv = np.linalg.pinv(self.Jacobian_robot2)
        self.desired_joint_velocity_robot1 = self.Jacobian_robot1_pinv.dot(pose_error_robot1)
        self.desired_joint_velocity_robot2 = self.Jacobian_robot2_pinv.dot(pose_error_robot2)
        norm_robot1 = np.linalg.norm(self.desired_joint_velocity_robot1)
        norm_robot2 = np.linalg.norm(self.desired_joint_velocity_robot2)
        if norm_robot1 > 0.01:
            self.desired_joint_velocity_robot1 = (self.desired_joint_velocity_robot1 / norm_robot1) * 0.01
        if norm_robot2 > 0.01:
            self.desired_joint_velocity_robot2 = (self.desired_joint_velocity_robot2 / norm_robot2) * 0.01
