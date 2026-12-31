import numpy as np
from scipy.spatial.transform import Rotation as R


class RobotController:
    def __init__(self):
        self.orientation = R.from_euler("y", -135, degrees=True).as_quat()
        self.pub_tip_vel = self

    def publish(self, vx, vy, vz):
        self.velocity = np.array([vx, vy, vz])

    def move_along_needle_axis(self, linear_vel=0.1):
        current_quat = self.orientation
        r_current = R.from_quat(current_quat)
        rotation_matrix_current = r_current.as_matrix()
        moving_direction = np.matmul(rotation_matrix_current, np.array((0, 0, -1)))
        send_linear_velocity = moving_direction * linear_vel
        self.pub_tip_vel.publish(
            send_linear_velocity[0],
            send_linear_velocity[1],
            send_linear_velocity[2],
        )

