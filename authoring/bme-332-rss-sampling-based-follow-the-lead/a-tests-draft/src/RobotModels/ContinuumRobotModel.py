import numpy as np


def seg_clark_to_task(length, offset, cx, cy):
    """
    Compute transformation matrix for a constant curvature segment using Clark coordinates.

    Args:
        length: Length of the segment
        offset: Tendon offset from center axis
        cx, cy: Clark coordinates (tendon pulls)

    Returns:
        4x4 transformation matrix from segment base to segment tip
    """
    theta = np.sqrt(cx**2 + cy**2) / offset
    if np.isclose(theta, 0.0):
        # Straight segment
        fk_mat = np.eye(4)
        fk_mat[2, 3] = length
    else:
        # Curved segment
        phi = np.arctan2(cy, cx)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)

        # Rotation matrix components
        r11 = cos_phi * cos_phi * (cos_theta - 1) + 1
        r12 = sin_phi * cos_phi * (cos_theta - 1)
        r13 = cos_phi * sin_theta
        r21 = sin_phi * cos_phi * (cos_theta - 1)
        r22 = cos_phi * cos_phi * (1 - cos_theta) + cos_theta
        r23 = sin_phi * sin_theta
        r31 = -cos_phi * sin_theta
        r32 = -sin_phi * sin_theta
        r33 = cos_theta

        # Translation components
        tx = cos_phi * (1 - cos_theta) * length / theta
        ty = sin_phi * (1 - cos_theta) * length / theta
        tz = length * sin_theta / theta

        fk_mat = np.array([
            [r11, r12, r13, tx],
            [r21, r22, r23, ty],
            [r31, r32, r33, tz],
            [0, 0, 0, 1]
        ])

    return np.nan_to_num(fk_mat)

class ContinuumRobotModel:

    def __init__(
        self,
        num_segments: int = 3,
        segment_lengths: list[float] = [1.0, 1.0, 1.0],
        tendon_offset: list[float] = [0.1, 0.1, 0.1],
        points_resolution: float = 0.1
    ):
        """Constructor for continuum robot model class. This class contains the basic methods required
        to use a continuum robot such as forward kinematics.

        Args:
            num_segments (int, optional): How many segments compose your robot. Defaults to 3.
            segment_length (list[float], optional): Length of each segment. Defaults to [1.0, 1.0, 1.0].
            tendon_offset (list[float], optional): How far from center line each tendon is. Defaults to [0.1, 0.1, 0.1].
            points_resolution (float, optional): Resolution to describe the shape of the robot with discrete points.
                In the forward kinematics function, if the resolution is 0.1 then the robot shape will be returned as a discretized line with each point being
                0.1 distance from eachother. Defaults to 0.1.
        """
        self.num_segments = num_segments
        self.segment_lengths = segment_lengths
        self.tendon_offset = tendon_offset
        self.points_resolution = points_resolution

        self.num_discretized_points = round(sum(self.segment_lengths) / self.points_resolution)


        self.robot_length = sum(self.segment_lengths)

    def forward_kinematics(self, clarke_coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Performs forward kinematics of a continuum robot.

        Args:
            clarke_coordinates (np.ndarray): Desired configuration to perform FK on.
                Example, [0, 0, -0.2, 0.2, 0, 0.5]

        Returns:
            tuple[np.ndarray, np.ndarray]: Endpoints and shape points of robot.
                Endpoints contain the center of the last link for each segment. It is self.num_seg
        """

        raise NotImplementedError("Forward Kinematics - not implemented. Implement in child class")

    def forward_kinematics_from_base(self, clarke_coords: np.ndarray,
                                     base_position: np.ndarray,
                                     base_orientation: np.ndarray,
                                     ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute forward kinematics from an arbitrary base pose.

        Args:
            clarke_coords: Array of shape (num_segments * 2) with Clark coordinates
            base_position: Base position [x, y, z]
            base_orientation: Base orientation as 3x3 rotation matrix
        Returns:
            endpoints: Array of shape (num_segments, 3) with endpoints of each segment
            shape_points: Array of shape (sum of lengths/resolution, 3) with points along the shape
        """
        endpoints, shapepoints, tip_SE3 = self.forward_kinematics(clarke_coords, tip_at_origin=False)

        current_transform = np.eye(4)
        current_transform[:3, :3] = base_orientation
        current_transform[:3, 3] = base_position


        homogeneous_endpoints = np.hstack((endpoints, np.ones((self.num_segments, 1)))).T
        homogeneous_shapepoints = np.hstack((shapepoints, np.ones((len(shapepoints), 1)))).T

        transformed_endpoints = (current_transform @ homogeneous_endpoints)[:3].T
        transformed_shapepoints = (current_transform @ homogeneous_shapepoints)[:3].T
        transformed_tip = current_transform @ tip_SE3

        return transformed_endpoints, transformed_shapepoints, transformed_tip

