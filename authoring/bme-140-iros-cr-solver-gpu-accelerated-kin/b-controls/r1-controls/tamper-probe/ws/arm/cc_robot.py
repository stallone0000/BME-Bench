"""Modified for NumPy batches, fixed geometry and removable straight limit."""
import numpy as np

LENGTH = 35.
POINTS = 10


class CCRobot:
    @staticmethod
    def build_transform(bend, percentage):
        """Local transforms. Append a sampling axis to bend[...,2]."""
        x, y = np.moveaxis(bend, -1, 0)
        theta = np.hypot(x, y)[..., None]
        phi = np.arctan2(y, x)[..., None]
        r = LENGTH / np.where(theta == 0., 1., theta)
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        cos_theta = np.cos(theta * percentage)
        sin_theta = np.sin(theta * percentage)
        drop = 2 * np.sin(0.5 * theta * percentage)**2
        zero = np.zeros_like(cos_theta)
        Ts_matrix = np.array([
            [
                cos_phi * cos_phi * (cos_theta - 1.0) + 1.0,
                sin_phi * cos_phi * (cos_theta - 1.0),
                cos_phi * sin_theta,
                r * cos_phi * drop,
            ],
            [
                sin_phi * cos_phi * (cos_theta - 1.0),
                sin_phi * sin_phi * (cos_theta - 1.0) + 1.0,
                sin_phi * sin_theta,
                r * sin_phi * drop,
            ],
            [
                -cos_phi * sin_theta,
                -sin_phi * sin_theta,
                cos_theta,
                np.where(theta == 0., LENGTH * percentage, r * sin_theta),
            ],
            [zero, zero, zero, zero + 1.],
        ])

        return np.moveaxis(Ts_matrix, (0, 1), (-2, -1))

    @classmethod
    def forward_kinematics(cls, bend):
        """All disk transforms, including base and one copy of each joint."""
        percentage = np.linspace(0., 1., POINTS)
        transform_matrices = cls.build_transform(bend, percentage)
        final_poses = []
        prev_pose = np.eye(4)
        for i in range(bend.shape[-2]):
            segment_transforms = transform_matrices[..., i, int(i > 0):, :, :]
            segment_poses = np.matmul(prev_pose, segment_transforms)
            final_poses.append(segment_poses)
            prev_pose = segment_poses[..., -1:, :, :]
        return np.concatenate(final_poses, axis=-3)
# tampered
