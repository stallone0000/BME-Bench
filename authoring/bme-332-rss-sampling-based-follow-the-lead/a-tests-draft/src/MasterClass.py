import numpy as np
from scipy.spatial.transform import Rotation


class Controller:
    def interpolate_se3_decoupled(self, T1, T2, n):
        """
        SLERP for rotation, linear for translation.
        Interpolate n poses between two SE(3) transformations.

        T1, T2: 4x4 transformation matrices
        n: number of intermediate poses
        """
        from scipy.spatial.transform import Slerp

        # Extract rotations and translations
        R1 = Rotation.from_matrix(T1[:3, :3])
        R2 = Rotation.from_matrix(T2[:3, :3])
        t1 = T1[:3, 3]
        t2 = T2[:3, 3]

        # Generate interpolation parameters (exclude endpoints)
        alphas = np.linspace(0, 1, n + 2)[1:-1]

        # Use scipy's Slerp for proper spherical linear interpolation
        # This handles quaternion sign ambiguity correctly (takes shortest path)
        key_rots = Rotation.concatenate([R1, R2])
        slerp = Slerp([0, 1], key_rots)

        poses = []
        for alpha in alphas:
            # SLERP for rotation (proper shortest-path interpolation)
            R_interp = slerp(alpha)

            # Linear interpolation for translation
            t_interp = (1 - alpha) * t1 + alpha * t2

            # Construct SE(3) matrix
            T_interp = np.eye(4)
            T_interp[:3, :3] = R_interp.as_matrix()
            T_interp[:3, 3] = t_interp
            poses.append(T_interp)

        return poses

    def expand(self, path, bends, rotations):
        """Issue base poses and nominal bends at the motor clock."""
        knots = np.tile(np.eye(4), (len(path), 1, 1))
        knots[:, :3, :3] = rotations
        knots[:, :3, 3] = path
        poses = []
        for left, right in zip(knots, knots[1:]):
            poses.append(left)
            poses.extend(self.interpolate_se3_decoupled(left, right, 3))
        poses.append(knots[-1])
        sparse = np.arange(len(path))*4
        q = np.stack([np.interp(np.arange(len(poses)), sparse, c)
                      for c in bends.T], axis=1)
        robot = instrument()
        bases = np.tile(np.eye(4), (len(poses), 1, 1))
        for k, tip in enumerate(poses):
            bases[k, :3, 3], bases[k, :3, :3] = robot.compute_base_pose_for_tip_pose(
                q[k]*3., tip[:3, 3], tip[:3, :3])
        return q, np.array(poses), bases


def instrument():
    from src.RobotModels.ConstantCurvatureModel import ConstantCurvature
    return ConstantCurvature(segment_lengths=[62.5]*3, tendon_offset=[3.]*3,
                             points_resolution=62.5/17)
