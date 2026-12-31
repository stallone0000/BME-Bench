"""Immutable reference operators and scoring functions for verification.

Independent copy of the supplied action_utils operators above
`# === TRACKING EXTENSION ===` so grading never depends on candidate-editable code.
"""
import hashlib
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(0)

EXPECTED_PREFIX_BYTES = 9339
EXPECTED_PREFIX_SHA256 = "cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739"
MARKER_LINE = b"# === TRACKING EXTENSION ===\n"

_VEL_UV_CLIP, _VEL_Z_CLIP, _ACCEL_CLIP = 400.0, 0.2, 4.0
BONES = [(0, 1), (1, 2), (2, 3), (2, 4)]
BONE_CATEGORIES = {b: i for i, b in enumerate(BONES)}
SEMANTIC_COLORS = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255), 3: (0, 0, 255)}

METRIC_NAMES = ("part", "depth_mm", "joint_rad", "velocity", "acceleration")
POOLED_CEILINGS = np.array([0.0292, 0.1127, 0.00599, 0.00316, 0.001275])
REGIME_CEILINGS = np.array([
    [0.0275, 0.1125, 0.00563, 0.00347, 0.001655],  # Transport
    [0.0268, 0.1057, 0.0056, 0.00288, 0.000995],  # Closure
    [0.0312, 0.1155, 0.00563, 0.00315, 0.00124],  # Queue
    [0.0336, 0.1265, 0.0076, 0.00343, 0.00133],  # Combined
])


def verify_workspace_prefix(path: str = "/workspace/action_utils.py") -> Tuple[bool, str]:
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        return False, f"Cannot read {path}: {exc}"
    if len(raw) < EXPECTED_PREFIX_BYTES:
        return False, f"{path} shorter than immutable prefix ({len(raw)} < {EXPECTED_PREFIX_BYTES})"
    prefix = raw[:EXPECTED_PREFIX_BYTES]
    if not prefix.endswith(MARKER_LINE):
        return False, "Immutable prefix does not end with exact `# === TRACKING EXTENSION ===\\n` marker"
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != EXPECTED_PREFIX_SHA256:
        return False, f"Immutable prefix modified (sha256={digest}, expected={EXPECTED_PREFIX_SHA256})"
    return True, "ok"


def check_physical_bounds(x: np.ndarray, expected_T: int) -> Tuple[bool, str]:
    if not isinstance(x, np.ndarray):
        return False, f"Return type is {type(x).__name__}, expected numpy.ndarray"
    if x.dtype != np.float64:
        return False, f"Return dtype is {x.dtype}, expected float64"
    if x.shape != (expected_T, 9):
        return False, f"Return shape is {x.shape}, expected ({expected_T}, 9)"
    if not np.isfinite(x).all():
        return False, "Non-finite values in returned trajectory"
    if np.any(x[:, 0] < -40.0) or np.any(x[:, 0] > 40.0):
        return False, f"X out of [-40, 40]: [{x[:,0].min():.4f}, {x[:,0].max():.4f}]"
    if np.any(x[:, 1] < -40.0) or np.any(x[:, 1] > 40.0):
        return False, f"Y out of [-40, 40]: [{x[:,1].min():.4f}, {x[:,1].max():.4f}]"
    if np.any(x[:, 2] < 50.0) or np.any(x[:, 2] > 125.0):
        return False, f"Z out of [50, 125]: [{x[:,2].min():.4f}, {x[:,2].max():.4f}]"
    rn = np.linalg.norm(x[:, 3:6], axis=1)
    if np.any(rn > 2.5):
        return False, f"Rotation vector norm > 2.5: max={rn.max():.6f}"
    if np.any(x[:, 6] < -1.2) or np.any(x[:, 6] > 1.2):
        return False, f"Shaft angle a out of [-1.2, 1.2]: [{x[:,6].min():.4f}, {x[:,6].max():.4f}]"
    if np.any(x[:, 7] < 0.0) or np.any(x[:, 7] > 0.8):
        return False, f"Left opening l out of [0, 0.8]: [{x[:,7].min():.4f}, {x[:,7].max():.4f}]"
    if np.any(x[:, 8] < 0.0) or np.any(x[:, 8] > 0.8):
        return False, f"Right opening r out of [0, 0.8]: [{x[:,8].min():.4f}, {x[:,8].max():.4f}]"
    return True, "ok"


def landmarks(q: np.ndarray) -> np.ndarray:
    """(...,9) state -> (...,9,3) marker positions in mm."""
    a, l, r = np.moveaxis(q[..., 6:], -1, 0)
    p = np.zeros(q.shape + (3,))
    p[..., 0, 0] = -21 * np.cos(a)
    p[..., 0, 2] = -21 * np.sin(a)
    p[..., 2, 0] = 7
    for i, angle in [(3, l), (4, -r)]:
        p[..., i, 0] = 7 + 12 * np.cos(angle)
        p[..., i, 1] = 12 * np.sin(angle)
    p[..., 5:, :] = [[1, 2.5, 0], [1, -2.5, 0], [5, 0, -2.5], [5, 0, 2.5]]
    R = Rotation.from_rotvec(q[..., 3:6].reshape(-1, 3)).as_matrix()
    return p @ R.reshape(q.shape[:-1] + (3, 3)).swapaxes(-1, -2) + q[..., None, :3]


def stereo(q: np.ndarray, f: float, baseline: float) -> np.ndarray:
    xyz = landmarks(q)
    uv = f * xyz[..., :2] / xyz[..., 2:] + [320.0, 240.0]
    right = uv.copy()
    right[..., 0] -= f * baseline / xyz[..., 2]
    return np.stack((uv, right), axis=-3)


def compute_skeleton_3d(instrument, pose_info):
    return dict(enumerate(pose_info.xyz))


def project_3d_to_2d(points, K):
    return ({i: (K[:2] @ p) / p[2] for i, p in points.items()},
            {i: p[2] for i, p in points.items()})


def _compute_keypoint_velocities_and_accels(
    memory_pool: dict,
    instrument,
    sample_frame_indices: List[int],
    focal_length: float,
    image_shape: Tuple[int, int],
) -> Dict[int, Dict[str, Tuple[float, float, float, float]]]:
    H, W = image_shape
    cx, cy = W / 2.0, H / 2.0
    fx = fy = float(focal_length)
    dt = 1.0 / 30.0

    def _get_pose_info(fi: int):
        return memory_pool.get(fi)

    needed = set()
    for fi in sample_frame_indices:
        needed.update((fi - 1, fi, fi + 1))

    pos_3d_all: Dict[int, Dict[str, np.ndarray]] = {}
    for fi in needed:
        pose_info = _get_pose_info(fi)
        if pose_info is None:
            continue
        try:
            pts = compute_skeleton_3d(instrument, pose_info)
            valid = {}
            for kp, pt in pts.items():
                arr = np.array(pt, dtype=np.float64)
                if np.isfinite(arr).all():
                    valid[kp] = arr
            if valid:
                pos_3d_all[fi] = valid
        except Exception:
            pass

    result: Dict[int, Dict[str, Tuple[float, float, float, float]]] = {}
    for fi in sample_frame_indices:
        if fi not in pos_3d_all:
            result[fi] = {}
            continue

        kps_t = pos_3d_all[fi]
        vel_3d: Dict[str, np.ndarray] = {}
        accel_3d: Dict[str, np.ndarray] = {}

        for kp, pos_t in kps_t.items():
            has_prev = (fi - 1) in pos_3d_all and kp in pos_3d_all[fi - 1]
            has_next = (fi + 1) in pos_3d_all and kp in pos_3d_all[fi + 1]

            if has_prev and has_next:
                v = (pos_3d_all[fi + 1][kp] - pos_3d_all[fi - 1][kp]) / (2.0 * dt)
                a = (pos_3d_all[fi + 1][kp] - 2.0 * pos_t + pos_3d_all[fi - 1][kp]) / (dt * dt)
            elif has_next:
                v = (pos_3d_all[fi + 1][kp] - pos_t) / dt
                a = np.zeros(3, dtype=np.float64)
            elif has_prev:
                v = (pos_t - pos_3d_all[fi - 1][kp]) / dt
                a = np.zeros(3, dtype=np.float64)
            else:
                v = np.zeros(3, dtype=np.float64)
                a = np.zeros(3, dtype=np.float64)

            vel_3d[kp] = v
            accel_3d[kp] = a

        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        try:
            points_2d_fi, depths_fi = project_3d_to_2d(kps_t, K)
        except Exception:
            result[fi] = {}
            continue

        frame_vels: Dict[str, Tuple[float, float, float, float]] = {}
        for kp, (vX, vY, vZ) in vel_3d.items():
            if kp not in depths_fi or kp not in points_2d_fi:
                continue
            Z = float(depths_fi[kp])
            if abs(Z) < 1e-6:
                continue
            u, v_coord = points_2d_fi[kp]

            vel_u_raw = (fx * vX - (u - cx) * vZ) / Z
            vel_v_raw = (fy * vY - (v_coord - cy) * vZ) / Z
            vel_z_raw = vZ
            accel_mag_raw = float(np.linalg.norm(accel_3d.get(kp, np.zeros(3))))

            vel_u_n = float(np.clip(vel_u_raw / _VEL_UV_CLIP, -1.0, 1.0))
            vel_v_n = float(np.clip(vel_v_raw / _VEL_UV_CLIP, -1.0, 1.0))
            vel_z_n = float(np.clip(vel_z_raw / _VEL_Z_CLIP, -1.0, 1.0))
            accel_n = float(np.clip(accel_mag_raw / _ACCEL_CLIP, 0.0, 1.0))

            frame_vels[kp] = (vel_u_n, vel_v_n, vel_z_n, accel_n)

        result[fi] = frame_vels

    return result


def render_skeleton_maps(
    points_2d: Dict[str, Tuple[float, float]],
    depths: Dict[str, float],
    pose_info,
    image_shape: Tuple[int, int],
    line_width: int = 3,
    frame_velocities: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H, W = image_shape
    semantic_map = np.zeros((H, W, 3), dtype=np.uint8)
    depth_map = np.zeros((H, W, 1), dtype=np.float32)
    rotation_map = np.zeros((H, W, 1), dtype=np.float32)
    vel_u_map = np.zeros((H, W, 1), dtype=np.float32)
    vel_v_map = np.zeros((H, W, 1), dtype=np.float32)
    vel_z_map = np.zeros((H, W, 1), dtype=np.float32)
    accel_mag_map = np.zeros((H, W, 1), dtype=np.float32)

    _zero_vel = (0.0, 0.0, 0.0, 0.0)

    for (start_name, end_name) in BONES:
        if start_name not in points_2d or end_name not in points_2d:
            continue

        u1, v1 = points_2d[start_name]
        u2, v2 = points_2d[end_name]

        if not all(np.isfinite(v) for v in [u1, v1, u2, v2]):
            continue

        category = BONE_CATEGORIES.get((start_name, end_name), 0)
        color = SEMANTIC_COLORS.get(category, (255, 255, 255))

        pt1 = (int(u1), int(v1))
        pt2 = (int(u2), int(v2))
        cv2.line(semantic_map, pt1, pt2, color, thickness=line_width)

        line_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.line(line_mask, pt1, pt2, 255, thickness=line_width)
        mask_pixels = np.flatnonzero(line_mask)

        depth1 = depths.get(start_name, 0.0)
        depth2 = depths.get(end_name, 0.0)
        depth_map.ravel()[mask_pixels] = (depth1 + depth2) / 2.0

        rotation_value = (0.0, pose_info.alpha, pose_info.theta_l, pose_info.theta_r)[category]
        rotation_map.ravel()[mask_pixels] = rotation_value

        if frame_velocities is not None:
            vu1, vv1, vz1, am1 = frame_velocities.get(start_name, _zero_vel)
            vu2, vv2, vz2, am2 = frame_velocities.get(end_name, _zero_vel)
            vel_u_map.ravel()[mask_pixels] = (vu1 + vu2) / 2.0
            vel_v_map.ravel()[mask_pixels] = (vv1 + vv2) / 2.0
            vel_z_map.ravel()[mask_pixels] = (vz1 + vz2) / 2.0
            accel_mag_map.ravel()[mask_pixels] = (am1 + am2) / 2.0

    return (
        semantic_map,
        depth_map,
        rotation_map,
        vel_u_map,
        vel_v_map,
        vel_z_map,
        accel_mag_map,
    )


def build_camera_intrinsic(focal_length: float, img_width: int, img_height: int) -> np.ndarray:
    cx = img_width / 2.0
    cy = img_height / 2.0
    K = np.array(
        [[focal_length, 0.0, cx], [0.0, focal_length, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return K


def fields(q: np.ndarray, f: float, support: Optional[np.ndarray] = None):
    """Yield frame, semantics and six float planes. Optional fixed raster support."""
    shape = (120, 160)
    K = build_camera_intrinsic(f / 4, 160, 120)
    idx = list(range(1, len(q) - 1, 5))
    xyz = landmarks(q)[:, :5] * 0.001
    xy = xyz if support is None else landmarks(support)[:, :5] * 0.001
    pool = {
        i: SimpleNamespace(xyz=p, alpha=row[6], theta_l=row[7], theta_r=row[8])
        for i, (p, row) in enumerate(zip(xyz, q))
    }
    vel = _compute_keypoint_velocities_and_accels(pool, None, idx, f / 4, shape)
    for i in idx:
        uv, _ = project_3d_to_2d(dict(enumerate(xy[i])), K)
        z = dict(enumerate(xyz[i, :, 2]))
        sem, *planes = render_skeleton_maps(uv, z, pool[i], shape, 3, vel[i])
        yield i, sem, planes


def score_clip(Q: np.ndarray, X: np.ndarray, f: float) -> np.ndarray:
    """Compute clip-averaged [part, depth_mm, joint_rad, velocity, acceleration]."""
    part_sum = 0.0
    depth_sum = 0.0
    joint_sum = 0.0
    vel_sum = 0.0
    acc_sum = 0.0
    n_frames = 0

    for (fi_q, sem_q, pl_q), (fi_xs, sem_x, _), (fi_xp, _, pl_x) in zip(
        fields(Q, f), fields(X, f), fields(X, f, Q)
    ):
        assert fi_q == fi_xs == fi_xp
        sq = sem_q > 0
        sx = sem_x > 0
        card_s = int(np.count_nonzero(sq))
        card_a = int(np.count_nonzero(sx))
        card_inter = int(np.count_nonzero(sq & sx))
        denom = card_s + card_a
        part_err = 1.0 - (2.0 * card_inter / denom) if denom > 0 else 0.0

        F = sq.any(axis=-1)
        J = sq[..., 1] | sq[..., 2]

        dq = pl_q[0][..., 0].astype(np.float64)
        dx = pl_x[0][..., 0].astype(np.float64)
        depth_err = 1000.0 * float(np.mean(np.abs(dq[F] - dx[F]))) if np.any(F) else 0.0

        rq = pl_q[1][..., 0].astype(np.float64)
        rx = pl_x[1][..., 0].astype(np.float64)
        joint_err = float(np.mean(np.abs(rq[J] - rx[J]))) if np.any(J) else 0.0

        if np.any(F):
            dv0 = pl_q[2][..., 0].astype(np.float64)[F] - pl_x[2][..., 0].astype(np.float64)[F]
            dv1 = pl_q[3][..., 0].astype(np.float64)[F] - pl_x[3][..., 0].astype(np.float64)[F]
            dv2 = pl_q[4][..., 0].astype(np.float64)[F] - pl_x[4][..., 0].astype(np.float64)[F]
            vel_err = float(np.mean(np.sqrt(dv0 * dv0 + dv1 * dv1 + dv2 * dv2)))

            aq = pl_q[5][..., 0].astype(np.float64)[F]
            ax = pl_x[5][..., 0].astype(np.float64)[F]
            acc_err = float(np.mean(np.abs(aq - ax)))
        else:
            vel_err = 0.0
            acc_err = 0.0

        part_sum += part_err
        depth_sum += depth_err
        joint_sum += joint_err
        vel_sum += vel_err
        acc_sum += acc_err
        n_frames += 1

    if n_frames == 0:
        raise RuntimeError("No scored frames produced by fields()")
    return np.array(
        [
            part_sum / n_frames,
            depth_sum / n_frames,
            joint_sum / n_frames,
            vel_sum / n_frames,
            acc_sum / n_frames,
        ],
        dtype=np.float64,
    )
