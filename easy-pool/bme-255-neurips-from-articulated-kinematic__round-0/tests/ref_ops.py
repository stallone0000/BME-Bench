"""Immutable reference operators and exact CONTRACT.md scoring functions."""
import hashlib
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(0)

PREFIX_MARKER = b"# === TRACKING EXTENSION ==="
PREFIX_LEN = 9338
PREFIX_SHA256 = "46ff8d536948f7322373d5ba9e3c62fbda6c326e05d5daba87620dc161909f3e"

_VEL_UV_CLIP, _VEL_Z_CLIP, _ACCEL_CLIP = 400.0, 0.2, 4.0
BONES = [(0, 1), (1, 2), (2, 3), (2, 4)]
BONE_CATEGORIES = {b: i for i, b in enumerate(BONES)}
SEMANTIC_COLORS = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255), 3: (0, 0, 255)}

POOLED_CEIL = {
    "part": 0.0143,
    "depth": 0.108,
    "joint": 0.00426,
    "velocity": 0.00449,
    "acceleration": 0.00261,
}
REGIME_CEIL = {
    "part": 0.01785,
    "depth": 0.133,
    "joint": 0.00537,
    "velocity": 0.00595,
    "acceleration": 0.00328,
}
METRIC_KEYS = ("part", "depth", "joint", "velocity", "acceleration")


def verify_action_utils_prefix(path: str = "/workspace/action_utils.py") -> Tuple[bool, str]:
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return False, f"Cannot read {path}: {exc}"
    if len(raw) < PREFIX_LEN + 1:
        return False, f"File shorter than immutable prefix ({len(raw)} < {PREFIX_LEN + 1})"
    prefix = raw[:PREFIX_LEN]
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != PREFIX_SHA256:
        return False, f"Immutable prefix modified (sha256={digest}, expected={PREFIX_SHA256})"
    if raw[PREFIX_LEN : PREFIX_LEN + 1] not in (b"\n", b"\r"):
        return False, "Missing newline immediately after # === TRACKING EXTENSION ==="
    return True, "ok"


def landmarks(q: np.ndarray) -> np.ndarray:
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
    return ({i: (K[:2] @ p) / p[2] for i, p in points.items()}, {i: p[2] for i, p in points.items()})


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

    needed = set()
    for fi in sample_frame_indices:
        needed.update((fi - 1, fi, fi + 1))

    pos_3d_all = {}
    for fi in needed:
        pose_info = memory_pool.get(fi)
        if pose_info is None:
            continue
        pts = compute_skeleton_3d(instrument, pose_info)
        valid = {}
        for kp, pt in pts.items():
            arr = np.array(pt, dtype=np.float64)
            if np.isfinite(arr).all():
                valid[kp] = arr
        if valid:
            pos_3d_all[fi] = valid

    result = {}
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    for fi in sample_frame_indices:
        if fi not in pos_3d_all:
            result[fi] = {}
            continue
        kps_t = pos_3d_all[fi]
        vel_3d = {}
        accel_3d = {}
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

        points_2d_fi, depths_fi = project_3d_to_2d(kps_t, K)
        frame_vels = {}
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
    points_2d,
    depths,
    pose_info,
    image_shape: Tuple[int, int],
    line_width: int = 3,
    frame_velocities=None,
):
    H, W = image_shape
    semantic_map = np.zeros((H, W, 3), dtype=np.uint8)
    depth_map = np.zeros((H, W, 1), dtype=np.float32)
    rotation_map = np.zeros((H, W, 1), dtype=np.float32)
    vel_u_map = np.zeros((H, W, 1), dtype=np.float32)
    vel_v_map = np.zeros((H, W, 1), dtype=np.float32)
    vel_z_map = np.zeros((H, W, 1), dtype=np.float32)
    accel_mag_map = np.zeros((H, W, 1), dtype=np.float32)
    _zero_vel = (0.0, 0.0, 0.0, 0.0)

    for start_name, end_name in BONES:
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

    return (semantic_map, depth_map, rotation_map, vel_u_map, vel_v_map, vel_z_map, accel_mag_map)


def build_camera_intrinsic(focal_length: float, img_width: int, img_height: int) -> np.ndarray:
    cx = img_width / 2.0
    cy = img_height / 2.0
    return np.array(
        [[focal_length, 0.0, cx], [0.0, focal_length, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def fields(q: np.ndarray, f: float, support: Optional[np.ndarray] = None):
    shape = (120, 160)
    K = build_camera_intrinsic(f / 4.0, 160, 120)
    idx = list(range(1, len(q) - 1, 5))
    xyz = landmarks(q)[:, :5] * 0.001
    xy = xyz if support is None else landmarks(support)[:, :5] * 0.001
    pool = {
        i: SimpleNamespace(xyz=p, alpha=row[6], theta_l=row[7], theta_r=row[8])
        for i, (p, row) in enumerate(zip(xyz, q))
    }
    vel = _compute_keypoint_velocities_and_accels(pool, None, idx, f / 4.0, shape)
    for i in idx:
        uv, _ = project_3d_to_2d(dict(enumerate(xy[i])), K)
        z = dict(enumerate(xyz[i, :, 2]))
        sem, *planes = render_skeleton_maps(uv, z, pool[i], shape, 3, vel[i])
        yield i, sem, planes


def check_state_array(x: np.ndarray, expected_T: int) -> Tuple[bool, str]:
    if not isinstance(x, np.ndarray):
        return False, f"Return type is {type(x).__name__}, expected numpy.ndarray"
    if x.dtype != np.float64:
        return False, f"dtype is {x.dtype}, expected float64"
    if x.shape != (expected_T, 9):
        return False, f"shape is {x.shape}, expected ({expected_T}, 9)"
    if not np.isfinite(x).all():
        return False, "Non-finite value (NaN or Inf) in output"
    if np.any(x[:, 0] < -40.0) or np.any(x[:, 0] > 40.0):
        return False, f"X out of [-40, 40]: [{x[:,0].min():.4f}, {x[:,0].max():.4f}]"
    if np.any(x[:, 1] < -40.0) or np.any(x[:, 1] > 40.0):
        return False, f"Y out of [-40, 40]: [{x[:,1].min():.4f}, {x[:,1].max():.4f}]"
    if np.any(x[:, 2] < 50.0) or np.any(x[:, 2] > 125.0):
        return False, f"Z out of [50, 125]: [{x[:,2].min():.4f}, {x[:,2].max():.4f}]"
    rnorm = np.linalg.norm(x[:, 3:6], axis=1)
    if np.any(rnorm > 2.5):
        return False, f"rotvec norm out of [0, 2.5]: max={rnorm.max():.6f}"
    if np.any(x[:, 6] < -1.2) or np.any(x[:, 6] > 1.2):
        return False, f"shaft angle a out of [-1.2, 1.2]: [{x[:,6].min():.4f}, {x[:,6].max():.4f}]"
    if np.any(x[:, 7] < 0.0) or np.any(x[:, 7] > 0.8):
        return False, f"left jaw l out of [0, 0.8]: [{x[:,7].min():.4f}, {x[:,7].max():.4f}]"
    if np.any(x[:, 8] < 0.0) or np.any(x[:, 8] > 0.8):
        return False, f"right jaw r out of [0, 0.8]: [{x[:,8].min():.4f}, {x[:,8].max():.4f}]"
    return True, "ok"


def score_clip(Q: np.ndarray, X: np.ndarray, f: float) -> Dict[str, float]:
    part_list, depth_list, joint_list, vel_list, acc_list = [], [], [], [], []
    true_gen = fields(Q, f)
    est_sem_gen = fields(X, f)
    est_sup_gen = fields(X, f, Q)

    for (fi_t, sem_t, planes_t), (fi_s, sem_e, _), (fi_p, _, planes_e) in zip(
        true_gen, est_sem_gen, est_sup_gen
    ):
        assert fi_t == fi_s == fi_p
        S = sem_t > 0
        A = sem_e > 0
        s_cnt = int(S.sum())
        a_cnt = int(A.sum())
        inter = int((S & A).sum())
        part = 1.0 - (2.0 * inter) / (s_cnt + a_cnt) if (s_cnt + a_cnt) > 0 else 0.0

        F = np.any(S, axis=-1)
        J = S[..., 1] | S[..., 2]

        dt = planes_t[0][..., 0].astype(np.float64)
        de = planes_e[0][..., 0].astype(np.float64)
        depth = 1000.0 * float(np.mean(np.abs(dt[F] - de[F]))) if np.any(F) else 0.0

        rt = planes_t[1][..., 0].astype(np.float64)
        re = planes_e[1][..., 0].astype(np.float64)
        joint = float(np.mean(np.abs(rt[J] - re[J]))) if np.any(J) else 0.0

        v_sq = np.zeros((120, 160), dtype=np.float64)
        for k in (2, 3, 4):
            diff = planes_t[k][..., 0].astype(np.float64) - planes_e[k][..., 0].astype(np.float64)
            v_sq += diff * diff
        vel = float(np.mean(np.sqrt(v_sq[F]))) if np.any(F) else 0.0

        at = planes_t[5][..., 0].astype(np.float64)
        ae = planes_e[5][..., 0].astype(np.float64)
        acc = float(np.mean(np.abs(at[F] - ae[F]))) if np.any(F) else 0.0

        part_list.append(part)
        depth_list.append(depth)
        joint_list.append(joint)
        vel_list.append(vel)
        acc_list.append(acc)

    return {
        "part": float(np.mean(part_list)),
        "depth": float(np.mean(depth_list)),
        "joint": float(np.mean(joint_list)),
        "velocity": float(np.mean(vel_list)),
        "acceleration": float(np.mean(acc_list)),
    }
