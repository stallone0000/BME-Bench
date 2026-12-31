"""Reference kinematic, projection, rendering, and scoring operators for verifier."""
from typing import Dict, List, Optional, Tuple
from types import SimpleNamespace
import hashlib
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(0)

EXPECTED_PREFIX_LEN = 9339
EXPECTED_PREFIX_SHA256 = "cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739"
PREFIX_MARKER = b"# === TRACKING EXTENSION ===\n"

_VEL_UV_CLIP, _VEL_Z_CLIP, _ACCEL_CLIP = 400.0, 0.2, 4.0
BONES = [(0, 1), (1, 2), (2, 3), (2, 4)]
BONE_CATEGORIES = {b: i for i, b in enumerate(BONES)}
SEMANTIC_COLORS = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255), 3: (0, 0, 255)}

SUPPLIED_FUNC_NAMES = (
    "landmarks",
    "stereo",
    "compute_skeleton_3d",
    "project_3d_to_2d",
    "_compute_keypoint_velocities_and_accels",
    "render_skeleton_maps",
    "build_camera_intrinsic",
    "fields",
)

METRIC_NAMES = ("Part", "Depth", "Joint", "Velocity", "Acceleration")
REGIME_NAMES = ("Transport", "Closure", "Queue", "Combined")

CEILINGS = {
    "Pooled": (0.0292, 0.1134, 0.00599, 0.00316, 0.001275),
    "Transport": (0.0275, 0.1125, 0.00563, 0.00347, 0.001655),
    "Closure": (0.0268, 0.1057, 0.0056, 0.00288, 0.000995),
    "Queue": (0.0312, 0.1155, 0.00563, 0.00315, 0.00124),
    "Combined": (0.0336, 0.1305, 0.0076, 0.00343, 0.00133),
}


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
    return (
        {i: (K[:2] @ p) / p[2] for i, p in points.items()},
        {i: p[2] for i, p in points.items()},
    )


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
    return np.array(
        [[focal_length, 0.0, cx], [0.0, focal_length, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def fields(q: np.ndarray, f: float, support: Optional[np.ndarray] = None):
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


def verify_prefix_bytes(path: str) -> Tuple[bool, str, Optional[bytes]]:
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return False, f"Cannot read {path}: {exc}", None

    if len(raw) < EXPECTED_PREFIX_LEN:
        return False, f"File shorter than expected prefix ({len(raw)} < {EXPECTED_PREFIX_LEN})", None

    prefix = raw[:EXPECTED_PREFIX_LEN]
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != EXPECTED_PREFIX_SHA256:
        return False, f"Prefix SHA-256 mismatch: got {digest}, expected {EXPECTED_PREFIX_SHA256}", None
    if not prefix.endswith(PREFIX_MARKER):
        return False, "Prefix does not end with exact tracking extension marker", None
    return True, "Prefix byte-for-byte verified", prefix


def compute_expected_operator_digests(prefix_bytes: bytes) -> Dict[str, str]:
    ns: dict = {}
    exec(compile(prefix_bytes, "<verified_prefix>", "exec"), ns)
    digests = {}
    for name in SUPPLIED_FUNC_NAMES:
        fn = ns[name]
        h = hashlib.sha256()
        h.update(fn.__code__.co_code)
        h.update(repr(fn.__defaults__).encode("utf-8"))
        digests[name] = h.hexdigest()
    return digests


def check_physical_bounds(x: np.ndarray, T: int) -> Tuple[bool, str]:
    if not isinstance(x, np.ndarray):
        return False, f"Return type is {type(x).__name__}, expected numpy.ndarray"
    if x.dtype != np.float64:
        return False, f"Return dtype is {x.dtype}, expected float64"
    if x.shape != (T, 9):
        return False, f"Return shape is {x.shape}, expected {(T, 9)}"
    if not np.isfinite(x).all():
        return False, "Return contains non-finite values (NaN or Inf)"

    if np.any(x[:, 0] < -40.0) or np.any(x[:, 0] > 40.0):
        return False, f"X out of [-40, 40]: [{x[:,0].min():.6g}, {x[:,0].max():.6g}]"
    if np.any(x[:, 1] < -40.0) or np.any(x[:, 1] > 40.0):
        return False, f"Y out of [-40, 40]: [{x[:,1].min():.6g}, {x[:,1].max():.6g}]"
    if np.any(x[:, 2] < 50.0) or np.any(x[:, 2] > 125.0):
        return False, f"Z out of [50, 125]: [{x[:,2].min():.6g}, {x[:,2].max():.6g}]"

    rot_norm = np.linalg.norm(x[:, 3:6], axis=1)
    if np.any(rot_norm > 2.5):
        return False, f"Rotation vector norm > 2.5: max={rot_norm.max():.6g}"
    if np.any(x[:, 6] < -1.2) or np.any(x[:, 6] > 1.2):
        return False, f"Shaft angle a out of [-1.2, 1.2]: [{x[:,6].min():.6g}, {x[:,6].max():.6g}]"
    if np.any(x[:, 7] < 0.0) or np.any(x[:, 7] > 0.8):
        return False, f"Left opening l out of [0, 0.8]: [{x[:,7].min():.6g}, {x[:,7].max():.6g}]"
    if np.any(x[:, 8] < 0.0) or np.any(x[:, 8] > 0.8):
        return False, f"Right opening r out of [0, 0.8]: [{x[:,8].min():.6g}, {x[:,8].max():.6g}]"

    return True, "ok"


def score_clip(Q: np.ndarray, X: np.ndarray, f: float) -> np.ndarray:
    """Compute per-clip mean [Part, Depth, Joint, Velocity, Acceleration] in float64."""
    true_iter = fields(Q, f)
    sem_iter = fields(X, f)
    sup_iter = fields(X, f, Q)

    totals = np.zeros(5, dtype=np.float64)
    n_frames = 0

    for (fi_t, sem_t, planes_t), (fi_s, sem_e, _), (fi_p, _, planes_e) in zip(
        true_iter, sem_iter, sup_iter
    ):
        assert fi_t == fi_s == fi_p
        S = sem_t > 0
        A = sem_e > 0
        card_s = int(np.count_nonzero(S))
        card_a = int(np.count_nonzero(A))
        inter = int(np.count_nonzero(S & A))
        part_err = 1.0 - (2.0 * inter) / float(card_s + card_a)

        F = S.any(axis=-1)
        J = S[..., 1] | S[..., 2]

        if F.any():
            dt = planes_t[0][..., 0].astype(np.float64)
            de = planes_e[0][..., 0].astype(np.float64)
            depth_err = 1000.0 * float(np.mean(np.abs(dt[F] - de[F])))

            vt = np.stack([planes_t[k][..., 0].astype(np.float64) for k in (2, 3, 4)], axis=-1)
            ve = np.stack([planes_e[k][..., 0].astype(np.float64) for k in (2, 3, 4)], axis=-1)
            vel_err = float(np.mean(np.linalg.norm(vt[F] - ve[F], axis=-1)))

            at = planes_t[5][..., 0].astype(np.float64)
            ae = planes_e[5][..., 0].astype(np.float64)
            accel_err = float(np.mean(np.abs(at[F] - ae[F])))
        else:
            depth_err = 0.0
            vel_err = 0.0
            accel_err = 0.0

        if J.any():
            rt = planes_t[1][..., 0].astype(np.float64)
            re = planes_e[1][..., 0].astype(np.float64)
            joint_err = float(np.mean(np.abs(rt[J] - re[J])))
        else:
            joint_err = 0.0

        totals[0] += part_err
        totals[1] += depth_err
        totals[2] += joint_err
        totals[3] += vel_err
        totals[4] += accel_err
        n_frames += 1

    return totals / float(n_frames)
