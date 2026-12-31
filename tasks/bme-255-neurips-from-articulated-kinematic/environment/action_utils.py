"""Modified Apache-2.0 action utilities. In-memory SI skeleton adapter,
scalar poses, explicit frame ids and rescaled motion channels."""
from typing import List, Tuple, Optional, Dict
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(0)
_VEL_UV_CLIP, _VEL_Z_CLIP, _ACCEL_CLIP = 400., .2, 4.
BONES = [(0,1), (1,2), (2,3), (2,4)]
BONE_CATEGORIES = {b:i for i,b in enumerate(BONES)}
SEMANTIC_COLORS = {0:(255,0,0), 1:(0,255,0), 2:(0,0,255), 3:(0,0,255)}


def landmarks(q):
    """(...,9) state -> (...,9,3) marker positions in mm."""
    a, l, r = np.moveaxis(q[...,6:], -1, 0)
    p = np.zeros(q.shape + (3,))
    p[...,0,0] = -21*np.cos(a)
    p[...,0,2] = -21*np.sin(a)
    p[...,2,0] = 7
    for i, angle in [(3,l), (4,-r)]:
        p[...,i,0] = 7 + 12*np.cos(angle)
        p[...,i,1] = 12*np.sin(angle)
    p[...,5:,:] = [[1,2.5,0],[1,-2.5,0],[5,0,-2.5],[5,0,2.5]]
    R = Rotation.from_rotvec(q[...,3:6].reshape(-1,3)).as_matrix()
    return p @ R.reshape(q.shape[:-1]+(3,3)).swapaxes(-1,-2) + q[...,None,:3]


def stereo(q, f, baseline):
    xyz = landmarks(q)
    uv = f * xyz[...,:2] / xyz[...,2:] + [320.,240.]
    right = uv.copy()
    right[...,0] -= f * baseline / xyz[...,2]
    return np.stack((uv,right),axis=-3)


def compute_skeleton_3d(instrument, pose_info):
    return dict(enumerate(pose_info.xyz))


def project_3d_to_2d(points, K):
    return ({i: (K[:2] @ p)/p[2] for i,p in points.items()},
            {i:p[2] for i,p in points.items()})


def _compute_keypoint_velocities_and_accels(
    memory_pool: dict,
    instrument,
    sample_frame_indices: List[int],
    focal_length: float,
    image_shape: Tuple[int, int],
) -> Dict[int, Dict[str, Tuple[float, float, float, float]]]:
    """
    Compute per-keypoint image-plane velocities and 3D acceleration magnitudes.

    Uses central finite differences (forward/backward at boundaries).
    PTH frames are assumed at 30 Hz (dt = 1/30 s).

    Returns:
        {frame_idx: {kp_name: (vel_u_norm, vel_v_norm, vel_z_norm, accel_mag_norm)}}
    """
    H, W = image_shape
    cx, cy = W / 2.0, H / 2.0
    fx = fy = float(focal_length)
    dt = 1.0 / 30.0  # PTH annotations at 30 Hz

    def _get_pose_info(fi: int):
        return memory_pool.get(fi)

    # Gather 3D positions for sample frames plus their immediate neighbours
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

        # Project 3D positions to 2D to get (u, v, Z) for velocity projection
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

            vel_u_n  = float(np.clip(vel_u_raw  / _VEL_UV_CLIP, -1.0, 1.0))
            vel_v_n  = float(np.clip(vel_v_raw  / _VEL_UV_CLIP, -1.0, 1.0))
            vel_z_n  = float(np.clip(vel_z_raw  / _VEL_Z_CLIP,  -1.0, 1.0))
            accel_n  = float(np.clip(accel_mag_raw / _ACCEL_CLIP,  0.0, 1.0))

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
    """
    Render semantic, depth, rotation, and velocity/acceleration maps from 2D skeleton keypoints.

    Returns:
        (semantic_map [H,W,3], depth_map [H,W,1], rotation_map [H,W,1],
         vel_u_map [H,W,1], vel_v_map [H,W,1], vel_z_map [H,W,1], accel_mag_map [H,W,1])
    """

    H, W = image_shape
    semantic_map  = np.zeros((H, W, 3), dtype=np.uint8)
    depth_map     = np.zeros((H, W, 1), dtype=np.float32)
    rotation_map  = np.zeros((H, W, 1), dtype=np.float32)
    vel_u_map     = np.zeros((H, W, 1), dtype=np.float32)
    vel_v_map     = np.zeros((H, W, 1), dtype=np.float32)
    vel_z_map     = np.zeros((H, W, 1), dtype=np.float32)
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

        rotation_value = (0., pose_info.alpha, pose_info.theta_l, pose_info.theta_r)[category]
        rotation_map.ravel()[mask_pixels] = rotation_value

        if frame_velocities is not None:
            vu1, vv1, vz1, am1 = frame_velocities.get(start_name, _zero_vel)
            vu2, vv2, vz2, am2 = frame_velocities.get(end_name,   _zero_vel)
            vel_u_map.ravel()[mask_pixels] = (vu1 + vu2) / 2.0
            vel_v_map.ravel()[mask_pixels] = (vv1 + vv2) / 2.0
            vel_z_map.ravel()[mask_pixels] = (vz1 + vz2) / 2.0
            accel_mag_map.ravel()[mask_pixels] = (am1 + am2) / 2.0

    return (semantic_map, depth_map, rotation_map,
            vel_u_map, vel_v_map, vel_z_map, accel_mag_map)


def build_camera_intrinsic(focal_length: float, img_width: int, img_height: int) -> np.ndarray:
    """Build camera intrinsic matrix K."""
    cx = img_width / 2.0
    cy = img_height / 2.0
    K = np.array([
        [focal_length, 0.0, cx],
        [0.0, focal_length, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    return K



def fields(q, f, support=None):
    """Yield frame, semantics and six float planes. Optional fixed raster support."""
    shape = (120,160)
    K = build_camera_intrinsic(f/4,160,120)
    idx = list(range(1,len(q)-1,5))
    xyz = landmarks(q)[:,:5] * .001
    xy = xyz if support is None else landmarks(support)[:,:5] * .001
    pool = {i:SimpleNamespace(xyz=p, alpha=row[6], theta_l=row[7], theta_r=row[8])
            for i,(p,row) in enumerate(zip(xyz,q))}
    vel = _compute_keypoint_velocities_and_accels(pool,None,idx,f/4,shape)
    for i in idx:
        uv,_ = project_3d_to_2d(dict(enumerate(xy[i])), K)
        z = dict(enumerate(xyz[i,:,2]))
        sem,*planes = render_skeleton_maps(uv,z,pool[i],shape,3,vel[i])
        yield i, sem, planes


# === TRACKING EXTENSION ===
def reconstruct(pixels, enc, f, baseline, sigma):
    """Recover a (T,9) float64 state sequence on the optical clock."""
    raise NotImplementedError
