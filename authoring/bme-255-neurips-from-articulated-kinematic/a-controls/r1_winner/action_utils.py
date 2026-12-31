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
from math import comb

from scipy import ndimage, sparse
from scipy.signal import savgol_filter
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits


_FIXED = np.array([1, 2, 5, 6, 7, 8])
_LOWER = np.array([-40., -40., 50., -2.5, -2.5, -2.5, -1.2, 0., 0.])
_UPPER = np.array([40., 40., 125., 2.5, 2.5, 2.5, 1.2, .8, .8])
_DRIFT = np.array([.020] * 3 + [.0010] * 6)


def _physical(q):
    q = np.clip(q, _LOWER, _UPPER)
    radius = np.linalg.norm(q[:, 3:6], axis=1)
    q[:, 3:6] *= np.minimum(1., (2.5 - 1e-14) / np.maximum(radius, 1e-14))[:, None]
    return q


def _skew(v):
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def _optical(q, f, baseline):
    """Project all markers and differentiate with respect to the nine coordinates."""
    n = len(q)
    a, l, r = q[:, 6:].T
    angles = np.stack((a, l, -r), axis=1)
    c, s = np.cos(angles), np.sin(angles)
    p = np.zeros((n, 9, 3))
    p[:, 0, 0], p[:, 0, 2] = -21 * c[:, 0], -21 * s[:, 0]
    p[:, 2, 0] = 7
    p[:, 3:5, 0], p[:, 3:5, 1] = 7 + 12 * c[:, 1:], 12 * s[:, 1:]
    p[:, 5:] = [[1, 2.5, 0], [1, -2.5, 0], [5, 0, -2.5], [5, 0, 2.5]]
    dp = np.zeros((n, 3, 3))
    dp[:, 0, 0], dp[:, 0, 2] = 21 * s[:, 0], -21 * c[:, 0]
    dp[:, 1:, 0], dp[:, 1:, 1] = -12 * s[:, 1:], 12 * c[:, 1:]
    dp[:, 2] *= -1

    rot = q[:, 3:6]
    rotation = Rotation.from_rotvec(rot).as_matrix()
    cross = _skew(rot)
    theta = np.linalg.norm(rot, axis=1)
    safe = np.maximum(theta, 1e-4)
    b = np.where(theta < 1e-4, 1 / 6 - theta**2 / 120,
                 (safe - np.sin(safe)) / safe**3)
    right_jac = (np.eye(3) - (.5 * np.sinc(theta / (2 * np.pi))**2)[:, None, None] * cross
                 + b[:, None, None] * (cross @ cross))
    rt = rotation.transpose(0, 2, 1)
    xyz = p @ rt + q[:, None, :3]
    local_jac = np.zeros((n, 9, 3, 9))
    local_jac[..., :3] = np.eye(3)
    local_jac[..., 3:6] = -rotation[:, None] @ _skew(p) @ right_jac[:, None]
    local_jac[:, [0, 3, 4], :, [6, 7, 8]] = (dp @ rt).transpose(1, 0, 2)
    scale = f / xyz[..., 2]
    coords = xyz[:, None, :, :2].copy()
    coords = np.repeat(coords, 2, axis=1)
    coords[:, 1, :, 0] -= baseline
    uv = coords * scale[:, None, :, None] + [320., 240.]
    j = scale[:, None, :, None, None] * (
        local_jac[:, None, :, :2] -
        (coords / xyz[:, None, :, 2:])[:, :, :, :, None] * local_jac[:, None, :, 2:3])
    return uv, j


def _encoder_jumps(enc):
    """Find persistent steps using a local polynomial plus a step at each row."""
    length = len(enc)
    steps = np.zeros_like(enc)
    width = 5
    if length < 2 * width:
        return steps
    rows = np.arange(width, length - width + 1)
    offsets = np.arange(-width, width)
    z = (offsets + .5) / width
    design = np.stack((z**0, z, z**2, z**3, z**4, z**5, z > 0), axis=1)
    filt = np.linalg.pinv(design)[-1]
    windows = rows[:, None] + offsets
    amplitude = np.einsum('i,rik->rk', filt, enc[windows])
    noise = np.maximum(np.median(np.abs(amplitude), axis=0) * 1.55, 2.1 * _DRIFT)
    response = (windows[:, :, None] >= rows[None, None, :]).transpose(0, 2, 1) @ filt
    separation = np.ones(len(rows), dtype=bool)
    for _ in range(min(12, len(rows))):
        size = np.abs(amplitude) / noise
        evidence = np.sum(np.maximum(size - 2.9, 0.)**2, axis=1) * separation
        i = np.argmax(evidence)
        if evidence[i] < 26:
            break
        step = amplitude[i].copy()
        steps[rows[i]] = step
        amplitude -= response[:, i, None] * step
        separation &= np.abs(rows - rows[i]) >= 3
    return steps


def _smooth_encoder(enc, steps):
    cleaned = enc - np.cumsum(steps, axis=0)
    return savgol_filter(cleaned, min(7, len(enc) // 2 * 2 - 1), 3, axis=0)


def _wrist_clock(pixels, guide, f, baseline, sigma):
    observed = pixels[:, :, _FIXED]
    count = len(pixels)
    # Overlapping differences suppress offsets and drift. A longer baseline
    # gives the lag score leverage even when successive pixels move slowly.
    best = np.inf
    chosen = 0
    for lag in (0, -1, 1, -2, 2, -3, 3):
        prediction = stereo(_physical(guide[3 + lag:3 + lag + count]), f, baseline)[:, :, _FIXED]
        difference = observed - prediction
        score = 0.
        for interval in (2, 5):
            innovation = difference[interval:] - difference[:-interval]
            energy = np.nansum(innovation**2, axis=-1)
            score += np.sum(np.log1p(energy / (5 * sigma**2)))
        if score < best:
            best, chosen = score, lag
    return chosen


def _calibrate_wrist(q, pixels, capture, f, baseline, sigma):
    fixed = pixels[:, :, _FIXED]
    time, camera, marker = np.nonzero(np.isfinite(fixed).all(axis=-1) & (capture[:, :, None] >= 0))
    target = fixed[time, camera, marker]
    source = capture[time, camera]
    marker = _FIXED[marker]
    calibrated = q.copy()
    for cap in (8., 4., 3.):
        pred, jac = _optical(calibrated, f, baseline)
        e = target - pred[source, camera, marker]
        g = jac[source, camera, marker, :, :6]
        w = 1 / np.maximum(1., np.linalg.norm(e, axis=-1) / (sigma * cap))**3
        g = (g * w[:, None, None]**.5).reshape(-1, 6)
        y = (e * w[:, None]**.5).ravel()
        delta = np.linalg.solve(g.T @ g + np.diag([.05] * 3 + [10.] * 3), g.T @ y)
        calibrated[:, :6] += delta
        calibrated = _physical(calibrated)
    return calibrated


def _capture_clock(pixels, q, f, baseline, sigma):
    n = len(q)
    time = np.arange(n)
    states = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [0, 1], [0, 2], [0, 3]])
    pred = stereo(q, f, baseline)[:, :, _FIXED]
    velocity = pred[1] - pred[0] if n > 1 else np.zeros_like(pred[0])
    obs = pixels[:, :, _FIXED]
    cost = np.empty((n, len(states)))
    for i, delay in enumerate(states):
        source = time[:, None] - delay
        uv = pred[np.maximum(0, source), np.arange(2)]
        uv += np.minimum(0, source)[:, :, None, None] * velocity
        e = np.nansum(((uv - obs) / sigma)**2, axis=-1)
        cost[:, i] = np.sum(3.5 * np.log1p(e / 7.), axis=(1, 2)) + (.65 if i else 0.)
    transition = np.full((7, 7), 19.)
    np.fill_diagonal(transition, 0.)
    transition[0, 1:] = 11.
    transition[1:, 0] = 8.
    previous = np.empty((n, 7), dtype=int)
    value = cost[0] + transition[0]
    for t in range(1, n):
        proposals = value[:, None] + transition
        previous[t] = proposals.argmin(axis=0)
        value = proposals.min(axis=0) + cost[t]
    path = np.empty(n, dtype=int)
    path[-1] = value.argmin()
    for t in range(n - 1, 0, -1):
        path[t - 1] = previous[t, path[t]]
    return time[:, None] - states[path]


def _matches(pixels, capture, predicted, sigma):
    """Assign the two tip detections together, allowing either one to be absent."""
    uv = predicted[np.maximum(0, capture), np.arange(2)]
    jaws = pixels[:, :, 3:5]
    direct = np.nansum((jaws - uv[:, :, 3:5])**2, axis=-1)
    crossed = np.nansum((jaws - uv[:, :, 4:2:-1])**2, axis=-1)
    exchange_cost = (np.log1p(crossed / (7 * sigma**2)) -
                     np.log1p(direct / (7 * sigma**2))).sum(axis=-1)
    # An identity change is uncommon, including when the jaws are coincident.
    decisions = np.zeros(capture.shape, dtype=bool)
    for camera in range(2):
        back = np.empty((len(pixels), 2), dtype=int)
        value = np.zeros(2)
        for t, change in enumerate(exchange_cost[:, camera]):
            options = value[:, None] + np.array([[0., 3.], [3., 0.]])
            back[t] = options.argmin(axis=0)
            value = options.min(axis=0) + [0., change]
        choice = value.argmin()
        for t in range(len(pixels) - 1, -1, -1):
            decisions[t, camera] = choice
            choice = back[t, choice]
    frames, cameras, markers = np.nonzero(np.isfinite(pixels).all(axis=-1) & (capture[:, :, None] >= 0))
    swapped = decisions[frames, cameras] & ((markers == 3) | (markers == 4))
    return (capture[frames, cameras], cameras, np.where(swapped, 7 - markers, markers),
            pixels[frames, cameras, markers])


def _joint_samples(q, pixels, capture, f, baseline, sigma):
    """Measure articulations conditionally on the current wrist trajectory."""
    q = q.copy()
    for iteration in range(6):
        uv, jac = _optical(q, f, baseline)
        t, c, k, obs = _matches(pixels, capture, uv, sigma)
        take = (k == 0) | (k == 3) | (k == 4)
        t, c, k, obs = t[take], c[take], k[take], obs[take]
        axis = np.where(k == 0, 0, k - 2)
        e = obs - uv[t, c, k]
        g = jac[t, c, k, :, 6 + axis]
        gg = np.sum(g * g, axis=-1)
        along = (g * e).sum(axis=-1) / np.maximum(gg, 1e-10)
        across = np.linalg.norm(e - g * along[:, None], axis=-1)
        w = 1. / np.maximum(1., across / (2.5 * sigma))**4
        if iteration >= 3:
            w /= np.maximum(1., np.abs(along) * gg**.5 / (3.5 * sigma))**3
        flat = 3 * t + axis
        weight = np.bincount(flat, weights=w * gg, minlength=3 * len(q)).reshape(-1, 3)
        step = np.bincount(flat, weights=w * gg * along, minlength=3 * len(q)).reshape(-1, 3)
        q[:, 6:] = np.clip(q[:, 6:] + np.clip(step / (weight + 20), -.25, .25),
                           [-1.25, -.04, -.04], [1.25, .84, .84])
    return q[:, 6:], np.sqrt(weight) / sigma


def _distal_clock(guide, joint, confidence):
    n = len(joint)
    best = np.inf
    for lag in (0, -1, 1, -2, 2, -3, 3):
        data = guide[3 + lag:3 + lag + n, 6:]
        features = data - data.mean(axis=0)
        design = np.column_stack((np.ones(n), features, np.linspace(-1., 1., n)))
        penalty = np.diag([2., 85., 85., 85., 3500.])
        error = joint - data
        residual = error.copy()
        adjustment = np.empty((5, 3))
        score = 0.
        for axis in range(3):
            for threshold in (7., 4., 2.8):
                r = residual[:, axis] * confidence[:, axis]
                w = confidence[:, axis]**2 / np.maximum(1., np.abs(r) / threshold)**2
                b = np.linalg.solve(design.T @ (design * w[:, None]) + penalty,
                                    design.T @ (error[:, axis] * w))
                b[1:4] = np.clip(b[1:4], -.27, .27)
                residual[:, axis] = error[:, axis] - design @ b
            adjustment[:, axis] = b
            score += np.log1p((residual[:, axis] * confidence[:, axis] / 2.6)**2).sum()
            score += .1 * (b @ penalty @ b)
        if score < best:
            best = score
            result = lag, adjustment
    return result


def _differences(n, order):
    return sparse.diags([(-1)**(order - i) * comb(order, i) for i in range(order + 1)],
                        np.arange(order + 1), shape=(n - order, n), format='csr')



def _coherent_motion(encoder, jumps, drift):
    """Learn supported oscillations and smooth local changes from the encoder."""
    n = len(encoder)
    model = np.zeros_like(encoder)
    if n < 32:
        return model

    time = np.arange(n) - (n - 1) / 2
    grid = np.arange(.055, .82, .015)
    phases = time[:, None] * grid
    harmonics = np.diff(np.stack((np.sin(phases), np.cos(phases)), axis=-1), axis=0)
    centers, widths = np.meshgrid(time[::3], [1.8, 2.8, 4.5, 7., 11.], indexing='ij')
    centers, widths = centers.ravel(), widths.ravel()
    local_time = (time[:, None] - centers) / widths
    pulses = np.diff(np.exp(-.5 * local_time**2), axis=0)
    transitions = np.diff(np.tanh(local_time), axis=0)

    def basis(parameters, harmonic_count, kinds):
        phase = time[:, None] * parameters[:harmonic_count]
        local = parameters[harmonic_count:].reshape(-1, 2)
        z = (time[:, None] - local[:, 0]) / local[:, 1]
        shapes = np.where(np.asarray(kinds, dtype=bool), np.tanh(z), np.exp(-.5 * z**2))
        return np.column_stack((time, np.sin(phase), np.cos(phase), shapes))

    for axis in range(9):
        valid = ~jumps[1:, axis]
        if valid.sum() < n * .72:
            continue
        y = np.diff(encoder[:, axis])[valid]
        wave_bank = harmonics[valid]
        pulse_bank = pulses[valid]
        transition_bank = transitions[valid]
        transition_power = np.sum(transition_bank**2, axis=0)
        wave_power = np.sum(wave_bank**2, axis=0)
        pulse_power = np.sum(pulse_bank**2, axis=0)

        def project(parameters, n_waves, shapes):
            mat = np.diff(basis(parameters, n_waves, shapes), axis=0)[valid]
            coefficient = np.linalg.lstsq(mat, y, rcond=1e-6)[0]
            return mat @ coefficient - y, coefficient

        def fit_components(local_first):
            parameters = np.empty(0)
            harmonic_count = 0
            kinds = []
            residual = y - np.median(y)
            fit = None

            for iteration in range(6):
                if np.mean(residual**2) < 1.65 * drift[axis]**2:
                    break
                wave_score = np.sum(np.einsum('t,tfc->fc', residual, wave_bank)**2 /
                                    wave_power, axis=-1)
                pulse_score = (residual @ pulse_bank)**2 / pulse_power
                transition_score = (residual @ transition_bank)**2 / transition_power
                take_transition = transition_score.max() > pulse_score.max()
                if take_transition:
                    pulse_score = transition_score
                shapes = kinds
                if harmonic_count:
                    close = np.abs(grid[:, None] - parameters[:harmonic_count]) < .057
                    wave_score[close.any(axis=1)] = 0
                peak, pulse = np.argmax(wave_score), np.argmax(pulse_score)
                if wave_score[peak] >= .87 * pulse_score[pulse] and (iteration or not local_first):
                    guess = np.insert(parameters, harmonic_count, grid[peak])
                    n_waves = harmonic_count + 1
                    score = wave_score[peak]
                else:
                    guess = np.r_[parameters, centers[pulse], widths[pulse]]
                    n_waves = harmonic_count
                    shapes = [*kinds, take_transition]
                    score = .87 * pulse_score[pulse]
                if score < 19 * drift[axis]**2:
                    break
                waves, local = guess[:n_waves], guess[n_waves:].reshape(-1, 2)
                lower_local = np.column_stack((local[:, 0] - 5., np.maximum(1.35, local[:, 1] * .56)))
                upper_local = np.column_stack((local[:, 0] + 5., local[:, 1] * 1.8))
                bounds = (np.r_[np.maximum(.035, waves - .048), lower_local.ravel()],
                          np.r_[np.minimum(.87, waves + .048), upper_local.ravel()])
                proposal = least_squares(lambda value: project(value, n_waves, shapes)[0], guess,
                                         bounds=bounds, max_nfev=14, ftol=1e-4)
                trial, coefficients = project(proposal.x, n_waves, shapes)
                if residual @ residual - trial @ trial < 18 * drift[axis]**2:
                    break
                parameters = proposal.x
                harmonic_count = n_waves
                kinds = shapes
                fit = basis(parameters, harmonic_count, kinds) @ coefficients
                residual = -trial
            return fit, residual @ residual

        fit, energy = fit_components(False)
        if energy > 3.6 * len(y) * drift[axis]**2:
            alternate, alternate_energy = fit_components(True)
            if alternate_energy < .9 * energy:
                fit = alternate
        if fit is not None:
            model[:, axis] = fit - fit.mean()
    return model


def _motion_precision(guide, drift):
    n = len(guide)
    width = min(15, (n - 1) // 2 * 2 + 1)
    order = min(6, n - 1)
    if width < 7:
        return sparse.kron(_differences(n, min(2, n - 1)), np.diag(1 / (5 * drift)),
                           format='csr')
    third = savgol_filter(guide, width, 5, deriv=3, axis=0)
    fourth = savgol_filter(guide, width, 5, deriv=4, axis=0)
    power3 = ndimage.gaussian_filter1d(third**2, 3., axis=0)
    power4 = ndimage.gaussian_filter1d(fourth**2, 3., axis=0)
    freq = np.sqrt(np.maximum(power4 - (.055 * drift)**2, 0.) /
                   (power3 + (.30 * drift)**2))
    excess = np.maximum(np.sqrt(power4) / drift - .08, 0.)
    cutoff = np.clip(.33 + 1.25 * freq + .12 * np.tanh(4 * excess), .35, .95)
    at_center = np.arange(n - order) + order // 2
    high_scale = drift * cutoff[at_center]**(order - 1)
    low_scale = (.7 * drift + 2.5 * np.sqrt(power3))[1:n - 1]
    high = sparse.kron(_differences(n, order), sparse.eye(9), format='csr')
    low = sparse.kron(_differences(n, 2), sparse.eye(9), format='csr')
    return sparse.vstack([high.multiply(1 / high_scale.ravel()[:, None]),
                          low.multiply(.085 / low_scale.ravel()[:, None])], format='csr')


def _encoder_noise(enc, step):
    filt = np.array([1., -4., 6., -4., 1.])
    high = _differences(len(enc), 4) @ enc
    unaffected = np.convolve(np.any(step != 0, axis=1), np.ones(5), 'valid') == 0
    if unaffected.sum() < 12:
        return _DRIFT, .55 * _DRIFT
    magnitude = np.median(np.abs(high[unaffected]), axis=0) / .67449
    normalized = magnitude / (_DRIFT * np.sqrt(20 + .55**2 * (filt @ filt)))
    factor = np.repeat([np.median(normalized[:3]), np.median(normalized[3:6]),
                        np.median(normalized[6:])], 3)
    # Shrink estimates from the short, correlated high-pass sample.
    drift = _DRIFT * np.clip(factor, .55, 1.85)**.65
    return drift, .55 * drift


def _prior(encoder, guide, jumps, drift, read, coupling, model):
    n = len(encoder)
    dim = 18 * n + (9 if coupling else 0)
    idx = np.arange(9 * n)
    time = idx // 9
    axis = idx % 9
    state = 18 * time + axis
    bias = state + 9
    width = np.tile(read, n)
    rows = [idx, idx]
    cols = [state, bias]
    values = [1 / width, 1 / width]
    if coupling:
        features = guide[:, 6:] - guide[:, 6:].mean(axis=0)
        distal = axis >= 6
        for j in range(3):
            rows.append(idx[distal])
            cols.append(18 * n + 3 * (axis[distal] - 6) + j)
            values.append(-features[time[distal], j] / width[distal])
    measurement = sparse.csr_matrix((np.concatenate(values),
                                     (np.concatenate(rows), np.concatenate(cols))),
                                    shape=(9 * n, dim))
    targets = [encoder.ravel() / width]
    diff = np.arange(9 * (n - 1))
    jump_width = np.broadcast_to(drift, (n - 1, 9)).copy()
    # Both buses can jump at a shared row, even where individual step
    # amplitudes are too small to resolve from the encoder alone.
    jump_width += jumps[1:] * np.array([.15] * 3 + [.008] * 6)
    inverse = 1 / jump_width.ravel()
    bias_differences = sparse.csr_matrix((np.r_[-inverse, inverse],
                                         (np.r_[diff, diff], np.r_[bias[:-9], bias[9:]])),
                                        shape=(len(diff), dim))
    targets.append(np.zeros(len(diff)))
    width = min(7, n // 2 * 2 - 1)
    filtered_model = savgol_filter(model, width, min(3, width - 1), axis=0)
    motion = _motion_precision(guide - filtered_model, drift).tocoo()
    process = sparse.csr_matrix((motion.data, (motion.row, state[motion.col])),
                                shape=(motion.shape[0], dim))
    targets.append(motion @ model.ravel())
    idx0 = np.arange(9 + (9 if coupling else 0))
    regularizer = sparse.csr_matrix(
        (1 / np.r_[[8.] * 3, [.24] * 6, [.105] * (len(idx0) - 9)],
         (idx0, np.r_[bias[9 * (n // 2):9 * (n // 2 + 1)], np.arange(18 * n, dim)])),
        shape=(len(idx0), dim))
    targets.append(np.zeros(len(idx0)))
    jac = sparse.vstack([measurement, bias_differences, process, regularizer], format='csr')
    jt = jac.T
    return (jt @ jac).tocsc(), jt @ np.concatenate(targets)



def _persistent_weights(t, camera, marker, residual, radius, length):
    # A misplaced track can have smaller residuals than the point rejection
    # threshold. Look for residuals that point in the same direction nearby.
    key = (t * 2 + camera) * 9 + marker
    winsorized = residual / np.maximum(1., radius[:, None] / 4.)
    support = np.bincount(key, minlength=length * 18).reshape(length, 18)
    summed = np.column_stack([np.bincount(key, weights=v, minlength=length * 18)
                              for v in winsorized.T]).reshape(length, 18, 2)
    support = ndimage.uniform_filter1d(support.astype(float), 7, axis=0, mode='constant')
    summed = ndimage.uniform_filter1d(summed, 7, axis=0, mode='constant')
    track = camera * 9 + marker
    average = summed[t, track] / np.maximum(.65, support[t, track, None])
    coherent = np.sum(average * residual, axis=-1) / np.maximum(radius, 1e-8)
    return np.maximum(1., coherent / 1.55)**-2

def _fit_track(q, encoder, guide, jumps, drift, read, pixels, capture, f, baseline, sigma,
               thresholds, fixed_only=False, model=None):
    n = len(q)
    if model is None:
        model = np.zeros_like(guide)
    prior, target = _prior(encoder, guide, jumps, drift, read, not fixed_only, model)
    track = np.zeros(len(target))
    track[:18 * n].reshape(n, 18)[:, :9] = q
    track[:18 * n].reshape(n, 18)[:, 9:] = encoder - q
    cols = 18 * np.arange(n)[:, None] + np.arange(9)
    row_indices = np.broadcast_to(cols[:, :, None], (n, 9, 9)).ravel()
    col_indices = np.broadcast_to(cols[:, None, :], (n, 9, 9)).ravel()
    used = None

    for i, threshold in enumerate(thresholds):
        q = track[:18 * n].reshape(n, 18)[:, :9]
        uv, jac = _optical(q, f, baseline)
        if used is None or (not fixed_only and i in (2, 4)):
            t, c, k, obs = _matches(pixels, capture, uv, sigma)
            if fixed_only:
                keep = np.isin(k, _FIXED)
                t, c, k, obs = t[keep], c[keep], k[keep], obs[keep]
            used = t, c, k, obs
        t, c, k, obs = used
        e = (obs - uv[t, c, k]) / sigma
        g = jac[t, c, k] / sigma
        radius = np.linalg.norm(e, axis=-1)
        weight = np.maximum(1., radius / threshold)**-4
        if i >= 2:
            weight *= _persistent_weights(t, c, k, e, radius, n)
        # Accumulate the normal equations in per-frame blocks.
        gj = g * (weight[:, None, None]**.5)
        ej = e * (weight[:, None]**.5)
        hessian = np.zeros((n, 9, 9))
        gradient = np.zeros((n, 9))
        np.add.at(hessian, t, gj.transpose(0, 2, 1) @ gj)
        np.add.at(gradient, t, (gj.transpose(0, 2, 1) @ ej[..., None])[..., 0])
        constrained = q - np.clip(q, _LOWER, _UPPER)
        penalty = (constrained != 0) * np.array([100.] * 3 + [6000.] * 6)
        hessian[:, np.arange(9), np.arange(9)] += 1e-5 + penalty
        gradient -= penalty * constrained
        optical = sparse.coo_matrix((hessian.ravel(), (row_indices, col_indices)), shape=prior.shape)
        rhs = target - prior @ track
        rhs[cols.ravel()] += gradient.ravel()
        delta = spsolve(prior + optical.tocsc(), rhs, permc_spec='MMD_AT_PLUS_A')
        if not np.isfinite(delta).all():
            break
        state_delta = delta[cols]
        damping = max(1., np.max(np.abs(state_delta) /
                                np.array([7.] * 3 + [.30] * 6)))
        track += delta / damping
        if i >= 2 and threshold == thresholds[-1] and np.max(np.abs(state_delta)) < 2e-5:
            break
    return _physical(track[:18 * n].reshape(n, 18)[:, :9])


def _aligned_encoder(enc, smooth, steps, wrist_lag, distal_lag, length):
    time = np.arange(length)
    rows = time[:, None] + 3 + np.array([wrist_lag] * 6 + [distal_lag] * 3)
    axis = np.arange(9)
    step_rows = np.any(steps != 0, axis=1)
    return (enc[rows, axis], smooth[rows, axis], step_rows[rows])


def _reconstruct_track(pixels, enc, f, baseline, sigma):
    n = len(pixels)
    if n == 0:
        return np.empty((0, 9))
    if n < 3:
        return _physical(enc[3:3 + n])
    steps = _encoder_jumps(enc)
    clean = enc - steps.cumsum(axis=0)
    smooth = _smooth_encoder(enc, steps)
    drift, read = _encoder_noise(enc, steps)
    wrist_lag = _wrist_clock(pixels, smooth, f, baseline, sigma)
    encoder, guide, jumps = _aligned_encoder(clean, smooth, steps, wrist_lag, 0, n)
    synchronous = np.broadcast_to(np.arange(n)[:, None], (n, 2))
    initial = _calibrate_wrist(_physical(guide), pixels, synchronous, f, baseline, sigma)
    capture = _capture_clock(pixels, initial, f, baseline, sigma)
    initial = _calibrate_wrist(initial, pixels, capture, f, baseline, sigma)
    capture = _capture_clock(pixels, initial, f, baseline, sigma)
    wrist = _fit_track(initial, encoder, guide, jumps, drift, read, pixels, capture,
                       f, baseline, sigma, (5., 3.3, 2.7), fixed_only=True)
    updated = _capture_clock(pixels, wrist, f, baseline, sigma)
    if np.any(updated != capture):
        capture = updated
        wrist = _fit_track(wrist, encoder, guide, jumps, drift, read, pixels, capture,
                           f, baseline, sigma, (4., 2.7, 2.7), fixed_only=True)
    joints, confidence = _joint_samples(wrist, pixels, capture, f, baseline, sigma)
    distal_lag, correction = _distal_clock(smooth, joints, confidence)
    aligned_distal = smooth[3 + distal_lag:3 + distal_lag + n, 6:]
    features = smooth[:, 6:] - aligned_distal.mean(axis=0)
    calibrated_clean = clean.copy()
    calibrated_smooth = smooth.copy()
    adjustment = correction[0] + features @ correction[1:4]
    calibrated_clean[:, 6:] += adjustment
    calibrated_smooth[:, 6:] += adjustment
    encoder, guide, jumps = _aligned_encoder(calibrated_clean, calibrated_smooth, steps,
                                             wrist_lag, distal_lag, n)
    row_jumps = np.broadcast_to(np.any(steps != 0, axis=1)[:, None], clean.shape)
    full_model = _coherent_motion(calibrated_clean, row_jumps, drift)
    model, _, _ = _aligned_encoder(full_model, full_model, steps, wrist_lag, distal_lag, n)
    wrist[:, 6:] = guide[:, 6:] + np.linspace(-1., 1., n)[:, None] * correction[4]
    return _fit_track(_physical(wrist), encoder, guide, jumps, drift, read, pixels, capture,
                      f, baseline, sigma, (5., 3.3, 2.6, 2.6, 2.6, 2.6), model=model)


def reconstruct(pixels, enc, f, baseline, sigma):
    """Recover a physically admissible trajectory on the optical clock."""
    with threadpool_limits(limits=1, user_api='blas'):
        return _reconstruct_track(pixels, enc, f, baseline, sigma)
