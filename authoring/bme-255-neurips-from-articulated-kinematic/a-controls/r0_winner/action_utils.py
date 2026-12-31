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

from scipy.linalg import cholesky_banded, cho_solve_banded, solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import savgol_filter
from threadpoolctl import threadpool_limits


_TRACK_SCALE = np.array([1., 1., 1., .05, .05, .05, .05, .05, .05])
_TRACK_LOWER = np.array([-40., -40., 50., -2.5, -2.5, -2.5, -1.2, 0., 0.])
_TRACK_UPPER = np.array([40., 40., 125., 2.5, 2.5, 2.5, 1.2, .8, .8])
_TRACK_SWAP = [0, 1, 2, 4, 3, 5, 6, 7, 8]


def _track_difference(n, order):
    matrix = np.zeros((n-order, n))
    rows = np.arange(n-order)
    for k in range(order+1):
        matrix[rows, rows+k] = (-1)**(order-k)*comb(order, k)
    return matrix


def _track_encoder_prior(enc):
    """Estimate the noise of the encoder and build a Gaussian trajectory prior."""
    n = len(enc)
    d1 = _track_difference(n, 1)
    d5 = _track_difference(n, 5)
    increments = d1 @ enc
    # High-pass the increments with a local polynomial. Matching the full
    # impulse response distinguishes encoder steps from brief smooth motion.
    width = min(9, (len(increments)-1)//2*2+1)
    highpass = np.eye(n-1) - savgol_filter(np.eye(n-1), width, 4, axis=0)
    residual = highpass @ increments
    high = d5 @ enc
    scatter = np.maximum(np.median(np.abs(high), axis=0)/(.6745*np.sqrt(70)), .0015)
    template_norm = np.maximum(np.linalg.norm(highpass, axis=0), 1e-8)
    templates = highpass/template_norm
    jumps = np.zeros(n-1, dtype=bool)
    jump_scale = np.zeros(n-1)
    for _ in range(min(8, n//4)):
        matched = templates.T @ residual
        strength = np.linalg.norm(matched/scatter, axis=1)
        strength[jumps] = 0.
        i = int(np.argmax(strength))
        if strength[i] < 8.5:
            break
        jumps[i] = True
        jump_scale[i] = np.linalg.norm(matched[i]) / (np.sqrt(9)*template_norm[i])
        residual -= templates[:, i, None]*matched[i]
    good = ~(np.abs(d5) @ np.r_[jumps, False] > 0)
    # A fifth difference of the readings is the sum of a motion innovation,
    # a fourth difference of the drift steps and a fifth difference of read noise.
    drift_diff = _track_difference(n-1, 4)
    covs = [np.eye(n-5), drift_diff @ drift_diff.T, d5 @ d5.T]
    rows = np.arange(n-5)
    bands = np.zeros((3, 6, n-5))
    for k in range(min(6, n-5)):
        for i, cov in enumerate(covs):
            bands[i, k, :n-5-k] = cov[rows[k:], rows[:n-5-k]] * good[k:] * good[:n-5-k]
    bands[0, 0, ~good] = 1.
    estimate = np.empty((3, 9))
    for j in range(9):
        y = high[:, j] * good
        scale = scatter[j]
        y = y / scale

        def likelihood(log_variances):
            variances = np.exp(log_variances)
            cov = np.einsum('i,ijk->jk', variances, bands)
            cov[0, ~good] = 1.
            factor = cholesky_banded(cov, lower=True, check_finite=False)
            solution = cho_solve_banded((factor, True), y, check_finite=False)
            penalty = (log_variances - center) / spread
            return (2*np.log(factor[0]).sum() + y @ solution + penalty @ penalty)/2

        center = np.log([.001, .65, .12])
        spread = np.array([3.5, 1.6, 1.7])
        fit = minimize(likelihood, center, method='L-BFGS-B',
                       bounds=[(-17, 7), (-6, 3), (-9, 2)],
                       options={'maxiter': 27, 'ftol': 2e-5})
        estimate[:, j] = np.sqrt(np.exp(fit.x))*scale

    motion, drift, read = estimate
    # Pool noise estimates across coordinates, where a brief correction in
    # one coordinate can otherwise be mistaken for large drift throughout.
    for group in (slice(0, 3), slice(3, 9)):
        drift[group] = drift[group]**.4 * np.median(drift[group])**.6
        read[group] = read[group]**.6 * np.median(read[group])**.4
    for j in range(9):
        y = high[:, j]*good
        noise = drift[j]**2*bands[1] + read[j]**2*bands[2]

        def motion_likelihood(log_scale):
            variance = np.exp(2*log_scale)
            cov = noise + variance*bands[0]
            cov[0, ~good] = 1.
            factor = cholesky_banded(cov, lower=True, check_finite=False)
            solution = cho_solve_banded((factor, True), y, check_finite=False)
            return (2*np.log(factor[0]).sum() + y @ solution
                    + ((log_scale-np.log(scatter[j]*.035))/2.)**2)

        fit = minimize_scalar(motion_likelihood, bounds=(np.log(6e-5),
                              np.log(max(scatter[j]*40., .002))), method='bounded')
        motion[j] = np.exp(fit.x)

    # Whiten the observed increments on either side of each detected step.
    # The inverse Cholesky tail decays geometrically for this tridiagonal model.
    factors = np.zeros((n-1, n))
    base = np.zeros((46, n*9))
    rhs = np.zeros_like(enc)
    for j in range(9):
        variance = drift[j]**2 + 2*read[j]**2
        diagonal = np.full(n-1, np.sqrt(variance))
        factors.fill(0.)
        for i in range(n-1):
            if jumps[i]:
                factors[i] = d1[i] / max(.15, 1.4*jump_scale[i])
                continue
            if i and not jumps[i-1]:
                sub = -read[j]**2 / diagonal[i-1]
                diagonal[i] = np.sqrt(variance-sub**2)
                factors[i] = -sub * factors[i-1]
            factors[i] += d1[i]
            earliest = max(0, i-4)
            factors[i, earliest] += factors[i, :earliest].sum()
            factors[i, :earliest] = 0.
            factors[i] /= diagonal[i]
        precision = factors.T @ factors
        # A preliminary smooth fit supplies a local scale for brief corrections.
        motion_precision = d5.T @ d5 / motion[j]**2
        pilot_system = precision + .16*motion_precision + np.eye(n)*.002
        pilot = np.linalg.solve(pilot_system, precision @ enc[:, j] + enc[:, j].mean()*.002)
        activity = gaussian_filter1d((d5 @ pilot)**2, 2.5, mode='nearest')
        weight = np.clip(1.35/(.8 + activity/motion[j]**2), .09, 1.6)
        precision = precision + (d5.T * (weight/motion[j]**2)) @ d5
        # A weak absolute reference provides an answer even in a complete outage.
        anchor = .004
        for k in range(6):
            diag = np.diagonal(precision, offset=-k)
            base[9*k, j:9*(n-k):9] = diag + (anchor if k == 0 else 0.)
        rhs[:, j] = factors.T @ (factors @ enc[:, j]) + anchor * enc[:, j]
    return base, rhs


def _track_projection(state, f, baseline, jacobian=True):
    """Stereo projections and derivatives in scaled pose coordinates."""
    q = state * _TRACK_SCALE
    angle, left, right = q[:, 6:].T
    local = np.zeros((len(q), 9, 3))
    local[:, 0, 0] = -21*np.cos(angle)
    local[:, 0, 2] = -21*np.sin(angle)
    local[:, 2, 0] = 7.
    local[:, 3, 0] = 7 + 12*np.cos(left)
    local[:, 3, 1] = 12*np.sin(left)
    local[:, 4, 0] = 7 + 12*np.cos(right)
    local[:, 4, 1] = -12*np.sin(right)
    local[:, 5:] = [[1, 2.5, 0], [1, -2.5, 0], [5, 0, -2.5], [5, 0, 2.5]]
    rotation = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
    xyz = local @ rotation.transpose(0, 2, 1) + q[:, None, :3]
    camera = np.stack((xyz, xyz - [baseline, 0., 0.]), axis=1)
    inverse_depth = 1 / np.maximum(camera[..., 2], 10.)
    uv = camera[..., :2] * inverse_depth[..., None]
    pixels = f * uv + [320., 240.]
    if not jacobian:
        return pixels
    basis = np.eye(3)
    axis = q[:, 3:6]
    theta = np.linalg.norm(axis, axis=1)
    skew = np.cross(axis[:, None, :], basis).transpose(0, 2, 1)
    safe_theta = np.maximum(theta, 1e-4)
    coefficient = (safe_theta - np.sin(safe_theta))/safe_theta**3
    right_jac = (basis - (.5*np.sinc(theta/(2*np.pi))**2)[:, None, None]*skew
                 + coefficient[:, None, None]*(skew @ skew))
    rot_local = np.cross(basis, local[:, :, None, :]).transpose(0, 1, 3, 2)
    derivative = np.zeros((len(q), 9, 3, 9))
    derivative[..., :3] = basis
    derivative[..., 3:6] = rotation[:, None] @ rot_local @ right_jac[:, None]
    derivative[:, 0, :, 6] = np.einsum('tij,tj->ti', rotation,
                                      np.stack((-local[:, 0, 2], angle*0, local[:, 0, 0]), axis=1))
    derivative[:, 3, :, 7] = (-local[:, 3, 1, None]*rotation[:, :, 0]
                              + (local[:, 3, 0, None]-7)*rotation[:, :, 1])
    derivative[:, 4, :, 8] = (local[:, 4, 1, None]*rotation[:, :, 0]
                              - (local[:, 4, 0, None]-7)*rotation[:, :, 1])
    j = f * inverse_depth[..., None, None] * (
        derivative[:, None, :, :2] - uv[..., None]*derivative[:, None, :, 2:3])
    return pixels, j * _TRACK_SCALE


def _track_robust(square, cutoff):
    """A bounded loss for a complete (u,v) detection."""
    if cutoff < 0.:
        ratio = square / cutoff**2
        return cutoff**2*np.log1p(ratio), 1. / (1. + ratio)
    ratio = square / cutoff**2
    remaining = np.maximum(1.-ratio, 0.)
    # Tukey's biweight, evaluated without subtracting nearly equal numbers.
    cost = np.minimum(ratio, 1.)*(1.+remaining+remaining**2)*cutoff**2/3
    return cost, remaining**2


def _track_assignment(observed, projected, sigma, cutoff):
    direct = (observed-projected)/sigma
    crossed = (observed[:, :, _TRACK_SWAP]-projected)/sigma
    err0 = np.sum(direct**2, axis=-1)
    err1 = np.sum(crossed**2, axis=-1)
    cost0, weight0 = _track_robust(err0, cutoff)
    cost1, weight1 = _track_robust(err1, cutoff)
    emissions = np.stack((cost0[:, :, 3:5].sum(axis=(1, 2)),
                          cost1[:, :, 3:5].sum(axis=(1, 2))), axis=1)
    previous = np.zeros((len(observed), 2), dtype=np.intp)
    cum = emissions[0] + [0., 1.]
    switch = 5.
    for i in range(1, len(observed)):
        previous[i] = [int(cum[1]+switch < cum[0]), int(cum[1] < cum[0]+switch)]
        cum = emissions[i] + np.minimum(cum, cum[::-1]+switch)
    label = np.empty(len(observed), dtype=np.intp)
    label[-1] = np.argmin(cum)
    for i in range(len(label)-1, 0, -1):
        label[i-1] = previous[i, label[i]]
    swap = label[:, None, None].astype(bool)
    return (np.where(swap[..., None], crossed, direct),
            np.where(swap, weight1, weight0),
            np.where(swap, cost1, cost0).sum() + switch*np.count_nonzero(np.diff(label)))


def _track_multiply(band, vector):
    out = band[0] * vector
    for k in range(9, len(band), 9):
        diagonal = band[k, :-k]
        out[k:] += diagonal * vector[:-k]
        out[:-k] += diagonal * vector[k:]
    return out


def _track_fit(pixels, state, start, base, rhs, f, baseline, sigma, cutoffs, reject=None):
    n = len(state)
    active = slice(start, start+len(pixels))
    frames = np.arange(start, start+len(pixels))
    lower = _TRACK_LOWER/_TRACK_SCALE
    upper = _TRACK_UPPER/_TRACK_SCALE
    # Limit the influence of missing detections at both assignments.
    observed = np.where(np.isfinite(pixels), pixels, 1e12)
    inside = np.isfinite(pixels).all(axis=-1)
    rotation_indices = np.arange(3, 6)
    for cutoff in cutoffs:
        projected, jac = _track_projection(state[active], f, baseline)
        residual, weight, cost = _track_assignment(observed, projected, sigma, cutoff)
        weight *= np.abs(residual).max(axis=-1) < 1e6
        if reject is not None:
            weight *= reject
        j = jac.reshape(len(pixels), 36, 9) / sigma
        weighted = j * np.repeat(weight.reshape(len(pixels), 18), 2, axis=1)[..., None]
        hessian = j.transpose(0, 2, 1) @ weighted
        grad = (weighted.transpose(0, 2, 1) @ residual.reshape(len(pixels), 36, 1))[..., 0]
        band = base.copy()
        vector = state.ravel()
        target = (rhs.ravel() - _track_multiply(base, vector)).reshape(n, 9)
        target[active] += grad

        # Soft active constraints keep the linearization on the physical branch.
        delta = np.clip(state[active], lower, upper) - state[active]
        constraint = 1000.
        hessian[:, np.arange(9), np.arange(9)] += constraint*(delta != 0.)
        target[active] += constraint*delta
        rot = state[active, 3:6]
        norm = np.linalg.norm(rot, axis=1)
        axis = rot / np.maximum(norm[:, None], 1e-12)
        excess = np.maximum(norm-50., 0.)
        hessian[:, rotation_indices[:, None], rotation_indices] += (
            constraint * (excess > 0.)[:, None, None]*axis[:, :, None]*axis[:, None, :])
        target[active, 3:6] -= constraint*excess[:, None]*axis
        for k in range(9):
            col = np.arange(9-k)
            band[k, (9*frames[:, None] + col).ravel()] += hessian[:, col+k, col].ravel()
        band[0] += .13
        step = solveh_banded(band, target.ravel(), lower=True, check_finite=False).reshape(n, 9)
        state = state + step * min(1., 9./max(np.max(np.abs(step)), 1e-12))
    projected = _track_projection(state[active], f, baseline, False)
    residual, weights, cost = _track_assignment(observed, projected, sigma, cutoffs[-1])
    cost -= np.count_nonzero(~inside)*cutoffs[-1]**2/3.
    vector = state.ravel()
    cost += vector @ (_track_multiply(base, vector) - 2*rhs.ravel())
    return state, cost, residual, weights


def _track_jaw_seed(pixels, state, start, f, baseline, sigma):
    """Search constant jaw recalibrations using the unlabeled tip detections."""
    t = len(pixels)
    on_clock = state[start:start+t]
    shifts = np.linspace(-.45, .45, 37) / _TRACK_SCALE[7]
    hypotheses = np.broadcast_to(on_clock, (len(shifts), t, 9)).copy()
    hypotheses[:, :, 7:] += shifts[:, None, None]
    projected = _track_projection(hypotheses.reshape(-1, 9), f, baseline, False)
    tips = projected.reshape(len(shifts), t, 2, 9, 2)[:, :, :, 3:5]
    observed = np.where(np.isfinite(pixels[:, :, 3:5]), pixels[:, :, 3:5], 1e12)
    error = np.sum((tips[..., :, None, :] - observed[None, ..., None, :, :])**2, axis=-1)
    cost, _ = _track_robust(error.min(axis=-1)/sigma**2, 8.)
    score = cost.sum(axis=(1, 2))
    angle = hypotheses[:, :, 7:] * _TRACK_SCALE[7:]
    score += 400*np.sum((angle-np.clip(angle, 0., .8))**2, axis=1)
    seeded = state.copy()
    seeded[:, 7:] += shifts[np.argmin(score, axis=0)]
    return seeded


def _track_physical(state):
    output = np.clip(state*_TRACK_SCALE, _TRACK_LOWER, _TRACK_UPPER)
    norm = np.linalg.norm(output[:, 3:6], axis=1)
    output[:, 3:6] *= np.minimum(1., (2.5-1e-12)/np.maximum(norm, 1e-12))[:, None]
    return output


def reconstruct(pixels, enc, f, baseline, sigma):
    """Recover a (T,9) float64 state sequence on the optical clock."""
    t = len(pixels)
    if not t:
        return np.empty((0, 9), dtype=np.float64)
    sigma = max(float(sigma), 1e-4)
    enc = np.asarray(enc, dtype=np.float64) / _TRACK_SCALE
    with threadpool_limits(limits=1, user_api='blas'):
        base, rhs = _track_encoder_prior(enc)
        initial = solveh_banded(base, rhs.ravel(), lower=True, check_finite=False).reshape(-1, 9)
        if not np.isfinite(pixels).any():
            return _track_physical(initial[3:3+t])
        candidates = []
        for start in range(7):
            fit = _track_fit(pixels, initial, start, base, rhs, f, baseline, sigma,
                             [-35., -25., -15., -9., -6., 9., 6., 5.5, 5.5])
            candidates.append((fit[1], start, fit[0]))
        finalists = sorted(candidates, key=lambda entry: entry[0])[:2]
        solutions = []
        for _, start, state in finalists:
            fit = _track_fit(pixels, state, start, base, rhs, f, baseline, sigma,
                             [5.5, 5.5, 5.5, 5.5])
            solutions.append((fit[1], start, fit[0], fit[2], fit[3]))
        cost, start, state, residual, weights = min(solutions, key=lambda entry: entry[0])
        seeded = _track_jaw_seed(pixels, state, start, f, baseline, sigma)
        if np.max(np.abs(seeded-state)) > .45:
            alternate = _track_fit(pixels, seeded, start, base, rhs, f, baseline, sigma,
                                   [-9., -6., 8., 6., 5.5, 5.5])
            if alternate[1] < cost:
                state, _, residual, weights = alternate
        # Consistent residuals along a track can indicate a displaced detection
        # even when individual observations are near the inlier threshold.
        valid = (np.abs(residual).max(axis=-1) < 1e6)
        support = gaussian_filter1d((weights*valid), 3., axis=0)
        average = gaussian_filter1d(residual*weights[..., None]*valid[..., None], 3., axis=0)
        mean = average / np.maximum(support[..., None], .05)
        disagreement = np.linalg.norm(mean, axis=-1)*np.sqrt(support)
        reject = 1 / (1. + (disagreement/1.15)**6)
        state, _, _, _ = _track_fit(pixels, state, start, base, rhs, f, baseline, sigma,
                                    [6., 6., 6.], reject)
    return _track_physical(state[start:start+t])
