"""Independent 4D cerebral rotational DSA phantom & regime generator.

Strictly follows CONTRACT.md physics and interface specifications.
Covers 12 distinct adversarial clinical/physical regimes (10 studies each = 120 studies).
"""
import hashlib
import math
import numpy as np


B_FIXED = 14
L_FIXED = 12
N_FIXED = B_FIXED * L_FIXED
K_FIXED = 10
H_FIXED = 60


REGIME_SPECS = [
    {
        "id": "R01_nominal_dsa",
        "F": 20,
        "arc_deg": (185.0, 210.0),
        "pitch_amp": (0.14, 0.24),
        "noise_sigma": (0.027, 0.034),
        "bg_std": (0.011, 0.015),
        "line_count": (1, 2),
        "line_amp": (0.08, 0.13),
        "motion_amp": (0.55, 0.75),
        "jump_count": (1, 2),
        "r_spread": 0.19,
        "duration": 0.16,
        "delay": 0.11,
        "compact_scale": 1.00,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R02_limited_arc",
        "F": 18,
        "arc_deg": (136.0, 152.0),
        "pitch_amp": (0.14, 0.24),
        "noise_sigma": (0.032, 0.040),
        "bg_std": (0.016, 0.020),
        "line_count": (2, 3),
        "line_amp": (0.08, 0.14),
        "motion_amp": (0.70, 0.90),
        "jump_count": (1, 2),
        "r_spread": 0.22,
        "duration": 0.145,
        "delay": 0.12,
        "compact_scale": 0.98,
        "thin_extra": 3,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": True,
        "nonuniform_time": True,
    },
    {
        "id": "R03_high_noise",
        "F": 20,
        "arc_deg": (178.0, 198.0),
        "pitch_amp": (0.14, 0.24),
        "noise_sigma": (0.042, 0.052),
        "bg_std": (0.012, 0.017),
        "line_count": (2, 3),
        "line_amp": (0.08, 0.14),
        "motion_amp": (0.60, 0.80),
        "jump_count": (1, 2),
        "r_spread": 0.21,
        "duration": 0.165,
        "delay": 0.10,
        "compact_scale": 0.95,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R04_heavy_residual_background",
        "F": 19,
        "arc_deg": (162.0, 182.0),
        "pitch_amp": (0.14, 0.24),
        "noise_sigma": (0.029, 0.036),
        "bg_std": (0.022, 0.028),
        "line_count": (2, 3),
        "line_amp": (0.09, 0.14),
        "motion_amp": (0.70, 0.90),
        "jump_count": (1, 2),
        "r_spread": 0.22,
        "duration": 0.15,
        "delay": 0.12,
        "compact_scale": 0.98,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": True,
        "nonuniform_time": True,
    },
    {
        "id": "R05_abrupt_detector_motion",
        "F": 18,
        "arc_deg": (185.0, 205.0),
        "pitch_amp": (0.14, 0.25),
        "noise_sigma": (0.030, 0.036),
        "bg_std": (0.013, 0.018),
        "line_count": (2, 3),
        "line_amp": (0.08, 0.14),
        "motion_amp": (1.15, 1.40),
        "jump_count": (2, 3),
        "r_spread": 0.20,
        "duration": 0.16,
        "delay": 0.12,
        "compact_scale": 1.00,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R06_narrow_rapid_bolus",
        "F": 19,
        "arc_deg": (175.0, 195.0),
        "pitch_amp": (0.14, 0.24),
        "noise_sigma": (0.027, 0.034),
        "bg_std": (0.011, 0.016),
        "line_count": (1, 2),
        "line_amp": (0.08, 0.13),
        "motion_amp": (0.60, 0.80),
        "jump_count": (1, 2),
        "r_spread": 0.19,
        "duration": 0.115,
        "delay": 0.11,
        "compact_scale": 0.96,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R07_wide_vessel_heterogeneity",
        "F": 18,
        "arc_deg": (152.0, 170.0),
        "pitch_amp": (0.14, 0.25),
        "noise_sigma": (0.032, 0.039),
        "bg_std": (0.014, 0.019),
        "line_count": (2, 3),
        "line_amp": (0.08, 0.14),
        "motion_amp": (0.65, 0.85),
        "jump_count": (1, 2),
        "r_spread": 0.32,
        "duration": 0.165,
        "delay": 0.13,
        "compact_scale": 0.98,
        "thin_extra": 3,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": True,
        "nonuniform_time": True,
    },
    {
        "id": "R08_sparse_views_15",
        "F": 15,
        "arc_deg": (182.0, 202.0),
        "pitch_amp": (0.14, 0.25),
        "noise_sigma": (0.028, 0.035),
        "bg_std": (0.011, 0.016),
        "line_count": (2, 3),
        "line_amp": (0.08, 0.14),
        "motion_amp": (0.70, 0.90),
        "jump_count": (1, 2),
        "r_spread": 0.21,
        "duration": 0.15,
        "delay": 0.12,
        "compact_scale": 0.98,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R09_dense_overlapping_junctions",
        "F": 19,
        "arc_deg": (165.0, 185.0),
        "pitch_amp": (0.15, 0.26),
        "noise_sigma": (0.030, 0.037),
        "bg_std": (0.013, 0.018),
        "line_count": (1, 2),
        "line_amp": (0.08, 0.14),
        "motion_amp": (0.60, 0.80),
        "jump_count": (1, 2),
        "r_spread": 0.20,
        "duration": 0.16,
        "delay": 0.10,
        "compact_scale": 0.72,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R10_strong_line_artifacts",
        "F": 19,
        "arc_deg": (180.0, 200.0),
        "pitch_amp": (0.14, 0.24),
        "noise_sigma": (0.028, 0.034),
        "bg_std": (0.014, 0.018),
        "line_count": (4, 5),
        "line_amp": (0.08, 0.125),
        "motion_amp": (0.60, 0.80),
        "jump_count": (1, 2),
        "r_spread": 0.20,
        "duration": 0.16,
        "delay": 0.12,
        "compact_scale": 0.96,
        "thin_extra": 2,
        "focal_attenuation_branches": 2,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R11_heterogeneous_transit_attenuation",
        "F": 20,
        "arc_deg": (175.0, 195.0),
        "pitch_amp": (0.14, 0.25),
        "noise_sigma": (0.028, 0.035),
        "bg_std": (0.013, 0.018),
        "line_count": (2, 3),
        "line_amp": (0.08, 0.14),
        "motion_amp": (0.75, 0.95),
        "jump_count": (1, 2),
        "r_spread": 0.19,
        "duration": 0.15,
        "delay": 0.18,
        "compact_scale": 0.90,
        "thin_extra": 3,
        "focal_attenuation_branches": 4,
        "unnormalized_quat": False,
        "nonuniform_time": True,
    },
    {
        "id": "R12_sparse_views_17_combined_stress",
        "F": 17,
        "arc_deg": (146.0, 162.0),
        "pitch_amp": (0.15, 0.26),
        "noise_sigma": (0.031, 0.039),
        "bg_std": (0.016, 0.020),
        "line_count": (2, 4),
        "line_amp": (0.08, 0.125),
        "motion_amp": (0.80, 1.00),
        "jump_count": (1, 2),
        "r_spread": 0.25,
        "duration": 0.14,
        "delay": 0.14,
        "compact_scale": 0.88,
        "thin_extra": 2,
        "focal_attenuation_branches": 3,
        "unnormalized_quat": True,
        "nonuniform_time": True,
    },
]


def _seed_for(tag: str, regime_idx: int, study_idx: int) -> int:
    h = hashlib.sha256(f"bme254-roleb-v2|{tag}|{regime_idx}|{study_idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def make_camera(azimuth: float, pitch: float, z_dist: float, focal: float) -> np.ndarray:
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    cb, sb = math.cos(pitch), math.sin(pitch)
    C = np.zeros((4, 4), dtype=np.float64)
    C[0, 0] = ca
    C[0, 1] = -sa
    C[1, 0] = sb * sa
    C[1, 1] = sb * ca
    C[1, 2] = -cb
    C[2, 0] = cb * sa
    C[2, 1] = cb * ca
    C[2, 2] = sb
    C[2, 3] = z_dist
    C[3, 0] = focal
    return C


def grading_cameras() -> tuple[np.ndarray, np.ndarray]:
    j = np.arange(14, dtype=np.float64)
    times = (j + 0.5) / 14.0
    cams = np.empty((14, 4, 4), dtype=np.float64)
    for idx, t in enumerate(times):
        a = 2.3 - 4.6 * float(t)
        b = 0.24 * math.cos(7.0 * float(t))
        cams[idx] = make_camera(a, b, 150.0, 150.0)
    return cams, times


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert proper 3x3 rotation matrix to scalar-first unit quaternion [w, x, y, z]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _cubic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, s: np.ndarray) -> np.ndarray:
    u = 1.0 - s
    return (
        (u ** 3)[:, None] * p0
        + (3.0 * (u ** 2) * s)[:, None] * p1
        + (3.0 * u * (s ** 2))[:, None] * p2
        + (s ** 3)[:, None] * p3
    )


def _generate_vascular_tree(rng: np.random.Generator, spec: dict):
    """Build independent B=14 segment 3D cerebral arterial tree with L=12 primitives each."""
    B, L = B_FIXED, L_FIXED
    compact = float(spec["compact_scale"])

    # Coincident junctions at bifurcations/trifurcations and side branches
    parents = [
        (-1, -1),    # 0: left ICA feeder
        (-1, -1),    # 1: right ICA feeder
        (-1, -1),    # 2: basilar feeder
        (0, L - 1),  # 3: L-M1
        (0, L - 1),  # 4: L-A1 (coincident junction with 3 and tip of 0)
        (1, L - 1),  # 5: R-M1
        (1, L - 1),  # 6: R-A1
        (2, L - 1),  # 7: L-P1
        (2, L - 1),  # 8: R-P1
        (3, L - 1),  # 9: L-M2 superior
        (3, 8),      # 10: L-M2 temporal side branch
        (5, L - 1),  # 11: R-M2 superior
        (4, L - 1),  # 12: pericallosal distal
        (7, 7),      # 13: posterior cortical/perforator
    ]
    depth = [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]

    base_dirs = [
        np.array([-0.15,  0.10,  0.98]),
        np.array([ 0.18,  0.08,  0.98]),
        np.array([ 0.00, -0.22,  0.97]),
        np.array([-0.88,  0.22,  0.42]),
        np.array([-0.15,  0.82,  0.55]),
        np.array([ 0.88,  0.20,  0.42]),
        np.array([ 0.15,  0.80,  0.58]),
        np.array([-0.62, -0.68,  0.38]),
        np.array([ 0.62, -0.68,  0.38]),
        np.array([-0.68,  0.45,  0.58]),
        np.array([-0.65, -0.45,  0.60]),
        np.array([ 0.68,  0.42,  0.60]),
        np.array([ 0.08,  0.65,  0.75]),
        np.array([-0.45, -0.60,  0.65]),
    ]

    # Random slight 3D anatomical tilt (yaw/roll) to break axis alignment
    yaw = rng.uniform(-math.pi, math.pi)
    roll = rng.uniform(-0.22, 0.22)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    R_roll = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    global_rot = R_roll @ R_yaw

    s_grid = np.linspace(0.0, 1.0, L)
    branch_pts = []
    branch_tangents = []

    for b in range(B):
        par, jidx = parents[b]
        if par == -1:
            if b == 0:
                p0 = np.array([-7.5,  2.0, -16.5]) * compact + rng.normal(0.0, 1.1, 3)
            elif b == 1:
                p0 = np.array([ 7.5,  2.0, -16.5]) * compact + rng.normal(0.0, 1.1, 3)
            else:
                p0 = np.array([ 0.0, -8.5, -16.0]) * compact + rng.normal(0.0, 1.1, 3)
            seg_len = rng.uniform(13.0, 16.5) * compact
        else:
            p0 = branch_pts[par][jidx].copy()
            seg_len = rng.uniform(11.0, 15.0) * compact

        d_raw = base_dirs[b] + rng.normal(0.0, 0.24, 3)
        if np.linalg.norm(p0) > 13.5:
            d_raw = d_raw - 0.30 * (p0 / np.linalg.norm(p0))
        d_hat = _normalize(d_raw)

        tmp = np.array([1.0, 0.0, 0.0]) if abs(d_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_orth = _normalize(np.cross(d_hat, tmp))
        v_orth = _normalize(np.cross(d_hat, u_orth))

        c1 = rng.uniform(-0.28, 0.28) * seg_len
        c2 = rng.uniform(-0.28, 0.28) * seg_len
        c3 = rng.uniform(-0.28, 0.28) * seg_len
        c4 = rng.uniform(-0.28, 0.28) * seg_len

        p3 = p0 + seg_len * d_hat + 0.12 * seg_len * (rng.uniform(-1, 1) * u_orth + rng.uniform(-1, 1) * v_orth)
        norm_p3 = float(np.linalg.norm(p3))
        max_rad = 20.5 * max(compact, 0.85)
        if norm_p3 > max_rad:
            p3 = p3 * (max_rad / norm_p3)
        p1 = p0 + (1.0 / 3.0) * (p3 - p0) + c1 * u_orth + c2 * v_orth
        p2 = p0 + (2.0 / 3.0) * (p3 - p0) + c3 * u_orth + c4 * v_orth

        pts = _cubic_bezier(p0, p1, p2, p3, s_grid)
        for l_idx in range(1, L):
            r_norm = float(np.linalg.norm(pts[l_idx]))
            if r_norm > 21.0:
                pts[l_idx] *= 21.0 / r_norm

        tangs = np.empty_like(pts)
        tangs[0] = pts[1] - pts[0]
        tangs[-1] = pts[-1] - pts[-2]
        tangs[1:-1] = 0.5 * (pts[2:] - pts[:-2])
        for l_idx in range(L):
            tangs[l_idx] = _normalize(tangs[l_idx])

        branch_pts.append(pts)
        branch_tangents.append(tangs)

    all_pts = np.vstack(branch_pts) @ global_rot.T
    center_shift = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    all_pts = all_pts - 0.55 * center_shift
    max_r = float(np.max(np.linalg.norm(all_pts, axis=1)))
    if max_r > 21.0:
        all_pts *= 21.0 / max_r

    all_tangs = np.vstack(branch_tangents) @ global_rot.T
    all_tangs /= np.linalg.norm(all_tangs, axis=1, keepdims=True)

    quats = np.empty((N_FIXED, 4), dtype=np.float64)
    for b in range(B):
        t0 = all_tangs[b * L]
        ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        n_vec = _normalize(np.cross(t0, ref))
        for l_idx in range(L):
            idx = b * L + l_idx
            e0 = all_tangs[idx]
            n_proj = n_vec - float(np.dot(n_vec, e0)) * e0
            if float(np.linalg.norm(n_proj)) < 1e-6:
                ref = np.array([0.0, 1.0, 0.0]) if abs(e0[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
                n_proj = np.cross(e0, ref)
            e1 = _normalize(n_proj)
            e2 = _normalize(np.cross(e0, e1))
            n_vec = e1
            Rmat = np.column_stack([e0, e1, e2])
            q = rotmat_to_quat(Rmat)
            if spec["unnormalized_quat"] and rng.random() < 0.45:
                q = q * rng.uniform(0.55, 2.3) * (1.0 if rng.random() < 0.5 else -1.0)
            quats[idx] = q

    scales = np.empty((N_FIXED, 3), dtype=np.float64)
    branch_arr = np.repeat(np.arange(B, dtype=np.int64), L)

    # Make depth 2 branches always thin (< 0.75 mm), plus several depth 1 branches
    extra_thin = set(rng.choice([3, 4, 5, 6, 7, 8], size=min(int(spec["thin_extra"]) + 2, 6), replace=False).tolist())

    for b in range(B):
        pts_b = all_pts[b * L:(b + 1) * L]
        step_dists = np.linalg.norm(np.diff(pts_b, axis=0), axis=1)
        mean_step = float(np.mean(step_dists))
        if depth[b] == 0:
            r_nom = rng.uniform(0.84, 1.12)
        elif depth[b] == 1:
            if b in extra_thin:
                r_nom = rng.uniform(0.46, 0.70)
            else:
                r_nom = rng.uniform(0.76, 0.94)
        else:
            r_nom = rng.uniform(0.42, 0.68)

        ecc = rng.uniform(0.95, 1.05)
        for l_idx in range(L):
            idx = b * L + l_idx
            scales[idx, 0] = float(np.clip(0.58 * mean_step, 0.66, 1.28))
            scales[idx, 1] = r_nom
            scales[idx, 2] = r_nom * ecc

    base = np.full(N_FIXED, 0.018, dtype=np.float64)
    return all_pts, quats, scales, branch_arr, base, parents, depth


def _generate_bolus_dynamics(rng: np.random.Generator, spec: dict, parents, depth):
    """Generate diverse smooth hemodynamic curves (log-normal + skewed bells) per branch."""
    B, L, K = B_FIXED, L_FIXED, K_FIXED
    knots = np.linspace(0.0, 1.0, K, dtype=np.float64)
    P = np.zeros((N_FIXED, K), dtype=np.float64)

    duration = float(spec["duration"])
    delay = float(spec["delay"])
    n_att = int(spec["focal_attenuation_branches"])
    att_branches = set(rng.choice(np.arange(3, B), size=min(n_att, B - 3), replace=False).tolist())

    branch_peak = np.zeros(B, dtype=np.float64)
    for b in range(B):
        if depth[b] == 0:
            branch_peak[b] = rng.uniform(0.24, 0.37)
        elif depth[b] == 1:
            branch_peak[b] = rng.uniform(0.39, 0.61)
        else:
            branch_peak[b] = rng.uniform(0.53, 0.71)

    x_s = np.linspace(0.0, 1.0, L)
    for b in range(B):
        amp_b = rng.uniform(0.33, 0.53) if depth[b] == 0 else rng.uniform(0.20, 0.43)
        delay_b = rng.uniform(0.55, 1.35) * delay
        w_b = duration * rng.uniform(0.84, 1.16)
        ret_a = rng.uniform(0.07, 0.20)
        ret_lag = rng.uniform(2.45, 2.90)

        # Gentle amplitude variation + possible focal stenosis/attenuation
        amp_prof = amp_b * (1.0 + rng.uniform(-0.15, 0.15) * np.sin(5.0 * x_s + rng.uniform(0.0, 6.28)))
        if b in att_branches:
            xc = rng.uniform(0.22, 0.78)
            att_d = rng.uniform(0.28, 0.56)
            amp_prof *= 1.0 - att_d * np.exp(-((x_s - xc) / 0.15) ** 2)

        # Mix realistic smooth hemodynamic pulse shapes across branches:
        # ~21% smooth log-normal (sigma=0.19..0.24), ~79% varied asymmetric bell
        use_lognorm = (b % 5 == 0)
        skew_r = rng.uniform(1.10, 1.30)
        skew_l = rng.uniform(0.84, 0.93)
        s_ln = rng.uniform(0.19, 0.24)

        for l_idx in range(L):
            frac = x_s[l_idx]
            loc = branch_peak[b] + frac * delay_b
            w = w_b * (1.0 + 0.14 * frac)
            if use_lognorm:
                shift = w / s_ln
                t0 = loc - shift
                tau = np.maximum(knots - t0, 1e-9)
                mu_ln = math.log(shift) + s_ln * s_ln
                c = np.where(knots > t0, np.exp(-0.5 * ((np.log(tau) - mu_ln) / s_ln) ** 2), 0.0)
                c /= max(float(np.max(c)), 1e-9)
                ret = ret_a * np.exp(-0.5 * ((knots - (loc + ret_lag * w)) / (1.35 * w)) ** 2)
            else:
                d = (knots - loc) / w
                c = np.exp(-0.5 * (d / np.where(d > 0.0, skew_r, skew_l)) ** 2)
                ret = ret_a * np.exp(-0.28 * (d - ret_lag) ** 2)
            P[b * L + l_idx] = np.clip(amp_prof[l_idx] * (c + ret), 0.0, 0.76)

    return P, knots


def _generate_acquisition(rng: np.random.Generator, spec: dict):
    """Generate rotational C-arm acquisition times, cameras, and detector shifts D_true."""
    F = int(spec["F"])
    t = np.linspace(0.0, 1.0, F, dtype=np.float64)
    if spec["nonuniform_time"] and F > 2:
        t[1:-1] += rng.uniform(-0.30, 0.30, size=F - 2) / (F - 1)
        t.sort()
        t[0] = 0.0
        t[-1] = 1.0

    sweep_deg = rng.uniform(*spec["arc_deg"])
    sweep_rad = math.radians(sweep_deg)
    direction = 1.0 if rng.random() < 0.5 else -1.0
    a0 = rng.uniform(-math.pi, math.pi)
    p_amp = rng.uniform(*spec["pitch_amp"])
    p_freq = rng.uniform(2.0, 5.0)
    p_phase = rng.uniform(0.0, 2.0 * math.pi)

    z_dist = 150.0
    focal = 150.0

    cams = np.empty((F, 4, 4), dtype=np.float64)
    for f in range(F):
        az = a0 + direction * sweep_rad * (float(t[f]) - 0.5)
        pitch = p_amp * math.sin(p_freq * float(t[f]) + p_phase)
        cams[f] = make_camera(az, pitch, z_dist, focal)

    # Detector translation: smooth drift + random jitter + abrupt multi-frame jump
    motion = rng.uniform(*spec["motion_amp"])
    D = motion * (
        0.55 * np.sin(t[:, None] * rng.uniform(4.5, 11.5, size=(1, 2)) + rng.uniform(0.0, 2.0 * math.pi, size=(1, 2)))
        + rng.normal(0.0, 0.28, size=(F, 2))
    )
    n_jumps = int(rng.integers(spec["jump_count"][0], spec["jump_count"][1] + 1))
    for _ in range(n_jumps):
        jf = int(rng.integers(1, F - 1))
        span = int(rng.integers(1, min(4, F - jf + 1)))
        D[jf:jf + span] += motion * rng.uniform(-0.75, 0.75, size=(1, 2))

    D = np.clip(D, -1.92, 1.92)
    return t, cams, D


def _add_nuisances(rng: np.random.Generator, clean_img: np.ndarray, spec: dict) -> np.ndarray:
    """Add frame-dependent noise, smooth residual background fields, and signed line artifacts."""
    F, H, W = clean_img.shape
    obs = clean_img.copy()

    grid = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    rows_px, cols_px = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )

    sig_lo, sig_hi = spec["noise_sigma"]
    bg_lo, bg_hi = spec["bg_std"]
    lc_lo, lc_hi = spec["line_count"]
    la_lo, la_hi = spec["line_amp"]

    base_bg = rng.normal(0.0, 1.0, size=6)
    for f in range(F):
        # 1. Smooth residual subtraction background field (polynomial + broad Gaussian lobe)
        bg_target_std = rng.uniform(bg_lo, bg_hi)
        c = 0.35 * base_bg + 0.94 * rng.normal(0.0, 1.0, size=6)
        bg = (
            c[0] * 0.45
            + c[1] * 0.60 * xx
            + c[2] * 0.60 * yy
            + c[3] * 0.45 * (xx * xx - 0.33)
            + c[4] * 0.45 * (yy * yy - 0.33)
            + c[5] * 0.50 * (xx * yy)
        )
        gx = rng.uniform(-0.75, 0.75)
        gy = rng.uniform(-0.75, 0.75)
        gs = rng.uniform(0.35, 0.70)
        bg += rng.uniform(-0.9, 0.9) * np.exp(-0.5 * (((xx - gx) ** 2 + (yy - gy) ** 2) / (gs ** 2)))
        bg = bg / (float(np.std(bg)) + 1e-12) * bg_target_std
        obs[f] += bg

        # 2. Signed line/streak artifacts (horizontal/vertical readout + oblique streaks)
        n_lines = int(rng.integers(lc_lo, lc_hi + 1))
        for _ in range(n_lines):
            amp = rng.uniform(la_lo, la_hi) * (1.0 if rng.random() < 0.5 else -1.0)
            mode = int(rng.integers(0, 4))
            if mode == 0:
                r_pos = int(rng.integers(2, H - 2))
                obs[f, r_pos, :] += amp
            elif mode == 1:
                c_pos = int(rng.integers(2, W - 2))
                obs[f, :, c_pos] += amp
            else:
                theta = rng.uniform(0.0, math.pi)
                offset = rng.uniform(-0.38 * H, 0.38 * H)
                dist = (cols_px - 0.5 * (W - 1)) * math.cos(theta) + (rows_px - 0.5 * (H - 1)) * math.sin(theta) - offset
                width_px = rng.uniform(0.45, 0.90)
                obs[f] += amp * np.exp(-0.5 * (dist / width_px) ** 2)

        # 3. Frame-dependent additive Gaussian noise
        sigma_f = rng.uniform(sig_lo, sig_hi)
        obs[f] += rng.normal(0.0, sigma_f, size=(H, W))

    return obs


def generate_study(regime_idx: int, study_idx: int, render_fn) -> tuple[dict, dict]:
    """Generate one independent study (scan, truth) for the given regime and study index."""
    spec = REGIME_SPECS[regime_idx]
    rng = np.random.default_rng(_seed_for(spec["id"], regime_idx, study_idx))

    xyz, rotation, scale, branch, base, parents, depth = _generate_vascular_tree(rng, spec)
    P_true, knots = _generate_bolus_dynamics(rng, spec, parents, depth)
    r_sp = float(spec["r_spread"])
    R_true = (1.0 + rng.uniform(-r_sp, r_sp, size=B_FIXED)).astype(np.float64)
    times, cameras, D_true = _generate_acquisition(rng, spec)

    scan_stub = {
        "xyz": xyz.astype(np.float64),
        "rotation": rotation.astype(np.float64),
        "scale": scale.astype(np.float64),
        "branch": branch.astype(np.int64),
        "base": base.astype(np.float64),
        "knots": knots.astype(np.float64),
        "time": times.astype(np.float64),
        "camera": cameras.astype(np.float64),
    }

    clean_acq = render_fn(scan_stub, P_true, R_true, D_true, cameras, times, H_FIXED)
    obs_img = _add_nuisances(rng, clean_acq, spec)

    scan = dict(scan_stub)
    scan["image"] = obs_img.astype(np.float64)

    truth = {
        "P": P_true.astype(np.float64),
        "R": R_true.astype(np.float64),
        "D": D_true.astype(np.float64),
        "regime_id": spec["id"],
        "F": int(spec["F"]),
    }
    return scan, truth
