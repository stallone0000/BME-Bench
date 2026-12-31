"""Synthetic cerebral rotational DSA study generator (CONTRACT.md)."""
from __future__ import annotations

import ctypes
import math
import numpy as np

# Reference dimensions from CONTRACT.md
B_SEGMENTS = 14
L_PRIMS = 12
N_TOTAL = B_SEGMENTS * L_PRIMS
K_KNOTS = 10
H_SIDE = 60
BASE_OPACITY = 0.018

REGIME_SPECS = [
    ("regime_f20_persistence", 20),
    ("regime_f19_readout_motion", 19),
    ("regime_f18_rapid_mixed_flow", 18),
    ("regime_f17_limited_arc_crowding", 17),
]


def load_render_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.render_stack_f64.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dbl_p, dbl_p, dbl_p, dbl_p, i64_p, dbl_p, dbl_p, dbl_p,
    ]
    lib.render_stack_f64.restype = None
    lib.apply_channel_f64.argtypes = [
        ctypes.c_int, ctypes.c_int,
        dbl_p, dbl_p, dbl_p, dbl_p,
    ]
    lib.apply_channel_f64.restype = None
    return lib


def render_stack(lib, uv, shifts, axial, radial, branch, R, opacities, side):
    uv = np.ascontiguousarray(uv, dtype=np.float64)
    shifts = np.ascontiguousarray(shifts, dtype=np.float64)
    axial = np.ascontiguousarray(axial, dtype=np.float64)
    radial = np.ascontiguousarray(radial, dtype=np.float64)
    branch = np.ascontiguousarray(branch, dtype=np.int64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    opacities = np.ascontiguousarray(opacities, dtype=np.float64)
    F, N = opacities.shape
    out = np.empty((F, side, side), dtype=np.float64)
    lib.render_stack_f64(
        F, N, side,
        uv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        shifts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        axial.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        radial.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        branch.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        R.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        opacities.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def apply_channel(lib, clean_I, a, b):
    clean_I = np.ascontiguousarray(clean_I, dtype=np.float64)
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    F, H, _ = clean_I.shape
    out = np.empty((F, H, H), dtype=np.float64)
    lib.apply_channel_f64(
        F, H,
        clean_I.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def make_camera(azimuth: float, pitch: float, z_iso: float = 150.0, focal: float = 150.0) -> np.ndarray:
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
    C[2, 3] = z_iso
    C[3, 0] = focal
    return C


def grading_cameras_and_times():
    times = np.array([(j + 0.5) / 14.0 for j in range(14)], dtype=np.float64)
    cams = np.empty((14, 4, 4), dtype=np.float64)
    for j, t in enumerate(times):
        a = 2.3 - 4.6 * t
        b = 0.24 * math.cos(7.0 * t)
        cams[j] = make_camera(a, b, 150.0, 150.0)
    return cams, times


def _rotmat_to_quat(M: np.ndarray) -> np.ndarray:
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s
        y = (M[0, 2] - M[2, 0]) / s
        z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = 2.0 * math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
        w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s
        y = (M[0, 1] + M[1, 0]) / s
        z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = 2.0 * math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
        w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s
        y = 0.25 * s
        z = (M[1, 2] + M[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
        w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s
        y = (M[1, 2] + M[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def _random_rotation_3d(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    q = np.array([
        math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2),
        math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2),
        math.sqrt(u1) * math.sin(2.0 * math.pi * u3),
        math.sqrt(u1) * math.cos(2.0 * math.pi * u3),
    ], dtype=np.float64)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _sample_vessel_tree(rng: np.random.Generator, crowded: bool):
    """Build a 3D cerebral arterial tree with physiological lengths (ds ~ 1.3-1.9 mm) and coincident junctions."""
    # Topology: 2 main proximal feeding trunks splitting into 4 primary and 8 cortical/distal segments.
    parents = [-1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    gen = [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2]

    # Coincident bifurcation junctions (child l=0 coincides with parent l=11)
    coincident = [False, False, True, True, True, True, True, True, True, True, True, True, True, True]

    # Target endpoints inside the cortical sphere with realistic 3D vessel crossings & overlap
    s_grid = np.linspace(0.0, 1.0, L_PRIMS)
    shell = 17.6 if crowded else 19.2
    y_comp = 0.68 if crowded else 0.85

    # Anchor waypoints (start for roots, target endpoints for each branch)
    root0 = np.array([rng.uniform(1.0, 2.8), rng.uniform(-1.8, 1.8) * y_comp, rng.uniform(-15.0, -12.0)])
    root1 = np.array([rng.uniform(-2.8, -1.0), rng.uniform(-1.8, 1.8) * y_comp, rng.uniform(-15.0, -12.0)])

    targets = [
        np.array([4.8, 2.2 * y_comp, -1.8]),
        np.array([-4.8, -2.2 * y_comp, -1.8]),
        np.array([12.0, 8.2 * y_comp, 6.8]),
        np.array([10.5, -9.2 * y_comp, 6.4]),
        np.array([-12.0, 8.2 * y_comp, 6.8]),
        np.array([-10.5, -9.2 * y_comp, 6.4]),
        np.array([1.8, 13.5 * y_comp, 11.2]),
        np.array([13.8, 1.8 * y_comp, -8.5]),
        np.array([1.5, -13.8 * y_comp, 11.2]),
        np.array([13.0, -3.2 * y_comp, -8.5]),
        np.array([-1.8, 13.5 * y_comp, 11.2]),
        np.array([-13.8, 1.8 * y_comp, -8.5]),
        np.array([-1.5, -13.8 * y_comp, 11.2]),
        np.array([-13.0, -3.2 * y_comp, -8.5]),
    ]

    # Choose 5-6 distal/secondary segments to be thin (< 0.75 mm)
    thin_set = set(rng.choice(np.arange(4, B_SEGMENTS), size=int(rng.integers(5, 7)), replace=False).tolist())

    xyz_list = []
    tan_list = []
    scale_list = []
    seg_end = {}

    for b in range(B_SEGMENTS):
        p = parents[b]
        p0 = (root0 if b == 0 else root1).copy() if p == -1 else seg_end[p].copy()
        jitter = 1.8 if crowded else 2.6
        p3 = targets[b] + rng.normal(0.0, jitter, size=3)
        p3[1] *= (0.85 if crowded else 1.0)
        r3 = float(np.linalg.norm(p3))
        if r3 > shell:
            p3 *= (shell / r3)

        # Ensure chord length is at least 12 mm
        chord = p3 - p0
        clen = float(np.linalg.norm(chord))
        if clen < 12.0:
            cdir = chord / max(clen, 1e-6)
            p3 = p0 + 12.5 * cdir
            r3 = float(np.linalg.norm(p3))
            if r3 > shell:
                p3 *= (shell / r3)
            chord = p3 - p0
            clen = float(np.linalg.norm(chord))

        cdir = chord / max(clen, 1e-6)
        ortho1 = np.cross(cdir, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(ortho1) < 1e-3:
            ortho1 = np.cross(cdir, np.array([1.0, 0.0, 0.0]))
        ortho1 /= np.linalg.norm(ortho1)
        ortho2 = np.cross(cdir, ortho1)

        bow1 = rng.uniform(-0.22, 0.22) * clen
        bow2 = rng.uniform(-0.22, 0.22) * clen
        bow3 = rng.uniform(-0.20, 0.20) * clen
        bow4 = rng.uniform(-0.20, 0.20) * clen
        p1 = p0 + (1.0 / 3.0) * chord + bow1 * ortho1 + bow2 * ortho2
        p2 = p0 + (2.0 / 3.0) * chord + bow3 * ortho1 + bow4 * ortho2
        for ctrl in (p1, p2):
            rc = float(np.linalg.norm(ctrl))
            if rc > shell:
                ctrl *= (shell / rc)

        pts = np.empty((L_PRIMS, 3), dtype=np.float64)
        tans = np.empty((L_PRIMS, 3), dtype=np.float64)
        for idx, u in enumerate(s_grid):
            um = 1.0 - u
            pts[idx] = (
                (um ** 3) * p0
                + 3.0 * (um ** 2) * u * p1
                + 3.0 * um * (u ** 2) * p2
                + (u ** 3) * p3
            )
            dt = (
                3.0 * (um ** 2) * (p1 - p0)
                + 6.0 * um * u * (p2 - p1)
                + 3.0 * (u ** 2) * (p3 - p2)
            )
            tans[idx] = dt / max(float(np.linalg.norm(dt)), 1e-9)

        seg_end[b] = pts[-1].copy()
        ds = float(np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

        if gen[b] == 0:
            r0 = rng.uniform(0.80, 1.00)
        elif gen[b] == 1:
            r0 = rng.uniform(0.70, 0.88) if b not in thin_set else rng.uniform(0.48, 0.64)
        elif b in thin_set:
            r0 = rng.uniform(0.40, 0.60)
        else:
            r0 = rng.uniform(0.68, 0.84)
        taper = rng.uniform(0.86, 0.96)
        r_prof = r0 * (1.0 - (1.0 - taper) * s_grid)
        ellip = rng.uniform(0.92, 1.08, size=L_PRIMS)
        s_ax = np.full(L_PRIMS, ds * rng.uniform(0.70, 0.86), dtype=np.float64)
        scales = np.column_stack([s_ax, r_prof, r_prof * ellip])

        xyz_list.append(pts)
        tan_list.append(tans)
        scale_list.append(scales)

    xyz = np.vstack(xyz_list)
    tans_all = np.vstack(tan_list)
    scale = np.vstack(scale_list)

    # Center at isocenter
    center = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))
    xyz = xyz - center
    max_r = float(np.max(np.linalg.norm(xyz, axis=1)))
    cap_r = 19.2 if crowded else 21.5
    if max_r > cap_r:
        fac = cap_r / max_r
        xyz *= fac
        scale[:, 0] *= fac

    # Global random 3D rotation
    G = _random_rotation_3d(rng)
    xyz = xyz @ G.T
    tans_all = tans_all @ G.T

    quats = np.empty((N_TOTAL, 4), dtype=np.float64)
    for b in range(B_SEGMENTS):
        bi = b * L_PRIMS
        e0 = tans_all[bi] / np.linalg.norm(tans_all[bi])
        ref = np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(e0, ref)
        e1 /= np.linalg.norm(e1)
        for l in range(L_PRIMS):
            i = bi + l
            e0 = tans_all[i] / np.linalg.norm(tans_all[i])
            e1 = e1 - np.dot(e1, e0) * e0
            n1 = np.linalg.norm(e1)
            if n1 < 1e-6:
                ref = np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
                e1 = np.cross(e0, ref)
                n1 = np.linalg.norm(e1)
            e1 /= n1
            e2 = np.cross(e0, e1)
            q = _rotmat_to_quat(np.column_stack([e0, e1, e2]))
            if rng.random() < 0.25:
                q = q * rng.uniform(0.75, 1.35)
            quats[i] = q

    branch = np.repeat(np.arange(B_SEGMENTS, dtype=np.int64), L_PRIMS)
    base = np.full(N_TOTAL, BASE_OPACITY, dtype=np.float64)
    return xyz, quats, scale, branch, base, parents, gen, coincident


def _eval_bolus_pulse(t: np.ndarray, t_peak: float, sigma_rise: float, asym: float, mode: str) -> np.ndarray:
    """Physically smooth, Nyquist-resolved asymmetric or log-normal bolus with clean pre-arrival zero."""
    if mode == "lognormal":
        s = max(0.32, min(0.52, 0.33 * asym))
        shift = sigma_rise / s
        t0 = t_peak - shift
        u = t - t0
        out = np.zeros_like(t, dtype=np.float64)
        m = u > 1e-6
        if np.any(m):
            z = np.log(u[m] / shift) / s
            out[m] = np.exp(-0.5 * z * z)
        return np.where(out < 0.008, 0.0, out)
    dt = t - t_peak
    sig = np.where(dt < 0.0, sigma_rise, sigma_rise * asym)
    val = np.exp(-0.5 * (dt / np.maximum(sig, 0.05)) ** 2)
    return np.where(val < 0.008, 0.0, val)


def _sample_bolus_dynamics(
    rng: np.random.Generator,
    parents: list[int],
    gen: list[int],
    coincident: list[bool],
    regime_F: int,
) -> np.ndarray:
    """Synthesize P[N, K] with physically continuous junctions, transit delay, dispersion,
    focal attenuation, recirculation, and distal collateral retrograde filling."""
    knots = np.linspace(0.0, 1.0, K_KNOTS)
    P = np.zeros((N_TOTAL, K_KNOTS), dtype=np.float64)
    rapid = (regime_F == 18)

    # Propagate peak times, dispersion, and base contrast concentration smoothly across bifurcations
    tp_prox = np.zeros(B_SEGMENTS, dtype=np.float64)
    tp_dist = np.zeros(B_SEGMENTS, dtype=np.float64)
    sig_prox = np.zeros(B_SEGMENTS, dtype=np.float64)
    sig_dist = np.zeros(B_SEGMENTS, dtype=np.float64)
    amp_prox = np.zeros(B_SEGMENTS, dtype=np.float64)
    amp_dist = np.zeros(B_SEGMENTS, dtype=np.float64)

    root_tp0 = rng.uniform(0.24, 0.33)
    root_tp1 = root_tp0 + rng.uniform(-0.04, 0.07)
    base_sig = rng.uniform(0.082, 0.110) if rapid else rng.uniform(0.096, 0.128)

    for b in range(B_SEGMENTS):
        p = parents[b]
        if p == -1:
            tp_prox[b] = root_tp0 if b == 0 else root_tp1
            sig_prox[b] = base_sig * rng.uniform(0.95, 1.05)
            amp_prox[b] = rng.uniform(0.32, 0.44)
        else:
            tp_prox[b] = tp_dist[p]
            sig_prox[b] = sig_dist[p]
            amp_prox[b] = amp_dist[p]
        seg_delay = rng.uniform(0.065, 0.135) if rapid else rng.uniform(0.075, 0.145)
        tp_dist[b] = tp_prox[b] + seg_delay
        sig_dist[b] = sig_prox[b] * rng.uniform(1.03, 1.12)
        amp_dist[b] = amp_prox[b] * rng.uniform(0.82, 1.00)

    # Distal collateral retrograde supply (concentrated on distal generation-2 branches)
    n_coll = int(rng.integers(5, 8)) if rapid else int(rng.integers(2, 5))
    coll_branches = set(rng.choice(np.arange(6, B_SEGMENTS), size=n_coll, replace=False).tolist())

    # Focal attenuation (localized stenotic dip strictly interior to branch, preserving junction continuity!)
    n_focal = int(rng.integers(2, 4))
    focal_branches = set(rng.choice(np.arange(2, B_SEGMENTS), size=n_focal, replace=False).tolist())

    # Late-filling distal branches whose pulse extends beyond t=1.0
    late_candidates = [b for b in range(6, B_SEGMENTS) if b not in coll_branches]
    late_branches = set(rng.choice(late_candidates, size=min(2, len(late_candidates)), replace=False).tolist()) if late_candidates else set()

    s_grid = np.linspace(0.0, 1.0, L_PRIMS)
    branch_asym = np.zeros(B_SEGMENTS, dtype=np.float64)
    branch_mode = [""] * B_SEGMENTS
    branch_rec_amp = np.zeros(B_SEGMENTS, dtype=np.float64)
    branch_rec_lag = np.zeros(B_SEGMENTS, dtype=np.float64)

    for b in range(B_SEGMENTS):
        p = parents[b]
        if p == -1:
            branch_asym[b] = rng.uniform(1.25, 1.58)
            branch_mode[b] = "lognormal" if (rng.random() < 0.5) else "asym_gauss"
            branch_rec_amp[b] = rng.uniform(0.11, 0.22)
            branch_rec_lag[b] = rng.uniform(0.35, 0.48)
        else:
            # Inherit smoothly from parent at junction so coincident primitives are physically identical
            branch_asym[b] = branch_asym[p]
            branch_mode[b] = branch_mode[p]
            branch_rec_amp[b] = branch_rec_amp[p]
            branch_rec_lag[b] = branch_rec_lag[p]

    for b in range(B_SEGMENTS):
        tpp, tpd = tp_prox[b], tp_dist[b]
        if b in late_branches:
            # Slow down distal progression so distal end peaks near/past t=1.0 while proximal end matches parent
            tpd = min(1.06, tpp + rng.uniform(0.28, 0.46))

        asym = branch_asym[b]
        mode = branch_mode[b]
        rec_a = branch_rec_amp[b]
        rec_l = branch_rec_lag[b]

        # Local amplitude profile that equals 1.0 at u=0 (exact junction continuity)
        local_mod = 1.0 + rng.uniform(-0.08, 0.08) * np.sin(math.pi * s_grid)
        if b in focal_branches:
            fc = rng.uniform(0.38, 0.72)
            fs = rng.uniform(0.11, 0.18)
            fd = rng.uniform(0.26, 0.48)
            # Zero at u=0 via window u^2/(u^2+0.02)
            win = (s_grid * s_grid) / (s_grid * s_grid + 0.015)
            local_mod *= (1.0 - fd * win * np.exp(-0.5 * ((s_grid - fc) / fs) ** 2))

        has_coll = b in coll_branches
        if has_coll:
            # Collateral enters from distal end (u=1 -> u=0), vanishing smoothly at proximal junction u=0
            coll_dominant = (rng.random() < (0.55 if rapid else 0.40))
            coll_amp = rng.uniform(0.28, 0.45) if coll_dominant else rng.uniform(0.18, 0.34)
            if rng.random() < 0.55:
                t_coll_d = rng.uniform(0.26, 0.66) if rapid else rng.uniform(0.34, 0.76)
            else:
                t_coll_d = np.clip(tpd + rng.uniform(-0.14, 0.22), 0.22, 0.88)
            coll_delay = rng.uniform(0.06, 0.14)
            coll_sig = rng.uniform(0.078, 0.110) if rapid else rng.uniform(0.095, 0.128)
            coll_asym = rng.uniform(1.15, 1.48)
            # Antegrade attenuates smoothly away from junction on collateral-dominant branches
            ant_atten = rng.uniform(0.45, 0.75) if coll_dominant else rng.uniform(0.05, 0.25)
        else:
            ant_atten = 0.0

        for l in range(L_PRIMS):
            u = s_grid[l]
            tp = tpp + u * (tpd - tpp)
            sig_l = sig_prox[b] + u * (sig_dist[b] - sig_prox[b])
            amp_l = (amp_prox[b] + u * (amp_dist[b] - amp_prox[b])) * local_mod[l] * (1.0 - ant_atten * u)
            p1 = _eval_bolus_pulse(knots, tp, sig_l, asym, mode)
            p_rec = rec_a * np.exp(-0.5 * ((knots - (tp + rec_l)) / (1.45 * sig_l)) ** 2)
            p_rec = np.where(p_rec < 1e-3, 0.0, p_rec)
            val = amp_l * (p1 + p_rec)

            if has_coll:
                v = 1.0 - u
                tc = t_coll_d + v * coll_delay
                pc = _eval_bolus_pulse(knots, tc, coll_sig * (1.0 + 0.10 * v), coll_asym, "asym_gauss")
                # Smooth spatial weight: strong at distal end u=1, vanishes cleanly at junction u=0
                coll_w = u ** 1.15
                val = val + coll_amp * coll_w * pc

            P[b * L_PRIMS + l] = val

    return np.clip(P, 0.0, 0.78)


def _sample_switching_rate(rng: np.random.Generator, F: int, stress_high: bool) -> np.ndarray:
    """Piecewise weak/strong response in [0.02, 0.46] with 1-3 abrupt switches, drift, and fluctuation."""
    n_switches = int(rng.integers(2, 4)) if stress_high else int(rng.integers(1, 3))
    possible = np.arange(3, F - 2)
    switches = np.sort(rng.choice(possible, size=min(n_switches, len(possible)), replace=False))
    bounds = [0] + switches.tolist() + [F]

    state_strong = bool(rng.random() < (0.35 if stress_high else 0.40))
    vals = np.empty(F, dtype=np.float64)
    for seg_idx in range(len(bounds) - 1):
        i0, i1 = bounds[seg_idx], bounds[seg_idx + 1]
        if state_strong:
            base_v = rng.uniform(0.34, 0.44) if stress_high else rng.uniform(0.28, 0.42)
        else:
            base_v = rng.uniform(0.025, 0.095) if not stress_high else rng.uniform(0.03, 0.11)
        slope = rng.uniform(-0.006, 0.006)
        for f in range(i0, i1):
            vals[f] = base_v + slope * (f - i0) + rng.normal(0.0, 0.010)
        state_strong = not state_strong

    return np.clip(vals, 0.02, 0.46)


def _sample_shifts(rng: np.random.Generator, F: int, stress_motion: bool) -> np.ndarray:
    """Detector translation D[F, 2] in [-1.85, 1.85] with nonzero start, drift, jitter, and transient jumps."""
    t = np.linspace(0.0, 1.0, F)
    D = np.zeros((F, 2), dtype=np.float64)
    for ax in range(2):
        offset0 = rng.uniform(-0.68, 0.68) if stress_motion else rng.uniform(-0.55, 0.55)
        drift_amp = rng.uniform(0.32, 0.70) if stress_motion else rng.uniform(0.20, 0.48)
        freq = rng.uniform(0.7, 2.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        jitter_sd = rng.uniform(0.05, 0.12) if stress_motion else rng.uniform(0.04, 0.10)
        seq = offset0 + drift_amp * np.sin(2.0 * math.pi * freq * t + phase) + rng.normal(0.0, jitter_sd, size=F)
        n_jumps = int(rng.integers(2, 4)) if stress_motion else int(rng.integers(1, 3))
        jump_idx = rng.choice(np.arange(1, F), size=min(n_jumps, F - 1), replace=False)
        for jf in jump_idx:
            mag = rng.choice([-1.0, 1.0]) * (rng.uniform(0.36, 0.80) if stress_motion else rng.uniform(0.32, 0.72))
            if rng.random() < 0.55:
                dur = int(rng.integers(1, 3))
                seq[jf:min(F, jf + dur)] += mag
            else:
                seq[jf:] += 0.65 * mag
        D[:, ax] = seq
    return np.clip(D, -1.85, 1.85)


def _sample_background(rng: np.random.Generator, F: int, H: int) -> np.ndarray:
    """Smooth residual subtraction fields with low-order trends and broad lobes, std in [0.012, 0.019]."""
    grid = np.linspace(-1.0, 1.0, H)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    pix_y, pix_x = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(H, dtype=np.float64), indexing="ij")
    bg = np.empty((F, H, H), dtype=np.float64)

    c_base = rng.normal(0.0, 1.0, size=6)
    for f in range(F):
        c = 0.65 * c_base + 0.55 * rng.normal(0.0, 1.0, size=6)
        field = (
            c[0]
            + c[1] * xx
            + c[2] * yy
            + c[3] * (xx * xx - 1.0 / 3.0)
            + c[4] * (yy * yy - 1.0 / 3.0)
            + c[5] * xx * yy
        )
        n_lobes = int(rng.integers(2, 5))
        for _ in range(n_lobes):
            cx = rng.uniform(4.0, H - 5.0)
            cy = rng.uniform(4.0, H - 5.0)
            sig = rng.uniform(11.0, 22.0)
            amp = rng.normal(0.0, 1.1)
            field += amp * np.exp(-0.5 * (((pix_x - cx) ** 2 + (pix_y - cy) ** 2) / (sig * sig)))
        std_now = float(np.std(field))
        target_std = rng.uniform(0.012, 0.019)
        if std_now > 1e-12:
            field = (field - np.mean(field)) * (target_std / std_now) + rng.normal(0.0, 0.003)
        bg[f] = field
    return bg


def _sample_streaks(rng: np.random.Generator, F: int, H: int) -> np.ndarray:
    """1 to 3 signed streaks per frame: single row, single col, or oblique Gaussian ridge (0.45-0.90 px), |amp| in [0.065, 0.155]."""
    pix_y, pix_x = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(H, dtype=np.float64), indexing="ij")
    streaks = np.zeros((F, H, H), dtype=np.float64)
    for f in range(F):
        n_s = int(rng.integers(1, 4))
        for _ in range(n_s):
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.065, 0.155))
            kind = int(rng.integers(0, 3))
            if kind == 0:
                r = int(rng.integers(2, H - 2))
                streaks[f, r, :] += amp
            elif kind == 1:
                c = int(rng.integers(2, H - 2))
                streaks[f, :, c] += amp
            else:
                theta = rng.uniform(0.15, math.pi - 0.15)
                cx = rng.uniform(8.0, H - 9.0)
                cy = rng.uniform(8.0, H - 9.0)
                sig = rng.uniform(0.45, 0.90)
                dist = (pix_x - cx) * math.cos(theta) + (pix_y - cy) * math.sin(theta)
                streaks[f] += amp * np.exp(-0.5 * (dist / sig) ** 2)
    return streaks


def _sample_cameras_and_times(rng: np.random.Generator, F: int, limited_arc: bool):
    """Sample strictly increasing exposure times in [0,1] (endpoints included) and rotational cameras."""
    dts = rng.uniform(0.82, 1.20, size=F - 1)
    times = np.concatenate([[0.0], np.cumsum(dts)])
    times /= times[-1]
    times[0] = 0.0
    times[-1] = 1.0

    arc = rng.uniform(2.05, 2.55) if limited_arc else rng.uniform(3.40, 4.15)
    direction = float(rng.choice([-1.0, 1.0]))
    a0 = rng.uniform(-math.pi, math.pi)
    pitch_amp = rng.uniform(0.10, 0.20) if limited_arc else rng.uniform(0.16, 0.26)
    pitch_freq = rng.uniform(1.0, 2.2)
    pitch_phase = rng.uniform(0.0, 2.0 * math.pi)
    z_iso = rng.uniform(148.0, 154.0)
    focal = rng.uniform(148.0, 154.0)

    cams = np.empty((F, 4, 4), dtype=np.float64)
    for f, t in enumerate(times):
        az = a0 + direction * arc * t
        pt = pitch_amp * math.cos(2.0 * math.pi * pitch_freq * t + pitch_phase)
        cams[f] = make_camera(az, pt, z_iso, focal)
    return cams, times


def _sample_flex(rng, F):
    # Independent small corrections to magnification and detector roll, with
    # shared slips superimposed on slow C-arm flex and high frequency jitter.
    u = np.linspace(0., 1., F)[:, None]
    amp = np.array([.036, .059]) * (1.15 if F == 19 else 1.)
    q = rng.uniform(-.55, .55, 2) + np.sin(
        rng.uniform(3., 8., 2)*u + rng.uniform(-np.pi, np.pi, 2))
    q += rng.normal(0., .115, (F, 2))
    for k in rng.choice(np.arange(2,F-1), size=rng.integers(1,4), replace=False):
        q[k:] += rng.choice([-1., 1.], 2)*rng.uniform(.45, 1.15, 2)
    return np.clip(q*amp, [-.075,-.12], [.075,.12])


def _adjust_projection(uv, axial, radial, flex):
    center = (H_SIDE-1)/2
    zoom, turn = flex.T
    mat = np.stack([1+zoom,-turn,turn,1+zoom],axis=-1).reshape(-1,1,2,2)
    mt = mat.swapaxes(-1,-2)
    psf = .3*np.eye(2)
    return (center + (mat @ (uv-center)[...,None])[...,0],
            mat @ (axial-psf) @ mt + psf, mat @ radial @ mt)


def _interleaved(lib, clean, a, b):
    # Each bank has a different serial direction and independent memory.
    # Horizontal reversal commutes with temporal persistence.
    y = apply_channel(lib,clean,a[:,0],b[:,0])
    reflected = apply_channel(lib,clean[:,:,::-1],a[:,1],b[:,1])
    y[:,1::2] = reflected[:,1::2,::-1]
    return y


def generate_study(seed: int, regime_F: int, ref_api, render_lib):
    """Generate one complete synthetic study + ground truth strictly adhering to CONTRACT.md."""
    rng = np.random.Generator(np.random.PCG64(seed))
    crowded = (regime_F == 17)
    limited_arc = (regime_F == 17)
    stress_pers = (regime_F == 20)
    stress_readout_motion = (regime_F == 19)

    grade_cams, _ = grading_cameras_and_times()
    for _attempt in range(16):
        xyz, rotation, scale, branch, base, parents, gen, coincident = _sample_vessel_tree(rng, crowded=crowded)
        cameras, times = _sample_cameras_and_times(rng, regime_F, limited_arc=limited_arc)
        all_cams = np.concatenate([cameras, grade_cams], axis=0)
        W = all_cams[:, :3, :3]
        t_cam = xyz @ W.transpose(0, 2, 1) + all_cams[:, None, :3, 3]
        if float(np.min(t_cam[..., 2])) < 80.0:
            continue
        uv_all = (H_SIDE - 1) / 2.0 + (t_cam[..., :2] / t_cam[..., 2:]) * all_cams[:, None, 3, :1]
        if float(np.min(uv_all)) >= 3.2 and float(np.max(uv_all)) <= H_SIDE - 4.2:
            if int(np.sum(scale[:, 1] < 0.75)) >= 36:
                break

    R_true = rng.uniform(0.65, 1.35, size=B_SEGMENTS).astype(np.float64)
    P_true = _sample_bolus_dynamics(rng, parents, gen, coincident, regime_F)
    D_true = _sample_shifts(rng, regime_F, stress_motion=stress_readout_motion)
    a_true = _sample_switching_rate(rng, regime_F, stress_high=stress_readout_motion)
    b_true = _sample_switching_rate(rng, regime_F, stress_high=stress_pers)

    knots = np.linspace(0.0, 1.0, K_KNOTS, dtype=np.float64)
    scan_stub = dict(
        xyz=xyz,
        rotation=rotation,
        scale=scale,
        branch=branch,
        base=base,
        knots=knots,
        time=times,
        camera=cameras,
        image=np.zeros((regime_F, H_SIDE, H_SIDE), dtype=np.float64),
    )

    pc = ref_api["GaussianModel"](scan_stub)
    pc._time_opacity = P_true.copy()
    uv, axial, radial = ref_api["project"](pc, cameras, H_SIDE)
    opacities = np.vstack([ref_api["opacity_at"](pc, float(t)) for t in times])

    flex = _sample_flex(rng, regime_F)
    uv, axial, radial = _adjust_projection(uv, axial, radial, flex)
    a_true = np.column_stack([a_true, _sample_switching_rate(rng, regime_F, stress_readout_motion)])
    b_true = np.column_stack([b_true, _sample_switching_rate(rng, regime_F, stress_pers)])
    clean_I = render_stack(render_lib, uv, D_true, axial, radial, branch, R_true, opacities, H_SIDE)
    Y = _interleaved(render_lib, clean_I, a_true, b_true)

    bg = _sample_background(rng, regime_F, H_SIDE)
    streaks = _sample_streaks(rng, regime_F, H_SIDE)
    noise_sd = rng.uniform(0.018, 0.026, size=regime_F)
    noise = rng.normal(0.0, 1.0, size=(regime_F, H_SIDE, H_SIDE)) * noise_sd[:, None, None]
    image = (Y + bg + streaks + noise).astype(np.float64)

    scan = dict(
        xyz=xyz,
        rotation=rotation,
        scale=scale,
        branch=branch,
        base=base,
        knots=knots,
        time=times,
        camera=cameras,
        image=image,
    )
    truth = dict(
        P=P_true,
        R=R_true,
        D=D_true,
        flex=flex,
        a=a_true,
        b=b_true,
    )
    return scan, truth


def make_blank_probe() -> dict:
    """Exact blank probe from smoke.py."""
    n = 6
    cam = np.eye(4, dtype=np.float64)
    cam[2, 3] = cam[3, 0] = 100.0
    cam[3, 3] = 0.0
    return dict(
        xyz=np.column_stack([np.arange(n, dtype=np.float64) - 2.5, np.zeros((n, 2), dtype=np.float64)]),
        scale=np.ones((n, 3), dtype=np.float64),
        rotation=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1)),
        branch=np.zeros(n, dtype=np.int64),
        base=np.full(n, 0.018, dtype=np.float64),
        camera=np.tile(cam, (3, 1, 1)),
        time=np.linspace(0.0, 1.0, 3, dtype=np.float64),
        image=np.zeros((3, 16, 16), dtype=np.float64),
        knots=np.linspace(0.0, 1.0, 10, dtype=np.float64),
    )
