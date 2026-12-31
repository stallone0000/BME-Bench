"""Independent 4D cerebral angiography synthetic phantom suite (CONTRACT.md)."""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Problem constants strictly from CONTRACT.md
B_SEGMENTS = 14
L_PRIMS = 12
N_PRIMS = B_SEGMENTS * L_PRIMS  # 168
K_KNOTS = 10
H_SIDE = 60
BASE_OPACITY = 0.018
DETECTOR_VAR = 0.3
STUDIES_PER_REGIME = 48
REGIME_FRAMES = (20, 19, 18, 17)
TOTAL_STUDIES = len(REGIME_FRAMES) * STUDIES_PER_REGIME  # 192

# Independent blind master seed for Round 2 Role B verifier
MASTER_SEED = 2026123102

# 30 exact ceilings from CONTRACT.md
CEILINGS = {
    "Pooled": {
        "View": 0.047187,
        "Thin": 0.10826,
        "Change": 0.23616,
        "Width": 0.025574,
        "Motion": 0.058772,
        "Quiet": 0.009386,
    },
    20: {
        "View": 0.043894,
        "Thin": 0.10183,
        "Change": 0.22394,
        "Width": 0.024361,
        "Motion": 0.058359,
        "Quiet": 0.0089973,
    },
    19: {
        "View": 0.046297,
        "Thin": 0.10685,
        "Change": 0.23362,
        "Width": 0.024482,
        "Motion": 0.063919,
        "Quiet": 0.0093957,
    },
    18: {
        "View": 0.056152,
        "Thin": 0.12803,
        "Change": 0.26714,
        "Width": 0.027375,
        "Motion": 0.061659,
        "Quiet": 0.010217,
    },
    17: {
        "View": 0.049712,
        "Thin": 0.11178,
        "Change": 0.2522,
        "Width": 0.028012,
        "Motion": 0.059159,
        "Quiet": 0.0099666,
    },
}

METRICS = ("View", "Thin", "Change", "Width", "Motion", "Quiet")


class FastSplatter:
    """Compiled exact float64 Gaussian splatting renderer."""

    def __init__(self, work_dir: str):
        cpp_path = Path(__file__).resolve().parent / "fast_splat.cpp"
        so_path = os.path.join(work_dir, "libfast_splat.so")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c++17",
                str(cpp_path),
                "-o",
                so_path,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._lib = ctypes.CDLL(so_path)
        self._lib.splat_frames_f64.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.splat_frames_f64.restype = None

    def render(
        self,
        center: np.ndarray,
        cov: np.ndarray,
        opacity: np.ndarray,
        side: int = H_SIDE,
    ) -> np.ndarray:
        c = np.ascontiguousarray(center, dtype=np.float64)
        v = np.ascontiguousarray(cov, dtype=np.float64)
        o = np.ascontiguousarray(opacity, dtype=np.float64)
        F, N = o.shape
        out = np.empty((F, side, side), dtype=np.float64)
        self._lib.splat_frames_f64(
            F,
            N,
            side,
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out


def build_grading_cameras() -> Tuple[np.ndarray, np.ndarray]:
    """Return 14 grading times and packed (14, 4, 4) cameras per CONTRACT.md."""
    j = np.arange(14, dtype=np.float64)
    t = (j + 0.5) / 14.0
    a = 2.3 - 4.6 * t
    b = 0.24 * np.cos(7.0 * t)
    cams = np.zeros((14, 4, 4), dtype=np.float64)
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cams[:, 0, 0] = ca
    cams[:, 0, 1] = -sa
    cams[:, 1, 0] = sb * sa
    cams[:, 1, 1] = sb * ca
    cams[:, 1, 2] = -cb
    cams[:, 2, 0] = cb * sa
    cams[:, 2, 1] = cb * ca
    cams[:, 2, 2] = sb
    cams[:, 2, 3] = 150.0
    cams[:, 3, 0] = 150.0
    return t, cams


def pack_orbit_camera(az: float, pitch: float, roll: float, dist: float, focal: float) -> np.ndarray:
    """Build packed (4, 4) camera from azimuth, pitch, mild gantry roll, distance, focal."""
    ca, sa = math.cos(az), math.sin(az)
    cb, sb = math.cos(pitch), math.sin(pitch)
    W0 = np.array(
        [
            [ca, -sa, 0.0],
            [sb * sa, sb * ca, -cb],
            [cb * sa, cb * ca, sb],
        ],
        dtype=np.float64,
    )
    cr, sr = math.cos(roll), math.sin(roll)
    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    W = Rz @ W0
    C = np.zeros((4, 4), dtype=np.float64)
    C[:3, :3] = W
    C[2, 3] = dist
    C[3, 0] = focal
    return C


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to scalar-first unit quaternion."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def _orthonormal_frame(tangent: np.ndarray, ref_vec: np.ndarray) -> np.ndarray:
    e0 = tangent / max(np.linalg.norm(tangent), 1e-12)
    proj = ref_vec - np.dot(ref_vec, e0) * e0
    if np.linalg.norm(proj) < 1e-6:
        alt = np.array([1.0, 0.0, 0.0]) if abs(e0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        proj = alt - np.dot(alt, e0) * e0
    e1 = proj / np.linalg.norm(proj)
    e2 = np.cross(e0, e1)
    return np.column_stack([e0, e1, e2])


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def _generate_vascular_tree(
    rng: np.random.Generator, crowded: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a non-self-intersecting 3D cerebral vascular tree (B=14, L=12).

    Returns: xyz (N,3), rotation (N,4), scale (N,3), branch (N,), parents (B,), gen_depth (B,).
    """
    # Tree topology: 14 segments across 4 generations
    parents = np.array([-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6], dtype=np.int64)
    gen_depth = np.array([0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3], dtype=np.int64)

    max_rad = 24.5 if crowded else 25.5
    len_lo, len_hi = (19.5, 25.0) if crowded else (20.5, 26.5)
    min_clear = 4.0 if crowded else 4.5

    # Structured 3D target sector directions so branches spread organically without self-collision
    # Root goes inferior -> center; gen 1 splits left/right; gen 2/3 fan into 3D hemispheres
    sector_dirs = np.array([
        [ 0.00,  0.00,  1.00],  # 0: trunk (inferior -> center)
        [ 0.85,  0.25,  0.46],  # 1: right primary
        [-0.85, -0.25,  0.46],  # 2: left primary
        [ 0.72,  0.62,  0.31],  # 3: right anterior
        [ 0.68, -0.66,  0.32],  # 4: right posterior
        [-0.72, -0.62,  0.31],  # 5: left posterior
        [-0.68,  0.66,  0.32],  # 6: left anterior
        [ 0.55,  0.80,  0.24],  # 7: from 3
        [ 0.60,  0.35, -0.72],  # 8: from 3 (inferior-lateral)
        [ 0.55, -0.78, -0.29],  # 9: from 4
        [-0.55, -0.80,  0.24],  # 10: from 5
        [-0.60, -0.35, -0.72],  # 11: from 5
        [-0.55,  0.78, -0.29],  # 12: from 6
        [-0.20,  0.72,  0.66],  # 13: from 6 (superior)
    ], dtype=np.float64)
    sector_dirs /= np.linalg.norm(sector_dirs, axis=1, keepdims=True)

    seg_pts = np.zeros((B_SEGMENTS, L_PRIMS, 3), dtype=np.float64)
    seg_tan = np.zeros((B_SEGMENTS, L_PRIMS, 3), dtype=np.float64)
    seg_len = np.zeros(B_SEGMENTS, dtype=np.float64)

    # Random global 3D orientation of the vascular tree
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0

    # Choose 3-4 primary/secondary bifurcation junctions to have exact 2-way coincident primitives
    # (testing CONTRACT.md junction ties without degrading peripheral thin-branch SNR).
    coinc_candidates = [1, 2, 3, 4, 5, 6]
    n_coinc = int(rng.integers(3, 5))
    coinc_branches = set(rng.choice(coinc_candidates, size=n_coinc, replace=False).tolist())

    for b in range(B_SEGMENTS):
        par = int(parents[b])
        if b == 0:
            p0 = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), -18.5 if not crowded else -16.0])
            attach_idx = -1
            is_coinc = False
        else:
            # Bifurcate cleanly from parent distal tip (avoiding parallel run-along with parent continuation)
            attach_idx = L_PRIMS - 1
            is_coinc = b in coinc_branches
            p_anchor = seg_pts[par, attach_idx].copy()

        # Sample candidate smooth cubic Bezier curves and pick the best non-colliding full-length one
        best_score = -1e18
        best_pts = None
        best_tan = None
        best_len = 0.0

        u = np.linspace(0.0, 1.0, L_PRIMS)
        om = 1.0 - u
        n_tries = 96 if b > 0 else 8

        # Precompute combined prior reference points once per branch (fast vectorized clearance)
        if b > 0:
            ref_chunks = []
            for prev in range(b):
                if prev == par:
                    ref_chunks.append(seg_pts[prev, : L_PRIMS - 2])
                elif parents[prev] == par:
                    ref_chunks.append(seg_pts[prev, 2:])
                else:
                    ref_chunks.append(seg_pts[prev])
            ref_all = np.concatenate(ref_chunks, axis=0)
        else:
            ref_all = None

        for _ in range(n_tries):
            jitter_dir = sector_dirs[b] + rng.normal(0.0, 0.30 if crowded else 0.36, size=3)
            if b > 0:
                r_anc = np.linalg.norm(p_anchor)
                if r_anc > 0.42 * max_rad:
                    radial_out = p_anchor / r_anc
                    out_comp = float(np.dot(jitter_dir, radial_out))
                    if out_comp > 0.20:
                        jitter_dir = jitter_dir - (out_comp - 0.10) * radial_out
            init_dir = jitter_dir / max(np.linalg.norm(jitter_dir), 1e-12)
            scale_gen = 1.0 - 0.03 * gen_depth[b]
            length = rng.uniform(len_lo, len_hi) * scale_gen

            if b > 0:
                if is_coinc:
                    p0 = p_anchor.copy()
                else:
                    p0 = p_anchor + (length / (L_PRIMS - 1)) * init_dir

            bend_dir = _unit_vec(rng)
            bend_dir -= np.dot(bend_dir, init_dir) * init_dir
            bend_dir /= max(np.linalg.norm(bend_dir), 1e-12)
            bend_amt = rng.uniform(0.08, 0.26) * length

            p1 = p0 + (length / 3.0) * init_dir
            p2 = p0 + (2.0 * length / 3.0) * init_dir + 0.60 * bend_amt * bend_dir
            p3 = p0 + length * init_dir + bend_amt * bend_dir

            max_pt_r = max(float(np.linalg.norm(pt)) for pt in (p0, p1, p2, p3))
            if max_pt_r > max_rad:
                shrink = max(0.50, (max_rad - 0.5) / max_pt_r)
                p1 = p0 + shrink * (p1 - p0)
                p2 = p0 + shrink * (p2 - p0)
                p3 = p0 + shrink * (p3 - p0)
                for pt in (p1, p2, p3):
                    rn = np.linalg.norm(pt)
                    if rn > max_rad:
                        pt *= max_rad / rn

            pts = (
                (om**3)[:, None] * p0
                + (3.0 * om**2 * u)[:, None] * p1
                + (3.0 * om * u**2)[:, None] * p2
                + (u**3)[:, None] * p3
            )
            dpts = (
                3.0 * (om**2)[:, None] * (p1 - p0)
                + 6.0 * (om * u)[:, None] * (p2 - p1)
                + 3.0 * (u**2)[:, None] * (p3 - p2)
            )
            norms = np.maximum(np.linalg.norm(dpts, axis=1, keepdims=True), 1e-9)
            tans = dpts / norms
            sl = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

            min_step = float(np.min(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            if ref_all is not None and len(ref_all) > 0:
                diff_c = pts[1:, None, :] - ref_all[None, :, :]
                clearance = float(math.sqrt(float(np.min(np.sum(diff_c * diff_c, axis=2)))))
            else:
                clearance = 1e9

            score = 2.0 * min(clearance, min_clear * 1.6) + 0.08 * sl + (0.0 if min_step >= 0.85 else -12.0)
            if best_pts is None or score > best_score:
                best_score = score
                best_pts = pts
                best_tan = tans
                best_len = sl
            if clearance >= min_clear and min_step >= 0.85 and sl >= len_lo * 0.72:
                break

        seg_pts[b] = best_pts
        seg_tan[b] = best_tan
        seg_len[b] = best_len

    # Center cloud at isocenter and apply random 3D rotation Q
    mean_xyz = seg_pts.reshape(-1, 3).mean(axis=0)
    seg_pts = (seg_pts - mean_xyz) @ Q.T
    seg_tan = seg_tan @ Q.T

    # Ensure strictly bounded radius so all projections stay safely inside H=60
    r_max = float(np.max(np.linalg.norm(seg_pts.reshape(-1, 3), axis=1)))
    if r_max > max_rad:
        fac = max_rad / r_max
        seg_pts *= fac
        seg_len *= fac

    # Build flat arrays
    xyz = seg_pts.reshape(N_PRIMS, 3)
    branch = np.repeat(np.arange(B_SEGMENTS, dtype=np.int64), L_PRIMS)
    rotation = np.zeros((N_PRIMS, 4), dtype=np.float64)
    scale = np.zeros((N_PRIMS, 3), dtype=np.float64)

    # Nominal widths: realistic cerebral artery calibers,
    # with 6 thin segments (scale[:, 1] strictly < 0.75 mm) well-represented across the tree.
    base_widths = np.zeros(B_SEGMENTS, dtype=np.float64)
    for b in range(B_SEGMENTS):
        d = int(gen_depth[b])
        if d == 0:
            base_widths[b] = rng.uniform(1.02, 1.24)
        elif d == 1:
            base_widths[b] = rng.uniform(0.90, 1.12)
        elif d == 2:
            base_widths[b] = rng.uniform(0.76, 0.98)
        else:
            base_widths[b] = rng.uniform(0.71, 0.744)
    thin_idx = np.where(base_widths < 0.75)[0]
    if len(thin_idx) < 6:
        for b in np.argsort(base_widths)[:6]:
            base_widths[b] = min(base_widths[b], rng.uniform(0.71, 0.742))

    for b in range(B_SEGMENTS):
        ref = _unit_vec(rng)
        ds = seg_len[b] / (L_PRIMS - 1)
        w1_base = base_widths[b]
        aspect = rng.uniform(1.08, 1.24) if w1_base < 0.75 else rng.uniform(1.00, 1.14)
        for l in range(L_PRIMS):
            idx = b * L_PRIMS + l
            Rmat = _orthonormal_frame(seg_tan[b, l], ref)
            ref = Rmat[:, 1]
            q = rotmat_to_quat_wxyz(Rmat)
            if rng.random() < 0.5:
                q = q * rng.uniform(0.75, 1.45)
            rotation[idx] = q

            u = l / (L_PRIMS - 1)
            taper = 1.0 - 0.06 * (u - 0.5)
            s1 = w1_base * taper
            if w1_base < 0.75:
                s1 = min(s1, 0.745)
            else:
                s1 = max(s1, 0.76)
            s2 = s1 * aspect * rng.uniform(0.97, 1.05)
            s0 = max(1.42, ds * rng.uniform(0.84, 0.96)) if w1_base < 0.75 else max(1.30, ds * rng.uniform(0.78, 0.92))
            scale[idx] = (s0, s1, s2)

    return xyz, rotation, scale, branch, parents, gen_depth


def _lognormal_pulse(t: np.ndarray, t0: float, tau_peak: float, sigma: float) -> np.ndarray:
    """Asymmetric log-normal first-passage bolus shape normalized to unit peak."""
    dt = t - t0
    out = np.zeros_like(t, dtype=np.float64)
    mask = dt > 1e-6
    if not np.any(mask):
        return out
    x = dt[mask]
    # Mode of lognormal(mu, sigma) is exp(mu - sigma^2) = tau_peak
    mu = math.log(max(tau_peak, 1e-4)) + sigma * sigma
    val = np.exp(-0.5 * ((np.log(x) - mu) / sigma) ** 2) / x
    # Peak value at x = tau_peak
    peak = math.exp(-0.5 * ((math.log(max(tau_peak, 1e-4)) - mu) / sigma) ** 2) / max(tau_peak, 1e-4)
    out[mask] = val / max(peak, 1e-12)
    return out


def _asym_gaussian_pulse(t: np.ndarray, t_peak: float, sig_rise: float, sig_fall: float) -> np.ndarray:
    """Smooth asymmetric first-passage bolus pulse normalized to unit peak."""
    dt = t - t_peak
    sig = np.where(dt < 0.0, sig_rise, sig_fall)
    return np.exp(-0.5 * (dt / np.maximum(sig, 1e-4)) ** 2)


def _generate_bolus_table(
    rng: np.random.Generator,
    parents: np.ndarray,
    gen_depth: np.ndarray,
    knots: np.ndarray,
    rapid_mixed: bool,
) -> np.ndarray:
    """Generate (N, K) true bolus opacity offsets P in [0, 0.8]."""
    P = np.zeros((N_PRIMS, K_KNOTS), dtype=np.float64)
    # Peak times stagger across the vascular tree:
    # Proximal trunk peaks early (strong t=0 contrast for D[0]), while gen-2/3 branches peak
    # progressively across [0.35, 0.85], yielding ~52-62% genuinely quiet entries (P < 0.065)
    # with clean pre-arrival and post-washout quiet plateaus.
    peak_prox = np.zeros(B_SEGMENTS, dtype=np.float64)
    peak_dist = np.zeros(B_SEGMENTS, dtype=np.float64)
    peak_seg = np.zeros(B_SEGMENTS, dtype=np.float64)

    peak_prox[0] = rng.uniform(0.08, 0.16)
    for b in range(B_SEGMENTS):
        if b > 0:
            par = int(parents[b])
            peak_prox[b] = peak_dist[par] + rng.uniform(0.01, 0.045)
        transit = rng.uniform(0.085, 0.135) if not rapid_mixed else rng.uniform(0.075, 0.125)
        peak_dist[b] = peak_prox[b] + transit
        # Unsaturated radiative-transfer peak enhancement across all segments (well inside [0, 0.8])
        base_amp = rng.uniform(0.54, 0.65) if gen_depth[b] == 3 else rng.uniform(0.51, 0.63)
        peak_seg[b] = float(np.clip(base_amp, 0.50, 0.66))

    # Pick branches with distal collateral supply
    n_col = int(rng.integers(5, 8)) if rapid_mixed else int(rng.integers(2, 4))
    col_branches = set(rng.choice(np.arange(2, B_SEGMENTS), size=min(n_col, B_SEGMENTS - 2), replace=False).tolist())

    # Pick branches with focal attenuation
    n_focal = int(rng.integers(3, 5)) if rapid_mixed else int(rng.integers(2, 4))
    focal_branches = set(rng.choice(np.arange(1, B_SEGMENTS), size=n_focal, replace=False).tolist())

    for b in range(B_SEGMENTS):
        # Mix of smooth asymmetric first-passage and well-sampled log-normal pulses per CONTRACT.md
        use_lognorm = rng.random() < 0.28
        sig_rise = (rng.uniform(0.064, 0.092) if rapid_mixed else rng.uniform(0.076, 0.106)) + 0.004 * gen_depth[b]
        asym_ratio = rng.uniform(1.12, 1.38)
        sig_fall = sig_rise * asym_ratio
        ln_tau = rng.uniform(0.19, 0.25) if rapid_mixed else rng.uniform(0.22, 0.28)
        ln_sig = rng.uniform(0.38, 0.46)

        # Weaker late recirculation return on ~40% of early/mid branches
        has_recirc = (gen_depth[b] <= 2) and (rng.random() < 0.40)
        recirc_delay = rng.uniform(0.40, 0.54) if rapid_mixed else rng.uniform(0.44, 0.58)
        recirc_amp = rng.uniform(0.12, 0.20) if has_recirc else 0.0
        recirc_sig = 1.25 * sig_rise

        # Distal collateral retrograde front
        has_col = b in col_branches
        if has_col:
            if rng.random() < 0.55:
                t_col_peak = min(0.95, peak_dist[b] + rng.uniform(0.24, 0.38))
            else:
                t_col_peak = max(0.18, peak_prox[b] + rng.uniform(0.04, 0.16))
            col_transit = rng.uniform(0.04, 0.08)
            col_sr = rng.uniform(0.060, 0.086) if rapid_mixed else rng.uniform(0.072, 0.100)
            col_sf = col_sr * rng.uniform(1.12, 1.38)
            col_amp = peak_seg[b] * rng.uniform(0.42, 0.72)
            ant_fade = rng.uniform(0.22, 0.50)
        else:
            t_col_peak = col_transit = col_sr = col_sf = col_amp = ant_fade = 0.0

        # Focal attenuation along interior of segment
        has_focal = b in focal_branches
        focal_u = rng.uniform(0.30, 0.72)
        focal_w = rng.uniform(0.24, 0.36)
        focal_depth = rng.uniform(0.16, 0.30)
        slope_v = rng.uniform(-0.07, 0.07)

        for l in range(L_PRIMS):
            u = l / (L_PRIMS - 1)
            local_mod = 1.0 + slope_v * (u - 0.5)
            if has_focal:
                local_mod *= 1.0 - focal_depth * math.exp(-0.5 * ((u - focal_u) / focal_w) ** 2)

            tp = peak_prox[b] + (peak_dist[b] - peak_prox[b]) * u
            disp = 1.0 + 0.08 * u
            if use_lognorm:
                w_ant = _lognormal_pulse(knots, tp - ln_tau * disp, ln_tau * disp, ln_sig)
            else:
                w_ant = _asym_gaussian_pulse(knots, tp, sig_rise * disp, sig_fall * disp)

            w_rec = _asym_gaussian_pulse(knots, tp + recirc_delay, recirc_sig, recirc_sig * 1.2) if has_recirc else 0.0
            ant_weight = (1.0 - ant_fade * u) if has_col else 1.0
            curve = peak_seg[b] * local_mod * ant_weight * (w_ant + recirc_amp * w_rec)

            if has_col:
                t_c = t_col_peak + col_transit * (1.0 - u)
                w_col = _asym_gaussian_pulse(knots, t_c, col_sr * (1.0 + 0.06 * (1.0 - u)), col_sf * (1.0 + 0.06 * (1.0 - u)))
                col_weight = 0.15 + 0.85 * u
                curve = curve + col_amp * local_mod * col_weight * w_col

            P[b * L_PRIMS + l] = np.clip(curve, 0.0, 0.78)

    return P


def _switching_sequence(
    rng: np.random.Generator,
    F: int,
    lo_band: Tuple[float, float],
    hi_band: Tuple[float, float],
    n_switches: int,
    drift_scale: float,
    jitter_scale: float,
    vmin: float = 0.02,
    vmax: float = 0.46,
) -> np.ndarray:
    """Piecewise weak/strong response sequence with abrupt switches, drift, jitter."""
    state = int(rng.integers(0, 2))
    # Pick distinct interior switch frames in [2, F-2]
    avail = np.arange(2, F - 1)
    k = min(n_switches, len(avail))
    sw = sorted(rng.choice(avail, size=k, replace=False).tolist()) if k > 0 else []
    seq = np.empty(F, dtype=np.float64)
    level = rng.uniform(*hi_band) if state == 1 else rng.uniform(*lo_band)
    drift = rng.uniform(-drift_scale, drift_scale)
    sw_set = set(sw)
    for f in range(F):
        if f in sw_set:
            state = 1 - state
            level = rng.uniform(*hi_band) if state == 1 else rng.uniform(*lo_band)
            drift = rng.uniform(-drift_scale, drift_scale)
        val = level + drift * (f / max(F - 1, 1)) + rng.normal(0.0, jitter_scale)
        seq[f] = float(np.clip(val, vmin, vmax))
    return seq


def _generate_flex_and_shift(
    rng: np.random.Generator, time: np.ndarray, regime_F: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate g_f (|g|<=0.075), h_f (|h|<=0.12), D_f ([-2,2]^2)."""
    F = len(time)
    stress = regime_F == 19

    # Shared slip events (1 to 3)
    n_slips = int(rng.integers(2, 4)) if stress else int(rng.integers(1, 3))
    slip_frames = sorted(rng.choice(np.arange(2, F - 1), size=n_slips, replace=False).tolist())

    # Low-frequency flex + nonzero DC offset
    g_amp = rng.uniform(0.025, 0.050) if stress else rng.uniform(0.015, 0.036)
    h_amp = rng.uniform(0.040, 0.082) if stress else rng.uniform(0.025, 0.058)
    g0 = rng.uniform(-0.035, 0.035)
    h0 = rng.uniform(-0.055, 0.055)
    ph_g, ph_h = rng.uniform(0.0, 2.0 * math.pi, size=2)
    freq_g, freq_h = rng.uniform(0.7, 1.8, size=2)

    g = g0 + g_amp * np.sin(2.0 * math.pi * freq_g * time + ph_g)
    h = h0 + h_amp * np.sin(2.0 * math.pi * freq_h * time + ph_h)

    # Shared slip frames with separately signed changes
    for sf in slip_frames:
        dg = rng.choice([-1.0, 1.0]) * rng.uniform(0.022, 0.055 if stress else 0.040)
        dh = rng.choice([-1.0, 1.0]) * rng.uniform(0.035, 0.085 if stress else 0.060)
        g[sf:] += dg
        h[sf:] += dh

    g += rng.normal(0.0, 0.005 if stress else 0.0035, size=F)
    h += rng.normal(0.0, 0.008 if stress else 0.0055, size=F)
    g = np.clip(g, -0.075, 0.075)
    h = np.clip(h, -0.12, 0.12)

    # Detector translation D in [-2, 2]^2: drift + jitter + transient/sustained jumps
    D = np.zeros((F, 2), dtype=np.float64)
    for ax in range(2):
        d0 = rng.uniform(-0.9, 0.9)
        d_amp = rng.uniform(0.45, 1.05) if stress else rng.uniform(0.30, 0.75)
        ph = rng.uniform(0.0, 2.0 * math.pi)
        fr = rng.uniform(0.6, 1.6)
        seq = d0 + d_amp * np.sin(2.0 * math.pi * fr * time + ph)
        n_jumps = int(rng.integers(2, 4)) if stress else int(rng.integers(1, 3))
        jframes = rng.choice(np.arange(1, F - 1), size=n_jumps, replace=False)
        for jf in jframes:
            jval = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.25 if stress else 0.95)
            if rng.random() < 0.45:
                # Transient jump (1 to 2 frames)
                dur = int(rng.integers(1, 3))
                seq[jf : min(F, jf + dur)] += jval
            else:
                # Sustained jump
                seq[jf:] += jval
        seq += rng.normal(0.0, 0.14 if stress else 0.09, size=F)
        D[:, ax] = np.clip(seq, -2.0, 2.0)

    return g, h, D


def apply_acquisition_channel(
    I_clean: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Apply exact two-bank readout trail and temporal persistence per CONTRACT.md."""
    F, H, W = I_clean.shape
    Y = np.zeros((F, H, W), dtype=np.float64)
    Y_prev = np.zeros((H, W), dtype=np.float64)

    for f in range(F):
        I_f = I_clean[f]
        T_f = np.zeros((H, W), dtype=np.float64)

        # Bank 0: even rows (0, 2, ...), d = +1 -> I_f(u-1), I_f(u-2), I_f(u-3)
        even = I_f[0::2]
        T_even = T_f[0::2]
        T_even[:, 1:] += 0.45 * even[:, :-1]
        T_even[:, 2:] += 0.33 * even[:, :-2]
        T_even[:, 3:] += 0.22 * even[:, :-3]

        # Bank 1: odd rows (1, 3, ...), d = -1 -> I_f(u+1), I_f(u+2), I_f(u+3)
        odd = I_f[1::2]
        T_odd = T_f[1::2]
        T_odd[:, :-1] += 0.45 * odd[:, 1:]
        T_odd[:, :-2] += 0.33 * odd[:, 2:]
        T_odd[:, :-3] += 0.22 * odd[:, 3:]

        S_f = np.empty((H, W), dtype=np.float64)
        a0, a1 = float(a[f, 0]), float(a[f, 1])
        S_f[0::2] = (1.0 - a0) * even + a0 * T_even
        S_f[1::2] = (1.0 - a1) * odd + a1 * T_odd

        Y_f = np.empty((H, W), dtype=np.float64)
        b0, b1 = float(b[f, 0]), float(b[f, 1])
        Y_f[0::2] = (1.0 - b0) * S_f[0::2] + b0 * Y_prev[0::2]
        Y_f[1::2] = (1.0 - b1) * S_f[1::2] + b1 * Y_prev[1::2]

        Y[f] = Y_f
        Y_prev = Y_f

    return Y


def _generate_additive_disturbances(
    rng: np.random.Generator, F: int, H: int = H_SIDE
) -> np.ndarray:
    """Generate background + streaks + read noise strictly per CONTRACT.md."""
    coords = np.arange(H, dtype=np.float64)
    uu, vv = np.meshgrid(coords, coords)  # uu=col, vv=row
    xn = (uu - 0.5 * (H - 1)) / (0.5 * (H - 1))
    yn = (vv - 0.5 * (H - 1)) / (0.5 * (H - 1))

    dist = np.zeros((F, H, H), dtype=np.float64)
    for f in range(F):
        # 1. Background: low-order trends + broad smooth lobes, spatial std in [0.012, 0.019]
        bg = (
            rng.normal(0.0, 0.5) * xn
            + rng.normal(0.0, 0.5) * yn
            + rng.normal(0.0, 0.35) * (xn * xn - 1.0 / 3.0)
            + rng.normal(0.0, 0.35) * (yn * yn - 1.0 / 3.0)
            + rng.normal(0.0, 0.35) * (xn * yn)
        )
        n_lobes = int(rng.integers(2, 4))
        for _ in range(n_lobes):
            cu = rng.uniform(5.0, H - 6.0)
            cv = rng.uniform(5.0, H - 6.0)
            sig = rng.uniform(11.0, 21.0)
            amp = rng.normal(0.0, 1.0)
            bg += amp * np.exp(-0.5 * ((uu - cu) ** 2 + (vv - cv) ** 2) / (sig * sig))
        bg_std = float(np.std(bg))
        target_std = rng.uniform(0.012, 0.019)
        bg = (bg - np.mean(bg)) * (target_std / max(bg_std, 1e-12)) + rng.uniform(-0.006, 0.006)

        # 2. Streaks: 1 to 3 signed streaks (row, col, or oblique Gaussian ridge 0.45-0.90 px), |amp| in [0.065, 0.155]
        streaks = np.zeros((H, H), dtype=np.float64)
        n_streaks = int(rng.integers(1, 4))
        for _ in range(n_streaks):
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.065, 0.155)
            kind = int(rng.integers(0, 3))
            if kind == 0:
                r = int(rng.integers(0, H))
                streaks[r, :] += amp
            elif kind == 1:
                c = int(rng.integers(0, H))
                streaks[:, c] += amp
            else:
                th = rng.uniform(0.15, math.pi - 0.15)
                cu = rng.uniform(10.0, H - 10.0)
                cv = rng.uniform(10.0, H - 10.0)
                sig = rng.uniform(0.45, 0.90)
                d_perp = (uu - cu) * math.sin(th) - (vv - cv) * math.cos(th)
                streaks += amp * np.exp(-0.5 * (d_perp / sig) ** 2)

        # 3. Independent zero-mean Gaussian read noise, framewise std in [0.018, 0.026]
        sig_n = rng.uniform(0.018, 0.026)
        noise = rng.normal(0.0, sig_n, size=(H, H))

        dist[f] = bg + streaks + noise

    return dist


def interp_opacity(base: np.ndarray, P: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Exact piecewise-linear opacity matching gaussian_renderer.opacity_at."""
    F = len(times)
    N, K = P.shape
    out = np.empty((F, N), dtype=np.float64)
    for f in range(F):
        vt = float(times[f]) * (K - 1)
        x2 = math.ceil(vt)
        x1 = int(vt)
        out[f] = base + P[:, x1] + (vt - x1) * (P[:, x2] - P[:, x1])
    return out


def reference_project(
    xyz: np.ndarray,
    rotation: np.ndarray,
    scale: np.ndarray,
    cameras: np.ndarray,
    side: int = H_SIDE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact equivalent of reference project() for independent verification."""
    # build_rotation
    norm = np.sqrt(np.sum(rotation * rotation, axis=1, keepdims=True))
    q = rotation / norm
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    Rmat = np.zeros((len(q), 3, 3), dtype=np.float64)
    Rmat[:, 0, 0] = 1 - 2 * (y * y + z * z)
    Rmat[:, 0, 1] = 2 * (x * y - r * z)
    Rmat[:, 0, 2] = 2 * (x * z + r * y)
    Rmat[:, 1, 0] = 2 * (x * y + r * z)
    Rmat[:, 1, 1] = 1 - 2 * (x * x + z * z)
    Rmat[:, 1, 2] = 2 * (y * z - r * x)
    Rmat[:, 2, 0] = 2 * (x * z - r * y)
    Rmat[:, 2, 1] = 2 * (y * z + r * x)
    Rmat[:, 2, 2] = 1 - 2 * (x * x + y * y)

    W = cameras[:, :3, :3]
    t = xyz @ W.transpose(0, 2, 1) + cameras[:, None, :3, 3]
    ratio = t[..., :2] / t[..., 2:]
    mag = cameras[:, None, 3, :1] / t[..., 2:]
    uv = (side - 1) / 2.0 + ratio * cameras[:, None, 3, :1]
    J = np.empty((*ratio.shape, 3), dtype=np.float64)
    J[..., :2] = np.eye(2)
    J[..., 2] = -ratio
    T = (mag[..., None] * J) @ W[:, None]

    def push(mod):
        s = scale * np.array(mod, dtype=np.float64)
        L = np.zeros((len(q), 3, 3), dtype=np.float64)
        L[:, 0, 0] = s[:, 0]
        L[:, 1, 1] = s[:, 1]
        L[:, 2, 2] = s[:, 2]
        L = Rmat @ L
        cov3 = L @ L.transpose(0, 2, 1)
        return T @ cov3 @ T.swapaxes(-1, -2)

    return uv, push([1.0, 0.0, 0.0]) + DETECTOR_VAR * np.eye(2), push([0.0, 1.0, 1.0])


def generate_study(
    regime_F: int,
    study_idx: int,
    splatter: FastSplatter,
    master_seed: int = MASTER_SEED,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Generate one independent study (scan, truth) for regime_F in {20,19,18,17}."""
    seed = (master_seed * 1000003 + regime_F * 10007 + study_idx * 97) & 0xFFFFFFFFFFFFFFFF
    rng = np.random.default_rng(seed)

    crowded = regime_F == 17
    rapid_mixed = regime_F == 18

    xyz, rotation, scale, branch, parents, gen_depth = _generate_vascular_tree(rng, crowded=crowded)
    knots = np.linspace(0.0, 1.0, K_KNOTS, dtype=np.float64)
    base = np.full(N_PRIMS, BASE_OPACITY, dtype=np.float64)

    # True transverse multipliers R in [0.6, 1.4]
    R_true = rng.uniform(0.70, 1.32, size=B_SEGMENTS)

    # True bolus offsets P in [0, 0.8]
    P_true = _generate_bolus_table(rng, parents, gen_depth, knots, rapid_mixed=rapid_mixed)

    # Strictly increasing exposure times in [0, 1] including 0 and 1
    F = regime_F
    if F > 2:
        dt = rng.uniform(0.65, 1.35, size=F - 1)
        time = np.concatenate([[0.0], np.cumsum(dt) / np.sum(dt)])
        time[-1] = 1.0
    else:
        time = np.array([0.0, 1.0], dtype=np.float64)

    # Nominal rotational cameras
    if crowded:
        arc = rng.uniform(2.70, 3.25)  # limited arc ~155-186 deg
        pitch_amp = rng.uniform(0.19, 0.29)
    else:
        arc = rng.uniform(3.30, 4.25)  # wide arc ~189-244 deg
        pitch_amp = rng.uniform(0.22, 0.36)
    az0 = rng.uniform(-math.pi, math.pi)
    az_dir = float(rng.choice([-1.0, 1.0]))
    pitch_ph = rng.uniform(0.0, 2.0 * math.pi)
    pitch_freq = rng.uniform(1.0, 2.3)
    dist0 = rng.uniform(144.0, 156.0)
    focal0 = rng.uniform(146.0, 155.0)

    camera = np.empty((F, 4, 4), dtype=np.float64)
    for f in range(F):
        az = az0 + az_dir * arc * time[f] + rng.normal(0.0, 0.015)
        pitch = pitch_amp * math.cos(2.0 * math.pi * pitch_freq * time[f] + pitch_ph)
        roll = rng.normal(0.0, 0.03)
        dist = dist0 + rng.uniform(-2.0, 2.0)
        camera[f] = pack_orbit_camera(az, pitch, roll, dist, focal0)

    # Nominal projection
    uv, axial, radial = reference_project(xyz, rotation, scale, camera, H_SIDE)

    # Unobserved flex (g, h) and detector translation D
    g, h, D_true = _generate_flex_and_shift(rng, time, regime_F)

    # Build deformed centers and covariances per CONTRACT.md
    o = np.array([0.5 * (H_SIDE - 1), 0.5 * (H_SIDE - 1)], dtype=np.float64)
    r2 = (R_true[branch] ** 2)[None, :, None, None]  # (1, N, 1, 1)
    C0 = axial + radial * r2  # (F, N, 2, 2)
    C0_nodet = C0 - DETECTOR_VAR * np.eye(2)[None, None, :, :]

    M = np.empty((F, 2, 2), dtype=np.float64)
    M[:, 0, 0] = 1.0 + g
    M[:, 0, 1] = -h
    M[:, 1, 0] = h
    M[:, 1, 1] = 1.0 + g

    # center = o + M_f (uv - o) + D[f]
    center = o[None, None, :] + np.einsum("fij,fnj->fni", M, uv - o[None, None, :]) + D_true[:, None, :]
    # covariance = M_f (C0 - 0.3 I) M_f^T + 0.3 I
    cov = np.einsum("fij,fnjk,flk->fnil", M, C0_nodet, M) + DETECTOR_VAR * np.eye(2)[None, None, :, :]

    opacity = interp_opacity(base, P_true, time)
    I_clean = splatter.render(center, cov, opacity, H_SIDE)

    # Two-bank readout trail a[f,r] and persistence b[f,r] in [0.02, 0.46]
    a_seq = np.empty((F, 2), dtype=np.float64)
    b_seq = np.empty((F, 2), dtype=np.float64)
    for r in range(2):
        if regime_F == 20:
            # Stresses persistence
            a_seq[:, r] = _switching_sequence(
                rng, F, (0.03, 0.13), (0.20, 0.36), int(rng.integers(1, 3)), 0.04, 0.012
            )
            b_seq[:, r] = _switching_sequence(
                rng, F, (0.05, 0.16), (0.30, 0.45), int(rng.integers(2, 4)), 0.05, 0.014
            )
        elif regime_F == 19:
            # Stresses readout changes, flex, translation
            a_seq[:, r] = _switching_sequence(
                rng, F, (0.03, 0.14), (0.30, 0.45), int(rng.integers(2, 4)), 0.05, 0.014
            )
            b_seq[:, r] = _switching_sequence(
                rng, F, (0.03, 0.14), (0.22, 0.38), int(rng.integers(1, 3)), 0.04, 0.012
            )
        else:
            # F=18 and F=17: all mechanisms active
            a_seq[:, r] = _switching_sequence(
                rng, F, (0.03, 0.14), (0.22, 0.40), int(rng.integers(1, 3)), 0.04, 0.012
            )
            b_seq[:, r] = _switching_sequence(
                rng, F, (0.03, 0.15), (0.24, 0.42), int(rng.integers(1, 3)), 0.04, 0.012
            )

    Y = apply_acquisition_channel(I_clean, a_seq, b_seq)
    dist = _generate_additive_disturbances(rng, F, H_SIDE)
    image = Y + dist

    scan = {
        "xyz": np.ascontiguousarray(xyz, dtype=np.float64),
        "rotation": np.ascontiguousarray(rotation, dtype=np.float64),
        "scale": np.ascontiguousarray(scale, dtype=np.float64),
        "branch": np.ascontiguousarray(branch, dtype=np.int64),
        "base": np.ascontiguousarray(base, dtype=np.float64),
        "knots": np.ascontiguousarray(knots, dtype=np.float64),
        "time": np.ascontiguousarray(time, dtype=np.float64),
        "camera": np.ascontiguousarray(camera, dtype=np.float64),
        "image": np.ascontiguousarray(image, dtype=np.float64),
    }
    truth = {
        "P": P_true,
        "R": R_true,
        "D": D_true,
        "g": g,
        "h": h,
        "a": a_seq,
        "b": b_seq,
    }
    return scan, truth


def compute_study_errors(
    scan: Dict[str, np.ndarray],
    truth: Dict[str, np.ndarray],
    P_pred: np.ndarray,
    R_pred: np.ndarray,
    D_pred: np.ndarray,
    splatter: FastSplatter,
    grade_times: np.ndarray,
    grade_cams: np.ndarray,
) -> Dict[str, float]:
    """Compute all 6 exact float64 errors per CONTRACT.md."""
    P_true = truth["P"]
    R_true = truth["R"]
    D_true = truth["D"]
    branch = scan["branch"]
    base = scan["base"]

    uv_g, ax_g, rad_g = reference_project(
        scan["xyz"], scan["rotation"], scan["scale"], grade_cams, H_SIDE
    )

    # Render clean grading views (M = I2, D = 0)
    cov_true = ax_g + rad_g * (R_true[branch] ** 2)[None, :, None, None]
    cov_pred = ax_g + rad_g * (R_pred[branch] ** 2)[None, :, None, None]
    op_true = interp_opacity(base, P_true, grade_times)
    op_pred = interp_opacity(base, P_pred, grade_times)
    V_true = splatter.render(uv_g, cov_true, op_true, H_SIDE)
    V_pred = splatter.render(uv_g, cov_pred, op_pred, H_SIDE)

    def rel_l2(A: np.ndarray, T: np.ndarray) -> float:
        diff = A - T
        return float(math.sqrt(float(np.sum(diff * diff)) / float(np.sum(T * T))))

    err_view = rel_l2(V_pred, V_true)

    thin_mask = scan["scale"][:, 1] < 0.75
    err_thin = rel_l2(P_pred[thin_mask], P_true[thin_mask])

    dP_pred = np.diff(P_pred, axis=1)
    dP_true = np.diff(P_true, axis=1)
    err_change = rel_l2(dP_pred, dP_true)

    err_width = float(np.mean(np.abs(R_pred - R_true)))

    dD = D_pred - D_true
    err_motion = float(np.mean(np.sqrt(np.sum(dD * dD, axis=1))))

    quiet_mask = P_true < 0.065
    dq = P_pred[quiet_mask] - P_true[quiet_mask]
    err_quiet = float(math.sqrt(float(np.mean(dq * dq))))

    return {
        "View": err_view,
        "Thin": err_thin,
        "Change": err_change,
        "Width": err_width,
        "Motion": err_motion,
        "Quiet": err_quiet,
    }
