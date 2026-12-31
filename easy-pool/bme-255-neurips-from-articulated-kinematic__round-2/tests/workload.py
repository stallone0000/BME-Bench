"""Independent hidden workload generator strictly adhering to CONTRACT.md."""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

import ref_ops


@dataclass
class Clip:
    clip_id: str
    regime: str
    T: int
    Q: np.ndarray          # (T, 9) float64 true trajectory on replay clock 0..T-1
    pixels: np.ndarray     # (T, 2, 9, 2) float64
    enc: np.ndarray        # (T+6, 9) float64
    f: float
    baseline: float
    sigma: float


def _smooth_nonstationary_1d(
    rng: np.random.Generator,
    N: int,
    amp: float,
    n_knots: int,
    chirp_amp: float = 0.25,
    n_bumps: int = 1,
    bump_amp: float = 0.0,
    bump_width_range: Tuple[float, float] = (4.5, 8.0),
) -> np.ndarray:
    """Synthesize a smooth nonstationary C2 curve with no fixed basis."""
    t = np.linspace(0.0, 1.0, N)
    # 1) Non-uniform cubic spline component (jittered spacing to avoid near-duplicate knot spikes)
    base_knots = np.linspace(0.0, 1.0, n_knots)
    if n_knots > 2:
        step = 1.0 / (n_knots - 1)
        jitter = rng.uniform(-0.22 * step, 0.22 * step, size=n_knots - 2)
        base_knots[1:-1] += jitter
    knots = base_knots
    vals = rng.normal(0.0, 1.0, size=n_knots)
    vals -= np.mean(vals)
    cs = CubicSpline(knots, vals, bc_type="natural")
    sig = cs(t)
    s_std = np.std(sig)
    if s_std > 1e-8:
        sig = sig / s_std * (amp * 0.65)

    # 2) Modulated/chirped oscillatory component (smoothly varying frequency & envelope)
    f0 = rng.uniform(0.35, 1.15)
    f1 = rng.uniform(0.35, 1.45)
    phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t) + rng.uniform(0.0, 2.0 * np.pi)
    env = 0.55 + 0.45 * np.sin(np.pi * t + rng.uniform(-0.6, 0.6))
    sig = sig + (amp * chirp_amp) * env * np.sin(phase)

    # 3) Filtered Gaussian noise component for non-parametric smooth variation
    raw = rng.normal(0.0, 1.0, size=N + 24)
    filt = gaussian_filter1d(raw, sigma=rng.uniform(5.5, 10.5))[12 : 12 + N]
    f_std = np.std(filt)
    if f_std > 1e-8:
        sig = sig + (amp * 0.25) * (filt / f_std)

    # 4) Localized rapid corrective impulses (smooth Gaussian / sech^2 steps & bumps)
    idx = np.arange(N, dtype=np.float64)
    for _ in range(n_bumps):
        if bump_amp <= 0.0:
            break
        center = rng.uniform(14.0, N - 14.0)
        width = rng.uniform(bump_width_range[0], bump_width_range[1])
        sign = rng.choice([-1.0, 1.0])
        mag = sign * bump_amp * rng.uniform(0.6, 1.15)
        if rng.random() < 0.5:
            # Smooth corrective step (tanh)
            sig = sig + 0.5 * mag * np.tanh((idx - center) / width)
        else:
            # Smooth localized excursion (Gaussian bump)
            sig = sig + mag * np.exp(-0.5 * ((idx - center) / width) ** 2)

    return sig


def _generate_rotvec_trajectory(
    rng: np.random.Generator,
    N: int,
    base_norm_range: Tuple[float, float],
    excursion_scale: float,
    n_bumps: int,
) -> np.ndarray:
    """Generate smooth SO(3) trajectory keeping ||rotvec|| well inside [0.05, 2.2]."""
    for _ in range(25):
        axis0 = rng.normal(0.0, 1.0, size=3)
        axis0 /= np.linalg.norm(axis0) + 1e-12
        ang0 = rng.uniform(base_norm_range[0], base_norm_range[1])
        R0 = Rotation.from_rotvec(axis0 * ang0)

        # Integrate smooth body-frame angular velocity omega(t) (rad/frame)
        dt = 1.0 / 30.0
        omega = np.zeros((N, 3), dtype=np.float64)
        for k in range(3):
            omega[:, k] = _smooth_nonstationary_1d(
                rng,
                N,
                amp=excursion_scale * 0.65,
                n_knots=rng.integers(5, 8),
                chirp_amp=0.3,
                n_bumps=n_bumps,
                bump_amp=excursion_scale * 0.35,
                bump_width_range=(4.5, 8.5),
            )
        # Integrate SO(3)
        Rs = np.empty((N, 3, 3), dtype=np.float64)
        cur = R0
        for i in range(N):
            Rs[i] = cur.as_matrix()
            if i + 1 < N:
                cur = cur * Rotation.from_rotvec(omega[i] * dt)
        rv = Rotation.from_matrix(Rs).as_rotvec()
        norms = np.linalg.norm(rv, axis=1)
        # Check no branch jump near pi and comfortably inside 2.5 rad
        diffs = np.linalg.norm(np.diff(rv, axis=0), axis=1)
        if norms.max() <= 2.20 and diffs.max() <= 0.14:
            return rv

    # Fallback: smooth rotvec directly in R^3
    rv = np.zeros((N, 3), dtype=np.float64)
    for k in range(3):
        rv[:, k] = _smooth_nonstationary_1d(
            rng, N, amp=0.45 * excursion_scale, n_knots=6, chirp_amp=0.25, n_bumps=1, bump_amp=0.1
        ) + rng.uniform(-0.35, 0.35)
    norms = np.linalg.norm(rv, axis=1, keepdims=True)
    scale = np.minimum(1.0, 2.0 / np.maximum(norms, 1e-8))
    return rv * scale


def _generate_true_trajectory(rng: np.random.Generator, regime: str, T: int) -> np.ndarray:
    """Return extended true trajectory Q_ext of shape (T+12, 9) covering t in [-6, T+5]."""
    N = T + 12

    if regime == "Transport":
        pos_amp = (rng.uniform(7.0, 12.5), rng.uniform(5.0, 9.5), rng.uniform(5.0, 9.5))
        pos_bumps = 2
        pos_bump_amp = rng.uniform(2.0, 4.5)
        pos_bw = (5.5, 9.0)
        rot_scale = rng.uniform(0.90, 1.35)
        rot_bumps = 2
        a_amp = rng.uniform(0.24, 0.42)
        jaw_amp = rng.uniform(0.14, 0.23)
        asym_closure = False
    elif regime == "Closure":
        pos_amp = (rng.uniform(2.2, 5.2), rng.uniform(1.8, 4.2), rng.uniform(1.8, 4.2))
        pos_bumps = 1
        pos_bump_amp = rng.uniform(0.6, 1.6)
        pos_bw = (6.0, 9.5)
        rot_scale = rng.uniform(0.65, 1.10)
        rot_bumps = 1
        a_amp = rng.uniform(0.24, 0.45)
        jaw_amp = rng.uniform(0.17, 0.27)
        asym_closure = True
    elif regime == "Queue":
        pos_amp = (rng.uniform(4.2, 8.5), rng.uniform(3.2, 6.8), rng.uniform(3.2, 6.8))
        pos_bumps = 1
        pos_bump_amp = rng.uniform(1.2, 2.8)
        pos_bw = (6.0, 9.5)
        rot_scale = rng.uniform(0.68, 1.12)
        rot_bumps = 1
        a_amp = rng.uniform(0.22, 0.40)
        jaw_amp = rng.uniform(0.14, 0.24)
        asym_closure = rng.random() < 0.40
    else:  # Combined
        pos_amp = (rng.uniform(4.5, 9.2), rng.uniform(3.5, 7.2), rng.uniform(3.5, 7.5))
        pos_bumps = 1
        pos_bump_amp = rng.uniform(1.5, 3.2)
        pos_bw = (6.0, 9.5)
        rot_scale = rng.uniform(0.75, 1.20)
        rot_bumps = 1
        a_amp = rng.uniform(0.24, 0.42)
        jaw_amp = rng.uniform(0.15, 0.25)
        asym_closure = True

    Q_ext = np.zeros((N, 9), dtype=np.float64)

    # Position X, Y, Z
    x0 = rng.uniform(-11.0, 11.0)
    y0 = rng.uniform(-8.5, 8.5)
    z0 = rng.uniform(73.0, 102.0)

    Q_ext[:, 0] = x0 + _smooth_nonstationary_1d(
        rng, N, pos_amp[0], rng.integers(5, 8), 0.26, pos_bumps, pos_bump_amp, pos_bw
    )
    Q_ext[:, 1] = y0 + _smooth_nonstationary_1d(
        rng, N, pos_amp[1], rng.integers(5, 8), 0.26, pos_bumps, pos_bump_amp * 0.85, pos_bw
    )
    Q_ext[:, 2] = z0 + _smooth_nonstationary_1d(
        rng, N, pos_amp[2], rng.integers(5, 8), 0.24, pos_bumps, pos_bump_amp * 0.85, pos_bw
    )

    # Softly keep comfortably inside workspace bounds without clipping kinks
    for col, lo, hi in ((0, -32.0, 32.0), (1, -24.0, 24.0), (2, 58.0, 116.0)):
        c_min, c_max = Q_ext[:, col].min(), Q_ext[:, col].max()
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        cur_mid = 0.5 * (c_min + c_max)
        cur_half = 0.5 * (c_max - c_min)
        if cur_half > half:
            Q_ext[:, col] = mid + (Q_ext[:, col] - cur_mid) * (half / cur_half)
        else:
            if c_min < lo:
                Q_ext[:, col] += lo - c_min
            elif c_max > hi:
                Q_ext[:, col] -= c_max - hi

    # Orientation rotvec
    Q_ext[:, 3:6] = _generate_rotvec_trajectory(
        rng, N, (0.25, 1.35), rot_scale, rot_bumps
    )

    # Shaft angle a in [-1.02, 1.02]
    a_base = rng.uniform(-0.35, 0.35)
    a_sig = a_base + _smooth_nonstationary_1d(
        rng, N, a_amp, rng.integers(5, 8), 0.28, 1, a_amp * 0.4, (5.0, 9.0)
    )
    a_max = np.max(np.abs(a_sig))
    if a_max > 1.02:
        a_sig = a_sig * (1.02 / a_max)
    Q_ext[:, 6] = a_sig

    # Jaw openings l, r in [0.04, 0.74]
    idx = np.arange(N, dtype=np.float64)
    common_jaw = rng.uniform(0.28, 0.46) + _smooth_nonstationary_1d(
        rng, N, jaw_amp * 0.75, rng.integers(5, 8), 0.25, 1, jaw_amp * 0.45, (4.5, 8.0)
    )
    diff_scale = jaw_amp * (0.65 if asym_closure else 0.35)
    asym_sig = _smooth_nonstationary_1d(
        rng, N, diff_scale, rng.integers(5, 8), 0.30, 2 if asym_closure else 1, diff_scale * 0.5, (4.0, 7.5)
    )
    l_sig = common_jaw + 0.5 * asym_sig
    r_sig = common_jaw - 0.5 * asym_sig

    if asym_closure:
        # Add 1-2 fine correlated/asymmetric closure pinches
        for _ in range(rng.integers(1, 3)):
            c_idx = rng.uniform(16.0, N - 16.0)
            w_l = rng.uniform(5.2, 8.5)
            w_r = rng.uniform(5.2, 8.5)
            lag_r = rng.uniform(-2.5, 2.5)
            depth_l = rng.uniform(0.13, 0.28)
            depth_r = rng.uniform(0.13, 0.28)
            l_sig = l_sig - depth_l * np.exp(-0.5 * ((idx - c_idx) / w_l) ** 2)
            r_sig = r_sig - depth_r * np.exp(-0.5 * ((idx - (c_idx + lag_r)) / w_r) ** 2)

    for col, sig in ((7, l_sig), (8, r_sig)):
        lo, hi = 0.04, 0.74
        s_min, s_max = sig.min(), sig.max()
        if s_max - s_min > (hi - lo):
            sig = lo + (sig - s_min) * ((hi - lo) / (s_max - s_min))
        else:
            if s_min < lo:
                sig = sig + (lo - s_min)
            elif s_max > hi:
                sig = sig - (s_max - hi)
        Q_ext[:, col] = sig

    return Q_ext


def _build_encoder(
    rng: np.random.Generator,
    Q_ext: np.ndarray,
    regime: str,
    T: int,
) -> np.ndarray:
    """Build (T+6, 9) encoder readout strictly following CONTRACT.md."""
    M_rows = T + 6
    Lw = int(rng.integers(-3, 4))
    Ld = int(rng.integers(-3, 4))

    j = np.arange(M_rows, dtype=np.int64)
    # Q_ext index for physical time t is t + 6
    w_idx = (j - 3 - Lw) + 6  # in [0, T+11]
    d_idx = (j - 3 - Ld) + 6  # in [0, T+11]

    p_w = Q_ext[w_idx, 0:3]
    v_w = Q_ext[w_idx, 3:6]
    R_w = Rotation.from_rotvec(v_w).as_matrix()

    # Lever arm h in wrist-local coords, ||h|| in [5, 10] mm
    h_dir = rng.normal(0.0, 1.0, size=3)
    h_dir /= np.linalg.norm(h_dir) + 1e-12
    h_norm = rng.uniform(6.0, 10.0) if regime in ("Transport", "Combined") else rng.uniform(5.0, 9.5)
    h = h_dir * h_norm

    pos_clean = p_w + np.einsum("nij,j->ni", R_w - R_w[0], h)
    ori_clean = v_w.copy()

    # Distal bus on distal clock d(j)
    u_d = Q_ext[d_idx, 6:9]
    v_d = Q_ext[d_idx, 3:6]

    if regime in ("Closure", "Combined"):
        m_lim, b_lim = 0.21, 0.19
    else:
        m_lim, b_lim = 0.16, 0.15

    M_mat = rng.uniform(-m_lim, m_lim, size=(3, 3))
    B_mat = rng.uniform(-b_lim, b_lim, size=(3, 3))
    dist_clean = u_d + (u_d - u_d[0]) @ M_mat.T + (v_d - v_d[0]) @ B_mat.T

    enc = np.concatenate([pos_clean, ori_clean, dist_clean], axis=1)

    # Constant additive offsets (order 1 mm or 0.03 rad)
    off = np.zeros(9, dtype=np.float64)
    off[0:3] = np.clip(rng.normal(0.0, 1.0, size=3), -2.8, 2.8)
    off[3:9] = np.clip(rng.normal(0.0, 0.03, size=6), -0.09, 0.09)
    enc += off[None, :]

    # Cumulative random drift (order 0.02 mm or 0.001 rad per step)
    drift_step = np.zeros((M_rows, 9), dtype=np.float64)
    s_dp = rng.uniform(0.014, 0.021)
    s_da = rng.uniform(0.00070, 0.00105)
    drift_step[1:, 0:3] = rng.normal(0.0, s_dp, size=(M_rows - 1, 3))
    drift_step[1:, 3:9] = rng.normal(0.0, s_da, size=(M_rows - 1, 6))
    enc += np.cumsum(drift_step, axis=0)

    # Smaller independent read noise
    s_rp = rng.uniform(0.003, 0.006)
    s_ra = rng.uniform(0.00015, 0.00030)
    enc[:, 0:3] += rng.normal(0.0, s_rp, size=(M_rows, 3))
    enc[:, 3:9] += rng.normal(0.0, s_ra, size=(M_rows, 6))

    # Persistent jumps at shared row boundaries affecting both buses
    n_jumps = int(rng.integers(2, 4)) if regime == "Combined" else int(rng.integers(1, 3))
    jump_rows: List[int] = []
    for _ in range(40):
        if len(jump_rows) >= n_jumps:
            break
        cand = int(rng.integers(11, M_rows - 9))
        if all(abs(cand - r) >= 13 for r in jump_rows):
            jump_rows.append(cand)
    jump_rows.sort()

    for j_row in jump_rows:
        # Select multiple channels on wrist bus (>=2) and distal bus (>=1)
        n_w_ch = int(rng.integers(2, 6))
        w_chs = rng.choice(6, size=n_w_ch, replace=False)
        n_d_ch = int(rng.integers(1, 4))
        d_chs = rng.choice(3, size=n_d_ch, replace=False) + 6

        for ch in w_chs:
            sign = rng.choice([-1.0, 1.0])
            mag = rng.uniform(0.4, 1.7) if ch < 3 else rng.uniform(0.02, 0.09)
            enc[j_row:, ch] += sign * mag
        for ch in d_chs:
            sign = rng.choice([-1.0, 1.0])
            mag = rng.uniform(0.02, 0.09)
            enc[j_row:, ch] += sign * mag

    return enc


def _build_optics(
    rng: np.random.Generator,
    Q_ext: np.ndarray,
    f: float,
    baseline: float,
    sigma: float,
    regime: str,
    T: int,
) -> np.ndarray:
    """Build (T, 2, 9, 2) optical detections strictly following CONTRACT.md."""
    # 1) Unmarked queue bursts: delay in {1,2,3} for 6..12 frames, at most one head late at any t
    delay = np.zeros((T, 2), dtype=np.int64)
    if regime == "Queue":
        n_bursts = int(rng.integers(2, 4))
    elif regime == "Combined":
        n_bursts = int(rng.integers(1, 3))
    else:
        n_bursts = 1 if rng.random() < 0.7 else 2

    occupied = np.zeros(T, dtype=bool)
    for b_idx in range(n_bursts):
        for _ in range(30):
            length = int(rng.integers(6, 13))
            # Occasionally start near t=0 (including t=0..2) so captures before t=0 occur
            if regime == "Queue" and b_idx == 0 and rng.random() < 0.25:
                t0 = int(rng.integers(0, 3))
            else:
                t0 = int(rng.integers(0, T - length + 1))
            if not occupied[t0 : t0 + length].any():
                cam = int(rng.integers(0, 2))
                d_val = int(rng.integers(1, 4))
                delay[t0 : t0 + length, cam] = d_val
                occupied[t0 : t0 + length] = True
                break

    # Project nominal stereo detections at t - delay(t, c)
    pixels = np.empty((T, 2, 9, 2), dtype=np.float64)
    all_stereo = ref_ops.stereo(Q_ext, f, baseline)  # (T+12, 2, 9, 2)
    t_arr = np.arange(T, dtype=np.int64)
    for c in (0, 1):
        src_idx = (t_arr - delay[:, c]) + 6
        pixels[:, c, :, :] = all_stereo[src_idx, c, :, :]

    # 2) Residual digital stabilization shift (common 2D Gaussian shift per camera per frame)
    shift_std = np.empty((T, 2), dtype=np.float64)
    for c in (0, 1):
        shift_std[:, c] = rng.uniform(0.85, 1.45)

    n_vib = (
        int(rng.integers(3, 5))
        if regime == "Queue"
        else int(rng.integers(2, 4))
        if regime == "Combined"
        else int(rng.integers(1, 3))
    )
    for _ in range(n_vib):
        cam = int(rng.integers(0, 2))
        length = int(rng.integers(9, 18))
        t0 = int(rng.integers(0, T - length + 1))
        high_s = rng.uniform(3.2, 5.5)
        shift_std[t0 : t0 + length, cam] = np.maximum(shift_std[t0 : t0 + length, cam], high_s)

    shifts = rng.normal(0.0, 1.0, size=(T, 2, 1, 2)) * shift_std[:, :, None, None]
    pixels += shifts

    # 3) Independent localization noise std sigma per marker coordinate
    pixels += rng.normal(0.0, sigma, size=pixels.shape)

    # 4) Gross errors: sustained single-track displacement in one camera + isolated false detections
    n_tracks = int(rng.integers(1, 3)) if regime == "Combined" else 1
    for _ in range(n_tracks):
        cam = int(rng.integers(0, 2))
        m = int(rng.integers(0, 9))
        length = int(rng.integers(6, 15))
        t0 = int(rng.integers(0, T - length + 1))
        ang = rng.uniform(0.0, 2.0 * np.pi)
        mag = rng.uniform(8.0, 32.0)
        disp = np.array([np.cos(ang), np.sin(ang)]) * mag
        pixels[t0 : t0 + length, cam, m, :] += disp[None, :] + rng.normal(0.0, 0.8, size=(length, 2))

    iso_rate = 0.018 if regime in ("Combined", "Queue") else 0.012
    iso_mask = rng.random((T, 2, 9)) < iso_rate
    n_iso = int(np.count_nonzero(iso_mask))
    if n_iso > 0:
        angs = rng.uniform(0.0, 2.0 * np.pi, size=n_iso)
        mags = rng.uniform(10.0, 45.0, size=n_iso)
        offsets = np.stack([np.cos(angs) * mags, np.sin(angs) * mags], axis=-1)
        pixels[iso_mask] += offsets

    # 5) Visibility / missing detections -> (NaN, NaN)
    missing = rng.random((T, 2, 9)) < (0.06 if regime == "Combined" else 0.04)

    # Complete outages of 6-10 frames
    if regime == "Combined":
        out_len = int(rng.integers(8, 11))
        out_t0 = int(rng.integers(8, T - out_len - 8))
        missing[out_t0 : out_t0 + out_len, :, :] = True
    elif rng.random() < 0.65:
        out_len = int(rng.integers(6, 9))
        out_t0 = int(rng.integers(8, T - out_len - 8))
        missing[out_t0 : out_t0 + out_len, :, :] = True

    # Monocular window (all 9 markers missing in one camera)
    mono_prob = 0.85 if regime == "Combined" else 0.45
    if rng.random() < mono_prob:
        cam = int(rng.integers(0, 2))
        m_len = int(rng.integers(8, 16) if regime == "Combined" else rng.integers(6, 12))
        m_t0 = int(rng.integers(4, T - m_len - 4))
        missing[m_t0 : m_t0 + m_len, cam, :] = True

    # Extended jaw occlusion (markers 3 and/or 4)
    jaw_occ_prob = 0.85 if regime in ("Closure", "Combined") else 0.45
    if rng.random() < jaw_occ_prob:
        j_len = int(rng.integers(9, 17) if regime in ("Closure", "Combined") else rng.integers(8, 14))
        j_t0 = int(rng.integers(4, T - j_len - 4))
        both_cams = rng.random() < (0.45 if regime == "Combined" else 0.25)
        cams = [0, 1] if both_cams else [int(rng.integers(0, 2))]
        jaw_choice = int(rng.integers(0, 3))  # 0->marker3, 1->marker4, 2->both
        markers = [3] if jaw_choice == 0 else [4] if jaw_choice == 1 else [3, 4]
        for c in cams:
            for m in markers:
                missing[j_t0 : j_t0 + j_len, c, m] = True

    pixels[missing] = np.nan

    # 6) Independent per-camera jaw label exchange (3 <-> 4, including visibility!)
    for c in (0, 1):
        swap_prob = 0.80 if regime in ("Closure", "Combined") else 0.55
        if rng.random() < swap_prob:
            n_swaps = int(rng.integers(1, 3)) if regime in ("Closure", "Combined") else 1
            for _ in range(n_swaps):
                s_len = int(rng.integers(8, 22))
                s_t0 = int(rng.integers(0, T - s_len + 1))
                tmp = pixels[s_t0 : s_t0 + s_len, c, 3, :].copy()
                pixels[s_t0 : s_t0 + s_len, c, 3, :] = pixels[s_t0 : s_t0 + s_len, c, 4, :]
                pixels[s_t0 : s_t0 + s_len, c, 4, :] = tmp

    return pixels


def _verify_true_foreground(Q: np.ndarray, f: float) -> bool:
    """Confirm true foreground F is present on every scored frame."""
    for _, sem, _ in ref_ops.fields(Q, f):
        if not np.any(sem > 0):
            return False
    return True


def generate_scored_suite(
    master_seed: int = 2026123101,
    clips_per_regime: int = 144,
    T: int = 76,
) -> Dict[str, List[Clip]]:
    """Generate 4 regimes x 144 clips = 576 deterministic hidden clips."""
    ss = np.random.SeedSequence(master_seed)
    regime_seeds = ss.spawn(len(ref_ops.REGIME_NAMES))
    suite: Dict[str, List[Clip]] = {}

    for reg_name, reg_ss in zip(ref_ops.REGIME_NAMES, regime_seeds):
        clip_seeds = reg_ss.spawn(clips_per_regime)
        clips: List[Clip] = []
        for idx, cs in enumerate(clip_seeds):
            rng = np.random.default_rng(cs)
            for attempt in range(20):
                f = float(rng.uniform(530.0, 625.0))
                baseline = float(rng.uniform(5.4, 7.0))
                sigma = float(rng.uniform(0.65, 0.95))
                Q_ext = _generate_true_trajectory(rng, reg_name, T)
                Q = Q_ext[6 : 6 + T].copy()
                if not _verify_true_foreground(Q, f):
                    continue
                enc = _build_encoder(rng, Q_ext, reg_name, T)
                pixels = _build_optics(rng, Q_ext, f, baseline, sigma, reg_name, T)
                # Ensure non-degenerate optical support across clip
                vis_per_frame_cam = np.sum(np.isfinite(pixels[:, :, :, 0]), axis=2)  # (T, 2)
                usable_frames = int(np.sum(np.any(vis_per_frame_cam >= 5, axis=1)))
                bino_frames = int(np.sum(np.all(vis_per_frame_cam >= 5, axis=1)))
                if usable_frames >= 36 and bino_frames >= 22:
                    clips.append(
                        Clip(
                            clip_id=f"{reg_name.lower()}_{idx:03d}",
                            regime=reg_name,
                            T=T,
                            Q=Q,
                            pixels=pixels,
                            enc=enc,
                            f=f,
                            baseline=baseline,
                            sigma=sigma,
                        )
                    )
                    break
            else:
                raise RuntimeError(f"Failed to generate valid clip {reg_name}_{idx}")
        suite[reg_name] = clips

    return suite


def generate_boundary_clips(master_seed: int = 2026123102) -> List[Clip]:
    """Generate the 3 unscored boundary clips (T=10, 26, 26) per CONTRACT.md."""
    rng = np.random.default_rng(master_seed)
    clips: List[Clip] = []

    # 1) T=10 short motion clip (clean/simple measurements)
    T1 = 10
    f1, b1, s1 = 555.0, 6.0, 0.65
    t1 = np.linspace(0.0, 1.0, T1 + 12)
    Q1_ext = np.zeros((T1 + 12, 9), dtype=np.float64)
    Q1_ext[:, 0] = -4.0 + 8.0 * t1
    Q1_ext[:, 1] = 2.5 * np.sin(np.pi * t1)
    Q1_ext[:, 2] = 86.0 + 4.0 * np.cos(np.pi * t1)
    Q1_ext[:, 3] = 0.2 * np.sin(np.pi * t1)
    Q1_ext[:, 4] = -0.15 + 0.3 * t1
    Q1_ext[:, 5] = 0.25
    Q1_ext[:, 6] = -0.2 + 0.4 * t1
    Q1_ext[:, 7] = 0.25 + 0.15 * np.sin(np.pi * t1)
    Q1_ext[:, 8] = 0.30 - 0.10 * t1
    Q1 = Q1_ext[6 : 6 + T1].copy()
    pix1 = ref_ops.stereo(Q1, f1, b1) + rng.normal(0.0, s1, size=(T1, 2, 9, 2))
    enc1 = Q1_ext[3 : 3 + T1 + 6].copy()
    enc1[:, 0:3] += rng.normal(0.0, 0.01, size=(T1 + 6, 3))
    enc1[:, 3:9] += rng.normal(0.0, 0.0005, size=(T1 + 6, 6))
    clips.append(Clip("boundary_short_t10", "Boundary", T1, Q1, pix1, enc1, f1, b1, s1))

    # 2) T=26 out-of-range encoder clip (encoder exceeds physical output bounds!)
    T2 = 26
    f2, b2, s2 = 552.0, 6.0, 0.7
    t2 = np.linspace(0.0, 1.0, T2 + 12)
    Q2_ext = np.zeros((T2 + 12, 9), dtype=np.float64)
    Q2_ext[:, 0] = 31.0 + 4.0 * np.sin(2.0 * np.pi * t2)
    Q2_ext[:, 1] = -28.0 + 5.0 * np.cos(2.0 * np.pi * t2)
    Q2_ext[:, 2] = 114.0 + 4.0 * np.sin(np.pi * t2)
    Q2_ext[:, 3] = 0.9 + 0.3 * t2
    Q2_ext[:, 4] = -0.7 + 0.2 * np.sin(np.pi * t2)
    Q2_ext[:, 5] = 0.8
    Q2_ext[:, 6] = 0.95 + 0.12 * np.sin(np.pi * t2)
    Q2_ext[:, 7] = 0.06 + 0.04 * np.sin(2.0 * np.pi * t2)
    Q2_ext[:, 8] = 0.72 + 0.04 * np.cos(2.0 * np.pi * t2)
    Q2 = Q2_ext[6 : 6 + T2].copy()
    pix2 = ref_ops.stereo(Q2, f2, b2) + rng.normal(0.0, s2, size=(T2, 2, 9, 2))
    # Push encoder well outside physical bounds across all axes
    enc2 = Q2_ext[3 : 3 + T2 + 6].copy()
    enc2[:, 0] += 18.0    # X > 40
    enc2[:, 1] -= 22.0    # Y < -40
    enc2[:, 2] += 24.0    # Z > 125
    enc2[:, 3:6] *= 2.0   # ||v|| > 2.5
    enc2[:, 6] += 0.65    # a > 1.2
    enc2[:, 7] -= 0.35    # l < 0
    enc2[:, 8] += 0.35    # r > 0.8
    clips.append(Clip("boundary_oor_enc_t26", "Boundary", T2, Q2, pix2, enc2, f2, b2, s2))

    # 3) T=26 missing optics at both ends AND out-of-image detections
    T3 = 26
    f3, b3, s3 = 560.0, 6.0, 0.75
    t3 = np.linspace(0.0, 1.0, T3 + 12)
    Q3_ext = np.zeros((T3 + 12, 9), dtype=np.float64)
    # Near edges so some markers project outside [0, 640] x [0, 480]
    Q3_ext[:, 0] = 32.0 + 4.0 * np.sin(np.pi * t3)
    Q3_ext[:, 1] = 24.0 + 4.0 * np.cos(np.pi * t3)
    Q3_ext[:, 2] = 56.0 + 3.0 * t3
    Q3_ext[:, 3] = 0.25 * np.cos(np.pi * t3)
    Q3_ext[:, 4] = 0.35
    Q3_ext[:, 5] = -0.3 + 0.25 * t3
    Q3_ext[:, 6] = -0.4 + 0.5 * t3
    Q3_ext[:, 7] = 0.35 + 0.15 * np.sin(2.0 * np.pi * t3)
    Q3_ext[:, 8] = 0.30 + 0.12 * np.cos(2.0 * np.pi * t3)
    Q3 = Q3_ext[6 : 6 + T3].copy()
    pix3 = ref_ops.stereo(Q3, f3, b3) + rng.normal(0.0, s3, size=(T3, 2, 9, 2))
    # Verify some visible detections fall outside [0, 640] x [0, 480]
    pix3[:5, :, :, :] = np.nan
    pix3[-5:, :, :, :] = np.nan
    assert np.any((pix3[..., 0] > 640.0) | (pix3[..., 0] < 0.0) | (pix3[..., 1] > 480.0) | (pix3[..., 1] < 0.0))
    enc3 = Q3_ext[3 : 3 + T3 + 6].copy()
    enc3[:, 0:3] += np.array([0.8, -0.6, 1.1])
    enc3[:, 3:9] += np.array([0.02, -0.02, 0.01, -0.02, 0.02, -0.01])
    clips.append(Clip("boundary_end_gaps_ooi_t26", "Boundary", T3, Q3, pix3, enc3, f3, b3, s3))

    return clips


def generate_sensor_probes(master_seed: int = 2026123103) -> Dict[str, Tuple[Clip, Clip]]:
    """Generate the two paired sensor-response probes (T=40) per CONTRACT.md."""
    rng = np.random.default_rng(master_seed)
    T = 40
    f, baseline, sigma = 556.0, 6.0, 0.65

    def _base_traj(seed_rng: np.random.Generator) -> np.ndarray:
        N = T + 12
        t = np.linspace(0.0, 1.0, N)
        Q_ext = np.zeros((N, 9), dtype=np.float64)
        Q_ext[:, 0] = -2.0 + 7.0 * np.sin(2.0 * np.pi * 0.65 * t + 0.3)
        Q_ext[:, 1] = 1.5 + 5.0 * np.cos(2.0 * np.pi * 0.55 * t - 0.2)
        Q_ext[:, 2] = 88.0 + 6.0 * np.sin(2.0 * np.pi * 0.45 * t + 0.7)
        Q_ext[:, 3] = 0.25 * np.sin(2.0 * np.pi * 0.5 * t)
        Q_ext[:, 4] = -0.20 + 0.35 * np.cos(2.0 * np.pi * 0.4 * t)
        Q_ext[:, 5] = 0.15 + 0.20 * np.sin(2.0 * np.pi * 0.6 * t)
        Q_ext[:, 6] = 0.25 * np.sin(2.0 * np.pi * 0.7 * t)
        Q_ext[:, 7] = 0.32 + 0.14 * np.sin(2.0 * np.pi * 0.8 * t)
        Q_ext[:, 8] = 0.28 + 0.12 * np.cos(2.0 * np.pi * 0.75 * t)
        return Q_ext

    # Pair 1: Optical X displacement (+3.5 mm) with unchanged encoder, same noise realization, zero lag
    Q1_ext = _base_traj(rng)
    Q1_base = Q1_ext[6 : 6 + T].copy()
    Q1_disp = Q1_base.copy()
    Q1_disp[:, 0] += 3.5

    pix_noise_1 = rng.normal(0.0, sigma, size=(T, 2, 9, 2))
    enc_noise_1 = np.concatenate(
        [rng.normal(0.0, 0.008, size=(T + 6, 3)), rng.normal(0.0, 0.0004, size=(T + 6, 6))],
        axis=1,
    )
    enc1 = Q1_ext[3 : 3 + T + 6].copy() + enc_noise_1
    pix1_base = ref_ops.stereo(Q1_base, f, baseline) + pix_noise_1
    pix1_disp = ref_ops.stereo(Q1_disp, f, baseline) + pix_noise_1

    opt_pair = (
        Clip("probe_opt_base", "Probe", T, Q1_base, pix1_base, enc1.copy(), f, baseline, sigma),
        Clip("probe_opt_disp", "Probe", T, Q1_disp, pix1_disp, enc1.copy(), f, baseline, sigma),
    )

    # Pair 2: Identical optics missing at t=12..27 inclusive; encoder X bump ±4.5 exp(-0.5((j-3-20)/3)^2)
    Q2_ext = _base_traj(rng)
    Q2_ext[:, 0] *= -0.8
    Q2_base = Q2_ext[6 : 6 + T].copy()
    pix_noise_2 = rng.normal(0.0, sigma, size=(T, 2, 9, 2))
    pix2 = ref_ops.stereo(Q2_base, f, baseline) + pix_noise_2
    pix2[12:28, :, :, :] = np.nan

    enc_noise_2 = np.concatenate(
        [rng.normal(0.0, 0.008, size=(T + 6, 3)), rng.normal(0.0, 0.0004, size=(T + 6, 6))],
        axis=1,
    )
    j_arr = np.arange(T + 6, dtype=np.float64)
    bump = 4.5 * np.exp(-0.5 * ((j_arr - 3.0 - 20.0) / 3.0) ** 2)

    enc2_base = Q2_ext[3 : 3 + T + 6].copy() + enc_noise_2
    enc2_pos = enc2_base.copy()
    enc2_pos[:, 0] += bump
    enc2_neg = enc2_base.copy()
    enc2_neg[:, 0] -= bump

    enc_pair = (
        Clip("probe_enc_pos", "Probe", T, Q2_base, pix2.copy(), enc2_pos, f, baseline, sigma),
        Clip("probe_enc_neg", "Probe", T, Q2_base, pix2.copy(), enc2_neg, f, baseline, sigma),
    )

    return {"optical": opt_pair, "encoder": enc_pair}
