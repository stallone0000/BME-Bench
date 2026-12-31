"""Independent hidden workload generator strictly faithful to CONTRACT.md.

Generates:
- 3 unscored boundary clips (T=10, 26, 26)
- 2 paired sensor-response probes (T=40 each)
- 4 operating regimes x 144 scored clips (T=76)
"""
from typing import Dict, List, Tuple
import numpy as np
from ref_ops import stereo, Rotation

MASTER_SEED = 173853389
CLIPS_PER_REGIME = 144
SCORED_T = 76
REPEAT_CLIP_INDEX = 17

REGIME_NAMES = ("transport", "closure", "queue", "combined")


def _rng_for(tag: int, idx: int = 0) -> np.random.Generator:
    ss = np.random.SeedSequence([MASTER_SEED, tag, idx])
    return np.random.default_rng(ss)


def _smooth_gp(rng: np.random.Generator, n: int, sigma_frames: float) -> np.ndarray:
    pad = int(np.ceil(4.0 * sigma_frames)) + 6
    z = rng.standard_normal(n + 2 * pad)
    r = int(np.ceil(3.5 * sigma_frames))
    k = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma_frames) ** 2)
    w /= np.sqrt(np.sum(w * w))
    return np.convolve(z, w, mode="same")[pad : pad + n]


def _generate_trajectory(rng: np.random.Generator, T: int, regime: int) -> np.ndarray:
    """Generate smooth nonstationary trajectory q_full of shape (T+12, 9) for k=-6..T+5."""
    N = T + 12
    tau = (np.arange(N, dtype=np.float64) - 6.0) / 30.0
    dur = max(T / 30.0, 0.5)

    # Regime motion profiles: smooth, nonstationary, multi-scale, zero guaranteed rest
    if regime == 0:  # rapid_transport
        pos_amp, rot_amp, jaw_amp, freq_mul, gp_sig = 1.48, 1.38, 1.05, 1.36, 5.8
    elif regime == 1:  # fine_closure
        pos_amp, rot_amp, jaw_amp, freq_mul, gp_sig = 0.78, 0.96, 1.42, 1.15, 6.8
    elif regime == 2:  # view_delays
        pos_amp, rot_amp, jaw_amp, freq_mul, gp_sig = 1.24, 1.18, 1.12, 1.22, 6.4
    elif regime == 3:  # transmission_coupling
        pos_amp, rot_amp, jaw_amp, freq_mul, gp_sig = 1.05, 1.08, 1.42, 1.18, 6.5
    elif regime == 4:  # partial_visibility
        pos_amp, rot_amp, jaw_amp, freq_mul, gp_sig = 1.08, 1.06, 1.15, 1.14, 6.8
    else:  # combined_disturbances
        pos_amp, rot_amp, jaw_amp, freq_mul, gp_sig = 1.22, 1.20, 1.30, 1.24, 6.3

    for _ in range(30):
        q = np.zeros((N, 9), dtype=np.float64)
        q[:, 0] = rng.uniform(-7.0, 7.0)
        q[:, 1] = rng.uniform(-5.0, 5.0)
        q[:, 2] = rng.uniform(81.0, 101.0)
        ax0 = rng.standard_normal(3)
        ax0 /= max(np.linalg.norm(ax0), 1e-9)
        q[:, 3:6] = ax0 * rng.uniform(0.25, 1.05)
        q[:, 6] = rng.uniform(-0.28, 0.28)
        base_jaw = rng.uniform(0.18, 0.36) if regime == 1 else rng.uniform(0.24, 0.44)
        q[:, 7] = base_jaw + rng.uniform(-0.05, 0.05)
        q[:, 8] = base_jaw + rng.uniform(-0.05, 0.05)

        # Translations: chirp + AM/FM + smooth GP + localized rapid correction
        base_pos_amp = np.array([7.2, 5.4, 7.0]) * pos_amp
        for c in range(3):
            f1 = rng.uniform(0.24, 0.56) * freq_mul
            chirp = rng.uniform(-0.14, 0.14) * freq_mul
            p1 = rng.uniform(0.0, 2.0 * np.pi)
            f2 = rng.uniform(0.52, 0.88) * freq_mul
            p2 = rng.uniform(0.0, 2.0 * np.pi)
            fm = rng.uniform(0.14, 0.36)
            env = 1.0 + 0.25 * np.sin(2.0 * np.pi * fm * tau + rng.uniform(0.0, 2.0 * np.pi))
            sig = (
                0.52 * np.sin(2.0 * np.pi * (f1 * tau + 0.5 * chirp * tau * tau) + p1) * env
                + 0.24 * np.sin(2.0 * np.pi * f2 * tau + p2)
                + 0.30 * _smooth_gp(rng, N, rng.uniform(gp_sig, gp_sig + 2.0))
            )
            tc = rng.uniform(0.16 * dur, 0.84 * dur)
            w = rng.uniform(0.19, 0.34) / np.sqrt(freq_mul)
            sig += rng.uniform(-0.55, 0.55) * np.tanh((tau - tc) / w)
            q[:, c] += base_pos_amp[c] * sig

        # Reorientation (rotvec)
        for c in range(3, 6):
            f1 = rng.uniform(0.22, 0.52) * freq_mul
            chirp = rng.uniform(-0.10, 0.10) * freq_mul
            p1 = rng.uniform(0.0, 2.0 * np.pi)
            sig = (
                0.54 * np.sin(2.0 * np.pi * (f1 * tau + 0.5 * chirp * tau * tau) + p1)
                + 0.32 * _smooth_gp(rng, N, rng.uniform(gp_sig + 0.4, gp_sig + 2.4))
            )
            tc = rng.uniform(0.16 * dur, 0.84 * dur)
            w = rng.uniform(0.20, 0.36)
            sig += rng.uniform(-0.48, 0.48) * np.tanh((tau - tc) / w)
            q[:, c] += (0.28 * rot_amp) * sig

        # Shaft angle a
        f_a = rng.uniform(0.26, 0.60) * freq_mul
        p_a = rng.uniform(0.0, 2.0 * np.pi)
        tc_a = rng.uniform(0.16 * dur, 0.84 * dur)
        w_a = rng.uniform(0.19, 0.35)
        q[:, 6] += (0.29 * jaw_amp) * (
            0.52 * np.sin(2.0 * np.pi * f_a * tau + p_a)
            + 0.32 * _smooth_gp(rng, N, rng.uniform(gp_sig, gp_sig + 2.0))
            + rng.uniform(-0.50, 0.50) * np.tanh((tau - tc_a) / w_a)
        )

        # Correlated jaw closures + independent l, r articulation
        n_closures = 2 if regime in (1, 3, 5) else 1
        shared = np.zeros(N, dtype=np.float64)
        for _cl in range(n_closures):
            tc = rng.uniform(0.16 * dur, 0.84 * dur)
            w = rng.uniform(0.18, 0.32)
            depth = rng.uniform(0.12, 0.24) * jaw_amp
            shared -= depth * np.exp(-0.5 * ((tau - tc) / w) ** 2)

        for col in (7, 8):
            f_j = rng.uniform(0.28, 0.64) * freq_mul
            p_j = rng.uniform(0.0, 2.0 * np.pi)
            skew = rng.uniform(-0.04, 0.04)
            sh = np.interp(tau + skew, tau, shared)
            q[:, col] += sh * rng.uniform(0.86, 1.14) + (0.12 * jaw_amp) * (
                0.50 * np.sin(2.0 * np.pi * f_j * tau + p_j)
                + 0.36 * _smooth_gp(rng, N, rng.uniform(gp_sig, gp_sig + 2.0))
            )

        rn = np.linalg.norm(q[:, 3:6], axis=1)
        if (
            np.all(np.abs(q[:, 0]) <= 22.0)
            and np.all(np.abs(q[:, 1]) <= 15.5)
            and np.all((q[:, 2] >= 67.0) & (q[:, 2] <= 113.0))
            and np.all(rn <= 2.0)
            and np.all(np.abs(q[:, 6]) <= 0.95)
            and np.all((q[:, 7] >= 0.025) & (q[:, 7] <= 0.72))
            and np.all((q[:, 8] >= 0.025) & (q[:, 8] <= 0.72))
        ):
            return q

    # Soft projection fallback preserving smoothness
    q[:, 0] = 20.0 * np.tanh(q[:, 0] / 20.0)
    q[:, 1] = 14.0 * np.tanh(q[:, 1] / 14.0)
    q[:, 2] = 90.0 + 20.0 * np.tanh((q[:, 2] - 90.0) / 20.0)
    rn = np.linalg.norm(q[:, 3:6], axis=1, keepdims=True)
    scale = np.where(rn > 1e-9, (1.9 * np.tanh(rn / 1.9)) / np.maximum(rn, 1e-9), 1.0)
    q[:, 3:6] *= scale
    q[:, 6] = 0.90 * np.tanh(q[:, 6] / 0.90)
    q[:, 7:9] = 0.37 + 0.33 * np.tanh((q[:, 7:9] - 0.37) / 0.33)
    return q


def _sample_coupling_matrix(rng: np.random.Generator, regime: int) -> np.ndarray:
    """Sample 3x3 signed distal transmission coupling matrix M with |M_ab| <= 0.21."""
    if regime == 3:
        lo, hi = 0.085, 0.165
    elif regime == 5:
        lo, hi = 0.075, 0.150
    else:
        lo, hi = 0.06, 0.11
    mag = rng.uniform(lo, hi, size=(3, 3))
    sign = rng.choice([-1.0, 1.0], size=(3, 3))
    M = mag * sign
    # Guarantee strictly bounded |M_ab| <= 0.205 < 0.21 and well-conditioned I + M
    M = np.clip(M, -0.205, 0.205)
    return M


def _sample_lags(rng: np.random.Generator, regime: int) -> Tuple[int, int]:
    """Sample constant integer lags Lw, Ld in [-3, 3]."""
    if regime == 3:
        # Emphasize non-coincident lags with nontrivial separation
        for _ in range(20):
            lw = int(rng.integers(-3, 4))
            ld = int(rng.integers(-3, 4))
            if abs(lw - ld) >= 2:
                return lw, ld
    if regime == 5:
        lw = int(rng.integers(-3, 4))
        ld = int(rng.integers(-3, 4))
        if lw == ld and rng.random() < 0.85:
            ld = int(rng.choice([x for x in range(-3, 4) if x != lw]))
        return lw, ld
    # General regimes: full [-3, 3], allowing coincidence ~14% of the time
    lw = int(rng.integers(-3, 4))
    ld = int(rng.integers(-3, 4))
    return lw, ld


def _generate_encoder(
    rng: np.random.Generator, q_full: np.ndarray, T: int, regime: int
) -> Tuple[np.ndarray, Dict]:
    """Build encoder (T+6, 9) with separate lags, distal coupling M, offset, drift, read noise & shared-row jumps."""
    Lw, Ld = _sample_lags(rng, regime)
    M = _sample_coupling_matrix(rng, regime)

    # Row j = 0..T+5: wrist at j - 3 - Lw, distal at j - 3 - Ld
    # In q_full, index 6 corresponds to optical t = 0
    j_idx = np.arange(T + 6, dtype=np.int64)
    w_idx = j_idx - 3 - Lw + 6
    d_idx = j_idx - 3 - Ld + 6
    assert w_idx.min() >= 0 and w_idx.max() < len(q_full)
    assert d_idx.min() >= 0 and d_idx.max() < len(q_full)

    enc = np.zeros((T + 6, 9), dtype=np.float64)
    enc[:, :6] = q_full[w_idx, :6]

    u_j = q_full[d_idx, 6:9]
    u_0 = u_j[0:1, :]
    enc[:, 6:9] = u_j + (u_j - u_0) @ M.T

    # Residual tool-centre registration at a flange. Only the initial
    # position has been zeroed. Rotation reintroduces the lever error.
    r = Rotation.from_rotvec(q_full[w_idx, 3:6]).as_matrix()
    lever = rng.normal(size=3)
    lever *= rng.uniform(5, 10) / np.linalg.norm(lever)
    enc[:, :3] += (r - r[0]) @ lever

    # The distal cable bundle also bends at the wrist. Its reference
    # orientation belongs to the distal sampling time.
    phi = q_full[d_idx, 3:6]
    gain = .19 if regime in (1,5) else .14
    bend = rng.uniform(-gain, gain, size=(3, 3))
    enc[:, 6:] += (phi - phi[0]) @ bend.T

    # Additive constant offsets (order 1 mm or 0.03 rad)
    off_p = rng.normal(0.0, 1.05, size=3)
    off_a = rng.normal(0.0, 0.032, size=6)
    enc[:, :3] += off_p
    enc[:, 3:9] += off_a

    # Cumulative random drift (order 0.02 mm or 0.001 rad per step)
    drift_mul = 1.08 if regime in (3, 5) else 1.0
    drift_p_std = rng.uniform(0.019, 0.025) * drift_mul
    drift_a_std = rng.uniform(0.00080, 0.00112) * drift_mul
    steps = np.zeros((T + 6, 9), dtype=np.float64)
    steps[1:, :3] = rng.normal(0.0, drift_p_std, size=(T + 5, 3))
    steps[1:, 3:9] = rng.normal(0.0, drift_a_std, size=(T + 5, 6))
    enc += np.cumsum(steps, axis=0)

    # Smaller independent read noise
    read_p_std = rng.uniform(0.005, 0.0085)
    read_a_std = rng.uniform(0.00024, 0.00040)
    enc[:, :3] += rng.normal(0.0, read_p_std, size=(T + 6, 3))
    enc[:, 3:9] += rng.normal(0.0, read_a_std, size=(T + 6, 6))

    # Persistent jumps at shared row boundaries affecting both wrist and distal buses
    if regime in (3, 5):
        n_jumps = int(rng.choice([2, 3]))
    else:
        n_jumps = int(rng.choice([1, 2]))

    jump_rows: List[int] = []
    for _ in range(40):
        if len(jump_rows) >= n_jumps:
            break
        cand = int(rng.integers(10, T + 2))
        if all(abs(cand - r) >= 12 for r in jump_rows):
            jump_rows.append(cand)
    jump_rows.sort()

    for jr in jump_rows:
        # Affect multiple channels on BOTH buses simultaneously
        w_mask = np.zeros(6, dtype=bool)
        w_k = int(rng.integers(3, 7))
        w_mask[rng.choice(6, size=w_k, replace=False)] = True
        d_mask = np.zeros(3, dtype=bool)
        d_k = int(rng.integers(2, 4))
        d_mask[rng.choice(3, size=d_k, replace=False)] = True

        jmp = np.zeros(9, dtype=np.float64)
        for c in range(3):
            if w_mask[c]:
                jmp[c] = rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.65)
        for c in range(3, 6):
            if w_mask[c]:
                jmp[c] = rng.choice([-1.0, 1.0]) * rng.uniform(0.022, 0.088)
        for c in range(3):
            if d_mask[c]:
                jmp[6 + c] = rng.choice([-1.0, 1.0]) * rng.uniform(0.022, 0.088)
        enc[jr:, :] += jmp

    meta = {"Lw": Lw, "Ld": Ld, "n_jumps": len(jump_rows), "jump_rows": jump_rows}
    return enc, meta


def _generate_optical(
    rng: np.random.Generator,
    q_full: np.ndarray,
    T: int,
    f: float,
    baseline: float,
    sigma: float,
    regime: int,
) -> Tuple[np.ndarray, Dict]:
    """Build noisy/defective stereo pixels (T, 2, 9, 2) per CONTRACT.md."""
    # 1. Queue bursts d(t, c) in {0, 1, 2, 3}, duration 6-12, at most one camera delayed at any t
    d = np.zeros((T, 2), dtype=np.int64)
    if regime == 2:
        n_bursts = 4
    elif regime == 5:
        n_bursts = 3
    elif regime == 0:
        n_bursts = 2
    else:
        n_bursts = int(rng.choice([1, 2]))

    occupied = np.zeros(T, dtype=bool)
    burst_info = []
    for b_i in range(n_bursts):
        for _ in range(40):
            length = int(rng.integers(9, 13)) if regime in (2, 5) else int(rng.integers(7, 13))
            if b_i == 0 and regime in (2, 5) and rng.random() < 0.35:
                # Explicitly exercise captures before t=0
                t0 = int(rng.integers(0, 3))
            else:
                t0 = int(rng.integers(0, T - length + 1))
            if not np.any(occupied[t0 : t0 + length]):
                cam = int(rng.integers(0, 2))
                if regime in (2, 5):
                    # Include stealthy 1-frame lags alongside 2-3 frame lags
                    delay = int(rng.choice([1, 1, 2, 3]))
                else:
                    delay = int(rng.choice([1, 1, 2, 3]))
                d[t0 : t0 + length, cam] = delay
                occupied[t0 : t0 + length] = True
                burst_info.append((cam, t0, length, delay))
                break

    assert not np.any((d[:, 0] > 0) & (d[:, 1] > 0))

    # Project stereo at t - d(t, c)
    pixels = np.empty((T, 2, 9, 2), dtype=np.float64)
    for c in range(2):
        src_idx = np.arange(T, dtype=np.int64) - d[:, c] + 6
        assert src_idx.min() >= 0 and src_idx.max() < len(q_full)
        proj = stereo(q_full[src_idx], f, baseline)
        pixels[:, c, :, :] = proj[:, c, :, :]

    # Digital stabilization residuals act on packets, not keypoints.
    # Each head has its own episodes of high vibration.
    for c in range(2):
        sd = np.full(T, rng.uniform(.85, 1.45))
        for _ in range(2 if regime in (2, 5) else 1):
            width = int(rng.integers(9, 18))
            start = int(rng.integers(T-width+1))
            sd[start:start+width] = rng.uniform(3.2, 5.5)
        pixels[:, c] += rng.normal(size=(T,1,2)) * sd[:,None,None]

    # Add independent Gaussian localization noise
    pixels += rng.normal(0.0, sigma, size=pixels.shape)

    # 2. Visibility losses BEFORE label swap (so swapping 3 and 4 swaps their visibility too)
    # Scattered marker dropouts
    drop_rate = 0.075 if regime == 4 else (0.055 if regime == 5 else 0.035)
    drop_mask = rng.random((T, 2, 9)) < drop_rate
    pixels[drop_mask] = np.nan

    # Complete outage (6-10 frames, both cameras, all markers)
    if regime in (4, 5):
        out_len = int(rng.integers(8, 11))
    else:
        out_len = int(rng.integers(6, 10))
    out_t0 = int(rng.integers(8, T - out_len - 6))
    pixels[out_t0 : out_t0 + out_len, :, :, :] = np.nan

    # Monocular window (one camera completely missing)
    if regime in (4, 5) or (regime == 2 and rng.random() < 0.65) or rng.random() < 0.45:
        mono_len = int(rng.integers(10, 19)) if regime in (4, 5) else int(rng.integers(7, 14))
        mono_t0 = int(rng.integers(4, T - mono_len - 3))
        mono_cam = int(rng.integers(0, 2))
        pixels[mono_t0 : mono_t0 + mono_len, mono_cam, :, :] = np.nan

    # Extended jaw occlusion (markers 3 and/or 4 missing in one or both cameras)
    if regime in (1, 3, 4, 5) or rng.random() < 0.65:
        jaw_len = int(rng.integers(14, 23)) if regime in (4, 5) else int(rng.integers(9, 17))
        jaw_t0 = int(rng.integers(5, T - jaw_len - 4))
        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Both cameras lose both jaw tips
            pixels[jaw_t0 : jaw_t0 + jaw_len, :, 3:5, :] = np.nan
        elif mode == 1:
            # Both cameras lose one jaw tip, one camera loses the other
            m_hide = int(rng.choice([3, 4]))
            c_hide = int(rng.integers(0, 2))
            pixels[jaw_t0 : jaw_t0 + jaw_len, :, m_hide, :] = np.nan
            pixels[jaw_t0 : jaw_t0 + jaw_len, c_hide, 7 - m_hide, :] = np.nan
        else:
            # One camera loses both tips for full window, other camera loses partial
            c_hide = int(rng.integers(0, 2))
            pixels[jaw_t0 : jaw_t0 + jaw_len, c_hide, 3:5, :] = np.nan
            sub = max(5, jaw_len // 2)
            pixels[jaw_t0 : jaw_t0 + sub, 1 - c_hide, 3:5, :] = np.nan

    # 3. Gross errors: sustained single-track displacement + isolated false detections
    n_sust = 2 if regime in (4, 5) else 1
    for _ in range(n_sust):
        s_len = int(rng.integers(6, 14))
        s_t0 = int(rng.integers(3, T - s_len - 2))
        s_cam = int(rng.integers(0, 2))
        s_m = int(rng.integers(0, 9))
        ang = rng.uniform(0.0, 2.0 * np.pi)
        mag = rng.uniform(8.0, 28.0)
        shift = np.array([np.cos(ang), np.sin(ang)]) * mag
        # Slight drift in the displaced track
        step = rng.normal(0.0, 0.35, size=(s_len, 2))
        sl = pixels[s_t0 : s_t0 + s_len, s_cam, s_m, :]
        vis = np.isfinite(sl[:, 0])
        sl[vis] += shift + np.cumsum(step, axis=0)[vis]

    n_iso = int(rng.integers(6, 13)) if regime in (0, 2, 5) else int(rng.integers(4, 10))
    for _ in range(n_iso):
        it = int(rng.integers(0, T))
        ic = int(rng.integers(0, 2))
        im = int(rng.integers(0, 9))
        if np.isfinite(pixels[it, ic, im, 0]):
            ang = rng.uniform(0.0, 2.0 * np.pi)
            mag = rng.uniform(10.0, 45.0)
            pixels[it, ic, im, :] += np.array([np.cos(ang), np.sin(ang)]) * mag

    # 4. Sustained independent 3 <-> 4 label swaps per camera (including visibility!)
    swap_counts = [0, 0]
    for c in range(2):
        if regime in (1, 5):
            n_sw = int(rng.choice([1, 2]))
        else:
            n_sw = 1 if rng.random() < 0.80 else 0
        used = np.zeros(T, dtype=bool)
        for _ in range(n_sw):
            sw_len = int(rng.integers(10, 25)) if regime in (1, 5) else int(rng.integers(8, 20))
            sw_t0 = int(rng.integers(2, T - sw_len - 1))
            if not np.any(used[sw_t0 : sw_t0 + sw_len]):
                used[sw_t0 : sw_t0 + sw_len] = True
                tmp = pixels[sw_t0 : sw_t0 + sw_len, c, 3, :].copy()
                pixels[sw_t0 : sw_t0 + sw_len, c, 3, :] = pixels[sw_t0 : sw_t0 + sw_len, c, 4, :]
                pixels[sw_t0 : sw_t0 + sw_len, c, 4, :] = tmp
                swap_counts[c] += 1

    meta = {"n_bursts": len(burst_info), "swap_counts": swap_counts}
    return pixels, meta


def generate_scored_clip(regime: int, clip_idx: int) -> Dict:
    """Deterministically generate one scored clip (T=76) for the given regime and index."""
    rng = _rng_for(100 + regime, clip_idx)
    T = SCORED_T
    f = float(rng.uniform(530.0, 625.0))
    baseline = float(rng.uniform(5.4, 7.0))
    sigma = float(rng.uniform(0.65, 0.95))

    profile = (0,1,2,5)[regime]
    q_full = _generate_trajectory(rng, T, profile)
    Q = q_full[6 : 6 + T].copy()
    enc, enc_meta = _generate_encoder(rng, q_full, T, profile)
    pixels, opt_meta = _generate_optical(rng, q_full, T, f, baseline, sigma, profile)

    return {
        "regime": regime,
        "regime_name": REGIME_NAMES[regime],
        "clip_idx": clip_idx,
        "T": T,
        "Q": Q,
        "pixels": pixels,
        "enc": enc,
        "f": f,
        "baseline": baseline,
        "sigma": sigma,
        "meta": {**enc_meta, **opt_meta},
    }


def generate_boundary_clips() -> List[Dict]:
    """Generate the 3 mandatory unscored boundary clips (T=10, 26, 26) per CONTRACT.md."""
    clips = []

    # 1. Short motion (T=10)
    rng = _rng_for(10, 0)
    T = 10
    f, baseline, sigma = 555.0, 6.0, 0.60
    q_full = _generate_trajectory(rng, T, 0)
    Q = q_full[6 : 6 + T].copy()
    pixels = stereo(Q, f, baseline) + rng.normal(0.0, sigma, size=(T, 2, 9, 2))
    enc = q_full[3 : 3 + T + 6].copy()
    enc[:, :3] += rng.normal(0.0, 0.5, size=(1, 3))
    enc[:, 3:9] += rng.normal(0.0, 0.015, size=(1, 6))
    clips.append({
        "name": "boundary_short_T10",
        "T": T,
        "pixels": pixels,
        "enc": enc,
        "f": f,
        "baseline": baseline,
        "sigma": sigma,
    })

    # 2. Out-of-range encoder (T=26)
    rng = _rng_for(10, 1)
    T = 26
    f, baseline, sigma = 550.0, 6.0, 0.65
    q_full = _generate_trajectory(rng, T, 1)
    Q = q_full[6 : 6 + T].copy()
    pixels = stereo(Q, f, baseline) + rng.normal(0.0, sigma, size=(T, 2, 9, 2))
    enc = q_full[3 : 3 + T + 6].copy()
    # Deliberately exceed every physical output bound in raw encoder measurements
    enc[:12, 0] += 55.0       # X > 40
    enc[12:, 0] -= 55.0       # X < -40
    enc[:, 1] += 48.0         # Y > 40
    enc[:16, 2] += 45.0       # Z > 125
    enc[16:, 2] -= 55.0       # Z < 50
    enc[:, 3:6] *= 4.0        # ||rotvec|| > 2.5
    enc[:, 6] += 1.6          # a > 1.2
    enc[:, 7] -= 0.6          # l < 0
    enc[:, 8] += 0.9          # r > 0.8
    clips.append({
        "name": "boundary_oor_encoder_T26",
        "T": T,
        "pixels": pixels,
        "enc": enc,
        "f": f,
        "baseline": baseline,
        "sigma": sigma,
    })

    # 3. Missing optics at both ends + out-of-image detections (T=26)
    rng = _rng_for(10, 2)
    T = 26
    f, baseline, sigma = 560.0, 6.0, 0.70
    q_full = _generate_trajectory(rng, T, 4)
    # Shift wrist near image edge so some valid markers project outside [0, 640) x [0, 480)
    q_full[:, 0] = np.clip(q_full[:, 0] + 19.0, -34.0, 34.0)
    q_full[:, 1] = np.clip(q_full[:, 1] - 13.0, -32.0, 32.0)
    q_full[:, 2] = np.clip(q_full[:, 2] - 20.0, 56.0, 118.0)
    Q = q_full[6 : 6 + T].copy()
    pixels = stereo(Q, f, baseline) + rng.normal(0.0, sigma, size=(T, 2, 9, 2))
    # Explicit out-of-image detections as well
    pixels[8, 0, 3, :] = np.array([675.2, -18.4])
    pixels[14, 1, 0, :] = np.array([-32.7, 502.1])
    # Missing optics at both ends
    pixels[:4, :, :, :] = np.nan
    pixels[-4:, :, :, :] = np.nan
    enc = q_full[3 : 3 + T + 6].copy()
    enc[:, :3] += rng.normal(0.0, 0.4, size=(1, 3))
    clips.append({
        "name": "boundary_edge_missing_oof_T26",
        "T": T,
        "pixels": pixels,
        "enc": enc,
        "f": f,
        "baseline": baseline,
        "sigma": sigma,
    })

    return clips


def generate_sensor_probes() -> Dict:
    """Generate the 2 paired sensor-response probes (T=40 each) per CONTRACT.md."""
    T = 40
    f, baseline, sigma = 555.0, 6.0, 0.60

    # Pair 1: Optical response (+3.5 mm in X with unchanged encoder & identical noise)
    rng1 = _rng_for(20, 0)
    q1_full = _generate_trajectory(rng1, T, 0)
    q1_full[:, 0] = np.clip(q1_full[:, 0] * 0.6 - 2.0, -18.0, 14.0)
    Q1 = q1_full[6 : 6 + T].copy()
    Q1_plus = Q1.copy()
    Q1_plus[:, 0] += 3.5

    noise1 = rng1.normal(0.0, sigma, size=(T, 2, 9, 2))
    pix1_base = stereo(Q1, f, baseline) + noise1
    pix1_plus = stereo(Q1_plus, f, baseline) + noise1

    enc1 = q1_full[3 : 3 + T + 6].copy()
    enc1[:, :3] += rng1.normal(0.0, 0.6, size=(1, 3))
    enc1[:, 3:9] += rng1.normal(0.0, 0.02, size=(1, 6))
    drift1 = np.zeros_like(enc1)
    drift1[1:, :3] = rng1.normal(0.0, 0.015, size=(T + 5, 3))
    drift1[1:, 3:9] = rng1.normal(0.0, 0.0008, size=(T + 5, 6))
    enc1 += np.cumsum(drift1, axis=0)

    # Pair 2: Encoder response (+-4.5 * exp(-0.5 * ((j-3-20)/3)^2) mm during t=12..27 outage)
    rng2 = _rng_for(20, 1)
    q2_full = _generate_trajectory(rng2, T, 4)
    q2_full[:, 0] = np.clip(q2_full[:, 0] * 0.6, -15.0, 15.0)
    Q2 = q2_full[6 : 6 + T].copy()
    pix2 = stereo(Q2, f, baseline) + rng2.normal(0.0, sigma, size=(T, 2, 9, 2))
    pix2[12:28, :, :, :] = np.nan  # t = 12 through 27 inclusive

    enc2_base = q2_full[3 : 3 + T + 6].copy()
    enc2_base[:, :3] += rng2.normal(0.0, 0.5, size=(1, 3))
    enc2_base[:, 3:9] += rng2.normal(0.0, 0.015, size=(1, 6))
    drift2 = np.zeros_like(enc2_base)
    drift2[1:, :3] = rng2.normal(0.0, 0.015, size=(T + 5, 3))
    drift2[1:, 3:9] = rng2.normal(0.0, 0.0008, size=(T + 5, 6))
    enc2_base += np.cumsum(drift2, axis=0)

    j_rows = np.arange(T + 6, dtype=np.float64)
    bump = 4.5 * np.exp(-0.5 * ((j_rows - 3.0 - 20.0) / 3.0) ** 2)
    enc2_pos = enc2_base.copy()
    enc2_neg = enc2_base.copy()
    enc2_pos[:, 0] += bump
    enc2_neg[:, 0] -= bump

    return {
        "optical": {
            "T": T,
            "f": f,
            "baseline": baseline,
            "sigma": sigma,
            "pixels_base": pix1_base,
            "pixels_plus": pix1_plus,
            "enc": enc1,
        },
        "encoder": {
            "T": T,
            "f": f,
            "baseline": baseline,
            "sigma": sigma,
            "pixels": pix2,
            "enc_pos": enc2_pos,
            "enc_neg": enc2_neg,
        },
    }
