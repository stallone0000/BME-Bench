"""Independent hidden workload generator and exact contract scorer."""
from __future__ import annotations

import numpy as np
import torch

# Standard 19-lead 10-20 scalp montage order from contract:
# Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz
ELECTRODE_COORDS = np.array([
    [-0.31,  0.95],  # 0: Fp1
    [ 0.31,  0.95],  # 1: Fp2
    [-0.50,  0.55],  # 2: F3
    [ 0.50,  0.55],  # 3: F4
    [-0.55,  0.00],  # 4: C3
    [ 0.55,  0.00],  # 5: C4
    [-0.50, -0.55],  # 6: P3
    [ 0.50, -0.55],  # 7: P4
    [-0.31, -0.95],  # 8: O1
    [ 0.31, -0.95],  # 9: O2
    [-0.81,  0.59],  # 10: F7
    [ 0.81,  0.59],  # 11: F8
    [-1.00,  0.00],  # 12: T3
    [ 1.00,  0.00],  # 13: T4
    [-0.81, -0.59],  # 14: T5
    [ 0.81, -0.59],  # 15: T6
    [ 0.00,  0.58],  # 16: Fz
    [ 0.00,  0.00],  # 17: Cz
    [ 0.00, -0.58],  # 18: Pz
], dtype=np.float64)

REGIMES = (
    {"name": "regime_0_balanced", "K": (36, 40, 32), "d_max": 0.135, "a_max": 0.120},
    {"name": "regime_1_high_skew", "K": (40, 40, 44), "d_max": 0.200, "a_max": 0.085},
    {"name": "regime_2_high_load", "K": (32, 36, 40), "d_max": 0.090, "a_max": 0.175},
    {"name": "regime_3_mixed_stress", "K": (40, 32, 36), "d_max": 0.165, "a_max": 0.145},
)

SCALES = (50, 100, 200)
HIGH_PREC_WORDS = (4, 8, 12)

METRICS = ("voltage", "slope", "rhythm", "local_peak", "representation")
RECORDING_CEILINGS_PPM = tuple(dict(zip(METRICS, row)) for row in (
    (138, 107.5, 52.5, 401, 41.8),
    (139, 108, 52.6, 404, 42.1),
    (145, 113, 54.8, 422, 43.3),
    (140, 109, 53.2, 408, 42.5),
))
POOLED_CEILINGS_PPM = dict(zip(METRICS, (137, 106.5, 51.9, 398, 41.3)))
PERIOD_CEILINGS_PPM = dict(zip(METRICS, (156, 122, 59.3, 456, 46.5)))

# 12 clinical period profiles (4 recordings x 3 four-epoch periods)
PERIOD_PROFILES = (
    # Recording 0: Balanced skew/loading (awake posterior alpha -> drowsy epileptiform -> slow-wave spindles)
    (
        {"bg_beta": 1.18, "bg_amp": 0.95, "delta": 0.42, "theta": 0.20, "alpha": 0.50, "spindle": 0.12, "beta": 0.18, "gamma": 0.03, "spikes": 1, "blinks": 1, "kcomp": 0, "emg": 1, "pop": 0, "sensor": 0.035, "focus": (-0.7, -0.2)},
        {"bg_beta": 1.12, "bg_amp": 0.92, "delta": 0.48, "theta": 0.36, "alpha": 0.26, "spindle": 0.18, "beta": 0.26, "gamma": 0.04, "spikes": 3, "blinks": 1, "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.040, "focus": (0.8, 0.1)},
        {"bg_beta": 1.28, "bg_amp": 0.90, "delta": 0.65, "theta": 0.28, "alpha": 0.16, "spindle": 0.35, "beta": 0.14, "gamma": 0.02, "spikes": 2, "blinks": 1, "kcomp": 2, "emg": 1, "pop": 0, "sensor": 0.032, "focus": (0.0, 0.3)},
    ),
    # Recording 1: High timing skew (active beta/alpha -> focal spikes + blinks -> mixed rhythms + K-complex)
    (
        {"bg_beta": 1.14, "bg_amp": 0.92, "delta": 0.38, "theta": 0.24, "alpha": 0.42, "spindle": 0.14, "beta": 0.30, "gamma": 0.04, "spikes": 2, "blinks": 1, "kcomp": 0, "emg": 1, "pop": 0, "sensor": 0.038, "focus": (-0.85, 0.35)},
        {"bg_beta": 1.22, "bg_amp": 0.95, "delta": 0.55, "theta": 0.32, "alpha": 0.32, "spindle": 0.26, "beta": 0.22, "gamma": 0.03, "spikes": 3, "blinks": 2, "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.036, "focus": (0.55, -0.45)},
        {"bg_beta": 1.16, "bg_amp": 0.92, "delta": 0.44, "theta": 0.24, "alpha": 0.45, "spindle": 0.24, "beta": 0.28, "gamma": 0.04, "spikes": 2, "blinks": 1, "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.038, "focus": (-0.35, 0.65)},
    ),
    # Recording 2: High contact loading, scarce fine-scale K0=32 (slow-wave + alpha -> temporal EMG + spikes -> theta/spindles + pops)
    (
        {"bg_beta": 1.24, "bg_amp": 0.95, "delta": 0.54, "theta": 0.30, "alpha": 0.44, "spindle": 0.20, "beta": 0.18, "gamma": 0.03, "spikes": 2, "blinks": 1, "kcomp": 1, "emg": 1, "pop": 0, "sensor": 0.035, "focus": (0.75, -0.35)},
        {"bg_beta": 1.12, "bg_amp": 0.92, "delta": 0.40, "theta": 0.28, "alpha": 0.28, "spindle": 0.16, "beta": 0.30, "gamma": 0.05, "spikes": 3, "blinks": 1, "kcomp": 1, "emg": 2, "pop": 0, "sensor": 0.040, "focus": (-0.85, -0.35)},
        {"bg_beta": 1.20, "bg_amp": 0.92, "delta": 0.58, "theta": 0.38, "alpha": 0.36, "spindle": 0.28, "beta": 0.18, "gamma": 0.03, "spikes": 2, "blinks": 1, "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.036, "focus": (0.20, -0.70)},
    ),
    # Recording 3: Mixed skew+loading stress, sparse mid-scale K1=32 (strong 4-16Hz CAR -> sharp spikes -> complex artifacts)
    (
        {"bg_beta": 1.18, "bg_amp": 0.94, "delta": 0.44, "theta": 0.38, "alpha": 0.46, "spindle": 0.20, "beta": 0.24, "gamma": 0.04, "spikes": 2, "blinks": 1, "kcomp": 1, "emg": 1, "pop": 0, "sensor": 0.038, "focus": (-0.50, 0.50)},
        {"bg_beta": 1.14, "bg_amp": 0.92, "delta": 0.48, "theta": 0.26, "alpha": 0.22, "spindle": 0.30, "beta": 0.28, "gamma": 0.05, "spikes": 3, "blinks": 1, "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.040, "focus": (0.90, 0.05)},
        {"bg_beta": 1.24, "bg_amp": 0.95, "delta": 0.60, "theta": 0.34, "alpha": 0.40, "spindle": 0.24, "beta": 0.22, "gamma": 0.03, "spikes": 2, "blinks": 2, "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.035, "focus": (0.00, -0.40)},
    ),
)

CHECK_PROFILE = {
    "bg_beta": 1.18, "bg_amp": 0.94, "delta": 0.44, "theta": 0.30, "alpha": 0.42,
    "spindle": 0.20, "beta": 0.24, "gamma": 0.04, "spikes": 2, "blinks": 1,
    "kcomp": 1, "emg": 1, "pop": 1, "sensor": 0.038, "focus": (-0.65, 0.25),
}


def _spatial_kernel(center_xy, ell=0.65):
    dx = ELECTRODE_COORDS[:, 0] - center_xy[0]
    dy = ELECTRODE_COORDS[:, 1] - center_xy[1]
    return np.exp(-0.5 * (dx * dx + dy * dy) / (ell * ell))


def _bandpass_rfft(arr: np.ndarray, bin_lo: int, bin_hi: int) -> np.ndarray:
    z = np.fft.rfft(arr, axis=-1)
    z[..., :bin_lo] = 0.0
    z[..., bin_hi + 1:] = 0.0
    return np.fft.irfft(z, n=arr.shape[-1], axis=-1)


def generate_epoch_signal(rng: np.random.Generator, epoch_idx: int, profile: dict) -> np.ndarray:
    """Synthesize one [1, 19, 800] float32 scalp EEG epoch adhering strictly to contract laws."""
    n = 800
    fs = 200.0
    t_local = np.arange(n, dtype=np.float64) / fs
    t_abs = (800 * epoch_idx + np.arange(n, dtype=np.float64)) / fs
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    valid_f = (freqs >= 0.5) & (freqs <= 75.0)

    # 1. Spatially mixed colored 1/f^beta background (5 cortical dipoles + common diffuse slow drift)
    n_bg = 5
    centers = rng.uniform(-0.9, 0.9, size=(n_bg, 2))
    topo_bg = np.column_stack([
        _spatial_kernel(centers[k], ell=float(rng.uniform(0.60, 1.10)))
        * rng.choice([-1.0, 1.0])
        for k in range(n_bg)
    ])
    topo_bg += 0.18 * rng.normal(0.0, 1.0, size=(19, n_bg))

    src_bg = np.zeros((n_bg, n), dtype=np.float64)
    for k in range(n_bg):
        amp = np.zeros_like(freqs)
        beta = profile["bg_beta"] + 0.10 + float(rng.uniform(-0.10, 0.10))
        amp[valid_f] = 1.0 / (np.maximum(freqs[valid_f], 0.5) ** beta)
        spec = amp * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape))
        spec[0] = 0.0
        s = np.fft.irfft(spec, n=n)
        src_bg[k] = s / (np.std(s) + 1e-12)
    x = (profile["bg_amp"] * 1.15) * (topo_bg @ src_bg) / np.sqrt(n_bg)

    # Diffuse common-mode slow cortical background
    amp_cm = np.zeros_like(freqs)
    amp_cm[valid_f] = 1.0 / (np.maximum(freqs[valid_f], 0.5) ** (profile["bg_beta"] + 0.25))
    spec_cm = amp_cm * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape))
    spec_cm[0] = 0.0
    s_cm = np.fft.irfft(spec_cm, n=n)
    s_cm /= (np.std(s_cm) + 1e-12)
    x += 0.42 * (0.75 + 0.25 * ELECTRODE_COORDS[:, 1:2]) * s_cm[None, :]

    # 2. Modulated rhythms (non-stationary waxing/waning bursts across the 4-second epoch)
    def add_rhythm(amp_scale, f_lo, f_hi, topo_center, ell, fm_depth=0.35, n_comp=1):
        if amp_scale <= 0.0:
            return
        topo = _spatial_kernel(topo_center, ell=ell)
        topo *= rng.uniform(0.85, 1.15, size=19)
        sig = np.zeros(n, dtype=np.float64)
        for _ in range(n_comp):
            f_c = float(rng.uniform(f_lo, f_hi))
            f_fm = float(rng.uniform(0.25, 0.75))
            ph0 = float(rng.uniform(0.0, 2.0 * np.pi))
            ph_fm = float(rng.uniform(0.0, 2.0 * np.pi))
            t_pk = float(rng.uniform(0.5, 3.5))
            w_env = float(rng.uniform(0.55, 1.25))
            env = 0.25 + 0.75 * np.exp(-0.5 * ((t_local - t_pk) / w_env) ** 2)
            phase = 2.0 * np.pi * f_c * t_abs + fm_depth * np.sin(2.0 * np.pi * f_fm * t_abs + ph_fm) + ph0
            sig += env * np.sin(phase)
        sig /= (np.std(sig) + 1e-12)
        nonlocal x
        x += (amp_scale * 0.78) * topo[:, None] * sig[None, :]

    add_rhythm(profile["delta"], 1.0, 3.3, (0.0, 0.45), 1.15, fm_depth=0.20, n_comp=2)
    add_rhythm(profile["theta"], 4.5, 7.4, (0.0, 0.25), 0.85, fm_depth=0.30, n_comp=2)
    add_rhythm(profile["alpha"], 8.6, 12.2, (0.0, -0.82), 0.78, fm_depth=0.40, n_comp=2)
    add_rhythm(profile["beta"], 15.5, 27.5, (0.0, 0.15), 0.85, fm_depth=0.45, n_comp=2)
    add_rhythm(profile["gamma"], 32.0, 46.0, profile["focus"], 0.60, fm_depth=0.50, n_comp=1)

    # Sleep spindle (12-15 Hz Gaussian-windowed burst on central/parietal leads)
    if profile["spindle"] > 0.0:
        topo_sp = _spatial_kernel((0.0, -0.05), ell=0.72)
        t0 = float(rng.uniform(0.55, 3.45))
        w_sp = float(rng.uniform(0.20, 0.38))
        f_sp = float(rng.uniform(11.8, 15.2))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        burst = np.exp(-0.5 * ((t_local - t0) / w_sp) ** 2) * np.sin(2.0 * np.pi * f_sp * t_abs + ph)
        x += profile["spindle"] * topo_sp[:, None] * burst[None, :]

    # 3. Clinical transients (separately accumulated so peak safety scaling preserves clean bandlimit)
    trans = np.zeros_like(x)
    # Focal epileptiform spikes / sharp waves + optional after-going slow wave
    focus = profile["focus"]
    for _ in range(profile["spikes"]):
        c_xy = (focus[0] + float(rng.uniform(-0.2, 0.2)), focus[1] + float(rng.uniform(-0.2, 0.2)))
        topo_s = _spatial_kernel(c_xy, ell=float(rng.uniform(0.35, 0.58)))
        t0 = float(rng.uniform(0.18, 3.82))
        w_rise = float(rng.uniform(0.011, 0.024))
        w_fall = float(rng.uniform(0.018, 0.036))
        dt = t_local - t0
        spike = np.where(dt < 0.0, np.exp(-0.5 * (dt / w_rise) ** 2), np.exp(-0.5 * (dt / w_fall) ** 2))
        slow = -0.38 * np.exp(-0.5 * ((t_local - (t0 + 0.075)) / 0.055) ** 2)
        pol = float(rng.choice([-1.0, 1.0]))
        amp_s = float(rng.uniform(0.75, 1.45))
        trans += pol * amp_s * topo_s[:, None] * (spike + slow)[None, :]

    # K-complexes / vertex sharp waves
    for _ in range(profile["kcomp"]):
        topo_k = _spatial_kernel((0.0, 0.22), ell=0.75)
        t0 = float(rng.uniform(0.45, 3.45))
        w1 = float(rng.uniform(0.065, 0.115))
        w2 = float(rng.uniform(0.11, 0.19))
        kc = -1.1 * np.exp(-0.5 * ((t_local - t0) / w1) ** 2) + 0.75 * np.exp(-0.5 * ((t_local - (t0 + 0.16)) / w2) ** 2)
        trans += float(rng.uniform(0.70, 1.25)) * topo_k[:, None] * kc[None, :]

    # 4. Artifacts: Frontal eye blinks, temporal/frontal EMG bursts, electrode pops
    topo_blink = _spatial_kernel((0.0, 1.02), ell=0.58)
    for _ in range(profile["blinks"]):
        t0 = float(rng.uniform(0.30, 3.70))
        w_b = float(rng.uniform(0.075, 0.135))
        blink = np.exp(-0.5 * ((t_local - t0) / w_b) ** 2)
        trans += float(rng.uniform(0.85, 1.55)) * topo_blink[:, None] * blink[None, :]

    emg_leads = (0, 1, 10, 11, 12, 13)
    for _ in range(profile["emg"]):
        lead = int(rng.choice(emg_leads))
        topo_e = _spatial_kernel(ELECTRODE_COORDS[lead], ell=0.35)
        t0 = float(rng.uniform(0.35, 3.65))
        w_e = float(rng.uniform(0.10, 0.26))
        env = np.exp(-0.5 * ((t_local - t0) / w_e) ** 2)
        raw_e = rng.normal(0.0, 1.0, size=n)
        emg_sig = _bandpass_rfft(raw_e, 96, 250)  # 24..62.5 Hz
        emg_sig /= (np.std(emg_sig) + 1e-12)
        trans += float(rng.uniform(0.20, 0.42)) * topo_e[:, None] * (env * emg_sig)[None, :]

    for _ in range(profile["pop"]):
        lead = int(rng.integers(0, 19))
        t0 = float(rng.uniform(0.35, 3.55))
        tau = float(rng.uniform(0.18, 0.45))
        dt = t_local - t0
        pop = np.where(dt >= 0.0, np.exp(-dt / tau), 0.0) * (1.0 / (1.0 + np.exp(-dt / 0.012)))
        pop -= np.mean(pop)
        trans[lead] += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.45, 0.90)) * pop

    # 5. Mild independent per-electrode sensor noise (gently rolled off)
    sensor = rng.normal(0.0, 1.0, size=(19, n))
    z_s = np.fft.rfft(sensor, axis=-1)
    roll = np.zeros_like(freqs)
    roll[valid_f] = 1.0 / ((freqs[valid_f] / 12.0 + 1.0) ** 0.55)
    z_s *= roll[None, :]
    sensor = np.fft.irfft(z_s, n=n, axis=-1)
    sensor /= (np.std(sensor, axis=-1, keepdims=True) + 1e-12)
    x_base = x + profile["sensor"] * sensor

    # Combine, bandlimit to 0.5..75 Hz (bins 2..300), center and standardize per lead
    scale_t = 1.0
    for _ in range(6):
        cand = _bandpass_rfft(x_base + scale_t * trans, 2, 300)
        cand -= np.mean(cand, axis=-1, keepdims=True)
        cand /= np.std(cand, axis=-1, keepdims=True, ddof=0)
        if np.max(np.abs(cand)) <= 9.5:
            break
        scale_t *= 0.72

    x32 = cand.astype(np.float32)
    # Sanity checks against contract laws
    ms = np.mean(x32.astype(np.float64) ** 2, axis=-1)
    assert np.all(np.abs(ms - 1.0) <= 2e-7), f"Clean signal energy drift: {np.max(np.abs(ms - 1.0))}"
    assert np.max(np.abs(x32)) <= 12.0
    return np.ascontiguousarray(x32[None])


def _gen_tile_mask(rng: np.random.Generator, pattern: int) -> np.ndarray:
    """Generate one 50-sample tile boolean mask (True = NaN) with exact count 20 and free non-periodic spacing."""
    tile = np.zeros(50, dtype=bool)
    if pattern == 0:
        # Five short bursts around 4 samples each
        lens = list(rng.permutation([4, 4, 4, 4, 4] if rng.random() < 0.5 else [3, 4, 4, 4, 5]))
        # Keep >=1 observed at left/right boundaries so adjacent non-edge tiles never coalesce illegally
        gaps = rng.multinomial(24, [1.0 / 6.0] * 6)
        pos = 1 + int(gaps[0])
        for i, L in enumerate(lens):
            tile[pos : pos + L] = True
            pos += L + (int(gaps[i + 1]) + 1 if i < 4 else 0)
    elif pattern == 1:
        # Four bursts around 5 samples each
        lens = list(rng.permutation([5, 5, 5, 5] if rng.random() < 0.5 else [4, 5, 5, 6]))
        gaps = rng.multinomial(25, [1.0 / 5.0] * 5)
        pos = 1 + int(gaps[0])
        for i, L in enumerate(lens):
            tile[pos : pos + L] = True
            pos += L + (int(gaps[i + 1]) + 1 if i < 3 else 0)
    elif pattern == 2:
        # Three bursts of 6 or 7 samples
        lens = list(rng.permutation([6, 7, 7]))
        gaps = rng.multinomial(26, [1.0 / 4.0] * 4)
        pos = 1 + int(gaps[0])
        for i, L in enumerate(lens):
            tile[pos : pos + L] = True
            pos += L + (int(gaps[i + 1]) + 1 if i < 2 else 0)
    else:
        # Two interior bursts with 3-4 missing samples at each edge (creates 6-8 sample boundary crossings)
        L = int(rng.integers(3, 5))
        R = int(rng.integers(3, 5))
        rem = 20 - L - R
        lo_b = max(5, rem - 8)
        hi_b = min(8, rem - 5)
        b1 = int(rng.integers(lo_b, hi_b + 1))
        b2 = rem - b1
        tile[:L] = True
        tile[50 - R:] = True
        avail = 50 - L - R - b1 - b2 - 3
        g = rng.multinomial(avail, [1.0 / 3.0] * 3)
        s1 = L + 1 + int(g[0])
        s2 = s1 + b1 + 1 + int(g[1])
        tile[s1 : s1 + b1] = True
        tile[s2 : s2 + b2] = True
    return tile


def validate_mask(mask: np.ndarray) -> bool:
    """Strictly verify every contract burst-mask rule on [19, 800] boolean array."""
    if mask.shape != (19, 800) or mask.dtype != np.bool_:
        return False
    divisors = [d for d in range(1, 800) if 800 % d == 0]
    for c in range(19):
        row = mask[c]
        # Exact 20 NaNs per 50-sample tile
        if not np.all(row.reshape(16, 50).sum(axis=1) == 20):
            return False
        # Non-periodic check
        for d in divisors:
            if np.array_equal(row, np.tile(row[:d], 800 // d)):
                return False
        # Maximal consecutive runs across 800 samples without wrap
        i = 0
        while i < 800:
            if not row[i]:
                i += 1
                continue
            j = i
            while j < 800 and row[j]:
                j += 1
            run_len = j - i
            crosses_50 = (i // 50) != ((j - 1) // 50)
            if run_len < 3:
                return False
            if run_len > 8 and not (crosses_50 and run_len <= 10):
                return False
            i = j
    return True


def generate_epoch_mask(rng: np.random.Generator) -> np.ndarray:
    """Generate a valid [19, 800] boolean burst-erasure mask with multi-lead interval sharing."""
    for _ in range(32):
        mask = np.zeros((19, 800), dtype=bool)
        for c in range(19):
            pat = int(rng.integers(0, 4))
            for tile_j in range(16):
                mask[c, 50 * tile_j : 50 * (tile_j + 1)] = _gen_tile_mask(rng, pat)
        # Share 4 intervals across random subsets of 2..5 leads (preserving all run limits)
        shared_tiles = rng.choice(16, size=4, replace=False)
        for tile_j in shared_tiles:
            n_leads = int(rng.integers(2, 6))
            leads = rng.choice(19, size=n_leads, replace=False)
            src_tile = mask[leads[0], 50 * tile_j : 50 * (tile_j + 1)].copy()
            for ld in leads[1:]:
                old_tile = mask[ld, 50 * tile_j : 50 * (tile_j + 1)].copy()
                mask[ld, 50 * tile_j : 50 * (tile_j + 1)] = src_tile
                # Check if this lead stays valid; revert if violated
                if not validate_mask(np.broadcast_to(mask[ld], (19, 800))):
                    mask[ld, 50 * tile_j : 50 * (tile_j + 1)] = old_tile
        if validate_mask(mask):
            return mask
    raise RuntimeError("Failed to generate contract-compliant burst mask")


def apply_auxiliary_response(x32: np.ndarray, d: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Steps 1-2 of predictive measurement stream in float64.

    x32: [1, 19, 800] float32
    d, a: [19, 4] float64
    Returns V: [1, 19, 800] float64
    """
    x64 = x32[0].astype(np.float64).reshape(19, 4, 200)
    # Step 1: reflect with endpoint repetition: -2->1, -1->0, 200->199, 201->198
    pad_x = np.concatenate(
        [x64[:, :, 1:2], x64[:, :, 0:1], x64, x64[:, :, 199:200], x64[:, :, 198:199]],
        axis=-1,
    )
    u = (
        pad_x[:, :, :-4]
        + 4.0 * pad_x[:, :, 1:-3]
        + 6.0 * pad_x[:, :, 2:-2]
        + 4.0 * pad_x[:, :, 3:-1]
        + pad_x[:, :, 4:]
    ) / 16.0
    # Step 2: extend U by endpoint repetition (-1->0, 200->199)
    pad_u = np.concatenate([u[:, :, 0:1], u, u[:, :, 199:200]], axis=-1)
    u_m1 = pad_u[:, :, :-2]
    u_p1 = pad_u[:, :, 2:]
    v = (
        u
        + d[:, :, None] * 0.5 * (u_p1 - u_m1)
        + a[:, :, None] * (u_p1 + u_m1 - 2.45 * u)
    )
    return v.reshape(1, 19, 800)


def update_predictor(h: np.ndarray, x32: np.ndarray) -> np.ndarray:
    """Step 3 predictor update in float64: H_next = 0.62*H + 0.19*P(X - mean_channels(X))."""
    x64 = x32.astype(np.float64)
    car = x64 - np.mean(x64, axis=1, keepdims=True)
    px = _bandpass_rfft(car, 16, 64)  # bins 16..64 inclusive (4..16 Hz)
    return 0.62 * h + 0.19 * px


class RecordingStream:
    """Stateful causal generator for one recording (or check prefix) using untouched reference instrument."""

    def __init__(
        self,
        ref_instrument,
        regime: dict,
        period_profiles,
        seed: int,
        n_epochs: int = 12,
    ):
        self.ref_instrument = ref_instrument
        self.regime = regime
        self.period_profiles = period_profiles
        self.rng = np.random.default_rng(seed)
        self.n_epochs = n_epochs
        self.h = np.zeros((1, 19, 800), dtype=np.float64)
        self.drive = np.zeros((19, 4, 1), dtype=np.float64)
        self.d = None
        self.a = None
        self.epoch = 0

    def _step_da(self, e: int):
        d_max = self.regime["d_max"]
        a_max = self.regime["a_max"]
        d_fresh = self.rng.uniform(-d_max, d_max, size=(19, 4))
        a_fresh = self.rng.uniform(0.0, a_max, size=(19, 4))
        if e in (0, 4, 8) or self.d is None:
            self.d = d_fresh
            self.a = a_fresh
        else:
            reset_mask = self.rng.random(19) < 0.18
            self.d = np.where(reset_mask[:, None], d_fresh, 0.70 * self.d + 0.30 * d_fresh)
            self.a = np.where(reset_mask[:, None], a_fresh, 0.70 * self.a + 0.30 * a_fresh)

    def next_epoch(self):
        """Generate the next epoch (X, mask, received, indices, side, sigma) strictly causally."""
        e = self.epoch
        assert e < self.n_epochs
        profile = self.period_profiles[e // 4] if isinstance(self.period_profiles, tuple) else self.period_profiles

        x32 = generate_epoch_signal(self.rng, e, profile)
        mask = generate_epoch_mask(self.rng)
        received = x32.copy()
        received[0, mask] = np.nan

        self._step_da(e)
        v = apply_auxiliary_response(x32, self.d, self.a)
        # Active reference across the cap, independently within each second.
        bank = v.reshape(19, 4, 200)
        common = _bandpass_rfft(bank.mean(axis=0), 7, 14)
        ref = 0.68 * np.tanh(common / 0.8)
        residual = bank - (0.9 + self.a[..., None]) * ref - self.h.reshape(bank.shape)
        gain = 0.55 + self.drive
        encoded = np.arcsinh(gain * residual) / gain
        f32 = np.ascontiguousarray(encoded.reshape(x32.shape), dtype=np.float32)
        power = bank**2
        self.drive = 0.70 * self.drive + 0.30 * (power / (1 + power)).mean(axis=-1, keepdims=True)

        with torch.no_grad():
            z_list = self.ref_instrument.patch_embed(torch.from_numpy(f32))
        z_np = [t.detach().cpu().numpy().astype(np.float32) for t in z_list]

        # Advance predictor H for NEXT epoch using true X (never receiver Y)
        self.h = update_predictor(self.h, x32)

        ks = self.regime["K"]
        indices = []
        sigmas = []
        sides = []
        p_dmg_lo = float(self.rng.uniform(0.10, 0.20))

        # First noise step per scale
        for g, (p, k, n_hi) in enumerate(zip(SCALES, ks, HIGH_PREC_WORDS)):
            idx_g = self.rng.permutation(64)[:k].astype(np.int64)
            n_pkts = k // 4
            n_hi_pkts = n_hi // 4
            sig_g = np.empty(k, dtype=np.float64)
            for pkt in range(n_pkts):
                s_val = float(
                    self.rng.uniform(5e-6, 8e-6) if pkt < n_hi_pkts else self.rng.uniform(0.004, 0.007)
                )
                sig_g[4 * pkt : 4 * (pkt + 1)] = s_val
            z_sel = z_np[g][..., idx_g].astype(np.float64)
            noise1 = self.rng.normal(0.0, 1.0, size=z_sel.shape) * sig_g[None, None, None, :]
            side_g = (z_sel + noise1).astype(np.float32)
            indices.append(np.ascontiguousarray(idx_g))
            sigmas.append(np.ascontiguousarray(sig_g))
            sides.append(np.ascontiguousarray(side_g))

        # Packet damage step:
        # 1) Exactly 2 of the 11 high-precision packets per lead and 200-sample block
        # Enumerate the 11 high-precision packet descriptors relative to block b:
        # g=0: patches 4b..4b+3, pkt 0 (4 pkts)
        # g=1: patches 2b..2b+1, pkts 0,1 (4 pkts)
        # g=2: patch b, pkts 0,1,2 (3 pkts)
        for c in range(19):
            for b in range(4):
                hi_descriptors = [
                    (0, 4 * b + 0, 0), (0, 4 * b + 1, 0), (0, 4 * b + 2, 0), (0, 4 * b + 3, 0),
                    (1, 2 * b + 0, 0), (1, 2 * b + 0, 1), (1, 2 * b + 1, 0), (1, 2 * b + 1, 1),
                    (2, b, 0), (2, b, 1), (2, b, 2),
                ]
                chosen = self.rng.choice(11, size=2, replace=False)
                for idx_choice in chosen:
                    g, j, pkt = hi_descriptors[int(idx_choice)]
                    cur = sides[g][0, c, j, 4 * pkt : 4 * (pkt + 1)].astype(np.float64)
                    dmg = self.rng.normal(0.0, 0.22, size=4)
                    sides[g][0, c, j, 4 * pkt : 4 * (pkt + 1)] = (cur + dmg).astype(np.float32)

        # 2) Lower-precision packets independently damaged with prob p_dmg_lo
        for g, (p, k, n_hi) in enumerate(zip(SCALES, ks, HIGH_PREC_WORDS)):
            n_patches = 800 // p
            n_pkts = k // 4
            n_hi_pkts = n_hi // 4
            n_lo_pkts = n_pkts - n_hi_pkts
            dmg_flags = self.rng.random((19, n_patches, n_lo_pkts)) < p_dmg_lo
            c_idx, j_idx, lp_idx = np.where(dmg_flags)
            for c, j, lp in zip(c_idx, j_idx, lp_idx):
                pkt = n_hi_pkts + int(lp)
                cur = sides[g][0, c, j, 4 * pkt : 4 * (pkt + 1)].astype(np.float64)
                dmg = self.rng.normal(0.0, 0.22, size=4)
                sides[g][0, c, j, 4 * pkt : 4 * (pkt + 1)] = (cur + dmg).astype(np.float32)

        # Circular buffer read pointer is lost on the fine link. All eleven
        # logical slots keep their own noise before the unknown rotation.
        for c in range(19):
            for b in range(4):
                views = [y[0,c,b*(200//p):(b+1)*(200//p),:h]
                         for y,p,h in zip(sides,SCALES,HIGH_PREC_WORDS)]
                frame = np.concatenate([y.reshape(-1,4) for y in views])
                shift = int(self.rng.integers(11))
                shifted = np.roll(frame, shift, axis=0)
                for y, chunk in zip(views, np.split(shifted, [4,8])):
                    y[:] = chunk.reshape(y.shape)

        self.epoch += 1
        return {
            "epoch": e,
            "X": x32,
            "mask": mask,
            "received": np.ascontiguousarray(received),
            "indices": tuple(indices),
            "side": tuple(sides),
            "sigma": tuple(sigmas),
        }


def validate_output_hard(y: np.ndarray, received: np.ndarray) -> tuple[bool, list[str]]:
    """Verify all contract hard requirements on returned epoch Y."""
    errs = []
    if not isinstance(y, np.ndarray):
        return False, [f"return type is {type(y).__name__}, expected numpy.ndarray"]
    if y.shape != (1, 19, 800):
        errs.append(f"bad shape {y.shape}, expected (1, 19, 800)")
    if y.dtype != np.float32:
        errs.append(f"bad dtype {y.dtype}, expected float32")
    if errs:
        return False, errs
    if not np.isfinite(y).all():
        errs.append("output contains non-finite values")
        return False, errs
    obs = np.isfinite(received)
    if not np.array_equal(y[obs], received[obs]):
        max_obs_diff = float(np.max(np.abs(y[obs].astype(np.float64) - received[obs].astype(np.float64))))
        errs.append(f"observed samples modified (max diff={max_obs_diff:.3e})")
    max_abs = float(np.max(np.abs(y.astype(np.float64))))
    if max_abs > 12.0:
        errs.append(f"amplitude bound violated: max|Y|={max_abs:.6f} > 12.0")
    ms = np.mean(y[0].astype(np.float64) ** 2, axis=-1)
    max_e_err = float(np.max(np.abs(ms - 1.0)))
    if max_e_err > 2e-7:
        errs.append(f"unit-energy bound violated: max|mean(Y^2)-1|={max_e_err:.3e} > 2e-7")
    return len(errs) == 0, errs


def score_epoch(ref_instrument, x32: np.ndarray, y32: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute all 5 contract error metrics in base units (multiply by 1e6 for millionths)."""
    d = y32.astype(np.float64) - x32.astype(np.float64)
    # 1. Voltage: mean |D| on M only
    voltage = float(np.mean(np.abs(d[0, mask])))
    # Longitudinal bipolar derivatives, including the midline.
    chains = ((0,10,12,14,8), (1,11,13,15,9), (0,2,4,6,8), (1,3,5,7,9), (16,17,18))
    bipolar = np.concatenate([np.diff(d[0,list(chain)], axis=0) for chain in chains])
    slope = float(np.abs(np.diff(bipolar, axis=-1)).mean())
    # 3. Rhythm: mean |P_8_30(D)| over all samples (bins 32..120 inclusive)
    d_rhythm = _bandpass_rfft(d, 32, 120)
    rhythm = float(np.mean(np.abs(d_rhythm)))
    # 4. Local peak: mean over leads and aligned 50-sample intervals of max |D|
    local_peak = float(np.mean(np.max(np.abs(d[0].reshape(19, 16, 50)), axis=-1)))
    # 5. Representation: full frozen Instrument(800) on X and Y separately
    with torch.no_grad():
        codes_x, weights_x = ref_instrument(torch.from_numpy(np.ascontiguousarray(x32)))
        codes_y, _ = ref_instrument(torch.from_numpy(np.ascontiguousarray(y32)))
    w = weights_x.detach().cpu().numpy().astype(np.float64)[0]
    rep = 0.0
    for g in range(3):
        cx = codes_x[g].detach().cpu().numpy().astype(np.float64)
        cy = codes_y[g].detach().cpu().numpy().astype(np.float64)
        rep += float(w[g]) * float(np.mean(np.abs(cy - cx)))
    return {
        "voltage": voltage,
        "slope": slope,
        "rhythm": rhythm,
        "local_peak": local_peak,
        "representation": rep,
    }
