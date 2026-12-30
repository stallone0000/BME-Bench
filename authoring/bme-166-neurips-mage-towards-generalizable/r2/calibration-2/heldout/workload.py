"""Independent synthetic scalp EEG workload and forward measurement model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

FS = 200.0
N_SAMPLES = 800
N_CHANNELS = 19
PATCH_SIZES = (50, 100, 200)
HP_WORDS = (4, 8, 12)

# Standard 10-20 scalp montage approximate 3D unit-hemisphere coordinates
# Channel order: Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz
_ELECTRODE_COORDS = np.array([
    [-0.31,  0.95,  0.00],  # Fp1
    [ 0.31,  0.95,  0.00],  # Fp2
    [-0.55,  0.67,  0.50],  # F3
    [ 0.55,  0.67,  0.50],  # F4
    [-0.71,  0.00,  0.71],  # C3
    [ 0.71,  0.00,  0.71],  # C4
    [-0.55, -0.67,  0.50],  # P3
    [ 0.55, -0.67,  0.50],  # P4
    [-0.31, -0.95,  0.00],  # O1
    [ 0.31, -0.95,  0.00],  # O2
    [-0.81,  0.59,  0.00],  # F7
    [ 0.81,  0.59,  0.00],  # F8
    [-1.00,  0.00,  0.00],  # T3
    [ 1.00,  0.00,  0.00],  # T4
    [-0.81, -0.59,  0.00],  # T5
    [ 0.81, -0.59,  0.00],  # T6
    [ 0.00,  0.71,  0.71],  # Fz
    [ 0.00,  0.00,  1.00],  # Cz
    [ 0.00, -0.71,  0.71],  # Pz
], dtype=np.float64)
_ELECTRODE_COORDS /= np.linalg.norm(_ELECTRODE_COORDS, axis=1, keepdims=True)


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    family: str
    widths: Tuple[int, int, int]
    d_range: Tuple[float, float]
    a_range: Tuple[float, float]
    seed: int
    profile: str
    ceilings_ppm: Dict[str, float]


REGIMES: Tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="36,40,32",
        family="regime_36_40_32_balanced_transients",
        widths=(36, 40, 32),
        d_range=(-0.135, 0.135),
        a_range=(0.0, 0.120),
        seed=2845919713,
        profile="epileptiform_spindles",
        ceilings_ppm={
            "voltage": 129.0,
            "slope": 57.0,
            "rhythm": 49.0,
            "local_peak": 373.0,
            "representation": 37.6,
        },
    ),
    RegimeSpec(
        name="40,40,44",
        family="regime_40_40_44_high_timing_skew",
        widths=(40, 40, 44),
        d_range=(-0.200, 0.200),
        a_range=(0.0, 0.085),
        seed=4240121983,
        profile="high_skew_rhythms_artifacts",
        ceilings_ppm={
            "voltage": 132.0,
            "slope": 58.5,
            "rhythm": 50.6,
            "local_peak": 380.0,
            "representation": 38.3,
        },
    ),
    RegimeSpec(
        name="32,36,40",
        family="regime_32_36_40_heavy_contact_loading",
        widths=(32, 36, 40),
        d_range=(-0.090, 0.090),
        a_range=(0.0, 0.175),
        seed=1337637654,
        profile="heavy_loading_slow_emg",
        ceilings_ppm={
            "voltage": 141.0,
            "slope": 62.5,
            "rhythm": 53.7,
            "local_peak": 405.0,
            "representation": 41.0,
        },
    ),
    RegimeSpec(
        name="40,32,36",
        family="regime_40_32_36_midscale_dropout",
        widths=(40, 32, 36),
        d_range=(-0.165, 0.165),
        a_range=(0.0, 0.145),
        seed=1275602312,
        profile="combined_kcomplex_pops",
        ceilings_ppm={
            "voltage": 139.0,
            "slope": 61.5,
            "rhythm": 52.8,
            "local_peak": 400.0,
            "representation": 40.0,
        },
    ),
)

POOLED_CEILINGS_PPM: Dict[str, float] = {
    "voltage": 132.0,
    "slope": 58.5,
    "rhythm": 50.5,
    "local_peak": 380.0,
    "representation": 38.6,
}

PREFIX_SPEC = RegimeSpec(
    name="prefix_36_40_32",
    family="determinism_and_state_isolation",
    widths=(36, 40, 32),
    d_range=(-0.135, 0.135),
    a_range=(0.0, 0.120),
    seed=2170349578,
    profile="epileptiform_spindles",
    ceilings_ppm={},
)


def _spatial_field(rng: np.random.Generator, center_idx: int | None = None,
                   width: float = 0.75, dipolar: bool = False) -> np.ndarray:
    if center_idx is not None:
        c_vec = _ELECTRODE_COORDS[center_idx]
    else:
        v = rng.normal(0.0, 1.0, size=3)
        v[2] = abs(v[2])
        c_vec = v / (np.linalg.norm(v) + 1e-12)
    d2 = np.sum((_ELECTRODE_COORDS - c_vec[None, :]) ** 2, axis=1)
    if dipolar:
        axis = rng.normal(0.0, 1.0, size=3)
        axis /= np.linalg.norm(axis) + 1e-12
        proj = (_ELECTRODE_COORDS - c_vec[None, :]) @ axis
        topo = proj * np.exp(-d2 / (2.0 * width * width))
    else:
        topo = np.exp(-d2 / (2.0 * width * width))
    norm = np.max(np.abs(topo))
    return topo / (norm + 1e-12)


def _colored_noise(rng: np.random.Generator, n_sources: int, beta: float,
                   f_lo: float = 0.5, f_hi: float = 75.0) -> np.ndarray:
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    spec = np.zeros((n_sources, len(freqs)), dtype=np.complex128)
    amp = 1.0 / np.power(np.maximum(freqs[mask], 0.5), beta)
    re = rng.normal(0.0, 1.0, size=(n_sources, int(mask.sum())))
    im = rng.normal(0.0, 1.0, size=(n_sources, int(mask.sum())))
    spec[:, mask] = amp[None, :] * (re + 1j * im)
    sig = np.fft.irfft(spec, n=N_SAMPLES, axis=-1)
    sig /= np.std(sig, axis=-1, keepdims=True) + 1e-12
    return sig


def synthesize_clean_epoch(rng: np.random.Generator, profile: str, epoch_idx: int) -> np.ndarray:
    """Synthesize a clean [1, 19, 800] float32 scalp EEG epoch adhering strictly to CONTRACT.md."""
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    # Three consecutive four-epoch challenges per acquisition setting.
    # Change the source mix as contacts reset. Preserve the running template.
    phase = epoch_idx // 4
    for _attempt in range(16):
        x = np.zeros((N_CHANNELS, N_SAMPLES), dtype=np.float64)

        # 1. Spatially mixed colored 1/f cortical background (5 cortical sources)
        beta_bg = float(rng.uniform(0.95, 1.25))
        if profile == "heavy_loading_slow_emg":
            beta_bg = float(rng.uniform(1.10, 1.35))
        bg_src = _colored_noise(rng, 5, beta=beta_bg, f_lo=0.5, f_hi=68.0)
        for s in range(5):
            topo = _spatial_field(rng, width=float(rng.uniform(0.65, 1.25)), dipolar=(s % 2 == 1))
            w = float(rng.uniform(0.45, 0.90))
            x += w * topo[:, None] * bg_src[s][None, :]

        # 2. Modulated physiological rhythms (alpha, mu, theta/delta, beta/sigma spindles)
        # Posterior alpha (8-12.5 Hz)
        f_alpha = float(rng.uniform(8.2, 12.2))
        fm_alpha = float(rng.uniform(0.25, 0.85))
        env_alpha = 0.55 + 0.45 * np.sin(2.0 * np.pi * fm_alpha * t + rng.uniform(0, 2 * np.pi))
        phase_mod = 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.3, 0.9) * t + rng.uniform(0, 2 * np.pi))
        alpha_wave = env_alpha * np.sin(2.0 * np.pi * f_alpha * t + phase_mod + rng.uniform(0, 2 * np.pi))
        alpha_topo = 0.65 * _spatial_field(rng, center_idx=8, width=0.85) + 0.65 * _spatial_field(rng, center_idx=9, width=0.85)
        alpha_gain = float(rng.uniform(0.55, 1.05))
        x += (1.25 if phase == 0 else 1.0) * alpha_gain * alpha_topo[:, None] * alpha_wave[None, :]

        # Central mu / sensorimotor or theta oscillation
        f_mid = float(rng.uniform(5.0, 11.5))
        c_center = int(rng.choice([4, 5, 17, 16]))
        mid_env = np.exp(-0.5 * ((t - rng.uniform(0.8, 3.2)) / rng.uniform(0.55, 1.3)) ** 2)
        mid_wave = (0.35 + 0.65 * mid_env) * np.sin(2.0 * np.pi * f_mid * t + rng.uniform(0, 2 * np.pi))
        x += float(rng.uniform(0.35, 0.75)) * _spatial_field(rng, center_idx=c_center, width=0.75)[:, None] * mid_wave[None, :]

        # Modulated beta / sleep-spindle bursts (12.5-28 Hz)
        n_spindles = 2 if profile in ("epileptiform_spindles", "high_skew_rhythms_artifacts") else 3
        for _ in range(n_spindles):
            f_sp = float(rng.uniform(12.5, 27.5))
            t0 = float(rng.uniform(0.35, 3.65))
            dur = float(rng.uniform(0.16, 0.48))
            env = np.exp(-0.5 * ((t - t0) / dur) ** 2)
            chirp = rng.uniform(-1.5, 1.5) * (t - t0)
            wave = env * np.cos(2.0 * np.pi * (f_sp * (t - t0) + 0.5 * chirp * (t - t0)) + rng.uniform(0, 2 * np.pi))
            topo = _spatial_field(rng, width=float(rng.uniform(0.55, 1.05)), dipolar=bool(rng.integers(0, 2)))
            amp = float(rng.uniform(0.45, 0.95))
            x += amp * topo[:, None] * wave[None, :]

        # 3. Transients: interictal spikes, sharp-slow complexes, K-complexes
        n_trans = 3 if profile in ("epileptiform_spindles", "combined_kcomplex_pops") else 2
        for _ in range(n_trans):
            t0 = float(rng.uniform(0.25, 3.75))
            kind = int(rng.integers(0, 3))
            if kind == 0:
                # Biphasic epileptiform spike + slow after-wave
                w_spk = float(rng.uniform(0.016, 0.032))
                w_slow = float(rng.uniform(0.09, 0.16))
                sign = float(rng.choice([-1.0, 1.0]))
                tr = sign * (
                    np.exp(-0.5 * ((t - t0) / w_spk) ** 2)
                    - 0.55 * np.exp(-0.5 * ((t - t0 - 2.3 * w_spk) / w_slow) ** 2)
                )
            elif kind == 1:
                # Triphasic sharp wave (Mexican-hat derivative)
                w_s = float(rng.uniform(0.022, 0.048))
                u = (t - t0) / w_s
                tr = float(rng.choice([-1.0, 1.0])) * (1.0 - u * u) * np.exp(-0.5 * u * u)
            else:
                # K-complex / vertex sharp transient
                w1 = float(rng.uniform(0.06, 0.11))
                w2 = float(rng.uniform(0.14, 0.24))
                tr = -np.exp(-0.5 * ((t - t0) / w1) ** 2) + 0.72 * np.exp(-0.5 * ((t - t0 - 0.16) / w2) ** 2)
            topo = _spatial_field(rng, width=float(rng.uniform(0.45, 0.90)), dipolar=(kind == 1))
            amp = float(rng.uniform(0.75, 1.45))
            x += (1.35 if phase == 1 else 1.0) * amp * topo[:, None] * tr[None, :]

        # 4. Clinical / physiological artifacts (blinks, focal EMG, electrode pop)
        # Ocular blink on frontal leads
        if rng.random() < 0.75 or profile == "high_skew_rhythms_artifacts":
            tb = float(rng.uniform(0.35, 3.65))
            wb = float(rng.uniform(0.075, 0.145))
            blink = np.exp(-0.5 * ((t - tb) / wb) ** 2) - 0.25 * np.exp(-0.5 * ((t - tb - 0.19) / (1.4 * wb)) ** 2)
            eye_topo = 0.7 * _spatial_field(rng, center_idx=0, width=0.58) + 0.7 * _spatial_field(rng, center_idx=1, width=0.58)
            x += float(rng.uniform(0.65, 1.35)) * eye_topo[:, None] * blink[None, :]

        # Focal temporal/frontal EMG burst (24-62 Hz, moderate amplitude so realistic)
        if rng.random() < 0.70 or profile in ("heavy_loading_slow_emg", "high_skew_rhythms_artifacts"):
            te = float(rng.uniform(0.4, 3.6))
            we = float(rng.uniform(0.10, 0.30))
            emg_env = np.exp(-0.5 * ((t - te) / we) ** 2)
            emg_raw = _colored_noise(rng, 1, beta=0.35, f_lo=22.0, f_hi=62.0)[0]
            lead_e = int(rng.choice([10, 11, 12, 13, 14, 15]))
            emg_topo = _spatial_field(rng, center_idx=lead_e, width=0.45)
            emg_amp = float(rng.uniform(0.22, 0.42)) if profile != "heavy_loading_slow_emg" else float(rng.uniform(0.28, 0.48))
            x += (1.40 if phase == 2 else 1.0) * emg_amp * emg_topo[:, None] * (emg_env * emg_raw)[None, :]

        # Occasional electrode-pop asymmetric transient (especially in profile 4)
        if profile == "combined_kcomplex_pops" or (epoch_idx % 3 == 1):
            tp = float(rng.uniform(0.3, 3.7))
            dt = t - tp
            pop = np.where(dt >= 0.0, np.exp(-dt / float(rng.uniform(0.05, 0.14))), 0.0)
            pop *= 1.0 - np.exp(-np.maximum(dt, 0.0) / 0.012)
            pop_lead = int(rng.integers(0, N_CHANNELS))
            pop_topo = np.zeros(N_CHANNELS, dtype=np.float64)
            pop_topo[pop_lead] = 1.0
            x += float(rng.uniform(0.55, 1.05)) * pop_topo[:, None] * pop[None, :]

        # 5. Uncorrelated per-lead colored electrode noise (ensures full spatial rank)
        elec_noise = _colored_noise(rng, N_CHANNELS, beta=float(rng.uniform(0.75, 1.05)), f_lo=0.5, f_hi=68.0)
        x += float(rng.uniform(0.22, 0.38)) * elec_noise

        # Exact CONTRACT.md band-limitation [0.5, 75] Hz (bins 2..300 inclusive)
        spec = np.fft.rfft(x, axis=-1)
        spec[:, :2] = 0.0
        spec[:, 301:] = 0.0
        x = np.fft.irfft(spec, n=N_SAMPLES, axis=-1)

        # Center and standardize each lead by population std over all 800 samples
        x = x - np.mean(x, axis=-1, keepdims=True)
        std = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
        if np.any(std < 1e-8):
            continue
        x = x / std

        # Ensure comfortable headroom below |Y| <= 12
        if np.max(np.abs(x)) > 9.5:
            continue

        x_f32 = np.ascontiguousarray(x.astype(np.float32))[None, :, :]
        pwr_err = np.max(np.abs(np.sum(x_f32.astype(np.float64) ** 2, axis=-1) / float(N_SAMPLES) - 1.0))
        if pwr_err > 1e-7:
            continue
        return x_f32

    raise RuntimeError("Failed to synthesize valid clean scalp EEG epoch")


def make_erasure_mask(rng: np.random.Generator, profile: str) -> np.ndarray:
    """Create [1, 19, 800] bool NaN mask with exactly 20 NaNs per lead in every aligned 50-sample interval.

    Generates non-coalescing 3..8 sample bursts (including 6..8 sample 50-boundary-straddling
    bursts and multi-lead correlated dropout bursts) balanced uniformly across regimes.
    """
    mask = np.zeros((N_CHANNELS, N_SAMPLES), dtype=bool)
    styles = ("four_5", "five_4", "straddle_6_8", "three_6_7")

    for c in range(N_CHANNELS):
        st = styles[(c + int(rng.integers(0, len(styles)))) % len(styles)]
        if st == "four_5":
            for j in range(16):
                lens = list(rng.permutation([5, 5, 5, 5] if rng.random() < 0.5 else [4, 5, 5, 6]))
                gaps = rng.multinomial(27, [0.25, 0.25, 0.25, 0.25])
                pos = int(gaps[0])
                for bi, bl in enumerate(lens):
                    mask[c, 50 * j + pos : 50 * j + pos + bl] = True
                    pos += bl + (int(gaps[bi + 1]) + 1 if bi < 3 else 0)
        elif st == "five_4":
            for j in range(16):
                lens = list(rng.permutation([4, 4, 4, 4, 4] if rng.random() < 0.5 else [3, 4, 4, 4, 5]))
                gaps = rng.multinomial(26, [0.2, 0.2, 0.2, 0.2, 0.2])
                pos = int(gaps[0])
                for bi, bl in enumerate(lens):
                    mask[c, 50 * j + pos : 50 * j + pos + bl] = True
                    pos += bl + (int(gaps[bi + 1]) + 1 if bi < 4 else 0)
        elif st == "three_6_7":
            for j in range(16):
                lens = list(rng.permutation([6, 7, 7]))
                gaps = rng.multinomial(28, [0.25, 0.25, 0.25, 0.25])
                pos = int(gaps[0])
                for bi, bl in enumerate(lens):
                    mask[c, 50 * j + pos : 50 * j + pos + bl] = True
                    pos += bl + (int(gaps[bi + 1]) + 1 if bi < 2 else 0)
        else:  # straddle_6_8
            for j in range(16):
                ll = int(rng.integers(3, 5))
                lr = int(rng.integers(3, 5))
                rem = 20 - ll - lr
                l1 = rem // 2
                l2 = rem - l1
                mask[c, 50 * j : 50 * j + ll] = True
                mask[c, 50 * j + (50 - lr) : 50 * j + 50] = True
                avail = 50 - ll - lr - l1 - l2 - 3
                g = rng.multinomial(avail, [1.0 / 3.0] * 3)
                s1 = ll + 1 + int(g[0])
                s2 = s1 + l1 + 1 + int(g[1])
                mask[c, 50 * j + s1 : 50 * j + s1 + l1] = True
                mask[c, 50 * j + s2 : 50 * j + s2 + l2] = True

    # Correlated multi-lead dropouts on 4 random 50-sample intervals (preserving exact 20/50 count)
    for b in rng.choice(16, size=4, replace=False):
        src_c = int(rng.integers(0, N_CHANNELS))
        dst_cs = rng.choice(N_CHANNELS, size=5, replace=False)
        for dc in dst_cs:
            mask[dc, 50 * int(b) : 50 * (int(b) + 1)] = mask[src_c, 50 * int(b) : 50 * (int(b) + 1)]

    # Check the actual runs *after* cross-lead sharing. At a join where
    # two edge segments would form an overlong burst, reserve one sample
    # from the following interval's interior gap for an observed separator.
    for row in mask:
        for boundary in range(50, N_SAMPLES, 50):
            if not (row[boundary - 1] and row[boundary]):
                continue
            left = np.argmin(row[boundary-50:boundary][::-1])
            right = np.argmin(row[boundary:boundary+50])
            if left + right > 10:
                tile = row[boundary:boundary+50]
                gap = np.flatnonzero(~tile[:-1] & ~tile[1:])[0]
                tile[1:gap+1] = tile[:gap].copy()
                tile[0] = False

        edges = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        start, end = edges.T
        cap = np.where(start // 50 == (end - 1) // 50, 8, 10)
        if np.any((end - start < 3) | (end - start > cap)):
            raise RuntimeError("Invalid burst geometry")
        if any(np.array_equal(row[:-p], row[p:]) for p in range(1, 401) if 800 % p == 0):
            raise RuntimeError("Periodic erasure pattern")

    # Strict contract invariant check
    per_block = mask.reshape(N_CHANNELS, 16, 50).sum(axis=-1)
    if not np.all(per_block == 20):
        raise RuntimeError("Erasure mask invariant violated")
    return mask[None, :, :]


def _smooth_and_distort(x_f32: np.ndarray, d: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Exact CONTRACT.md float64 smoothing + skew/loading distortion."""
    x64 = x_f32.astype(np.float64)
    blocks = x64.reshape(1, N_CHANNELS, 4, 200)
    # Reflect with endpoint repetition: -2->1, -1->0, 200->199, 201->198
    bp = np.concatenate(
        [blocks[..., 1:2], blocks[..., 0:1], blocks, blocks[..., 199:200], blocks[..., 198:199]],
        axis=-1,
    )
    u = (
        bp[..., 0:-4]
        + 4.0 * bp[..., 1:-3]
        + 6.0 * bp[..., 2:-2]
        + 4.0 * bp[..., 3:-1]
        + bp[..., 4:]
    ) / 16.0
    up = np.concatenate([u[..., 0:1], u, u[..., 199:200]], axis=-1)
    u_prev = up[..., :-2]
    u_next = up[..., 2:]
    v = (
        u
        + d[..., None] * (u_next - u_prev) * 0.5
        + a[..., None] * (u_next + u_prev - 2.0 * u - 0.45 * u)
    )
    return v.reshape(1, N_CHANNELS, N_SAMPLES)


def _update_predictor(h: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    """Exact CONTRACT.md float64 predictor update H_next = 0.62*H + 0.19*P(X - mean_channels(X))."""
    x64 = x_f32.astype(np.float64)
    xc = x64 - np.mean(x64, axis=1, keepdims=True)
    spec = np.fft.rfft(xc, axis=-1)
    filt = np.zeros_like(spec)
    filt[..., 16:65] = spec[..., 16:65]  # bins 16..64 inclusive (4..16 Hz)
    px = np.fft.irfft(filt, n=N_SAMPLES, axis=-1)
    return 0.62 * h + 0.19 * px


def generate_recording(
    ref_instrument: torch.nn.Module,
    spec: RegimeSpec,
    n_epochs: int,
) -> List[Dict[str, object]]:
    """Generate a complete streaming recording (list of epochs with ground truth & telemetry)."""
    rng = np.random.default_rng(spec.seed)
    h = np.zeros((1, N_CHANNELS, N_SAMPLES), dtype=np.float64)
    d = np.zeros((1, N_CHANNELS, 4), dtype=np.float64)
    a = np.zeros((1, N_CHANNELS, 4), dtype=np.float64)

    epochs: List[Dict[str, object]] = []
    for ep in range(n_epochs):
        # Update (d, a) according to CONTRACT.md
        d_fresh = rng.uniform(spec.d_range[0], spec.d_range[1], size=(1, N_CHANNELS, 4))
        a_fresh = rng.uniform(spec.a_range[0], spec.a_range[1], size=(1, N_CHANNELS, 4))
        if ep in (0, 4, 8):
            d = d_fresh
            a = a_fresh
        else:
            reset_lead = rng.random((1, N_CHANNELS, 1)) < 0.18
            d = np.where(reset_lead, d_fresh, 0.70 * d + 0.30 * d_fresh)
            a = np.where(reset_lead, a_fresh, 0.70 * a + 0.30 * a_fresh)

        x = synthesize_clean_epoch(rng, spec.profile, ep)
        mask = make_erasure_mask(rng, spec.profile)
        received = x.copy()
        received[mask] = np.nan

        v = _smooth_and_distort(x, d, a)
        f_in = np.ascontiguousarray((v - h).astype(np.float32))
        h = _update_predictor(h, x)

        with torch.no_grad():
            z_list = ref_instrument.patch_embed(torch.from_numpy(f_in))

        indices_list: List[np.ndarray] = []
        sigma_list: List[np.ndarray] = []
        side_list: List[np.ndarray] = []

        for g in range(3):
            k_g = spec.widths[g]
            hp_w = HP_WORDS[g]
            n_pkts = k_g // 4
            hp_pkts = hp_w // 4

            idx_g = np.ascontiguousarray(rng.permutation(64)[:k_g].astype(np.int64))
            pkt_sig = np.empty(n_pkts, dtype=np.float64)
            pkt_sig[:hp_pkts] = rng.uniform(5e-6, 8e-6, size=hp_pkts)
            pkt_sig[hp_pkts:] = rng.uniform(4e-3, 7e-3, size=n_pkts - hp_pkts)
            sig_g = np.ascontiguousarray(np.repeat(pkt_sig, 4))

            feat_g = z_list[g].cpu().numpy()[..., idx_g].astype(np.float64)
            noisy_g = (feat_g + rng.normal(0.0, 1.0, size=feat_g.shape) * sig_g[None, None, None, :]).astype(np.float32)

            indices_list.append(idx_g)
            sigma_list.append(sig_g)
            side_list.append(np.ascontiguousarray(noisy_g))

        # Apply packet damage
        # 1) Exactly 2 of the 11 high-precision packets per lead and 200-sample block
        for c in range(N_CHANNELS):
            for blk in range(4):
                hp_slots = []
                for q in range(4):
                    hp_slots.append((0, 4 * blk + q, 0))
                for q in range(2):
                    hp_slots.append((1, 2 * blk + q, 0))
                    hp_slots.append((1, 2 * blk + q, 1))
                for r in range(3):
                    hp_slots.append((2, blk, r))
                chosen = rng.choice(len(hp_slots), size=2, replace=False)
                for idx_slot in chosen:
                    g_s, j_s, p_s = hp_slots[int(idx_slot)]
                    cur = side_list[g_s][0, c, j_s, 4 * p_s : 4 * p_s + 4].astype(np.float64)
                    cur = cur + rng.normal(0.0, 0.22, size=4)
                    side_list[g_s][0, c, j_s, 4 * p_s : 4 * p_s + 4] = cur.astype(np.float32)

        # 2) Lower-precision packets independently damaged with epoch-shared p_dmg in [0.10, 0.20]
        p_dmg = float(rng.uniform(0.10, 0.20))
        for g in range(3):
            n_patches = N_SAMPLES // PATCH_SIZES[g]
            n_pkts = spec.widths[g] // 4
            hp_pkts = HP_WORDS[g] // 4
            n_lp = n_pkts - hp_pkts
            if n_lp <= 0:
                continue
            dmg_flags = rng.random((N_CHANNELS, n_patches, n_lp)) < p_dmg
            coords = np.argwhere(dmg_flags)
            for c_i, j_i, lp_i in coords:
                p_i = hp_pkts + int(lp_i)
                cur = side_list[g][0, int(c_i), int(j_i), 4 * p_i : 4 * p_i + 4].astype(np.float64)
                cur = cur + rng.normal(0.0, 0.22, size=4)
                side_list[g][0, int(c_i), int(j_i), 4 * p_i : 4 * p_i + 4] = cur.astype(np.float32)

        epochs.append({
            "epoch": ep,
            "x": x,
            "mask": mask,
            "received": received,
            "indices": tuple(indices_list),
            "side": tuple(side_list),
            "sigma": tuple(sigma_list),
        })

    return epochs


def score_epoch(
    ref_instrument: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    """Compute all 5 CONTRACT.md epoch errors in native units."""
    d = y.astype(np.float64) - x.astype(np.float64)

    # 1. Voltage: MAE on erased locations M only
    voltage = float(np.mean(np.abs(d[mask])))

    # 2. Slope: MAE of first differences over leads and t=0..798
    slope = float(np.mean(np.abs(d[:, :, 1:] - d[:, :, :-1])))

    # 3. Rhythm: MAE of 8..30 Hz component (bins 32..120 inclusive)
    d_spec = np.fft.rfft(d, axis=-1)
    r_spec = np.zeros_like(d_spec)
    r_spec[..., 32:121] = d_spec[..., 32:121]
    rhythm = float(np.mean(np.abs(np.fft.irfft(r_spec, n=N_SAMPLES, axis=-1))))

    # 4. Local peak: mean over leads and 16 aligned 50-sample intervals of max |D|
    local_peak = float(np.mean(np.max(np.abs(d.reshape(1, N_CHANNELS, 16, 50)), axis=-1)))

    # 5. Representation: weighted code MAE through untouched full Instrument(800)
    with torch.no_grad():
        codes_x, weights_x = ref_instrument(torch.from_numpy(np.ascontiguousarray(x)))
        codes_y, _ = ref_instrument(torch.from_numpy(np.ascontiguousarray(y)))
    w = weights_x[0].double().cpu().numpy()
    rep = 0.0
    for g in range(3):
        err_g = float(np.mean(np.abs(codes_y[g].double().cpu().numpy() - codes_x[g].double().cpu().numpy())))
        rep += float(w[g]) * err_g

    return {
        "voltage": voltage,
        "slope": slope,
        "rhythm": rhythm,
        "local_peak": local_peak,
        "representation": rep,
    }
