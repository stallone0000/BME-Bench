"""Independent streaming chest phantom simulator implementing CONTRACT.md."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import convolve1d

FAMILIES = ("Recovery", "Alternans", "Reflection", "Reposition")
SUBTYPES = (
    ("Fast", "Sparse", 8),
    ("Fast", "Dense", 8),
    ("Long", "Sparse", 12),
    ("Long", "Dense", 12),
)
MASTER_SEED = 2026123010

_N_RX = 50
_N_BANKS = 5
_RX_PER_BANK = 10
_N_TAPS = 65
_QUIET_LEN = 1600
_EPOCHS_PER_SESSION = 4
_BEATS_PER_EPOCH = 12
_LAGS_65 = np.arange(-32, 33, dtype=np.float64)
_LAGS_55 = np.arange(-27, 28, dtype=np.float64)
_T_WIN_65 = np.arange(65, dtype=np.float64)
_OMEGA_K = 2.0 * np.pi * np.arange(65, dtype=np.float64) / 128.0
_BANK_X = (np.arange(_N_BANKS, dtype=np.float64) - 2.0) / 2.0
_BANK_Q = _BANK_X ** 2 - 0.5
_RX_BANK = np.arange(_N_RX, dtype=np.int64) // _RX_PER_BANK


def _gauss_kernel_13(sigma: float) -> np.ndarray:
    offsets = np.arange(-6, 7, dtype=np.float64)
    w = np.exp(-0.5 * (offsets / sigma) ** 2)
    return w / np.sum(w)


_SMOOTH_SHARED = _gauss_kernel_13(1.5)
_SMOOTH_RADAR = _gauss_kernel_13(1.25)


@dataclass(frozen=True)
class SessionSpec:
    session_id: int
    family: str
    pacing: str
    interference: str
    seed: int


@dataclass
class EpochData:
    epoch_idx: int
    radar: np.ndarray        # (50, N) float64
    quiet: np.ndarray        # (50, 1600) float64
    count: int               # 12
    true_beats: np.ndarray   # (12, 3) float64: [r_local, s, d]
    length: int


@dataclass
class SessionData:
    spec: SessionSpec
    kernel: np.ndarray       # (2, 2, 50, 65) float64
    epochs: List[EpochData]
    true_global: np.ndarray  # (48, 3) float64: [r_global, s, d]
    total_length: int


def build_session_manifest() -> List[SessionSpec]:
    """Deterministic 160-session manifest (40 per family, exact subtype counts)."""
    ss = np.random.SeedSequence(MASTER_SEED)
    total = len(FAMILIES) * sum(c for _, _, c in SUBTYPES)
    child_seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in ss.spawn(total)]
    specs: List[SessionSpec] = []
    idx = 0
    for family in FAMILIES:
        for pacing, interference, count in SUBTYPES:
            for _ in range(count):
                specs.append(SessionSpec(idx, family, pacing, interference, child_seeds[idx]))
                idx += 1
    return specs


def _rand_sign(rng: np.random.Generator, size=None):
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=size)


def _signed_uniform(rng: np.random.Generator, lo: float, hi: float, size=None):
    return _rand_sign(rng, size=size) * rng.uniform(lo, hi, size=size)


def _packet_wave(t: np.ndarray, w: np.ndarray, omega: np.ndarray, psi: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (t / w) ** 2) * np.cos(omega * t + psi)


def _unit_mode(rng: np.random.Generator) -> np.ndarray:
    amps = _signed_uniform(rng, 0.45, 1.55, size=(_N_RX, 1))
    w = rng.uniform(5.0, 9.0, size=(_N_RX, 1))
    omega = rng.uniform(0.43, 0.86, size=(_N_RX, 1))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=(_N_RX, 1))
    mode = amps * _packet_wave(_LAGS_65[None, :], w, omega, psi)
    mode[:, 0] = 0.0
    mode[:, -1] = 0.0
    mode /= np.linalg.norm(mode)
    return mode


def _synthesize_kernel(rng: np.random.Generator) -> np.ndarray:
    kernel = np.zeros((2, 2, _N_RX, _N_TAPS), dtype=np.float64)
    common = _unit_mode(rng)
    s0 = float(_rand_sign(rng))
    signs = (s0, -s0)
    for b in range(2):
        h_b = float(rng.uniform(71.0, 76.0))
        raw0 = _unit_mode(rng) + 0.55 * common
        k0 = raw0 * (h_b / np.linalg.norm(raw0))
        mult = signs[b] * float(rng.uniform(0.33, 0.52))
        k1 = mult * k0 + 0.46 * h_b * _unit_mode(rng)
        kernel[b, 0] = k0
        kernel[b, 1] = k1
    return kernel


def _transform_bank_h(
    fk: np.ndarray,
    g_bank: np.ndarray,
    tau_bank: np.ndarray,
    phi_bank: np.ndarray,
) -> np.ndarray:
    """Compute H[b, m, i, :] for all b in {0,1}, m in {0,1}, i in 0..49.

    fk: rfft(kernel, n=128, axis=-1) of shape (2, 2, 50, 65).
    g_bank, tau_bank, phi_bank: shape (2, 5) indexed by (vibration b, bank j).
    """
    g_rx = g_bank[:, _RX_BANK]      # (2, 50)
    tau_rx = tau_bank[:, _RX_BANK]  # (2, 50)
    phi_rx = phi_bank[:, _RX_BANK]  # (2, 50)

    M = np.empty((2, _N_RX, 65), dtype=np.complex128)
    M[:, :, 0] = np.cos(phi_rx)
    M[:, :, 1:64] = np.exp(1j * (phi_rx[:, :, None] - _OMEGA_K[None, None, 1:64] * tau_rx[:, :, None]))
    M[:, :, 64] = np.cos(phi_rx - np.pi * tau_rx)

    spec = fk * M[:, None, :, :]
    H = g_rx[:, None, :, None] * np.fft.irfft(spec, n=128, axis=-1)[:, :, :, :_N_TAPS]
    H[:, :, :, 0] = 0.0
    H[:, :, :, -1] = 0.0
    return H


def _transform_single_vib(
    fk_b: np.ndarray,
    g_bank_b: np.ndarray,
    tau_bank_b: np.ndarray,
    phi_bank_b: np.ndarray,
) -> np.ndarray:
    """Compute H[m, i, :] for a single vibration b at a specific progress u.

    fk_b: shape (2, 50, 65), bank params: shape (5,).
    """
    g_rx = g_bank_b[_RX_BANK]      # (50,)
    tau_rx = tau_bank_b[_RX_BANK]  # (50,)
    phi_rx = phi_bank_b[_RX_BANK]  # (50,)

    M = np.empty((_N_RX, 65), dtype=np.complex128)
    M[:, 0] = np.cos(phi_rx)
    M[:, 1:64] = np.exp(1j * (phi_rx[:, None] - _OMEGA_K[None, 1:64] * tau_rx[:, None]))
    M[:, 64] = np.cos(phi_rx - np.pi * tau_rx)

    H = g_rx[None, :, None] * np.fft.irfft(fk_b * M[None, :, :], n=128, axis=-1)[:, :, :_N_TAPS]
    H[:, :, 0] = 0.0
    H[:, :, -1] = 0.0
    return H


def _add_packet(buf: np.ndarray, pkt: np.ndarray, center: float) -> None:
    """Add (50, 65) packet at fractional center c using linear interpolation between floor(c) and floor(c)+1."""
    n = buf.shape[1]
    j = int(math.floor(center))
    f = center - j
    for ic, w in ((j, 1.0 - f), (j + 1, f)):
        if w == 0.0:
            continue
        start = ic - 32
        end = ic + 33
        dst0 = 0 if start < 0 else start
        dst1 = n if end > n else end
        if dst0 < dst1:
            src0 = dst0 - start
            src1 = src0 + (dst1 - dst0)
            buf[:, dst0:dst1] += w * pkt[:, src0:src1]


def _draw_switched_settings(rng: np.random.Generator, family: str) -> Tuple[float, float, float]:
    if family == "Reposition":
        if rng.random() < 0.5:
            g = float(rng.uniform(0.68, 0.74))
        else:
            g = float(rng.uniform(1.26, 1.32))
        tau = float(_signed_uniform(rng, 1.55, 2.20))
        phi = float(_signed_uniform(rng, 0.70, 1.10))
    else:
        g = float(rng.uniform(0.68, 1.32))
        tau = float(rng.uniform(-2.20, 2.20))
        phi = float(rng.uniform(-1.10, 1.10))
    return g, tau, phi


def _draw_drift(rng: np.random.Generator, family: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if family == "Reposition":
        d1_tau = float(_signed_uniform(rng, 0.45, 0.80))
        d2_tau = float(_signed_uniform(rng, 0.35, 0.60))
        d1_g = float(_signed_uniform(rng, 0.14, 0.22))
        d2_g = float(_signed_uniform(rng, 0.10, 0.18))
        d1_phi = float(_signed_uniform(rng, 0.28, 0.50))
        d2_phi = float(_signed_uniform(rng, 0.20, 0.38))
    else:
        d1_tau = float(_signed_uniform(rng, 0.0, 0.55))
        d2_tau = float(_signed_uniform(rng, 0.0, 0.45))
        d1_g = float(_signed_uniform(rng, 0.0, 0.18))
        d2_g = float(_signed_uniform(rng, 0.0, 0.14))
        d1_phi = float(_signed_uniform(rng, 0.0, 0.38))
        d2_phi = float(_signed_uniform(rng, 0.0, 0.30))
    dtau = d1_tau * _BANK_X + d2_tau * _BANK_Q
    dg = d1_g * _BANK_X + d2_g * _BANK_Q
    dphi = d1_phi * _BANK_X + d2_phi * _BANK_Q
    return dg, dtau, dphi


def _draw_epoch_beats(
    rng: np.random.Generator,
    family: str,
    pacing: str,
    epoch_idx: int,
    session_signs: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if pacing == "Fast":
        a, b = 108.0, 148.0
    else:
        a, b = 157.0, 235.0
    span = b - a
    k_int = np.arange(_BEATS_PER_EPOCH - 1, dtype=np.float64)  # 0..10
    k_beat = np.arange(_BEATS_PER_EPOCH, dtype=np.float64)     # 0..11

    if family == "Recovery":
        v = float(rng.uniform(a, a + 0.22 * span))
        w = float(rng.uniform(a + 0.65 * span, b))
        tau = float(rng.uniform(2.2, 5.5))
        intervals = v + (w - v) * (1.0 - np.exp(-k_int / tau)) / (1.0 - np.exp(-10.0 / tau))

        off_s = float(rng.uniform(-0.22, 0.22))
        amp_s = float(rng.uniform(0.35, 0.68))
        s = off_s + session_signs["s"] * amp_s * (0.78 ** epoch_idx) * np.exp(-k_beat / tau)
        s += rng.normal(0.0, 0.08, size=_BEATS_PER_EPOCH)

        off_d = float(rng.uniform(-0.22, 0.22))
        amp_d = float(rng.uniform(0.30, 0.62))
        d = off_d + session_signs["d"] * amp_d * (0.78 ** epoch_idx) * np.exp(-k_beat / tau)
        d += rng.normal(0.0, 0.08, size=_BEATS_PER_EPOCH)

    elif family == "Alternans":
        start_short = bool(rng.integers(0, 2))
        if pacing == "Fast":
            short_rng, long_rng = (108.0, 109.5), (124.0, 148.0)
        else:
            short_rng, long_rng = (158.0, 159.5), (186.0, 235.0)
        intervals = np.empty(_BEATS_PER_EPOCH - 1, dtype=np.float64)
        for idx in range(_BEATS_PER_EPOCH - 1):
            is_short = (idx % 2 == 0) if start_short else (idx % 2 == 1)
            lo, hi = short_rng if is_short else long_rng
            intervals[idx] = rng.uniform(lo, hi)

        alt = np.where((np.arange(_BEATS_PER_EPOCH) % 2) == 0, 1.0, -1.0)
        off_s = float(rng.uniform(-0.25, 0.25))
        ph_s = float(rng.uniform(0.0, 6.28))
        amp_s = float(rng.uniform(0.38, 0.62))
        s = off_s + 0.14 * np.sin(0.32 * k_beat + ph_s) + session_signs["s"] * alt * amp_s
        s += rng.normal(0.0, 0.06, size=_BEATS_PER_EPOCH)

        off_d = float(rng.uniform(-0.25, 0.25))
        ph_d = float(rng.uniform(0.0, 6.28))
        amp_d = float(rng.uniform(0.28, 0.54))
        d = off_d + 0.14 * np.cos(0.28 * k_beat + ph_d) + session_signs["d"] * alt * amp_d
        d += rng.normal(0.0, 0.06, size=_BEATS_PER_EPOCH)

    else:
        # Reflection and Reposition
        off_rr = float(rng.uniform(a + 0.18 * span, b - 0.18 * span))
        amp_rr = float(rng.uniform(0.08 * span, 0.24 * span))
        freq_rr = float(rng.uniform(0.22, 0.65))
        ph_rr = float(rng.uniform(0.0, 6.28))
        intervals = off_rr + amp_rr * np.sin(freq_rr * k_int + ph_rr)
        intervals += rng.normal(0.0, 0.06 * span, size=_BEATS_PER_EPOCH - 1)

        off_s = float(rng.uniform(-0.30, 0.30))
        amp_s = float(rng.uniform(0.20, 0.48))
        freq_s = float(rng.uniform(0.20, 0.55))
        ph_s = float(rng.uniform(0.0, 6.28))
        s = off_s + amp_s * np.sin(freq_s * k_beat + ph_s) + rng.normal(0.0, 0.16, size=_BEATS_PER_EPOCH)

        off_d = float(rng.uniform(-0.30, 0.30))
        amp_d = float(rng.uniform(0.20, 0.48))
        freq_d = float(rng.uniform(0.20, 0.55))
        ph_d = float(rng.uniform(0.0, 6.28))
        d = off_d + amp_d * np.cos(freq_d * k_beat + ph_d) + rng.normal(0.0, 0.16, size=_BEATS_PER_EPOCH)

    intervals = np.clip(intervals, a, b)
    r0 = float(rng.uniform(90.0, 135.0))
    r = np.empty(_BEATS_PER_EPOCH, dtype=np.float64)
    r[0] = r0
    r[1:] = r0 + np.cumsum(intervals)
    n_samples = int(math.floor(r[-1] + float(rng.uniform(126.0, 160.0))))
    s = np.clip(s, -0.96, 0.96)
    d = np.clip(d, -0.96, 0.96)
    return r, s, d, n_samples


def _generate_spatial_modes(
    rng: np.random.Generator,
    loadings: np.ndarray,
    length: int,
    smooth_kern: np.ndarray,
    env_a: float,
    env_b: float,
) -> np.ndarray:
    n_modes = loadings.shape[1]
    t = np.arange(length, dtype=np.float64)
    series = np.empty((n_modes, length), dtype=np.float64)
    for m in range(n_modes):
        raw = rng.standard_normal(length)
        sm = convolve1d(raw, smooth_kern, mode="reflect")
        lo = float(rng.uniform(env_a, env_a + 0.45 * (env_b - env_a)))
        hi = float(rng.uniform(max(lo + 0.35, env_a + 0.25 * (env_b - env_a)), env_b))
        nu = float(rng.uniform(0.002, 0.011))
        psi = float(rng.uniform(0.0, 2.0 * np.pi))
        env = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.sin(nu * t + psi)
        series[m] = sm * env
    return loadings @ series


def _generate_background(
    rng: np.random.Generator,
    length: int,
    white_std: np.ndarray,
    l_shared: np.ndarray,
    l_radar: np.ndarray | None,
    cos_std: float,
) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    bg = white_std * rng.standard_normal((_N_RX, length))
    bg += _generate_spatial_modes(rng, l_shared, length, _SMOOTH_SHARED, 0.55, 5.2)
    if l_radar is not None:
        bg += _generate_spatial_modes(rng, l_radar, length, _SMOOTH_RADAR, 1.4, 5.8)
    cos_freq = float(rng.uniform(0.005, 0.014))
    cos_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    cos_amps = rng.normal(0.0, cos_std, size=(_N_RX, 1))
    bg += cos_amps * np.cos(cos_freq * t + cos_phase)
    return bg


def _add_local_interference(
    rng: np.random.Generator,
    radar: np.ndarray,
    quiet: np.ndarray,
    interference: str,
) -> None:
    if interference == "Sparse":
        pilot_lo, pilot_hi = 0, 3
        bb_lo, bb_hi = 1, 2
        ib_lo, ib_hi = 1, 3
    else:
        pilot_lo, pilot_hi = 6, 9
        bb_lo, bb_hi = 4, 6
        ib_lo, ib_hi = 5, 8

    # Pilot window local interference
    for w0, w1 in ((1248, 1313), (1448, 1513)):
        n_rx = int(rng.integers(pilot_lo, pilot_hi + 1))
        if n_rx > 0:
            rxs = rng.choice(_N_RX, size=n_rx, replace=False)
            for rx in rxs:
                if rng.random() < 0.5:
                    std = float(rng.uniform(4.0, 8.0))
                    quiet[rx, w0:w1] += rng.normal(0.0, std, size=65)
                else:
                    amp = float(_signed_uniform(rng, 6.0, 12.0))
                    c_p = float(rng.uniform(18.0, 46.0))
                    w_p = float(rng.uniform(6.0, 10.0))
                    om_p = float(rng.uniform(0.43, 0.86))
                    ps_p = float(rng.uniform(0.0, 2.0 * np.pi))
                    quiet[rx, w0:w1] += amp * _packet_wave(_T_WIN_65 - c_p, w_p, om_p, ps_p)

    # Broadband bursts on driven radar
    n_len = radar.shape[1]
    n_bb = int(rng.integers(bb_lo, bb_hi + 1))
    for _ in range(n_bb):
        rxs = rng.choice(_N_RX, size=4, replace=False)
        std = float(rng.uniform(3.0, 6.0))
        start = int(rng.integers(0, n_len - 41 + 1))
        radar[rxs, start : start + 41] += rng.normal(0.0, std, size=(4, 41))

    # In-band bursts on driven radar
    n_ib = int(rng.integers(ib_lo, ib_hi + 1))
    for _ in range(n_ib):
        rxs = rng.choice(_N_RX, size=6, replace=False)
        center = int(rng.integers(27, n_len - 28 + 1))
        w_b = float(rng.uniform(6.0, 10.0))
        om_b = float(rng.uniform(0.43, 0.86))
        std_b = float(rng.uniform(5.5, 10.5))
        amps = rng.normal(0.0, std_b, size=(6, 1))
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(6, 1))
        burst = amps * _packet_wave(_LAGS_55[None, :], w_b, om_b, phases)
        radar[rxs, center - 27 : center + 28] += burst


def generate_session(spec: SessionSpec) -> SessionData:
    """Generate one complete 4-epoch session strictly following CONTRACT.md."""
    rng = np.random.default_rng(spec.seed)
    kernel = _synthesize_kernel(rng)
    fk = np.fft.rfft(kernel, n=128, axis=-1)

    p_refl = float(rng.uniform(0.80, 0.90) if spec.family == "Reflection" else rng.uniform(0.20, 0.35))
    session_signs = {
        "s": float(_rand_sign(rng)),
        "d": float(_rand_sign(rng)),
        "reposition_p": float(_rand_sign(rng)),
    }

    # Bank state carried across epochs (shape: 2 vibrations x 5 banks)
    g_start = np.ones((2, _N_BANKS), dtype=np.float64)
    tau_start = np.zeros((2, _N_BANKS), dtype=np.float64)
    phi_start = np.zeros((2, _N_BANKS), dtype=np.float64)

    # Mechanical memory state persisted across epochs
    l_post = 0.0
    u_post = 0.0
    prev_r_global: float | None = None

    epochs: List[EpochData] = []
    global_rows: List[np.ndarray] = []
    clock_offset = 0

    for ep in range(_EPOCHS_PER_SESSION):
        # 1. Bank switching
        if ep == 0:
            switched = [0, 1, 2, 3, 4]
        else:
            switched = sorted(int(j) for j in rng.choice(_N_BANKS, size=2, replace=False))
        for j in switched:
            for b in range(2):
                g_val, tau_val, phi_val = _draw_switched_settings(rng, spec.family)
                g_start[b, j] = g_val
                tau_start[b, j] = tau_val
                phi_start[b, j] = phi_val

        # 2. Drift coefficients (shared by both vibrations)
        dg, dtau, dphi = _draw_drift(rng, spec.family)

        # 3. Beat schedule and controls
        r_loc, s_arr, d_arr, n_len = _draw_epoch_beats(rng, spec.family, spec.pacing, ep, session_signs)
        g_beat = rng.uniform(0.85, 1.22, size=_BEATS_PER_EPOCH)

        p_arr = np.empty(_BEATS_PER_EPOCH, dtype=np.float64)
        if spec.family == "Reposition":
            sign_p = session_signs["reposition_p"] * (1.0 if ep % 2 == 0 else -1.0)
            p_arr[0] = sign_p * float(rng.uniform(0.84, 1.0))
        else:
            p_arr[0] = float(rng.uniform(-1.0, 1.0))
        for k in range(1, _BEATS_PER_EPOCH):
            p_arr[k] = float(np.clip(p_arr[k - 1] + float(rng.uniform(-0.29, 0.29)), -1.0, 1.0))

        # 4. Shared background scales and loadings for this epoch
        white_std = rng.uniform(0.38, 2.59, size=(_N_RX, 1))
        l_shared = rng.standard_normal((_N_RX, 4))
        l_radar = rng.standard_normal((_N_RX, 2))
        cos_std = float(rng.uniform(0.25, 2.0))

        quiet = _generate_background(rng, _QUIET_LEN, white_std, l_shared, None, cos_std)
        radar = _generate_background(rng, n_len, white_std, l_shared, l_radar, cos_std)

        # 5. Pilots on switched banks at u = 0
        h_u0 = _transform_bank_h(fk, g_start, tau_start, phi_start)
        for j in switched:
            sl = slice(j * _RX_PER_BANK, (j + 1) * _RX_PER_BANK)
            quiet[sl, 1248:1313] += 1.2 * (h_u0[0, 0, sl, :] + h_u0[1, 0, sl, :])
            quiet[sl, 1448:1513] += 1.2 * (h_u0[0, 0, sl, :] - h_u0[1, 0, sl, :])

        # 6. Driven & reflected packets with mechanical memory
        for k in range(_BEATS_PER_EPOCH):
            r_k = float(r_loc[k])
            s_k = float(s_arr[k])
            d_k = float(d_arr[k])
            g_k = float(g_beat[k])
            p_k = float(p_arr[k])
            r_glob = clock_offset + r_k

            if prev_r_global is None:
                l_pre = 0.0
                u_pre = 0.0
                rho = 0.0
            else:
                delta_r = r_glob - prev_r_global
                l_pre = math.exp(-delta_r / 580.0) * l_post
                u_pre = math.exp(-delta_r / 310.0) * u_post
                rho = float(np.clip((160.0 - delta_r) / 55.0, -1.5, 1.5))

            A = 0.56 * s_k + 0.28 * l_pre + 0.11 * u_pre - 0.09 * s_k * l_pre + 0.06 * rho
            B = 0.60 * d_k + 0.24 * u_pre - 0.14 * l_pre + 0.08 * d_k * u_pre - 0.11 * rho
            c0 = r_k + 16.0 - 5.2 * s_k + 2.4 * d_k + 4.5 * l_pre - 3.2 * u_pre - 1.8 * rho + 1.2 * s_k * l_pre
            c1 = c0 + 55.0 + 12.5 * B - 5.2 * A + 1.8 * A * B
            a0 = g_k * (1.0 + 0.35 * A + 0.06 * A * A)
            a1 = 0.70 * g_k * (1.0 - 0.35 * A + 0.05 * B)

            l_post = l_pre + 0.44 * s_k + 0.09 * s_k * u_pre - 0.12 * (l_pre ** 3)
            u_post = u_pre + 0.56 * d_k - 0.10 * s_k * l_pre - 0.14 * (u_pre ** 3)
            prev_r_global = r_glob

            # Primary packets
            for b, c_b, a_b in ((0, c0, a0), (1, c1, a1)):
                u_prog = float(np.clip(c_b / n_len, 0.0, 1.0))
                h_b = _transform_single_vib(
                    fk[b],
                    g_start[b] * np.exp(u_prog * dg),
                    tau_start[b] + u_prog * dtau,
                    phi_start[b] + u_prog * dphi,
                )
                pkt = a_b * (h_b[0] + p_k * h_b[1])
                _add_packet(radar, pkt, c_b)

            # Dual-echo reflection
            if rng.random() < p_refl:
                delta_refl = float(rng.uniform(40.0, 68.0))
                gamma = float(rng.uniform(0.38, 0.72))
                p_prime = float(rng.uniform(-1.0, 1.0))
                for b, c_b, a_b in ((0, c0 + delta_refl, gamma * a0), (1, c1 + delta_refl, gamma * a1)):
                    u_prog = float(np.clip(c_b / n_len, 0.0, 1.0))
                    h_b = _transform_single_vib(
                        fk[b],
                        g_start[b] * np.exp(u_prog * dg),
                        tau_start[b] + u_prog * dtau,
                        phi_start[b] + u_prog * dphi,
                    )
                    pkt = a_b * (h_b[0] + p_prime * h_b[1])
                    _add_packet(radar, pkt, c_b)

        # 7. Local interference
        _add_local_interference(rng, radar, quiet, spec.interference)

        # 8. Carry end settings (u = 1) to next epoch (no resetting, wrapping, or clipping)
        g_start = g_start * np.exp(dg[None, :])
        tau_start = tau_start + dtau[None, :]
        phi_start = phi_start + dphi[None, :]

        true_local = np.column_stack((r_loc, s_arr, d_arr)).astype(np.float64, copy=False)
        true_glob_ep = true_local.copy()
        true_glob_ep[:, 0] += clock_offset
        global_rows.append(true_glob_ep)

        epochs.append(
            EpochData(
                epoch_idx=ep,
                radar=np.ascontiguousarray(radar, dtype=np.float64),
                quiet=np.ascontiguousarray(quiet, dtype=np.float64),
                count=_BEATS_PER_EPOCH,
                true_beats=true_local,
                length=n_len,
            )
        )
        clock_offset += n_len

    return SessionData(
        spec=spec,
        kernel=np.ascontiguousarray(kernel, dtype=np.float64),
        epochs=epochs,
        true_global=np.vstack(global_rows),
        total_length=clock_offset,
    )
