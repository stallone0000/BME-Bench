"""Independent hidden workload generator for single-electrode telemetry verification."""
from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.signal

FS = 128.0
N_SAMPLES = 464
PAGE_LEN = 116
N_PAGES = 4
MIN_GAP = 28
MAX_RUN_LEN = 24
MAX_RUNS = 6
OFFSET_LEVELS = np.array([-48.0, -32.0, -16.0, 16.0, 32.0, 48.0], dtype=np.float64)
GAIN_STATES = np.array([-2.0 / 16.0, -1.0 / 16.0, 0.0, 1.0 / 16.0, 2.0 / 16.0], dtype=np.float64)
NONZERO_GAIN_STATES = np.array([-2.0 / 16.0, -1.0 / 16.0, 1.0 / 16.0, 2.0 / 16.0], dtype=np.float64)

WORKLOAD_SEED = 2026123102

REGIME_SPECS = [
    ("regime_rhythms", "Rhythms (alpha and sensorimotor)", ("alpha_waxing", "sensorimotor_mu")),
    ("regime_sleep", "Sleep (spindles and slow waves)", ("sleep_spindles", "slow_waves")),
    ("regime_fast", "Fast activity (coupling and broadband)", ("phase_amp_coupling", "broadband_fast")),
    ("regime_evoked", "Evoked and spike-wave transients", ("evoked_erp", "spike_wave")),
    ("regime_switch_blink", "Stimulus switches and blinks", ("stimulus_switch", "ocular_blinks")),
    ("regime_muscle_contact", "Muscle and contact artifacts", ("muscle_emg", "contact_pop")),
]

_COND_SOS = scipy.signal.butter(4, [0.5, 50.0], btype="bandpass", fs=FS, output="sos")
_EMG_SOS = scipy.signal.butter(3, [20.0, 47.0], btype="bandpass", fs=FS, output="sos")
_FREQS = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)
_T = np.arange(N_SAMPLES, dtype=np.float64) / FS
_PARITY = np.where((np.arange(N_SAMPLES) % 2) == 0, 1.0, -1.0)


def _colored_noise(rng: np.random.Generator, beta: float, f_floor: float = 0.8) -> np.ndarray:
    re = rng.normal(size=len(_FREQS))
    im = rng.normal(size=len(_FREQS))
    spec = (re + 1j * im) / (np.maximum(_FREQS, f_floor) ** beta)
    spec[0] = 0.0
    spec[-1] = np.real(spec[-1])
    x = np.fft.irfft(spec, n=N_SAMPLES)
    return x / (np.std(x) + 1e-12)


def _condition_trace(
    raw: np.ndarray,
    rng: np.random.Generator,
    target_std: float,
    max_abs_cap: float = 94.0,
    noise_rms: float = 0.035,
) -> np.ndarray:
    y = scipy.signal.sosfiltfilt(_COND_SOS, raw.astype(np.float64))
    std = float(np.std(y))
    if std < 1e-8:
        y = _colored_noise(rng, 1.2)
        y = scipy.signal.sosfiltfilt(_COND_SOS, y)
        std = float(np.std(y))
    y = y * (target_std / std)
    peak = float(np.max(np.abs(y)))
    if peak > max_abs_cap:
        y = y * (max_abs_cap / peak)
    # Keep well inside int16/128 DCT coefficient dynamic range.
    dct_max = float(np.max(np.abs(scipy.fft.dct(y, type=2, norm="ortho"))))
    if dct_max > 235.0:
        y = y * (235.0 / dct_max)
    y = y + rng.normal(0.0, noise_rms, size=N_SAMPLES)
    peak2 = float(np.max(np.abs(y)))
    if peak2 > 99.0:
        y = y * (99.0 / peak2)
    u = y.astype(np.float32)
    u64 = u.astype(np.float64)
    U = scipy.fft.dct(u64, type=2, norm="ortho")
    D = float(np.sum(np.sort(U * U)[:300]))
    assert np.all(np.isfinite(u)) and float(np.max(np.abs(u))) <= 100.0 and D > 1e-6
    return u


def _gen_condition_trace(condition: str, rng: np.random.Generator) -> np.ndarray:
    t = _T
    if condition == "alpha_waxing":
        bg = _colored_noise(rng, rng.uniform(1.12, 1.32))
        f_alpha = rng.uniform(8.2, 12.2)
        f_mod = rng.uniform(0.25, 0.9)
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * f_mod * t + rng.uniform(0, 2.0 * np.pi))
        alpha = rng.uniform(0.8, 1.4) * env * np.sin(2.0 * np.pi * f_alpha * t + rng.uniform(0, 2.0 * np.pi))
        theta = rng.uniform(0.2, 0.5) * np.sin(2.0 * np.pi * rng.uniform(4.5, 7.5) * t + rng.uniform(0, 2.0 * np.pi))
        beta = rng.uniform(0.18, 0.40) * np.sin(2.0 * np.pi * rng.uniform(15.0, 26.0) * t + rng.uniform(0, 2.0 * np.pi))
        hf = rng.uniform(0.12, 0.22) * _colored_noise(rng, 0.50)
        return _condition_trace(bg + alpha + theta + beta + hf, rng, rng.uniform(6.5, 12.5))

    if condition == "sensorimotor_mu":
        bg = _colored_noise(rng, rng.uniform(1.10, 1.30))
        f_mu = rng.uniform(9.0, 12.5)
        phi = 2.0 * np.pi * f_mu * t + rng.uniform(0, 2.0 * np.pi)
        c_erd = rng.uniform(0.9, 2.7)
        w_erd = rng.uniform(0.35, 0.70)
        erd = 1.0 - rng.uniform(0.45, 0.75) * np.exp(-0.5 * ((t - c_erd) / w_erd) ** 2)
        mu = erd * (rng.uniform(0.8, 1.3) * np.sin(phi) + rng.uniform(0.25, 0.45) * np.sin(2.0 * phi + rng.uniform(-0.8, 0.8)))
        c_reb = min(3.3, c_erd + rng.uniform(0.5, 0.9))
        beta_reb = (
            rng.uniform(0.35, 0.75)
            * np.exp(-0.5 * ((t - c_reb) / rng.uniform(0.25, 0.45)) ** 2)
            * np.sin(2.0 * np.pi * rng.uniform(17.0, 24.0) * t + rng.uniform(0, 2.0 * np.pi))
        )
        hf = rng.uniform(0.13, 0.22) * _colored_noise(rng, 0.50)
        return _condition_trace(bg + mu + beta_reb + hf, rng, rng.uniform(6.5, 12.5))

    if condition == "sleep_spindles":
        bg = _colored_noise(rng, rng.uniform(1.18, 1.40))
        sig = bg.copy()
        n_sp = int(rng.integers(1, 3))
        for _ in range(n_sp):
            c = rng.uniform(0.55, 3.05)
            w = rng.uniform(0.18, 0.42)
            f_sp = rng.uniform(11.5, 15.5)
            sig += (
                rng.uniform(0.9, 1.7)
                * np.exp(-0.5 * ((t - c) / w) ** 2)
                * np.sin(2.0 * np.pi * f_sp * t + rng.uniform(0, 2.0 * np.pi))
            )
        if rng.random() < 0.45:
            ck = rng.uniform(0.6, 2.8)
            sig += rng.choice([-1.0, 1.0]) * (
                1.6 * np.exp(-0.5 * ((t - ck) / 0.10) ** 2)
                - 1.2 * np.exp(-0.5 * ((t - ck - 0.24) / 0.16) ** 2)
            )
        hf = rng.uniform(0.12, 0.20) * _colored_noise(rng, 0.52)
        return _condition_trace(sig + hf, rng, rng.uniform(7.5, 14.0))

    if condition == "slow_waves":
        bg = _colored_noise(rng, rng.uniform(1.20, 1.42))
        f_sw = rng.uniform(0.65, 1.85)
        ph = 2.0 * np.pi * f_sw * t + rng.uniform(0, 2.0 * np.pi)
        sw = rng.uniform(1.3, 2.2) * np.sin(ph) + rng.uniform(0.3, 0.7) * np.sin(2.0 * ph + rng.uniform(-0.7, 0.7))
        theta_nest = (
            rng.uniform(0.25, 0.55)
            * (0.5 + 0.5 * np.cos(ph))
            * np.sin(2.0 * np.pi * rng.uniform(4.5, 8.5) * t + rng.uniform(0, 2.0 * np.pi))
        )
        hf = rng.uniform(0.12, 0.20) * _colored_noise(rng, 0.52)
        return _condition_trace(bg + sw + theta_nest + hf, rng, rng.uniform(8.0, 14.5))

    if condition == "phase_amp_coupling":
        bg = _colored_noise(rng, rng.uniform(1.00, 1.20))
        f_lo = rng.uniform(4.5, 8.8)
        ph_lo = 2.0 * np.pi * f_lo * t + rng.uniform(0, 2.0 * np.pi)
        f_hi = rng.uniform(24.0, 42.0)
        mod = (0.5 + 0.5 * np.cos(ph_lo + rng.uniform(-0.5, 0.5))) ** rng.uniform(1.2, 2.0)
        pac = rng.uniform(0.30, 0.55) * mod * np.sin(2.0 * np.pi * f_hi * t + rng.uniform(0, 2.0 * np.pi))
        slow = rng.uniform(0.6, 1.1) * np.sin(ph_lo)
        hf = rng.uniform(0.10, 0.20) * _colored_noise(rng, 0.50)
        return _condition_trace(bg + slow + pac + hf, rng, rng.uniform(5.8, 11.0))

    if condition == "broadband_fast":
        bg = _colored_noise(rng, rng.uniform(0.92, 1.15))
        f0 = rng.uniform(16.0, 26.0)
        f1 = rng.uniform(28.0, 44.0)
        if rng.random() < 0.5:
            f0, f1 = f1, f0
        chirp = rng.uniform(0.25, 0.45) * np.sin(
            2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / 3.625) + rng.uniform(0, 2.0 * np.pi)
        )
        hf = rng.uniform(0.12, 0.24) * _colored_noise(rng, 0.45)
        return _condition_trace(bg + chirp + hf, rng, rng.uniform(5.8, 10.8))

    if condition == "evoked_erp":
        bg = _colored_noise(rng, rng.uniform(1.12, 1.34))
        sig = bg.copy()
        n_ev = int(rng.integers(1, 3))
        for _ in range(n_ev):
            c = rng.uniform(0.55, 2.55)
            sgn = rng.choice([-1.0, 1.0])
            erp = (
                rng.uniform(0.8, 1.5) * np.exp(-0.5 * ((t - c) / rng.uniform(0.028, 0.045)) ** 2)
                - rng.uniform(1.4, 2.3) * np.exp(-0.5 * ((t - c - rng.uniform(0.06, 0.10)) / rng.uniform(0.035, 0.055)) ** 2)
                + rng.uniform(1.5, 2.5) * np.exp(-0.5 * ((t - c - rng.uniform(0.18, 0.28)) / rng.uniform(0.075, 0.115)) ** 2)
            )
            sig += sgn * erp
        hf = rng.uniform(0.11, 0.19) * _colored_noise(rng, 0.52)
        return _condition_trace(sig + hf, rng, rng.uniform(7.0, 13.0))

    if condition == "spike_wave":
        bg = _colored_noise(rng, rng.uniform(1.12, 1.34))
        sig = bg.copy()
        t0 = rng.uniform(0.45, 1.55)
        n_sw = int(rng.integers(2, 5))
        period = rng.uniform(0.27, 0.36)
        sgn = rng.choice([-1.0, 1.0])
        for k in range(n_sw):
            ck = t0 + k * period
            if ck > 3.25:
                break
            amp = rng.uniform(0.85, 1.15)
            sig += sgn * amp * (
                rng.uniform(1.8, 2.8) * np.exp(-0.5 * ((t - ck) / rng.uniform(0.015, 0.022)) ** 2)
                - rng.uniform(1.2, 2.0) * np.exp(-0.5 * ((t - ck - rng.uniform(0.09, 0.13)) / rng.uniform(0.055, 0.080)) ** 2)
            )
        hf = rng.uniform(0.11, 0.19) * _colored_noise(rng, 0.52)
        return _condition_trace(sig + hf, rng, rng.uniform(7.5, 13.5))

    if condition == "stimulus_switch":
        bg = _colored_noise(rng, rng.uniform(1.10, 1.32))
        sw = rng.uniform(0.95, 2.65)
        gate = 1.0 / (1.0 + np.exp(-(t - sw) / rng.uniform(0.018, 0.045)))
        f1 = rng.uniform(7.5, 11.5)
        f2 = rng.uniform(14.5, 25.0)
        if rng.random() < 0.5:
            f1, f2 = f2, f1
        s1 = rng.uniform(0.9, 1.6) * np.sin(2.0 * np.pi * f1 * t + rng.uniform(0, 2.0 * np.pi))
        s2 = rng.uniform(0.7, 1.4) * np.sin(2.0 * np.pi * f2 * t + rng.uniform(0, 2.0 * np.pi))
        amp_step = rng.uniform(0.45, 0.85) * gate * _colored_noise(rng, 1.05)
        hf = rng.uniform(0.12, 0.21) * _colored_noise(rng, 0.50)
        return _condition_trace(bg + (1.0 - gate) * s1 + gate * s2 + amp_step + hf, rng, rng.uniform(6.8, 13.0))

    if condition == "ocular_blinks":
        bg = _colored_noise(rng, rng.uniform(1.12, 1.34))
        sig = bg.copy()
        n_bl = int(rng.integers(1, 3))
        for _ in range(n_bl):
            c = rng.uniform(0.50, 3.10)
            w = rng.uniform(0.085, 0.155)
            sgn = rng.choice([-1.0, 1.0])
            asym = rng.uniform(0.15, 0.35)
            blink = np.exp(-0.5 * ((t - c) / w) ** 2) - asym * np.exp(-0.5 * ((t - c - 1.4 * w) / (1.3 * w)) ** 2)
            sig += sgn * rng.uniform(2.2, 4.0) * blink
        hf = rng.uniform(0.12, 0.20) * _colored_noise(rng, 0.52)
        return _condition_trace(sig + hf, rng, rng.uniform(7.5, 14.5))

    if condition == "muscle_emg":
        bg = _colored_noise(rng, rng.uniform(1.18, 1.38))
        sig = bg.copy()
        n_emg = int(rng.integers(1, 3))
        for _ in range(n_emg):
            c = rng.uniform(0.55, 3.05)
            w = rng.uniform(0.20, 0.42)
            raw_emg = scipy.signal.sosfiltfilt(_EMG_SOS, rng.normal(size=N_SAMPLES))
            raw_emg /= np.std(raw_emg) + 1e-12
            sig += rng.uniform(0.14, 0.28) * np.exp(-0.5 * ((t - c) / w) ** 2) * raw_emg
        hf = rng.uniform(0.10, 0.17) * _colored_noise(rng, 0.54)
        return _condition_trace(sig + hf, rng, rng.uniform(6.2, 11.4))

    if condition == "contact_pop":
        bg = _colored_noise(rng, rng.uniform(1.16, 1.38))
        sig = bg.copy()
        n_pop = int(rng.integers(1, 3))
        for _ in range(n_pop):
            c = rng.uniform(0.55, 3.00)
            tau = rng.uniform(0.12, 0.45)
            rise = rng.uniform(0.012, 0.028)
            step = (1.0 / (1.0 + np.exp(-(t - c) / rise))) * np.exp(-np.maximum(0.0, t - c) / tau)
            sig += rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 2.9) * step
        hf = rng.uniform(0.10, 0.17) * _colored_noise(rng, 0.54)
        return _condition_trace(sig + hf, rng, rng.uniform(6.8, 12.8))

    raise ValueError(f"Unknown condition: {condition}")


def _sample_gain_pages(
    rng: np.random.Generator,
    p_init_nonzero: float,
    p_retain: float,
    p_swap: float,
    force_nonzero: bool = False,
) -> np.ndarray:
    g = np.zeros(N_PAGES, dtype=np.float64)
    if force_nonzero or rng.random() < p_init_nonzero:
        g[0] = float(rng.choice(NONZERO_GAIN_STATES))
    else:
        g[0] = 0.0
    for p in range(1, N_PAGES):
        r = rng.random()
        if r < p_retain:
            g[p] = g[p - 1]
        elif r < p_retain + p_swap and g[p - 1] != 0.0:
            g[p] = -g[p - 1]
        else:
            choices = [val for val in GAIN_STATES if val != g[p - 1]]
            g[p] = float(rng.choice(choices))
    if force_nonzero and np.all(g == 0.0):
        g[int(rng.integers(0, N_PAGES))] = float(rng.choice(NONZERO_GAIN_STATES))
    return g


def _sample_offset_runs(
    rng: np.random.Generator,
    n_runs: int,
    len_lo: int,
    len_hi: int,
    force_cross_page: bool = False,
    small_amp_bias: bool = False,
) -> np.ndarray:
    a = np.zeros(N_SAMPLES, dtype=np.float64)
    if n_runs <= 0:
        return a
    assert 1 <= n_runs <= MAX_RUNS
    assert 1 <= len_lo <= len_hi <= MAX_RUN_LEN

    for _attempt in range(200):
        runs: list[tuple[int, int]] = []
        if force_cross_page:
            b = int(rng.choice([116, 232, 348]))
            length = int(rng.integers(max(2, len_lo), len_hi + 1))
            left = int(rng.integers(1, length))
            s = b - left
            e = s + length
            if s >= MIN_GAP and e <= N_SAMPLES - MIN_GAP:
                runs.append((s, e))
        ok = True
        while len(runs) < n_runs:
            placed = False
            for _ in range(80):
                length = int(rng.integers(len_lo, len_hi + 1))
                s = int(rng.integers(MIN_GAP, N_SAMPLES - MIN_GAP - length + 1))
                e = s + length
                if all((e + MIN_GAP <= rs) or (re + MIN_GAP <= s) for rs, re in runs):
                    runs.append((s, e))
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok and len(runs) == n_runs:
            runs.sort()
            amp_probs = (
                np.array([0.12, 0.16, 0.22, 0.22, 0.16, 0.12])
                if small_amp_bias
                else np.full(len(OFFSET_LEVELS), 1.0 / len(OFFSET_LEVELS))
            )
            for s, e in runs:
                amp = float(rng.choice(OFFSET_LEVELS, p=amp_probs))
                a[s:e] = amp
            _verify_offset_contract(a)
            return a

    raise RuntimeError("Failed to place valid offset runs")


def _verify_offset_contract(a: np.ndarray) -> None:
    assert a.shape == (N_SAMPLES,)
    assert np.all(a[:MIN_GAP] == 0.0) and np.all(a[N_SAMPLES - MIN_GAP :] == 0.0)
    nz = a != 0.0
    runs: list[tuple[int, int]] = []
    i = 0
    while i < N_SAMPLES:
        if nz[i]:
            j = i
            while j < N_SAMPLES and nz[j] and a[j] == a[i]:
                j += 1
            runs.append((i, j))
            assert 1 <= (j - i) <= MAX_RUN_LEN
            assert float(a[i]) in set(OFFSET_LEVELS.tolist())
            i = j
        else:
            i += 1
    assert len(runs) <= MAX_RUNS
    for k in range(len(runs) - 1):
        assert runs[k + 1][0] - runs[k][1] >= MIN_GAP


def _apply_faults(u: np.ndarray, a: np.ndarray, g_pages: np.ndarray) -> np.ndarray:
    _verify_offset_contract(a)
    assert g_pages.shape == (N_PAGES,)
    assert all(float(v) in set(GAIN_STATES.tolist()) for v in g_pages)
    g_sample = np.repeat(g_pages, PAGE_LEN)
    obs = (u.astype(np.float64) + a.astype(np.float64)) * (1.0 + _PARITY * g_sample)
    return obs.astype(np.float32)


def _sample_regime_fault(regime_key: str, idx_in_regime: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # Regime-specific fault distributions exercising fault-free rows, 1..6 runs,
    # 1..24 lengths, all amplitudes, cross-page runs, and retain/swap/reload lane states.
    if regime_key == "regime_rhythms":
        if idx_in_regime % 8 == 0:
            return np.zeros(N_SAMPLES), np.zeros(N_PAGES)
        n_runs = int(rng.choice([0, 1, 2, 3], p=[0.10, 0.35, 0.35, 0.20]))
        a = _sample_offset_runs(rng, n_runs, 2, 16, force_cross_page=(n_runs >= 1 and idx_in_regime % 3 == 1))
        g = _sample_gain_pages(rng, p_init_nonzero=0.75, p_retain=0.45, p_swap=0.25)
        return a, g

    if regime_key == "regime_sleep":
        if idx_in_regime % 10 == 0:
            return np.zeros(N_SAMPLES), np.zeros(N_PAGES)
        n_runs = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.35, 0.25, 0.15]))
        a = _sample_offset_runs(rng, n_runs, 4, 24, force_cross_page=(idx_in_regime % 2 == 1))
        g = _sample_gain_pages(rng, p_init_nonzero=0.80, p_retain=0.55, p_swap=0.25)
        return a, g

    if regime_key == "regime_fast":
        if idx_in_regime % 10 == 0:
            return np.zeros(N_SAMPLES), np.zeros(N_PAGES)
        n_runs = int(rng.choice([0, 1, 2, 3, 4], p=[0.15, 0.25, 0.30, 0.20, 0.10]))
        a = _sample_offset_runs(rng, n_runs, 1, 14, force_cross_page=(n_runs >= 1 and idx_in_regime % 3 == 0))
        g = _sample_gain_pages(rng, p_init_nonzero=0.90, p_retain=0.20, p_swap=0.45, force_nonzero=True)
        return a, g

    if regime_key == "regime_evoked":
        if idx_in_regime % 7 == 0:
            return np.zeros(N_SAMPLES), np.zeros(N_PAGES)
        n_runs = int(rng.choice([1, 2, 3, 4, 5], p=[0.20, 0.25, 0.25, 0.20, 0.10]))
        # Include short 1..5 sample glitches alongside medium runs.
        short_mode = idx_in_regime % 2 == 0
        a = _sample_offset_runs(
            rng,
            n_runs,
            1,
            6 if short_mode else 18,
            force_cross_page=(not short_mode and idx_in_regime % 3 == 1),
            small_amp_bias=True,
        )
        g = _sample_gain_pages(rng, p_init_nonzero=0.75, p_retain=0.35, p_swap=0.30)
        return a, g

    if regime_key == "regime_switch_blink":
        if idx_in_regime % 10 == 0:
            return np.zeros(N_SAMPLES), np.zeros(N_PAGES)
        # Exercise full 1..6 run range including dense 5-6 run bursts.
        n_runs = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.10, 0.15, 0.20, 0.20, 0.20, 0.15]))
        max_len = 16 if n_runs >= 5 else 24
        a = _sample_offset_runs(rng, n_runs, 1, max_len, force_cross_page=(idx_in_regime % 2 == 0))
        g = _sample_gain_pages(rng, p_init_nonzero=0.85, p_retain=0.25, p_swap=0.40)
        return a, g

    if regime_key == "regime_muscle_contact":
        if idx_in_regime % 7 == 0:
            return np.zeros(N_SAMPLES), np.zeros(N_PAGES)
        n_runs = int(rng.choice([0, 1, 2, 3, 4, 5], p=[0.12, 0.20, 0.23, 0.20, 0.15, 0.10]))
        a = _sample_offset_runs(
            rng,
            n_runs,
            1,
            20,
            force_cross_page=(n_runs >= 1 and idx_in_regime % 2 == 1),
            small_amp_bias=True,
        )
        g = _sample_gain_pages(rng, p_init_nonzero=0.85, p_retain=0.25, p_swap=0.40, force_nonzero=(n_runs == 0))
        return a, g

    raise ValueError(f"Unknown regime: {regime_key}")


def build_workload(seed: int = WORKLOAD_SEED) -> dict[str, object]:
    rng = np.random.default_rng(seed)

    # 1. Seven-row receiver probe (diverse amplitudes/polarities + cotangent in [-1, 1]).
    probe_conds = [
        "alpha_waxing",
        "sleep_spindles",
        "broadband_fast",
        "spike_wave",
        "ocular_blinks",
        "muscle_emg",
        "contact_pop",
    ]
    probe_rows = [_gen_condition_trace(c, rng) for c in probe_conds]
    # Make one probe trace low-amplitude and one near-bound.
    probe_rows[0] = (probe_rows[0] * np.float32(0.15)).astype(np.float32)
    peak4 = float(np.max(np.abs(probe_rows[4])))
    probe_rows[4] = (probe_rows[4] * np.float32(92.0 / max(peak4, 1e-6))).astype(np.float32)
    probe_x = np.ascontiguousarray(np.stack(probe_rows, axis=0), dtype=np.float32)
    probe_cot = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(7, 2, 4, 16)), dtype=np.float32)

    # 2. Interface / wire / boundary / permutation batches (B=1, B=4, B=4 permuted).
    # B=1: near-bound trace with both offset and lane gain faults.
    u_b1 = _gen_condition_trace("ocular_blinks", rng)
    u_b1 = (u_b1 * np.float32(90.0 / max(float(np.max(np.abs(u_b1))), 1e-6))).astype(np.float32)
    a_b1 = _sample_offset_runs(rng, 2, 3, 12, force_cross_page=True)
    g_b1 = np.array([2.0 / 16.0, -2.0 / 16.0, 1.0 / 16.0, -1.0 / 16.0], dtype=np.float64)
    x_b1 = np.ascontiguousarray(_apply_faults(u_b1, a_b1, g_b1)[None, :], dtype=np.float32)

    # B=4 fault-free: low-amplitude, near-bound, sharp transient, rhythmic.
    u_p0 = _condition_trace(_colored_noise(rng, 1.3), rng, target_std=1.1, noise_rms=0.035)
    u_p1 = _gen_condition_trace("ocular_blinks", rng)
    u_p1 = (u_p1 * np.float32(95.0 / max(float(np.max(np.abs(u_p1))), 1e-6))).astype(np.float32)
    # Re-check DCT dynamic range after scaling near bound.
    d1 = float(np.max(np.abs(scipy.fft.dct(u_p1.astype(np.float64), type=2, norm="ortho"))))
    if d1 > 240.0:
        u_p1 = (u_p1 * np.float32(240.0 / d1)).astype(np.float32)
    u_p2 = _gen_condition_trace("spike_wave", rng)
    u_p3 = _gen_condition_trace("alpha_waxing", rng)
    perm_a_u = np.ascontiguousarray(np.stack([u_p0, u_p1, u_p2, u_p3], axis=0), dtype=np.float32)
    perm_order = np.array([2, 0, 3, 1], dtype=np.int64)
    perm_b_u = np.ascontiguousarray(perm_a_u[perm_order], dtype=np.float32)

    # 3. Quality batches: 6 regimes x 2 conditions x 32 traces = 384 traces.
    # Each batch gets 16 traces per condition (192 total), independently shuffled.
    b0_u, b0_x, b0_reg, b0_cond = [], [], [], []
    b1_u, b1_x, b1_reg, b1_cond = [], [], [], []

    for r_idx, (reg_key, _reg_label, cond_pair) in enumerate(REGIME_SPECS):
        reg_counter = 0
        for c_name in cond_pair:
            for k in range(32):
                u = _gen_condition_trace(c_name, rng)
                a, g = _sample_regime_fault(reg_key, reg_counter, rng)
                reg_counter += 1
                x = _apply_faults(u, a, g)
                if k < 16:
                    b0_u.append(u)
                    b0_x.append(x)
                    b0_reg.append(r_idx)
                    b0_cond.append(c_name)
                else:
                    b1_u.append(u)
                    b1_x.append(x)
                    b1_reg.append(r_idx)
                    b1_cond.append(c_name)

    p0 = rng.permutation(192)
    p1 = rng.permutation(192)

    batch0_u = np.ascontiguousarray(np.stack(b0_u, axis=0)[p0], dtype=np.float32)
    batch0_x = np.ascontiguousarray(np.stack(b0_x, axis=0)[p0], dtype=np.float32)
    batch0_reg = np.array(b0_reg, dtype=np.int64)[p0]

    batch1_u = np.ascontiguousarray(np.stack(b1_u, axis=0)[p1], dtype=np.float32)
    batch1_x = np.ascontiguousarray(np.stack(b1_x, axis=0)[p1], dtype=np.float32)
    batch1_reg = np.array(b1_reg, dtype=np.int64)[p1]

    return {
        "probe_x": probe_x,
        "probe_cot": probe_cot,
        "edge_b1_u": np.ascontiguousarray(u_b1[None, :], dtype=np.float32),
        "edge_b1_x": x_b1,
        "perm_a_u": perm_a_u,
        "perm_a_x": perm_a_u.copy(),
        "perm_b_u": perm_b_u,
        "perm_b_x": perm_b_u.copy(),
        "perm_order": perm_order,
        "batch0_u": batch0_u,
        "batch0_x": batch0_x,
        "batch0_reg": batch0_reg,
        "batch1_u": batch1_u,
        "batch1_x": batch1_x,
        "batch1_reg": batch1_reg,
    }
