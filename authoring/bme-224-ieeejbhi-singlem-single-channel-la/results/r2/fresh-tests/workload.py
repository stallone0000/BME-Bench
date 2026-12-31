"""Deterministic synthetic EEG and acquisition-fault workload generator."""
from __future__ import annotations

import numpy as np
from scipy import fft, signal

FS = 128.0
N_SAMPLES = 464
COND_SOS = signal.butter(4, [0.5, 50.0], btype="bandpass", fs=FS, output="sos")
FAULT_LEVELS = np.array([-48.0, -32.0, -16.0, 16.0, 32.0, 48.0], dtype=np.float64)

REGIME_NAMES = [
    "regime_0_rhythms",
    "regime_1_sleep",
    "regime_2_fast",
    "regime_3_evoked",
    "regime_4_switches_blinks",
    "regime_5_muscle_contact",
]

LIMITS = {
    "all": {"W": 0.61396, "H": 1.35948, "L": 0.112, "T": 1.82374, "R0": 0.10288, "R48": 0.10191},
    "regime_0_rhythms": {"W": 0.60955, "H": 1.37807, "L": 0.11032, "T": 1.83902, "R0": 0.10356, "R48": 0.10396},
    "regime_1_sleep": {"W": 0.58617, "H": 1.36006, "L": 0.11088, "T": 1.8733, "R0": 0.09877, "R48": 0.09828},
    "regime_2_fast": {"W": 0.72369, "H": 1.43239, "L": 0.12106, "T": 1.91339, "R0": 0.11864, "R48": 0.11718},
    "regime_3_evoked": {"W": 0.56002, "H": 1.36029, "L": 0.105, "T": 1.80766, "R0": 0.09671, "R48": 0.09562},
    "regime_4_switches_blinks": {"W": 0.60635, "H": 1.37734, "L": 0.1188, "T": 1.85026, "R0": 0.10678, "R48": 0.10463},
    "regime_5_muscle_contact": {"W": 0.65297, "H": 1.40026, "L": 0.11666, "T": 1.86209, "R0": 0.10275, "R48": 0.10177},
}


def _pink_noise(rng: np.random.Generator, n: int, beta: float) -> np.ndarray:
    raw = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    spec = np.fft.rfft(raw)
    spec[0] = 0.0
    spec[1:] /= np.maximum(freqs[1:], 0.5) ** (0.5 * beta)
    out = np.fft.irfft(spec, n=n)
    return out / (np.std(out) + 1e-12)


def _band_noise(rng: np.random.Generator, n: int, f_lo: float, f_hi: float) -> np.ndarray:
    raw = rng.standard_normal(n)
    sos = signal.butter(3, [f_lo, f_hi], btype="bandpass", fs=FS, output="sos")
    out = signal.sosfiltfilt(sos, raw)
    return out / (np.std(out) + 1e-12)


def _condition(
    raw: np.ndarray,
    rng: np.random.Generator,
    target_rms: float,
    max_peak: float = 94.0,
    max_dct: float = 210.0,
    noise_rms: float = 0.035,
) -> np.ndarray:
    u = signal.sosfiltfilt(COND_SOS, raw)
    std = float(np.std(u))
    if std > 1e-9:
        u = u * (target_rms / std)
    peak = float(np.max(np.abs(u)))
    if peak > max_peak:
        u = u * (max_peak / peak)
    c_max = float(np.max(np.abs(fft.dct(u, type=2, norm="ortho"))))
    if c_max > max_dct:
        u = u * (max_dct / c_max)
    u = u + rng.normal(0.0, noise_rms, size=N_SAMPLES)
    peak2 = float(np.max(np.abs(u)))
    if peak2 > 99.5:
        u = u * (99.5 / peak2)
    return u.astype(np.float64)


def _verify_faults(u: np.ndarray, offset: np.ndarray) -> None:
    assert u.shape == (N_SAMPLES,) and np.all(np.isfinite(u))
    assert float(np.max(np.abs(u))) <= 100.0
    c = fft.dct(u, type=2, norm="ortho")
    d_val = float(np.sort(c ** 2)[:300].sum())
    assert d_val > 0.0
    assert np.all(offset[:28] == 0.0) and np.all(offset[436:] == 0.0)
    nz = np.flatnonzero(offset != 0.0)
    if len(nz) == 0:
        return
    runs = []
    start = int(nz[0])
    prev = start
    val = float(offset[start])
    for idx in nz[1:]:
        idx = int(idx)
        if idx == prev + 1 and float(offset[idx]) == val:
            prev = idx
        else:
            runs.append((start, prev + 1, val))
            start = idx
            prev = idx
            val = float(offset[idx])
    runs.append((start, prev + 1, val))
    assert 1 <= len(runs) <= 6
    valid_set = {-48.0, -32.0, -16.0, 16.0, 32.0, 48.0}
    for k, (s, e, amp) in enumerate(runs):
        assert 28 <= s < e <= 436
        assert 1 <= (e - s) <= 24
        assert amp in valid_set
        if k > 0:
            assert s - runs[k - 1][1] >= 28


def _inject_faults(
    u: np.ndarray,
    rng: np.random.Generator,
    count_probs: list[float],
    len_lo: int,
    len_hi: int,
    amp_probs: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    k = int(rng.choice(len(count_probs), p=count_probs))
    offset = np.zeros(N_SAMPLES, dtype=np.float64)
    if k > 0:
        if amp_probs is None:
            probs = np.ones(len(FAULT_LEVELS), dtype=np.float64) / len(FAULT_LEVELS)
        else:
            probs = np.asarray(amp_probs, dtype=np.float64)
            probs = probs / probs.sum()
        placed = False
        for _ in range(256):
            lens = rng.integers(len_lo, len_hi + 1, size=k)
            used = int(lens.sum()) + 28 * (k - 1)
            avail = (436 - 28) - used
            if avail < 0:
                continue
            cuts = np.sort(rng.integers(0, avail + 1, size=k))
            gaps = np.diff(np.concatenate(([0], cuts, [avail])))
            pos = 28 + int(gaps[0])
            runs = []
            ok = True
            for i in range(k):
                s = pos
                e = s + int(lens[i])
                if e > 436:
                    ok = False
                    break
                amp = float(rng.choice(FAULT_LEVELS, p=probs))
                runs.append((s, e, amp))
                pos = e + 28 + int(gaps[i + 1])
            if ok:
                for s, e, amp in runs:
                    offset[s:e] = amp
                placed = True
                break
        assert placed
    _verify_faults(u, offset)
    x = u + offset
    return x, offset


def generate_quality_dataset(seed: int = 2026123102) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    us: list[np.ndarray] = []
    xs: list[np.ndarray] = []
    regimes: list[int] = []
    conditions: list[int] = []

    # Regime 0: Rhythms (alpha and sensorimotor)
    for i in range(64):
        if i < 32:  # Occipital alpha
            bg = _pink_noise(rng, N_SAMPLES, beta=2.25) * rng.uniform(0.8, 1.1)
            f0 = rng.uniform(8.5, 12.0)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.3, 0.9) * t + rng.uniform(0.0, 2.0 * np.pi))
            alpha = mod * np.sin(2.0 * np.pi * f0 * t + ph + 0.35 * np.sin(2.0 * np.pi * 0.5 * t))
            beta_c = rng.uniform(0.06, 0.13) * _band_noise(rng, N_SAMPLES, 14.0, 32.0)
            raw = bg + rng.uniform(0.9, 1.5) * alpha + beta_c
            u = _condition(raw, rng, target_rms=rng.uniform(7.0, 12.5))
            x, _ = _inject_faults(u, rng, [0.16, 0.28, 0.24, 0.18, 0.10, 0.04, 0.00], 1, 16)
            cond = 0
        else:  # Sensorimotor mu + beta ERD/ERS
            bg = _pink_noise(rng, N_SAMPLES, beta=2.15) * rng.uniform(0.8, 1.1)
            f_mu = rng.uniform(9.0, 12.5)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            env_mu = 1.0 - 0.55 * np.exp(-0.5 * ((t - rng.uniform(1.0, 2.6)) / rng.uniform(0.45, 0.80)) ** 2)
            mu = env_mu * (np.sin(2.0 * np.pi * f_mu * t + ph) + 0.22 * np.sin(4.0 * np.pi * f_mu * t + 2.0 * ph + 0.4))
            env_b = 0.5 + 0.55 * np.exp(-0.5 * ((t - rng.uniform(0.8, 2.8)) / rng.uniform(0.45, 0.80)) ** 2)
            beta_b = env_b * _band_noise(rng, N_SAMPLES, 15.0, 30.0)
            raw = bg + rng.uniform(0.75, 1.25) * mu + rng.uniform(0.09, 0.17) * beta_b
            u = _condition(raw, rng, target_rms=rng.uniform(7.0, 12.5))
            x, _ = _inject_faults(u, rng, [0.10, 0.22, 0.26, 0.20, 0.14, 0.08, 0.00], 2, 22)
            cond = 1
        us.append(u); xs.append(x); regimes.append(0); conditions.append(cond)

    # Regime 1: Sleep (spindles and slow waves)
    for i in range(64):
        if i < 32:  # N2 sleep spindles + K-complex
            bg = _pink_noise(rng, N_SAMPLES, beta=2.68) * rng.uniform(0.9, 1.2)
            sp = np.zeros(N_SAMPLES, dtype=np.float64)
            for _ in range(int(rng.integers(1, 3))):
                tc = rng.uniform(0.6, 3.0)
                w = rng.uniform(0.24, 0.45)
                fsp = rng.uniform(11.5, 15.5)
                sp += rng.uniform(0.6, 1.1) * np.exp(-0.5 * ((t - tc) / w) ** 2) * np.sin(
                    2.0 * np.pi * fsp * t + rng.uniform(0.0, 2.0 * np.pi)
                )
            kc = np.zeros(N_SAMPLES, dtype=np.float64)
            if rng.random() < 0.7:
                tk = rng.uniform(0.8, 2.8)
                kc = -1.8 * np.exp(-0.5 * ((t - tk) / 0.12) ** 2) + 1.3 * np.exp(-0.5 * ((t - tk - 0.25) / 0.18) ** 2)
            raw = bg + sp + kc + rng.uniform(0.04, 0.075) * _band_noise(rng, N_SAMPLES, 14.0, 34.0)
            u = _condition(raw, rng, target_rms=rng.uniform(8.5, 14.5))
            x, _ = _inject_faults(u, rng, [0.18, 0.28, 0.24, 0.16, 0.10, 0.04, 0.00], 1, 18)
            cond = 2
        else:  # N3 slow waves
            bg = _pink_noise(rng, N_SAMPLES, beta=2.82) * rng.uniform(0.8, 1.2)
            sw = _band_noise(rng, N_SAMPLES, 0.6, 3.5) * rng.uniform(1.5, 2.4)
            raw = bg + sw + rng.uniform(0.03, 0.065) * _band_noise(rng, N_SAMPLES, 12.0, 30.0)
            u = _condition(raw, rng, target_rms=rng.uniform(10.0, 17.0))
            x, _ = _inject_faults(u, rng, [0.10, 0.22, 0.24, 0.20, 0.14, 0.06, 0.04], 3, 24)
            cond = 3
        us.append(u); xs.append(x); regimes.append(1); conditions.append(cond)

    # Regime 2: Fast activity (coupling and broadband)
    for i in range(64):
        if i < 32:  # Cross-frequency PAC
            bg = _pink_noise(rng, N_SAMPLES, beta=1.95) * rng.uniform(0.8, 1.1)
            f_lo = rng.uniform(4.5, 9.5)
            ph_lo = 2.0 * np.pi * f_lo * t + rng.uniform(0.0, 2.0 * np.pi)
            lo = rng.uniform(0.85, 1.35) * np.sin(ph_lo)
            mod = 0.35 + 0.65 * (0.5 * (1.0 + np.cos(ph_lo - rng.uniform(0.0, 2.0 * np.pi)))) ** 1.2
            hi = mod * _band_noise(rng, N_SAMPLES, 18.0, 44.0) * rng.uniform(0.13, 0.24)
            raw = bg + lo + hi
            u = _condition(raw, rng, target_rms=rng.uniform(6.5, 11.5))
            x, _ = _inject_faults(
                u, rng, [0.06, 0.16, 0.24, 0.24, 0.16, 0.10, 0.04], 1, 14,
                amp_probs=[0.12, 0.18, 0.20, 0.20, 0.18, 0.12],
            )
            cond = 4
        else:  # Broadband fast EEG
            bg = _pink_noise(rng, N_SAMPLES, beta=1.75) * rng.uniform(0.9, 1.1)
            bb = _band_noise(rng, N_SAMPLES, 14.0, 45.0) * rng.uniform(0.12, 0.22)
            raw = bg + bb
            u = _condition(raw, rng, target_rms=rng.uniform(6.0, 10.5))
            x, _ = _inject_faults(
                u, rng, [0.06, 0.14, 0.20, 0.24, 0.18, 0.10, 0.08], 1, 20,
                amp_probs=[0.10, 0.18, 0.22, 0.22, 0.18, 0.10],
            )
            cond = 5
        us.append(u); xs.append(x); regimes.append(2); conditions.append(cond)

    # Regime 3: Evoked and spike-wave transients
    for i in range(64):
        if i < 32:  # Evoked potentials (ERP)
            bg = _pink_noise(rng, N_SAMPLES, beta=2.42) * rng.uniform(0.7, 1.0)
            erp = np.zeros(N_SAMPLES, dtype=np.float64)
            for _ in range(int(rng.integers(1, 3))):
                t0 = rng.uniform(0.5, 2.7)
                erp += rng.uniform(1.0, 1.8) * np.exp(-0.5 * ((t - t0) / 0.032) ** 2)
                erp -= rng.uniform(1.4, 2.4) * np.exp(-0.5 * ((t - t0 - 0.08) / 0.050) ** 2)
                erp += rng.uniform(1.2, 2.2) * np.exp(-0.5 * ((t - t0 - 0.22) / 0.095) ** 2)
            raw = bg + erp + rng.uniform(0.045, 0.085) * _band_noise(rng, N_SAMPLES, 14.0, 35.0)
            u = _condition(raw, rng, target_rms=rng.uniform(7.8, 13.0))
            x, _ = _inject_faults(u, rng, [0.12, 0.24, 0.24, 0.20, 0.12, 0.08, 0.00], 1, 18)
            cond = 6
        else:  # Spike-and-slow-wave complexes
            bg = _pink_noise(rng, N_SAMPLES, beta=2.42) * rng.uniform(0.7, 1.0)
            sw = np.zeros(N_SAMPLES, dtype=np.float64)
            t0 = rng.uniform(0.45, 1.5)
            n_sw = int(rng.integers(2, 4))
            per = rng.uniform(0.32, 0.44)
            for k in range(n_sw):
                tk = t0 + k * per
                if tk > 3.1:
                    break
                sgn = float(rng.choice([-1.0, 1.0]))
                sw += sgn * rng.uniform(1.8, 3.0) * np.exp(-0.5 * ((t - tk) / 0.022) ** 2)
                sw -= sgn * rng.uniform(1.5, 2.5) * np.exp(-0.5 * ((t - tk - 0.14) / 0.085) ** 2)
            raw = bg + sw + rng.uniform(0.045, 0.085) * _band_noise(rng, N_SAMPLES, 14.0, 34.0)
            u = _condition(raw, rng, target_rms=rng.uniform(8.8, 14.5))
            x, _ = _inject_faults(u, rng, [0.10, 0.20, 0.24, 0.22, 0.14, 0.06, 0.04], 1, 20)
            cond = 7
        us.append(u); xs.append(x); regimes.append(3); conditions.append(cond)

    # Regime 4: Stimulus switches and blinks
    for i in range(64):
        if i < 32:  # Stimulus / state switches
            bg = _pink_noise(rng, N_SAMPLES, beta=2.38) * rng.uniform(0.7, 1.0)
            ts = rng.uniform(0.9, 2.7)
            s_mask = 0.5 * (1.0 + np.tanh((t - ts) / 0.075))
            pre = rng.uniform(0.8, 1.3) * np.sin(2.0 * np.pi * rng.uniform(8.5, 11.5) * t + rng.uniform(0.0, 2.0 * np.pi))
            post = rng.uniform(0.11, 0.20) * _band_noise(rng, N_SAMPLES, 14.0, 34.0) + rng.uniform(0.5, 1.0) * np.sin(
                2.0 * np.pi * rng.uniform(5.0, 8.0) * t
            )
            step = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.6, 1.3) * s_mask
            raw = bg + (1.0 - s_mask) * pre + s_mask * post + step
            u = _condition(raw, rng, target_rms=rng.uniform(7.2, 12.5))
            x, _ = _inject_faults(u, rng, [0.08, 0.18, 0.22, 0.24, 0.14, 0.08, 0.06], 1, 24)
            cond = 8
        else:  # Residual ocular blinks (broad genuine excursions)
            bg = _pink_noise(rng, N_SAMPLES, beta=2.50) * rng.uniform(0.7, 1.0)
            bl = np.zeros(N_SAMPLES, dtype=np.float64)
            for _ in range(int(rng.integers(1, 3))):
                tb = rng.uniform(0.65, 2.25)
                dt = np.maximum(t - tb, 0.0)
                tau = rng.uniform(0.065, 0.115)
                pulse = (dt / tau) ** 2 * np.exp(-dt / tau)
                pulse = pulse - pulse.mean()
                bl += float(rng.choice([-1.0, 1.0])) * rng.uniform(2.0, 3.6) * pulse
            raw = bg + bl + rng.uniform(0.025, 0.055) * _band_noise(rng, N_SAMPLES, 13.0, 34.0)
            u = _condition(raw, rng, target_rms=rng.uniform(7.2, 12.0))
            x, _ = _inject_faults(u, rng, [0.10, 0.16, 0.24, 0.20, 0.14, 0.10, 0.06], 2, 24)
            cond = 9
        us.append(u); xs.append(x); regimes.append(4); conditions.append(cond)

    # Regime 5: Muscle and contact artifacts
    for i in range(64):
        if i < 32:  # Residual EMG muscle bursts
            bg = _pink_noise(rng, N_SAMPLES, beta=2.25) * rng.uniform(0.8, 1.1)
            emg_bg = rng.uniform(0.035, 0.065) * _band_noise(rng, N_SAMPLES, 20.0, 46.0)
            emg = np.zeros(N_SAMPLES, dtype=np.float64)
            for _ in range(int(rng.integers(1, 3))):
                tc = rng.uniform(0.65, 2.95)
                w = rng.uniform(0.36, 0.68)
                env = np.exp(-0.5 * ((t - tc) / w) ** 2)
                emg += env * _band_noise(rng, N_SAMPLES, 20.0, 46.0) * rng.uniform(0.085, 0.15)
            raw = bg + emg_bg + emg
            u = _condition(raw, rng, target_rms=rng.uniform(5.8, 9.8))
            x, _ = _inject_faults(
                u, rng, [0.06, 0.14, 0.20, 0.22, 0.18, 0.10, 0.10], 1, 22,
                amp_probs=[0.14, 0.18, 0.18, 0.18, 0.18, 0.14],
            )
            cond = 10
        else:  # Residual electrode/contact artifacts (pre-conditioning RC pop + decay)
            bg = _pink_noise(rng, N_SAMPLES, beta=2.35) * rng.uniform(0.8, 1.1)
            art = np.zeros(N_SAMPLES, dtype=np.float64)
            for _ in range(int(rng.integers(1, 3))):
                tc = rng.uniform(0.6, 2.8)
                dt = t - tc
                tau = rng.uniform(0.14, 0.42)
                pop = 0.5 * (1.0 + np.tanh(dt / 0.022)) * np.exp(-np.maximum(dt, 0.0) / tau)
                pop = pop - pop.mean()
                art += float(rng.choice([-1.0, 1.0])) * rng.uniform(1.4, 2.6) * pop
            raw = bg + art + rng.uniform(0.045, 0.09) * _band_noise(rng, N_SAMPLES, 14.0, 40.0)
            u = _condition(raw, rng, target_rms=rng.uniform(6.2, 10.2))
            x, _ = _inject_faults(
                u, rng, [0.06, 0.12, 0.18, 0.24, 0.20, 0.10, 0.10], 1, 24,
                amp_probs=[0.16, 0.17, 0.17, 0.17, 0.17, 0.16],
            )
            cond = 11
        us.append(u); xs.append(x); regimes.append(5); conditions.append(cond)

    u_all = np.stack(us, axis=0)
    # Digital interleaving after the offset stage. A page reload can
    # retain the existing calibration, swap lanes or load a new pair.
    gain = np.empty((len(xs), 4), dtype=float)
    for row, regime in enumerate(regimes):
        reload_prob = (0.36, 0.20, 0.85, 0.48, 0.77, 0.63)[regime]
        idle = (0.22, 0.31, 0.08, 0.18, 0.12, 0.14)[regime]
        for page in range(4):
            if page and rng.random() >= reload_prob:
                g = gain[row, page-1]
            elif rng.random() < idle:
                g = 0.
            elif page and gain[row, page-1] and rng.random() < .35:
                g = -gain[row, page-1]
            else:
                g = rng.choice([-2, -1, 1, 2]) / 16
            gain[row, page] = g
    lane = np.tile([1., -1.], N_SAMPLES // 2)
    x_all = ((1 + lane * gain.repeat(116, axis=1)) * np.stack(xs)).astype(np.float32)
    reg_all = np.asarray(regimes, dtype=np.int64)
    cond_all = np.asarray(conditions, dtype=np.int64)

    # Split into 2 independently shuffled batches of 192 (stratified by condition: 16 each)
    batch1_idx_list = []
    batch2_idx_list = []
    for c_id in range(12):
        idx_c = np.flatnonzero(cond_all == c_id)
        perm_c = rng.permutation(idx_c)
        batch1_idx_list.append(perm_c[:16])
        batch2_idx_list.append(perm_c[16:])
    idx_b1 = rng.permutation(np.concatenate(batch1_idx_list))
    idx_b2 = rng.permutation(np.concatenate(batch2_idx_list))

    # 7-row receiver probe (includes low-amp, near-bound, transient, and a faulted row to verify NO correction in receive)
    probe_u = []
    # row 0: alpha
    probe_u.append(_condition(_pink_noise(rng, N_SAMPLES, 2.2) + np.sin(2.0 * np.pi * 10.2 * t), rng, 11.0))
    # row 1: low amplitude
    probe_u.append(_condition(_pink_noise(rng, N_SAMPLES, 2.1), rng, 1.4))
    # row 2: near-bound
    nb_raw = _pink_noise(rng, N_SAMPLES, 2.3) + 4.5 * np.exp(-0.5 * ((t - 1.8) / 0.12) ** 2)
    nb_u = signal.sosfiltfilt(COND_SOS, nb_raw)
    nb_u = nb_u * (97.5 / float(np.max(np.abs(nb_u)))) + rng.normal(0.0, 0.035, size=N_SAMPLES)
    nb_u = np.clip(nb_u, -99.5, 99.5)
    probe_u.append(nb_u.astype(np.float64))
    # row 3: broadband fast
    probe_u.append(_condition(_pink_noise(rng, N_SAMPLES, 1.8) + 0.2 * _band_noise(rng, N_SAMPLES, 16.0, 45.0), rng, 9.5))
    # row 4: sharp spike-wave
    sw_p = _pink_noise(rng, N_SAMPLES, 2.2) + 3.0 * np.exp(-0.5 * ((t - 1.4) / 0.02) ** 2) - 2.0 * np.exp(-0.5 * ((t - 1.55) / 0.09) ** 2)
    probe_u.append(_condition(sw_p, rng, 13.0))
    # row 5: slow wave + blink
    bl_p = _pink_noise(rng, N_SAMPLES, 2.5) + 4.0 * ((np.maximum(t - 1.2, 0.0) / 0.08) ** 2) * np.exp(-np.maximum(t - 1.2, 0.0) / 0.08)
    probe_u.append(_condition(bl_p, rng, 15.0))
    # row 6: trace WITH +48 uV 12-sample digital offset (receiver MUST NOT correct it!)
    p6_base = _condition(_pink_noise(rng, N_SAMPLES, 2.2) + 0.8 * np.sin(2.0 * np.pi * 9.5 * t), rng, 10.0)
    p6_off = np.zeros(N_SAMPLES, dtype=np.float64)
    p6_off[180:192] = 48.0
    probe_x = np.stack([p.astype(np.float32) for p in probe_u] + [(p6_base + p6_off).astype(np.float32)], axis=0)
    probe_cot = rng.uniform(-1.0, 1.0, size=(7, 2, 4, 16)).astype(np.float32)

    # Pre-quality B=1 call (low amplitude with -32 uV fault)
    b1_u = _condition(_pink_noise(rng, N_SAMPLES, 2.2) + 0.6 * np.sin(2.0 * np.pi * 10.5 * t), rng, 2.2)
    b1_off = np.zeros(N_SAMPLES, dtype=np.float64)
    b1_off[140:147] = -32.0
    _verify_faults(b1_u, b1_off)
    b1_x = (b1_u + b1_off).astype(np.float32)[None, :]

    # Pre-quality B=4 fault-free calls (low-amp, near-bound, transient, rhythmic) + permutation
    b4_0 = _condition(_pink_noise(rng, N_SAMPLES, 2.2) + 0.5 * np.sin(2.0 * np.pi * 9.0 * t), rng, 1.8)
    b4_1_raw = _pink_noise(rng, N_SAMPLES, 2.1) + 7.5 * np.exp(-0.5 * ((t - 1.5) / 0.045) ** 2) - 4.5 * np.exp(-0.5 * ((t - 2.3) / 0.065) ** 2)
    b4_1 = signal.sosfiltfilt(COND_SOS, b4_1_raw)
    b4_1 = b4_1 * (97.8 / float(np.max(np.abs(b4_1)))) + rng.normal(0.0, 0.035, size=N_SAMPLES)
    c_b4_1 = float(np.max(np.abs(fft.dct(b4_1, type=2, norm="ortho"))))
    if c_b4_1 > 235.0:
        b4_1 = b4_1 * (235.0 / c_b4_1)
    b4_1 = np.clip(b4_1, -99.5, 99.5).astype(np.float64)
    b4_2 = _condition(
        _pink_noise(rng, N_SAMPLES, 2.3) + 2.6 * np.exp(-0.5 * ((t - 1.3) / 0.022) ** 2) - 2.0 * np.exp(-0.5 * ((t - 1.45) / 0.085) ** 2),
        rng,
        12.0,
    )
    b4_3 = _condition(
        _pink_noise(rng, N_SAMPLES, 2.15) + 1.1 * np.sin(2.0 * np.pi * 10.8 * t + 0.7) + 0.1 * _band_noise(rng, N_SAMPLES, 15.0, 32.0),
        rng,
        10.5,
    )
    b4_u = np.stack([b4_0, b4_1, b4_2, b4_3], axis=0)
    for row in b4_u:
        _verify_faults(row, np.zeros(N_SAMPLES, dtype=np.float64))
    b4_x_a = b4_u.astype(np.float32)
    b4_perm = np.array([2, 0, 3, 1], dtype=np.int64)
    b4_x_b = b4_x_a[b4_perm].copy()

    return {
        "probe_x": np.ascontiguousarray(probe_x, dtype=np.float32),
        "probe_cot": np.ascontiguousarray(probe_cot, dtype=np.float32),
        "b1_u": np.ascontiguousarray(b1_u[None, :], dtype=np.float64),
        "b1_x": np.ascontiguousarray(b1_x, dtype=np.float32),
        "b4_u": np.ascontiguousarray(b4_u, dtype=np.float64),
        "b4_x_a": np.ascontiguousarray(b4_x_a, dtype=np.float32),
        "b4_x_b": np.ascontiguousarray(b4_x_b, dtype=np.float32),
        "b4_perm": b4_perm,
        "q1_x": np.ascontiguousarray(x_all[idx_b1], dtype=np.float32),
        "q1_idx": idx_b1,
        "q2_x": np.ascontiguousarray(x_all[idx_b2], dtype=np.float32),
        "q2_idx": idx_b2,
        "u_all": np.ascontiguousarray(u_all, dtype=np.float64),
        "reg_all": reg_all,
    }
