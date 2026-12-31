"""Deterministic synthetic scalp EEG hidden workloads and frozen reference receiver."""
from __future__ import annotations

import types
import numpy as np
import scipy.fft
import scipy.signal
import torch

N_SAMPLES = 464
FS_HZ = 128.0

REGIME_SPECS = [
    ("R1_rhythms", "oscillations"),
    ("R2_sleep", "sleep"),
    ("R3_fast_activity", "fast_activity"),
    ("R4_evoked_and_spikes", "transients"),
    ("R5_switch_and_blink", "shifts"),
    ("R6_muscle_and_contact", "artifacts"),
]


def acquire(clean, groups, rng):
    """Simulated intermittent register offset after conditioning."""
    x = clean.astype(float)
    for row, g in zip(x, groups):
        count = rng.choice([[0,1,2], [1,2,4], [1,3,5], [0,2,4], [2,4,5], [3,5,6]][g])
        for b in rng.choice(6, count, replace=False):
            width = int(rng.choice([[3,7,12], [2,10,24], [1,5,9], [4,6,19],
                                    [1,13,21], [2,3,8,16]][g]))
            start = int(34 + 70*b + rng.integers(0, 35-width))
            offset = rng.choice([-1,1])*rng.choice([16,32,48])
            row[start:start+width] += offset
    return np.ascontiguousarray(x.astype(np.float32))


def _bandpass_sos():
    return scipy.signal.butter(4, [0.5, 50.0], btype="bandpass", fs=FS_HZ, output="sos")


def _condition_eeg(
    x: np.ndarray,
    sos: np.ndarray,
    target_rms: np.ndarray | float | None = None,
    max_abs: float = 95.0,
    max_dct: float = 235.0,
) -> np.ndarray:
    y = scipy.signal.sosfiltfilt(sos, x, axis=-1)
    if target_rms is not None:
        rms = np.sqrt(np.mean(y**2, axis=-1, keepdims=True)) + 1e-8
        y = y * (target_rms / rms)
    peak = np.max(np.abs(y), axis=-1, keepdims=True)
    y = y * np.where(peak > max_abs, max_abs / peak, 1.0)
    coeffs = scipy.fft.dct(y, type=2, norm="ortho", axis=-1)
    cmax = np.max(np.abs(coeffs), axis=-1, keepdims=True)
    y = y * np.where(cmax > max_dct, max_dct / cmax, 1.0)
    out = np.ascontiguousarray(y.astype(np.float32))
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) <= 100.0
    return out


def _colored_noise(rng: np.random.Generator, n: int, beta: float, sos: np.ndarray) -> np.ndarray:
    white = rng.standard_normal((n, N_SAMPLES))
    spec = np.fft.rfft(white, axis=-1)
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS_HZ)
    scale = np.where(freqs > 0.0, np.maximum(freqs, 0.5) ** (-beta / 2.0), 0.0)
    y = np.fft.irfft(spec * scale, n=N_SAMPLES, axis=-1)
    y = scipy.signal.sosfiltfilt(sos, y, axis=-1)
    return y / (np.std(y, axis=-1, keepdims=True) + 1e-8)


def make_probe_7(seed: int = 20260711) -> tuple[np.ndarray, np.ndarray]:
    """Build 7-row hidden differentiable receiver probe and [-1, 1] cotangent."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS_HZ
    sos = _bandpass_sos()
    rows = []

    # Row 0: waxing alpha + 1/f background
    r0 = 10.0 * _colored_noise(rng, 1, 1.4, sos) + 14.0 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.6 * t)) * np.sin(2 * np.pi * 10.2 * t + 0.7)
    rows.append(_condition_eeg(r0, sos, target_rms=16.0))

    # Row 1: sharp epileptiform spike-wave + slow drift
    sp = 32.0 * np.exp(-0.5 * ((t - 1.45) / 0.018) ** 2) - 18.0 * np.exp(-0.5 * ((t - 1.58) / 0.085) ** 2)
    r1 = 10.0 * _colored_noise(rng, 1, 1.5, sos) + sp[None, :]
    rows.append(_condition_eeg(r1, sos, target_rms=20.0))

    # Row 2: high-amplitude trace peaking close to +/- 97 uV
    r2 = 22.0 * _colored_noise(rng, 1, 1.3, sos) + 45.0 * np.exp(-0.5 * ((t - 2.1) / 0.09) ** 2)[None, :]
    r2 = _condition_eeg(r2, sos, target_rms=30.0, max_abs=97.0, max_dct=238.0)
    rows.append(r2)

    # Row 3: low-amplitude EEG (~2 uV RMS)
    r3 = 2.0 * _colored_noise(rng, 1, 1.2, sos) + 1.5 * np.sin(2 * np.pi * 7.5 * t)[None, :]
    rows.append(_condition_eeg(r3, sos, target_rms=2.2))

    # Row 4: broadband beta/gamma awake segment
    r4 = 12.0 * _colored_noise(rng, 1, 1.0, sos) + 6.0 * np.sin(2 * np.pi * 24.0 * t + 1.1)[None, :]
    rows.append(_condition_eeg(r4, sos, target_rms=14.0))

    # Row 5: asymmetric prefix-heavy burst (samples 0..47 active, 416..463 quiet)
    w_pre = np.exp(-0.5 * ((t - 0.18) / 0.10) ** 2)
    r5 = 4.0 * _colored_noise(rng, 1, 1.3, sos) + (35.0 * w_pre * np.sin(2 * np.pi * 11.0 * t))[None, :]
    rows.append(_condition_eeg(r5, sos, target_rms=15.0))

    # Row 6: asymmetric suffix-heavy burst (samples 416..463 active, 0..47 quiet)
    w_suf = np.exp(-0.5 * ((t - 3.45) / 0.10) ** 2)
    r6 = 4.0 * _colored_noise(rng, 1, 1.3, sos) + (35.0 * w_suf * np.sin(2 * np.pi * 9.0 * t + 0.5))[None, :]
    rows.append(_condition_eeg(r6, sos, target_rms=15.0))

    x_probe = np.ascontiguousarray(np.concatenate(rows, axis=0).astype(np.float32))
    cotangent = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(7, 2, 4, 16)).astype(np.float32))
    return x_probe, cotangent


def make_small_and_edge_probes(seed: int = 20260713) -> dict[str, np.ndarray]:
    """Build small-batch, permutation, and boundary/amplitude stress inputs."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS_HZ
    sos = _bandpass_sos()

    small_1 = _condition_eeg(
        10.0 * _colored_noise(rng, 1, 1.4, sos) + 12.0 * np.sin(2 * np.pi * 10.0 * t + 0.3)[None, :],
        sos,
        target_rms=16.0,
    )
    small_3 = _condition_eeg(
        10.0 * _colored_noise(rng, 3, 1.35, sos)
        + 10.0 * np.sin(2 * np.pi * rng.uniform(7.0, 14.0, (3, 1)) * t + rng.uniform(0, 2 * np.pi, (3, 1))),
        sos,
        target_rms=rng.uniform(12.0, 20.0, (3, 1)),
    )
    perm_4 = _condition_eeg(
        11.0 * _colored_noise(rng, 4, 1.4, sos)
        + 11.0 * np.sin(2 * np.pi * rng.uniform(6.0, 18.0, (4, 1)) * t + rng.uniform(0, 2 * np.pi, (4, 1))),
        sos,
        target_rms=rng.uniform(11.0, 22.0, (4, 1)),
    )
    perm_idx = np.array([2, 0, 3, 1], dtype=np.int64)

    # Edge-4 stress traces:
    # 0: peak right at +/- 99.4 uV (stresses |y| <= 100.0 constraint under DCT ringing)
    e0_raw = 18.0 * _colored_noise(rng, 1, 1.4, sos) + 65.0 * np.exp(-0.5 * ((t - 1.8) / 0.045) ** 2)[None, :]
    e0 = scipy.signal.sosfiltfilt(sos, e0_raw, axis=-1)
    e0 = e0 * (99.4 / float(np.max(np.abs(e0))))
    c0 = scipy.fft.dct(e0, type=2, norm="ortho", axis=-1)
    if np.max(np.abs(c0)) > 235.0:
        e0 = e0 * (235.0 / float(np.max(np.abs(c0))))
    e0 = np.ascontiguousarray(e0.astype(np.float32))

    # 1: very low amplitude (~1.2 uV RMS, small positive D)
    e1 = _condition_eeg(1.2 * _colored_noise(rng, 1, 1.5, sos), sos, target_rms=1.2)

    # 2: strong endpoint activity at n=0..15 and n=448..463 (real endpoints, no wrap)
    end_env = np.exp(-t / 0.12) + np.exp(-(t[-1] - t) / 0.12)
    e2 = _condition_eeg(
        8.0 * _colored_noise(rng, 1, 1.4, sos) + (32.0 * end_env * np.cos(2 * np.pi * 8.5 * t))[None, :],
        sos,
        target_rms=17.0,
    )

    # 3: sharp localized bursts right at client boundaries n=48 and n=415
    b_env = np.exp(-0.5 * ((t - 48.0 / FS_HZ) / 0.03) ** 2) - np.exp(-0.5 * ((t - 415.0 / FS_HZ) / 0.03) ** 2)
    e3 = _condition_eeg(
        9.0 * _colored_noise(rng, 1, 1.35, sos) + (35.0 * b_env)[None, :],
        sos,
        target_rms=16.0,
    )

    edge_4 = np.ascontiguousarray(np.concatenate([e0, e1, e2, e3], axis=0).astype(np.float32))
    return {
        "small_1": small_1,
        "small_3": small_3,
        "perm_4": perm_4,
        "perm_idx": perm_idx,
        "edge_4": edge_4,
    }


def make_quality_suite_192(seed: int = 11357611) -> dict[str, np.ndarray | list[str]]:
    """Build 12 EEG sources paired into 6 acquisition regimes."""
    rng = np.random.default_rng(seed)
    n = 16
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS_HZ
    sos = _bandpass_sos()
    sos_emg = scipy.signal.butter(4, [22.0, 48.0], btype="bandpass", fs=FS_HZ, output="sos")

    blocks = []

    # R01: Posterior alpha waxing/waning (8.5-11.5 Hz + 1/f^1.45)
    f_a = rng.uniform(8.6, 11.4, (n, 1))
    mod = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(0.3, 0.85, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    r01 = _condition_eeg(
        10.0 * _colored_noise(rng, n, 1.45, sos)
        + 15.0 * mod * np.sin(2 * np.pi * f_a * t + rng.uniform(0, 2 * np.pi, (n, 1))),
        sos,
        target_rms=rng.uniform(13.0, 22.0, (n, 1)),
    )
    blocks.append(r01)

    # R02: Sensorimotor arcuate mu (10 Hz + 20 Hz harmonic) + beta (17-26 Hz)
    f_mu = rng.uniform(9.4, 11.4, (n, 1))
    ph_mu = rng.uniform(0, 2 * np.pi, (n, 1))
    mu = np.sin(2 * np.pi * f_mu * t + ph_mu) + 0.42 * np.cos(4 * np.pi * f_mu * t + 2 * ph_mu)
    beta = 0.65 * np.sin(2 * np.pi * rng.uniform(17.0, 26.0, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    r02 = _condition_eeg(
        10.0 * _colored_noise(rng, n, 1.35, sos) + 9.5 * mu + 6.0 * beta,
        sos,
        target_rms=rng.uniform(12.0, 19.0, (n, 1)),
    )
    blocks.append(r02)

    # R03: NREM N2 sleep spindles (12-14.8 Hz) + biphasic K-complex
    t_kc = rng.uniform(0.7, 2.7, (n, 1))
    kc = -26.0 * np.exp(-0.5 * ((t - t_kc) / 0.09) ** 2) + 16.0 * np.exp(-0.5 * ((t - (t_kc + 0.24)) / 0.15) ** 2)
    t_sp = rng.uniform(0.6, 3.0, (n, 1))
    sp = (
        14.0
        * np.exp(-0.5 * ((t - t_sp) / 0.22) ** 2)
        * np.sin(2 * np.pi * rng.uniform(12.0, 14.8, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    )
    r03 = _condition_eeg(
        13.0 * _colored_noise(rng, n, 1.75, sos) + kc + sp,
        sos,
        target_rms=rng.uniform(16.0, 25.0, (n, 1)),
    )
    blocks.append(r03)

    # R04: Deep slow-wave delta (1-3.2 Hz) + riding fast beta activity
    f_d = rng.uniform(1.0, 3.2, (n, 1))
    sw = 18.0 * np.sin(2 * np.pi * f_d * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    r04 = _condition_eeg(
        15.0 * _colored_noise(rng, n, 1.95, sos) + sw + 3.2 * _colored_noise(rng, n, 0.9, sos),
        sos,
        target_rms=rng.uniform(18.0, 27.0, (n, 1)),
    )
    blocks.append(r04)

    # R05: Theta-gamma phase-amplitude coupling (4.5-7.2 Hz + nested 30-45 Hz bursts)
    f_th = rng.uniform(4.5, 7.2, (n, 1))
    th = np.sin(2 * np.pi * f_th * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    gm = (np.clip(th, 0.0, None) ** 1.6) * np.sin(
        2 * np.pi * rng.uniform(30.0, 45.0, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1))
    )
    r05 = _condition_eeg(
        10.0 * _colored_noise(rng, n, 1.45, sos) + 12.0 * th + 6.5 * gm,
        sos,
        target_rms=rng.uniform(12.0, 20.0, (n, 1)),
    )
    blocks.append(r05)

    # R06: Broadband desynchronized awake EEG (1/f^1.15 + localized beta/gamma bursts)
    b_burst = (
        6.5
        * np.exp(-0.5 * ((t - rng.uniform(0.7, 2.9, (n, 1))) / 0.35) ** 2)
        * np.sin(2 * np.pi * rng.uniform(18.0, 34.0, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    )
    r06 = _condition_eeg(
        10.5 * _colored_noise(rng, n, 1.15, sos) + b_burst,
        sos,
        target_rms=rng.uniform(11.0, 17.0, (n, 1)),
    )
    blocks.append(r06)

    # R07: Event-related N200/P300 complex + asymmetric alpha ERD/ERS modulation
    t_ev = rng.uniform(0.8, 2.2, (n, 1))
    erp = (
        -10.5 * np.exp(-0.5 * ((t - (t_ev + 0.18)) / 0.04) ** 2)
        + 16.5 * np.exp(-0.5 * ((t - (t_ev + 0.34)) / 0.075) ** 2)
    )
    erd = (
        1.0
        - 0.65 * np.exp(-0.5 * ((t - (t_ev + 0.50)) / 0.35) ** 2)
        + 0.40 * np.exp(-0.5 * ((t - (t_ev + 1.20)) / 0.35) ** 2)
    )
    r07 = _condition_eeg(
        11.0 * _colored_noise(rng, n, 1.45, sos)
        + erp
        + 10.5 * erd * np.sin(2 * np.pi * rng.uniform(9.4, 11.4, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1))),
        sos,
        target_rms=rng.uniform(12.0, 19.0, (n, 1)),
    )
    blocks.append(r07)

    # R08: Interictal epileptiform spike-and-slow-wave discharges
    sp_tot = np.zeros((n, N_SAMPLES), dtype=np.float64)
    for i in range(n):
        for _ in range(int(rng.integers(2, 5))):
            ts = float(rng.uniform(0.35, 3.15))
            pol = float(rng.choice([-1.0, 1.0]))
            sp_tot[i] += pol * (
                28.0 * np.exp(-0.5 * ((t - ts) / 0.020) ** 2)
                - 16.0 * np.exp(-0.5 * ((t - (ts + 0.12)) / 0.08) ** 2)
            )
    r08 = _condition_eeg(
        11.0 * _colored_noise(rng, n, 1.55, sos) + sp_tot,
        sos,
        target_rms=rng.uniform(15.0, 24.0, (n, 1)),
    )
    blocks.append(r08)

    # R09: Non-stationary SSVEP frequency switch (10-14.5 Hz -> 18-29 Hz)
    f1 = rng.uniform(10.0, 14.5, (n, 1))
    f2 = rng.uniform(18.0, 29.0, (n, 1))
    gate = 1.0 / (1.0 + np.exp(-8.0 * (t - rng.uniform(1.1, 2.4, (n, 1)))))
    ssvep = (1.0 - gate) * np.sin(2 * np.pi * f1 * t) + gate * np.sin(2 * np.pi * f2 * t) + 0.35 * np.sin(4 * np.pi * f1 * t)
    r09 = _condition_eeg(
        10.0 * _colored_noise(rng, n, 1.40, sos) + 11.5 * ssvep,
        sos,
        target_rms=rng.uniform(12.0, 20.0, (n, 1)),
    )
    blocks.append(r09)

    # R10: Residual ocular blink slow-wave transient + EEG
    t_bl = rng.uniform(0.5, 3.0, (n, 1))
    bl = 46.0 * np.exp(-0.5 * ((t - t_bl) / 0.14) ** 2) - 12.0 * np.exp(-0.5 * ((t - (t_bl + 0.35)) / 0.22) ** 2)
    r10 = _condition_eeg(
        12.0 * _colored_noise(rng, n, 1.45, sos) + bl,
        sos,
        target_rms=rng.uniform(16.0, 25.0, (n, 1)),
    )
    blocks.append(r10)

    # R11: Localized residual myogenic EMG burst (22-48 Hz) + resting EEG
    emg_raw = scipy.signal.sosfiltfilt(sos_emg, rng.standard_normal((n, N_SAMPLES)), axis=-1)
    emg_raw /= np.std(emg_raw, axis=-1, keepdims=True) + 1e-8
    emg_env = 0.12 + 0.88 * np.exp(-0.5 * ((t - rng.uniform(0.6, 2.9, (n, 1))) / 0.34) ** 2)
    r11 = _condition_eeg(
        12.5 * _colored_noise(rng, n, 1.50, sos) + 6.5 * emg_env * emg_raw,
        sos,
        target_rms=rng.uniform(13.0, 20.0, (n, 1)),
    )
    blocks.append(r11)

    # R12: Residual electrode pop step-decay transient + near-50 Hz mains-edge tone
    t_pop = rng.uniform(0.6, 3.0, (n, 1))
    pop = np.where(t >= t_pop, 28.0 * np.exp(-(t - t_pop) / 0.25), 0.0)
    mains = 4.5 * np.sin(2 * np.pi * rng.uniform(46.5, 49.5, (n, 1)) * t + rng.uniform(0, 2 * np.pi, (n, 1)))
    r12 = _condition_eeg(
        11.0 * _colored_noise(rng, n, 1.45, sos) + pop + mains,
        sos,
        target_rms=rng.uniform(13.0, 20.0, (n, 1)),
    )
    blocks.append(r12)

    x_ordered = np.ascontiguousarray(np.concatenate(blocks, axis=0).astype(np.float32))
    regime_ids_ordered = np.repeat(np.arange(len(REGIME_SPECS), dtype=np.int64), 2*n)
    x_ordered += rng.normal(0, 0.035, x_ordered.shape).astype(np.float32)
    observed = acquire(x_ordered, regime_ids_ordered, rng)

    # Verify positive D denominator on every trace
    c64 = scipy.fft.dct(x_ordered.astype(np.float64), type=2, norm="ortho", axis=-1)
    d_vals = np.sum(np.sort(c64**2, axis=-1)[:, :300], axis=-1)
    assert np.all(d_vals > 0.0), "All traces must have strictly positive distortion denominator D"

    perm = rng.permutation(x_ordered.shape[0]).astype(np.int64)
    x_shuffled = np.ascontiguousarray(x_ordered[perm])
    regime_ids_shuffled = regime_ids_ordered[perm]

    return {
        "x_shuffled": x_shuffled,
        "observed": np.ascontiguousarray(observed[perm]),
        "regime_ids_shuffled": regime_ids_shuffled,
        "perm": perm,
    }


def load_frozen_reference_encoder(
    model_prefix_bytes: bytes,
    weights_path: str,
    device: torch.device,
) -> torch.nn.Module:
    """Instantiate the frozen upstream EEGEncoder in an isolated namespace."""
    src = model_prefix_bytes.decode("utf-8") + "        raise NotImplementedError\n"
    mod = types.ModuleType("_isolated_ref_model")
    exec(compile(src, "<isolated_ref_model>", "exec"), mod.__dict__)
    cfg = mod.Config()
    cfg.mask_prob = 0.0
    model = mod.EEGEncoder(cfg)
    raw = torch.from_numpy(np.fromfile(weights_path, dtype="<f4"))
    with torch.no_grad():
        offset = 0
        for p in model.state_dict().values():
            num = p.numel()
            p.copy_(raw[offset : offset + num].view_as(p))
            offset += num
        assert offset == raw.numel()
    return model.to(device).eval().requires_grad_(False)


def reference_receive(ref_model: torch.nn.Module, x_cuda: torch.Tensor) -> torch.Tensor:
    """Exact two-grid frozen receiver evaluation matching CONTRACT.md."""
    scale = torch.tensor(0.01, dtype=torch.float32, device=x_cuda.device)
    xs = x_cuda * scale
    t0 = torch.stack([xs[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1)
    t48 = torch.stack([xs[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1)
    bsz = x_cuda.shape[0]
    inp = torch.cat([t0, t48], dim=0)
    reps, _, _ = ref_model(inp)
    return torch.stack([reps[:bsz], reps[bsz:]], dim=1)
