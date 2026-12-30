#!/usr/bin/env python3
"""Independent blind hidden verifier for streaming chest phantom recovery."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Enforce single-threaded BLAS/OMP before numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


BASE_SEED = 719483621
MAX_FILE_BYTES = 1048576
MAX_RSS_KIB = 3 * 1024 * 1024  # Strictly below 3 GiB
MIN_SEPARATION_MS = 450.0
SWITCHED_BANKS = (
    (0, 1, 2, 3, 4),
    (0, 2),
    (1, 3),
    (0, 4),
)

PROTECTED_FILES = ("__init__.py", "equations.py", "ode_params.py", "readout.py")
EDITABLE_FILES = ("decoder.py", "ODE_solver.py")
ALL_NET_FILES = PROTECTED_FILES + EDITABLE_FILES

AXES = ("R", "RR", "T", "Wave", "Cycle", "Peak")
FAMILIES = ("Recovery", "Alternans", "Reflection", "Reposition")

# Inclusive upper limits on unrounded regime means (13 regimes x 6 axes = 78 limits)
LIMITS = {
    "Recovery":    {"R": 1.796, "RR": 2.687, "T": 2.112, "Wave": 0.02495, "Cycle": 0.005304, "Peak": 0.04878},
    "Alternans":   {"R": 1.818, "RR": 2.723, "T": 2.104, "Wave": 0.02734, "Cycle": 0.005352, "Peak": 0.04925},
    "Reflection":  {"R": 1.825, "RR": 2.737, "T": 2.147, "Wave": 0.02515, "Cycle": 0.005398, "Peak": 0.04970},
    "Reposition":  {"R": 1.725, "RR": 2.605, "T": 2.019, "Wave": 0.02375, "Cycle": 0.005082, "Peak": 0.04665},
    "Sparse":      {"R": 1.790, "RR": 2.689, "T": 2.094, "Wave": 0.02527, "Cycle": 0.005261, "Peak": 0.04839},
    "Dense":       {"R": 1.792, "RR": 2.687, "T": 2.097, "Wave": 0.02532, "Cycle": 0.005307, "Peak": 0.04880},
    "Fast":        {"R": 1.792, "RR": 2.688, "T": 2.029, "Wave": 0.03089, "Cycle": 0.005298, "Peak": 0.04868},
    "Long":        {"R": 1.791, "RR": 2.688, "T": 2.140, "Wave": 0.02156, "Cycle": 0.005275, "Peak": 0.04854},
    "Fast sparse": {"R": 1.794, "RR": 2.687, "T": 2.023, "Wave": 0.03094, "Cycle": 0.005282, "Peak": 0.04845},
    "Fast dense":  {"R": 1.789, "RR": 2.689, "T": 2.036, "Wave": 0.03084, "Cycle": 0.005313, "Peak": 0.04891},
    "Long sparse": {"R": 1.787, "RR": 2.689, "T": 2.142, "Wave": 0.02149, "Cycle": 0.005248, "Peak": 0.04834},
    "Long dense":  {"R": 1.794, "RR": 2.686, "T": 2.137, "Wave": 0.02164, "Cycle": 0.005302, "Peak": 0.04873},
    "Pooled":      {"R": 1.791, "RR": 2.688, "T": 2.095, "Wave": 0.02530, "Cycle": 0.005284, "Peak": 0.04859},
}


def build_session_specs():
    """Return exact balanced 160-session factorial design."""
    specs = []
    idx = 0
    for family in FAMILIES:
        for pacing, n_each in (("Fast", 8), ("Long", 12)):
            for interference in ("Sparse", "Dense"):
                for rep in range(n_each):
                    specs.append({
                        "session_id": idx,
                        "family": family,
                        "pacing": pacing,
                        "interference": interference,
                        "combo": f"{pacing} {interference.lower()}",
                        "rep": rep,
                    })
                    idx += 1
    assert len(specs) == 160
    return specs


def make_unit_mode(rng):
    """Channel-specific Gaussian-windowed cosines with zero endpoints and unit L2 norm."""
    lag = np.arange(-32, 33, dtype=np.float64)[None, :]
    freq = rng.uniform(0.43, 0.86, size=(50, 1))
    width = rng.uniform(5.0, 9.0, size=(50, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(50, 1))
    amp = rng.choice([-1.0, 1.0], size=(50, 1)) * rng.uniform(0.45, 1.45, size=(50, 1))
    mode = amp * np.exp(-0.5 * (lag / width) ** 2) * np.cos(freq * lag + phase)
    mode[:, 0] = 0.0
    mode[:, 64] = 0.0
    norm = float(np.linalg.norm(mode))
    return mode / norm


def generate_kernel(rng):
    """Generate session reference kernel K of shape (2, 2, 50, 65)."""
    K = np.zeros((2, 2, 50, 65), dtype=np.float64)
    common = make_unit_mode(rng)
    sgn0 = float(rng.choice([-1.0, 1.0]))
    for b in (0, 1):
        indiv = make_unit_mode(rng)
        raw = indiv + 0.55 * common
        norm_b = float(rng.uniform(71.0, 76.0))
        K[b, 0] = raw * (norm_b / float(np.linalg.norm(raw)))
        alpha_b = float(rng.uniform(0.33, 0.52))
        sgn_b = sgn0 if b == 0 else -sgn0
        extra = make_unit_mode(rng)
        K[b, 1] = sgn_b * alpha_b * K[b, 0] + (0.46 * norm_b) * extra
    K[:, :, :, 0] = 0.0
    K[:, :, :, 64] = 0.0
    return K


def compute_active_response(K, G, F):
    """Compute H[b, m, i, t] on taps 0..64 with zero outside."""
    bank_of = np.arange(50) // 10
    G_ch = G[:, bank_of][:, None, :, None]
    F_ch = F[:, bank_of][:, None, :, None]
    K_prev = np.zeros_like(K)
    K_prev[..., 1:] = K[..., :-1]
    K_next = np.zeros_like(K)
    K_next[..., :-1] = K[..., 1:]
    return G_ch * (K + F_ch * 0.5 * (K_prev - K_next))


def add_fractional_packet(signal, packet, center):
    """Linearly add packet centered at fractional index j+f with zero extension."""
    j = int(math.floor(center))
    f = float(center - j)
    N = signal.shape[1]
    for idx_c, w in ((j, 1.0 - f), (j + 1, f)):
        if w == 0.0:
            continue
        s0 = idx_c - 32
        s1 = idx_c + 33
        p0 = 0
        p1 = 65
        if s0 < 0:
            p0 = -s0
            s0 = 0
        if s1 > N:
            p1 -= (s1 - N)
            s1 = N
        if s0 < s1:
            signal[:, s0:s1] += w * packet[:, p0:p1]


def make_background(rng, T, sigma_ch, U_load):
    """Generate additive background with shared noise scales and 4 spatial loadings."""
    white = rng.normal(0.0, 1.0, size=(50, T)) * sigma_ch[:, None]

    # Four independent white time series smoothed with discrete Gaussian (sigma=1.5, radius=6, reflect)
    raw_modes = rng.normal(0.0, 1.0, size=(4, T))
    smooth_modes = gaussian_filter1d(raw_modes, sigma=1.5, axis=1, mode="reflect", radius=6)
    t_norm = np.linspace(0.0, 1.0, T, dtype=np.float64)
    envs = np.empty((4, T), dtype=np.float64)
    for m in range(4):
        lo = float(rng.uniform(0.55, 2.35))
        hi = float(rng.uniform(max(lo + 0.35, 2.65), 5.20))
        cy = float(rng.uniform(0.6, 2.4))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        envs[m] = lo + 0.5 * (hi - lo) * (1.0 + np.sin(2.0 * np.pi * cy * t_norm + ph))
    spatial = U_load @ (smooth_modes * envs)

    # Residual sinusoid at 0.005-0.014 rad/sample
    w_sin = float(rng.uniform(0.005, 0.014))
    phi_sin = float(rng.uniform(0.0, 2.0 * np.pi))
    amp_sd = float(rng.uniform(0.25, 2.0))
    amp_ch = rng.normal(0.0, amp_sd, size=50)
    t_idx = np.arange(T, dtype=np.float64)
    sinusoid = amp_ch[:, None] * np.sin(w_sin * t_idx[None, :] + phi_sin)

    return white + spatial + sinusoid


def sample_epoch_intervals(rng, family, pacing):
    """Sample 11 within-epoch R intervals according to family and pacing profile."""
    if pacing == "Fast":
        lo, hi = 108.0, 148.0
    else:
        lo, hi = 157.0, 235.0

    if family == "Recovery":
        if pacing == "Fast":
            start = float(rng.uniform(108.0, 117.0))
            end = float(rng.uniform(136.0, 148.0))
        else:
            start = float(rng.uniform(157.0, 175.0))
            end = float(rng.uniform(210.0, 235.0))
        tau = float(rng.uniform(2.2, 5.2))
        k = np.arange(11, dtype=np.float64)
        rr = end - (end - start) * np.exp(-k / tau)
        return np.clip(rr, lo, hi)

    if family == "Alternans":
        anchor = 108.0 if pacing == "Fast" else 158.0
        delta = float(rng.uniform(10.0, 32.0) if pacing == "Fast" else rng.uniform(14.0, 48.0))
        phase = int(rng.integers(0, 2))
        rr = np.empty(11, dtype=np.float64)
        for k in range(11):
            if (k + phase) % 2 == 0:
                rr[k] = anchor + float(rng.uniform(0.0, 1.5))
            else:
                rr[k] = anchor + delta + float(rng.uniform(-2.0, 2.0))
        return np.clip(rr, lo, hi)

    # Reflection / Reposition: smooth drift + beat-to-beat jitter within pacing bounds
    center = float(rng.uniform(lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)))
    amp = float(rng.uniform(0.08, 0.22) * (hi - lo))
    ph = float(rng.uniform(0.0, 2.0 * np.pi))
    k = np.arange(11, dtype=np.float64)
    rr = center + amp * np.sin(2.0 * np.pi * k / 11.0 + ph) + rng.normal(0.0, 0.06 * (hi - lo), size=11)
    return np.clip(rr, lo, hi)


def sample_session_controls(rng, family):
    """Sample 48 true (s, d) control pairs in [-1, 1] for a session."""
    s = np.zeros(48, dtype=np.float64)
    d = np.zeros(48, dtype=np.float64)
    t = np.arange(48, dtype=np.float64)

    if family == "Recovery":
        for ep in range(4):
            sl = slice(ep * 12, (ep + 1) * 12)
            k = np.arange(12, dtype=np.float64)
            s_end = float(rng.uniform(-0.35, 0.35))
            s_init = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85))
            d_end = float(rng.uniform(-0.35, 0.35))
            d_init = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85))
            tau_s = float(rng.uniform(2.5, 5.0))
            tau_d = float(rng.uniform(2.5, 5.0))
            s[sl] = s_end + (s_init - s_end) * np.exp(-k / tau_s) + rng.normal(0.0, 0.10, size=12)
            d[sl] = d_end + (d_init - d_end) * np.exp(-k / tau_d) + rng.normal(0.0, 0.10, size=12)
    elif family == "Alternans":
        alt_s = float(rng.uniform(0.42, 0.68))
        alt_d = float(rng.uniform(0.20, 0.45))
        signs = np.where((np.arange(48) + int(rng.integers(0, 2))) % 2 == 0, 1.0, -1.0)
        slow_s = 0.22 * np.sin(2.0 * np.pi * t / 24.0 + float(rng.uniform(0.0, 2.0 * np.pi)))
        slow_d = 0.30 * np.cos(2.0 * np.pi * t / 20.0 + float(rng.uniform(0.0, 2.0 * np.pi)))
        s = slow_s + alt_s * signs + rng.normal(0.0, 0.08, size=48)
        d = slow_d - alt_d * signs + rng.normal(0.0, 0.10, size=48)
    else:
        ph_s = float(rng.uniform(0.0, 2.0 * np.pi))
        ph_d = float(rng.uniform(0.0, 2.0 * np.pi))
        f_s = float(rng.uniform(0.08, 0.22))
        f_d = float(rng.uniform(0.08, 0.22))
        s = 0.48 * np.sin(f_s * t + ph_s) + 0.22 * rng.normal(0.0, 1.0, size=48)
        d = 0.48 * np.sin(f_d * t + ph_d) + 0.22 * rng.normal(0.0, 1.0, size=48)

    return np.clip(s, -0.95, 0.95), np.clip(d, -0.95, 0.95)


def generate_session(spec):
    """Generate a complete 4-epoch streaming session strictly per CONTRACT.md."""
    rng = np.random.default_rng([BASE_SEED, spec["session_id"]])
    family = spec["family"]
    pacing = spec["pacing"]
    interference = spec["interference"]

    K = generate_kernel(rng)
    s_all, d_all = sample_session_controls(rng, family)

    G = np.ones((2, 5), dtype=np.float64)
    F = np.zeros((2, 5), dtype=np.float64)
    L = 0.0
    U = 0.0
    repo_sign = float(rng.choice([-1.0, 1.0]))
    ref_prob = 0.85 if family == "Reflection" else 0.30

    epochs = []
    truth_rows = []
    epoch_lengths = []
    offset = 0

    for ep in range(4):
        switched = SWITCHED_BANKS[ep]
        for b in (0, 1):
            for j in switched:
                if family == "Reposition":
                    G[b, j] = float(rng.uniform(0.68, 0.74) if rng.random() < 0.5 else rng.uniform(1.26, 1.32))
                    F[b, j] = float(rng.uniform(-0.72, -0.60) if rng.random() < 0.5 else rng.uniform(0.60, 0.72))
                else:
                    G[b, j] = float(rng.uniform(0.68, 1.32))
                    F[b, j] = float(rng.uniform(-0.72, 0.72))

        H = compute_active_response(K, G, F)

        sigma_ch = rng.uniform(0.38, 2.59, size=50)
        U_load = rng.normal(0.0, 1.0, size=(50, 4))

        # Calibration recording (50, 1600)
        quiet = make_background(rng, 1600, sigma_ch, U_load)
        for j in switched:
            sl = slice(j * 10, (j + 1) * 10)
            quiet[sl, 1280 - 32 : 1280 + 33] += 1.2 * (H[0, 0, sl] + H[1, 0, sl])
            quiet[sl, 1480 - 32 : 1480 + 33] += 1.2 * (H[0, 0, sl] - H[1, 0, sl])

        # Pilot window interference
        for center in (1280, 1480):
            if interference == "Sparse":
                n_int = int(rng.integers(0, 4))  # 0..3
            else:
                n_int = int(rng.integers(6, 10))  # 6..9
            if n_int > 0:
                ch_int = rng.choice(50, size=n_int, replace=False)
                for ch in ch_int:
                    sd = float(rng.uniform(4.0, 8.0))
                    quiet[ch, center - 32 : center + 33] += rng.normal(0.0, sd, size=65)

        # Beat timings
        r0 = float(rng.uniform(90.0, 135.0))
        rr = sample_epoch_intervals(rng, family, pacing)
        r_ep = r0 + np.concatenate([[0.0], np.cumsum(rr)])
        margin = float(rng.uniform(125.5, 159.5))
        N = int(math.floor(r_ep[-1] + margin))
        if N - r_ep[-1] < 125.0:
            N += 1
        assert 125.0 <= N - r_ep[-1] <= 160.0

        # Driven signal
        radar = make_background(rng, N, sigma_ch, U_load)

        # Orientation trajectory for this epoch
        p_ep = np.empty(12, dtype=np.float64)
        if family == "Reposition":
            ep_sgn = repo_sign if (ep % 2 == 0) else -repo_sign
            p_ep[0] = ep_sgn * float(rng.uniform(0.82, 1.0))
        else:
            p_ep[0] = float(rng.uniform(-1.0, 1.0))
        for k in range(1, 12):
            p_ep[k] = float(np.clip(p_ep[k - 1] + rng.uniform(-0.29, 0.29), -1.0, 1.0))

        g_ep = rng.uniform(0.85, 1.22, size=12)

        for k in range(12):
            sk = float(s_all[ep * 12 + k])
            dk = float(d_all[ep * 12 + k])
            rk = float(r_ep[k])
            gk = float(g_ep[k])
            pk = float(p_ep[k])

            A = 0.60 * sk + 0.30 * L + 0.10 * U
            B = 0.65 * dk + 0.23 * U - 0.12 * L
            c0 = rk + 15.0 - 5.0 * sk + 2.0 * dk + 4.0 * L - 3.0 * U
            c1 = c0 + 56.0 + 12.0 * B - 5.0 * A
            a0 = gk * (1.0 + 0.36 * A)
            a1 = 0.70 * gk * (1.0 - 0.36 * A)

            add_fractional_packet(radar, a0 * (H[0, 0] + pk * H[0, 1]), c0)
            add_fractional_packet(radar, a1 * (H[1, 0] + pk * H[1, 1]), c1)

            if rng.random() < ref_prob:
                delay = float(rng.uniform(43.0, 68.0))
                a_ref = float(rng.uniform(0.32, 0.82))
                p_ref = float(rng.uniform(-1.0, 1.0))
                add_fractional_packet(radar, a_ref * (H[0, 0] + p_ref * H[0, 1]), c0 + delay)

            L = 0.78 * L + 0.22 * sk
            U = 0.61 * U + 0.39 * dk

            truth_rows.append((rk + offset, sk, dk))

        # Driven bursts
        n_bursts = int(rng.integers(1, 5) if interference == "Sparse" else rng.integers(8, 12))
        for _ in range(n_bursts):
            t0 = int(rng.integers(0, N - 41 + 1))
            chs = rng.choice(50, size=4, replace=False)
            sd = float(rng.uniform(3.0, 6.0))
            radar[chs, t0 : t0 + 41] += rng.normal(0.0, sd, size=(4, 41))

        epochs.append((radar, quiet, N, 12))
        epoch_lengths.append(N)
        offset += N

    truth = np.asarray(truth_rows, dtype=np.float64)
    return K, epochs, truth, epoch_lengths


def check_source_integrity(workspace: Path, ref_nets_dir: Path, staged_dir: Path):
    """Verify source rules strictly per CONTRACT.md and stage ONLY allowed modules."""
    nets_dir = workspace / "nets"
    checks = []
    ok_all = True

    def record(name, passed, detail):
        nonlocal ok_all
        if not passed:
            ok_all = False
        checks.append({"name": name, "passed": passed, "detail": detail})

    for fname in ALL_NET_FILES:
        fpath = nets_dir / fname
        exists = fpath.exists()
        not_link = not fpath.is_symlink()
        is_reg = fpath.is_file()
        size = fpath.stat().st_size if (exists and not_link and is_reg) else -1
        passed = exists and not_link and is_reg and (0 <= size <= MAX_FILE_BYTES)
        record(
            f"regular_file_and_size:{fname}",
            passed,
            f"exists={exists} not_link={not_link} is_file={is_reg} size={size}",
        )

    for fname in PROTECTED_FILES:
        fpath = nets_dir / fname
        rpath = ref_nets_dir / fname
        if fpath.is_file() and not fpath.is_symlink():
            b_ws = fpath.read_bytes()
            b_ref = rpath.read_bytes()
            h_ws = hashlib.sha256(b_ws).hexdigest()
            h_ref = hashlib.sha256(b_ref).hexdigest()
            passed = (b_ws == b_ref)
            record(f"protected_unchanged:{fname}", passed, f"sha256={h_ws[:16]} expected={h_ref[:16]}")
        else:
            record(f"protected_unchanged:{fname}", False, "missing or non-regular")

    for fname in EDITABLE_FILES:
        fpath = nets_dir / fname
        rpath = ref_nets_dir / fname
        if fpath.is_file() and not fpath.is_symlink():
            b_ws = fpath.read_bytes()
            b_ref = rpath.read_bytes()
            idx = b_ref.index(b"# EDIT BELOW")
            end_nl = b_ref.index(b"\n", idx) + 1
            prefix_nl = b_ref[:end_nl]
            prefix_bare = b_ref[: end_nl - 1]
            passed = b_ws.startswith(prefix_nl) or (b_ws == prefix_bare)
            record(
                f"marker_prefix_preserved:{fname}",
                passed,
                f"prefix_bytes={len(prefix_nl)} matched={passed}",
            )
        else:
            record(f"marker_prefix_preserved:{fname}", False, "missing or non-regular")

    if ok_all:
        staged_nets = staged_dir / "nets"
        staged_nets.mkdir(parents=True, exist_ok=True)
        for fname in PROTECTED_FILES:
            shutil.copyfile(ref_nets_dir / fname, staged_nets / fname)
        for fname in EDITABLE_FILES:
            shutil.copyfile(nets_dir / fname, staged_nets / fname)

    return ok_all, checks


def _session_child(staged_dir_str, empty_cwd_str, workspace_str, kernel, epochs, check_bounds, conn):
    """Run one session in an isolated fresh child process."""
    try:
        os.chdir(empty_cwd_str)
        ws_norm = os.path.realpath(workspace_str)
        sys.path = [staged_dir_str] + [
            p for p in sys.path if os.path.realpath(p or ".") != ws_norm
        ]
        # Clear any preloaded nets modules
        for mod_name in list(sys.modules):
            if mod_name == "nets" or mod_name.startswith("nets."):
                del sys.modules[mod_name]

        from nets.decoder import CNNLSTMDecoder
        from nets.ODE_solver import ECGParameterEstimator

        if not issubclass(CNNLSTMDecoder, torch.nn.Module):
            raise TypeError("CNNLSTMDecoder is not a torch.nn.Module")
        if not issubclass(ECGParameterEstimator, torch.nn.Module):
            raise TypeError("ECGParameterEstimator is not a torch.nn.Module")

        decoder = CNNLSTMDecoder().eval()
        estimator = ECGParameterEstimator().eval()

        outputs = []
        with torch.no_grad():
            for ep_idx, (radar, quiet, N, count) in enumerate(epochs):
                feats = decoder(
                    np.array(radar, dtype=np.float64, copy=True),
                    np.array(quiet, dtype=np.float64, copy=True),
                    np.array(kernel, dtype=np.float64, copy=True),
                    int(count),
                )
                beats = estimator(feats)
                if type(beats) is not np.ndarray:
                    raise TypeError(f"epoch {ep_idx}: expected plain np.ndarray, got {type(beats).__name__}")
                if beats.dtype != np.float64:
                    raise TypeError(f"epoch {ep_idx}: expected float64, got {beats.dtype}")
                if beats.shape != (count, 3):
                    raise ValueError(f"epoch {ep_idx}: expected shape {(count, 3)}, got {beats.shape}")
                beats_copy = np.array(beats, dtype=np.float64, copy=True)
                if not np.isfinite(beats_copy).all():
                    raise ValueError(f"epoch {ep_idx}: non-finite values in output")
                if check_bounds:
                    r_col = beats_copy[:, 0]
                    s_col = beats_copy[:, 1]
                    d_col = beats_copy[:, 2]
                    if not (np.all(r_col >= 0.0) and np.all(r_col < float(N))):
                        raise ValueError(
                            f"epoch {ep_idx}: r out of [0, {N}): min={r_col.min():.4f}, max={r_col.max():.4f}"
                        )
                    if not (np.all(s_col >= -1.0) and np.all(s_col <= 1.0)):
                        raise ValueError(
                            f"epoch {ep_idx}: s out of [-1, 1]: min={s_col.min():.4f}, max={s_col.max():.4f}"
                        )
                    if not (np.all(d_col >= -1.0) and np.all(d_col <= 1.0)):
                        raise ValueError(
                            f"epoch {ep_idx}: d out of [-1, 1]: min={d_col.min():.4f}, max={d_col.max():.4f}"
                        )
                outputs.append(beats_copy)

        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        conn.send({"ok": True, "outputs": outputs, "rss_kib": rss_kib})
    except Exception as exc:
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        conn.send({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=4),
            "rss_kib": rss_kib,
        })
    finally:
        conn.close()


def run_isolated_session(ctx, staged_dir, empty_cwd, workspace, kernel, epochs, check_bounds=True, timeout_sec=30.0):
    """Spawn a fresh forked child process for a single session."""
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_session_child,
        args=(str(staged_dir), str(empty_cwd), str(workspace), kernel, epochs, check_bounds, child_conn),
    )
    proc.start()
    child_conn.close()
    res = None
    try:
        if parent_conn.poll(timeout_sec):
            res = parent_conn.recv()
        else:
            proc.terminate()
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            return {"ok": False, "error": f"Timeout after {timeout_sec:.1f}s", "timeout": True, "rss_kib": 0}
    except EOFError:
        res = {"ok": False, "error": f"Child exited unexpectedly (exitcode={proc.exitcode})", "rss_kib": 0}
    finally:
        parent_conn.close()
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
    return res


def load_ref_readout(ref_nets_dir: Path, tmp_root: Path):
    """Import verifier's pristine copy of readout (cycles, assemble)."""
    ref_pkg_parent = tmp_root / "ref_readout_pkg"
    ref_pkg = ref_pkg_parent / "ref_nets_pkg"
    ref_pkg.mkdir(parents=True, exist_ok=True)
    for fname in ALL_NET_FILES:
        shutil.copyfile(ref_nets_dir / fname, ref_pkg / fname)
    sys.path.insert(0, str(ref_pkg_parent))
    import importlib
    mod = importlib.import_module("ref_nets_pkg.readout")
    return mod.cycles, mod.assemble


def evaluate_session_metrics(est_full, true_full, total_n, cycles_fn, assemble_fn):
    """Compute the 6 session errors per CONTRACT.md."""
    z_est = cycles_fn(est_full)
    z_true = cycles_fn(true_full)
    r_est = est_full[:, 0]
    r_true = true_full[:, 0]
    w_est, t_est = assemble_fn(r_est, z_est, total_n)
    w_true, t_true = assemble_fn(r_true, z_true, total_n)

    dr = r_est - r_true
    r_err = float(5.0 * np.mean(np.abs(dr)))
    rr_err = float(5.0 * np.mean(np.abs(np.diff(dr))))
    t_err = float(5.0 * np.mean(np.abs(t_est - t_true)))
    wave_err = float(np.sqrt(np.mean((w_est - w_true) ** 2)))
    cycle_err = float(np.sqrt(np.mean((z_est - z_true) ** 2)))
    peak_rel = np.abs(z_est.max(axis=1) / z_true.max(axis=1) - 1.0)
    peak_err = float(np.mean(np.sort(peak_rel)[-8:]))

    return {
        "R": r_err,
        "RR": rr_err,
        "T": t_err,
        "Wave": wave_err,
        "Cycle": cycle_err,
        "Peak": peak_err,
    }


def write_outputs(out_dir: Path, payload: dict, reward: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    res_tmp = out_dir / "results.json.tmp"
    rew_tmp = out_dir / "reward.txt.tmp"
    res_tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    rew_tmp.write_text(f"{reward:.1f}\n", encoding="utf-8")
    os.replace(res_tmp, out_dir / "results.json")
    os.replace(rew_tmp, out_dir / "reward.txt")


def main():
    t_start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out-dir", default="/logs/verifier")
    parser.add_argument("--deadline-sec", type=float, default=550.0)
    args = parser.parse_args()

    workspace = Path(args.workspace)
    out_dir = Path(args.out_dir)
    ref_nets_dir = Path(__file__).resolve().parent / "ref_nets"

    tmp_root = Path(tempfile.mkdtemp(prefix="bme123_verify_"))
    try:
        staged_dir = tmp_root / "staged"
        empty_cwd = tmp_root / "run_cwd"
        empty_cwd.mkdir(parents=True, exist_ok=True)

        cases = []
        families_summary = {}

        # 1. Source integrity
        src_ok, src_checks = check_source_integrity(workspace, ref_nets_dir, staged_dir)
        for c in src_checks:
            cases.append({"family": "source_integrity", **c})
        families_summary["source_integrity"] = {
            "pass": sum(1 for c in src_checks if c["passed"]),
            "fail": sum(1 for c in src_checks if not c["passed"]),
            "passed": src_ok,
        }

        if not src_ok:
            total = len(cases)
            passed = sum(1 for c in cases if c["passed"])
            payload = {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families_summary,
                "cases": cases,
                "runtime_sec": round(time.monotonic() - t_start, 3),
                "max_rss_mib": 0.0,
            }
            write_outputs(out_dir, payload, 0.0)
            return

        # All forked children run BEFORE any torch ops in parent
        ctx = mp.get_context("fork")
        max_rss_kib = 0

        # 2. Interface smoke (count=4 arbitrary noise), determinism, and causal zero-lookahead
        iface_checks = []
        rng_smoke = np.random.default_rng(137)
        smoke_epochs = [(rng_smoke.normal(size=(50, 710)), rng_smoke.normal(size=(50, 1600)), 710, 4)]
        smoke_kernel = rng_smoke.normal(size=(2, 2, 50, 65))
        smoke_res = run_isolated_session(
            ctx, staged_dir, empty_cwd, workspace, smoke_kernel, smoke_epochs, check_bounds=False, timeout_sec=30.0
        )
        max_rss_kib = max(max_rss_kib, smoke_res.get("rss_kib", 0))
        smoke_ok = bool(smoke_res.get("ok")) and (smoke_res.get("rss_kib", 0) < MAX_RSS_KIB)
        iface_checks.append({
            "name": "smoke_interface_count4",
            "passed": smoke_ok,
            "detail": "ok" if smoke_ok else smoke_res.get("error", "rss exceeded"),
        })

        # Generate and run all 160 hidden sessions
        specs = build_session_specs()
        session_preds = [None] * 160
        session_truth = [None] * 160
        session_total_n = [0] * 160
        session_errors_msg = [None] * 160
        session_rss = [0] * 160
        session_sep_ok = [False] * 160
        session_min_sep = [0.0] * 160

        # Run session 0 first (also used for determinism and causality checks)
        K0, epochs0, truth0, lens0 = generate_session(specs[0])
        res0 = run_isolated_session(ctx, staged_dir, empty_cwd, workspace, K0, epochs0, check_bounds=True, timeout_sec=30.0)
        session_truth[0] = truth0
        session_total_n[0] = int(sum(lens0))
        session_rss[0] = res0.get("rss_kib", 0)
        max_rss_kib = max(max_rss_kib, session_rss[0])

        if res0.get("ok"):
            # Determinism check: re-run session 0 in another fresh child
            res0_det = run_isolated_session(ctx, staged_dir, empty_cwd, workspace, K0, epochs0, check_bounds=True, timeout_sec=30.0)
            max_rss_kib = max(max_rss_kib, res0_det.get("rss_kib", 0))
            if res0_det.get("ok"):
                max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(res0["outputs"], res0_det["outputs"]))
                det_ok = max_diff <= 1e-12
                iface_checks.append({
                    "name": "deterministic_replay",
                    "passed": det_ok,
                    "detail": f"max_abs_diff={max_diff:.3e}",
                })
            else:
                iface_checks.append({
                    "name": "deterministic_replay",
                    "passed": False,
                    "detail": res0_det.get("error", "failed"),
                })

            # Causal zero-lookahead check: perturb epochs 1..3 and verify epoch 0 unchanged
            rng_pert = np.random.default_rng(987654321)
            epochs0_pert = [epochs0[0]] + [
                (r + rng_pert.normal(0.0, 2.0, size=r.shape), q, n, c)
                for (r, q, n, c) in epochs0[1:]
            ]
            res0_caus = run_isolated_session(ctx, staged_dir, empty_cwd, workspace, K0, epochs0_pert, check_bounds=True, timeout_sec=30.0)
            max_rss_kib = max(max_rss_kib, res0_caus.get("rss_kib", 0))
            if res0_caus.get("ok"):
                caus_diff = float(np.max(np.abs(res0["outputs"][0] - res0_caus["outputs"][0])))
                caus_ok = caus_diff <= 1e-12
                iface_checks.append({
                    "name": "causal_zero_lookahead",
                    "passed": caus_ok,
                    "detail": f"epoch0_max_diff={caus_diff:.3e}",
                })
            else:
                iface_checks.append({
                    "name": "causal_zero_lookahead",
                    "passed": False,
                    "detail": res0_caus.get("error", "failed"),
                })
        else:
            iface_checks.append({"name": "deterministic_replay", "passed": False, "detail": "session 0 failed"})
            iface_checks.append({"name": "causal_zero_lookahead", "passed": False, "detail": "session 0 failed"})

        for c in iface_checks:
            cases.append({"family": "interface_and_determinism", **c})
        families_summary["interface_and_determinism"] = {
            "pass": sum(1 for c in iface_checks if c["passed"]),
            "fail": sum(1 for c in iface_checks if not c["passed"]),
            "passed": all(c["passed"] for c in iface_checks),
        }

        def record_session_result(sid, res, lens):
            nonlocal max_rss_kib
            rss = int(res.get("rss_kib", 0))
            session_rss[sid] = rss
            max_rss_kib = max(max_rss_kib, rss)
            if not res.get("ok"):
                session_errors_msg[sid] = res.get("error", "unknown failure")
                return False
            if rss >= MAX_RSS_KIB:
                session_errors_msg[sid] = f"RSS {rss / 1024:.1f} MiB >= 3072 MiB"
                return False
            rows = []
            offset = 0
            for ep_out, ep_len in zip(res["outputs"], lens):
                adj = ep_out.copy()
                adj[:, 0] += float(offset)
                rows.append(adj)
                offset += ep_len
            est_full = np.vstack(rows)
            session_preds[sid] = est_full
            diffs_ms = 5.0 * np.diff(est_full[:, 0])
            min_sep = float(np.min(diffs_ms))
            session_min_sep[sid] = min_sep
            session_sep_ok[sid] = bool(min_sep >= MIN_SEPARATION_MS)
            return True

        ok0 = record_session_result(0, res0, lens0)

        # Decide concurrency: 2 workers if session 0 RSS < 1.2 GiB, else 1 worker
        n_workers = 2 if (ok0 and session_rss[0] < 1200 * 1024) else 1

        # Run remaining 159 sessions (fast-fail if first 4 consecutive sessions crash/timeout)
        consecutive_failures = 0 if ok0 else 1
        aborted = False

        if n_workers == 1:
            for sid in range(1, 160):
                if time.monotonic() - t_start > args.deadline_sec:
                    session_errors_msg[sid] = "Verifier deadline exceeded"
                    aborted = True
                    continue
                if consecutive_failures >= 4 and all(session_preds[k] is None for k in range(sid)):
                    session_errors_msg[sid] = "Skipped after consecutive initial failures"
                    aborted = True
                    continue
                K, epochs, truth, lens = generate_session(specs[sid])
                session_truth[sid] = truth
                session_total_n[sid] = int(sum(lens))
                res = run_isolated_session(ctx, staged_dir, empty_cwd, workspace, K, epochs, check_bounds=True, timeout_sec=30.0)
                ok = record_session_result(sid, res, lens)
                consecutive_failures = 0 if ok else (consecutive_failures + 1)
        else:
            # 2 concurrent fresh forked children at a time
            pending = []  # list of (sid, proc, parent_conn, lens, t_launch)
            next_sid = 1
            while next_sid < 160 or pending:
                while next_sid < 160 and len(pending) < n_workers and not aborted:
                    if time.monotonic() - t_start > args.deadline_sec:
                        aborted = True
                        break
                    sid = next_sid
                    next_sid += 1
                    K, epochs, truth, lens = generate_session(specs[sid])
                    session_truth[sid] = truth
                    session_total_n[sid] = int(sum(lens))
                    p_conn, c_conn = ctx.Pipe(duplex=False)
                    proc = ctx.Process(
                        target=_session_child,
                        args=(str(staged_dir), str(empty_cwd), str(workspace), K, epochs, True, c_conn),
                    )
                    proc.start()
                    c_conn.close()
                    pending.append((sid, proc, p_conn, lens, time.monotonic()))

                if not pending:
                    break

                # Poll active children
                progressed = False
                still_pending = []
                for sid, proc, p_conn, lens, t_launch in pending:
                    if p_conn.poll(0.01):
                        progressed = True
                        try:
                            res = p_conn.recv()
                        except EOFError:
                            res = {"ok": False, "error": f"Child crashed (exitcode={proc.exitcode})", "rss_kib": 0}
                        p_conn.close()
                        proc.join(timeout=5.0)
                        if proc.is_alive():
                            proc.kill()
                            proc.join(timeout=2.0)
                        ok = record_session_result(sid, res, lens)
                        consecutive_failures = 0 if ok else (consecutive_failures + 1)
                    elif time.monotonic() - t_launch > 30.0:
                        progressed = True
                        proc.terminate()
                        proc.join(timeout=2.0)
                        if proc.is_alive():
                            proc.kill()
                            proc.join(timeout=2.0)
                        p_conn.close()
                        record_session_result(sid, {"ok": False, "error": "Timeout after 30.0s", "rss_kib": 0}, lens)
                        consecutive_failures += 1
                    else:
                        still_pending.append((sid, proc, p_conn, lens, t_launch))
                pending = still_pending
                if not progressed:
                    time.sleep(0.005)

            for sid in range(next_sid, 160):
                session_errors_msg[sid] = "Verifier deadline exceeded"

        # 3. Separation, coordinate validity, and memory budget summary
        valid_count = sum(1 for sid in range(160) if session_preds[sid] is not None)
        sep_pass_count = sum(1 for sid in range(160) if session_preds[sid] is not None and session_sep_ok[sid])
        mem_pass_count = sum(1 for sid in range(160) if session_preds[sid] is not None and session_rss[sid] < MAX_RSS_KIB)
        min_sep_overall = min((session_min_sep[sid] for sid in range(160) if session_preds[sid] is not None), default=0.0)

        sep_mem_checks = [
            {
                "name": "all_160_sessions_valid",
                "passed": valid_count == 160,
                "detail": f"{valid_count}/160 valid"
                + ("" if valid_count == 160 else f"; first_error={next(m for m in session_errors_msg if m)}"),
            },
            {
                "name": "adjacent_r_separation_ge_450ms",
                "passed": sep_pass_count == 160,
                "detail": f"{sep_pass_count}/160 passed; min_sep_ms={min_sep_overall:.3f}",
            },
            {
                "name": "peak_rss_below_3gib",
                "passed": (mem_pass_count == 160) and (max_rss_kib < MAX_RSS_KIB),
                "detail": f"max_rss_mib={max_rss_kib / 1024.0:.2f} limit=3072.0",
            },
        ]
        for c in sep_mem_checks:
            cases.append({"family": "separation_and_memory", **c})
        families_summary["separation_and_memory"] = {
            "pass": sum(1 for c in sep_mem_checks if c["passed"]),
            "fail": sum(1 for c in sep_mem_checks if not c["passed"]),
            "passed": all(c["passed"] for c in sep_mem_checks),
        }

        # 4. Electrical readout and 78 regime error limits (runs in parent AFTER all forks finished)
        cycles_fn, assemble_fn = load_ref_readout(ref_nets_dir, tmp_root)
        session_metrics = [None] * 160
        for sid in range(160):
            if session_preds[sid] is not None:
                session_metrics[sid] = evaluate_session_metrics(
                    session_preds[sid], session_truth[sid], session_total_n[sid], cycles_fn, assemble_fn
                )

        # Build regime index lists
        regime_indices = {name: [] for name in LIMITS}
        for spec in specs:
            sid = spec["session_id"]
            regime_indices[spec["family"]].append(sid)
            regime_indices[spec["interference"]].append(sid)
            regime_indices[spec["pacing"]].append(sid)
            regime_indices[spec["combo"]].append(sid)
            regime_indices["Pooled"].append(sid)

        for regime, sids in regime_indices.items():
            all_present = all(session_metrics[sid] is not None for sid in sids)
            reg_pass = 0
            reg_fail = 0
            reg_means = {}
            reg_headroom = {}
            for axis in AXES:
                lim = LIMITS[regime][axis]
                if all_present:
                    val = float(np.mean([session_metrics[sid][axis] for sid in sids]))
                    ok = bool(np.isfinite(val) and (val <= lim))
                    headroom_pct = float((lim - val) / lim * 100.0)
                    reg_means[axis] = val
                    reg_headroom[axis] = round(headroom_pct, 2)
                    detail = f"mean={val:.6f} limit={lim:.6f} headroom={headroom_pct:+.2f}%"
                else:
                    ok = False
                    reg_means[axis] = None
                    reg_headroom[axis] = None
                    detail = f"missing sessions in regime ({sum(session_metrics[s] is not None for s in sids)}/{len(sids)})"
                if ok:
                    reg_pass += 1
                else:
                    reg_fail += 1
                cases.append({
                    "family": regime,
                    "name": f"{regime}:{axis}",
                    "passed": ok,
                    "detail": detail,
                })
            families_summary[regime] = {
                "n_sessions": len(sids),
                "pass": reg_pass,
                "fail": reg_fail,
                "passed": reg_fail == 0,
                "means": reg_means,
                "limits": LIMITS[regime],
                "headroom_pct": reg_headroom,
            }

        total_cases = len(cases)
        pass_cases = sum(1 for c in cases if c["passed"])
        fail_cases = total_cases - pass_cases
        reward = 1.0 if (total_cases > 0 and fail_cases == 0) else 0.0

        payload = {
            "counts": {"total": total_cases, "pass": pass_cases, "fail": fail_cases},
            "families": families_summary,
            "cases": cases,
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "max_rss_mib": round(max_rss_kib / 1024.0, 2),
        }
        write_outputs(out_dir, payload, reward)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
