#!/usr/bin/env python3
"""
Streaming verifier for masked live EEG spatial-mode reconstruction.
Strictly enforces every invariant, calibration check, replay check, and 12-regime SLA
specified in /workspace/CONTRACT.md.
"""

import hashlib
import json
import math
import os
import re
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(os.environ.get("BME_WORKSPACE", "/workspace"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

# Frozen SHA-256 digests from public specification
EXPECTED_CHANNELS_SHA256 = "fa1ab2b31d6fda4496e733632e91290d063cdc6c72f2ddad4816c6205f98d4d2"
EXPECTED_WINDOW_SHA256 = "3b72dc67b3a3fd857bc3f15f296d755b98c4ccb8b046ba116d6df03f3caa07ca"
EXPECTED_SPATIAL_PREFIX_LEN = 3159
EXPECTED_SPATIAL_PREFIX_SHA256 = "2575dc2fa0f6cdbe7d7a7be47f5ba94c85c8a0a50abb789f87118d566d4307e7"

# Contract SLA ceilings (inclusive, float64)
AXES = ("combined", "slow", "rebound", "increment", "features", "seam")
CEILINGS_POOLED = {
    "combined": 2.28,
    "slow": 0.92,
    "rebound": 1.58,
    "increment": 0.865,
    "features": 0.158,
    "seam": 0.795,
}
CEILINGS_REGIME = {
    "combined": 2.62,
    "slow": 1.052,
    "rebound": 1.72,
    "increment": 0.925,
    "features": 0.169,
    "seam": 0.852,
}

MASTER_SEED = 72819154
SESSIONS_PER_REGIME = 20
MAX_RSS_MIB = 3072.0
WALL_GUARD_SEC = 580.0
VALUE_BOUND_UV = 1000.0
ADJOINT_TOL = 1e-10
REPLAY_TOL = 1e-9

# Approximate 2D 10-10 scalp geometry for smooth spatial topography synthesis
_ROW_Y = {
    "FP": 0.95, "AF": 0.78, "F": 0.58, "FT": 0.35, "FC": 0.32,
    "T": 0.0, "C": 0.0, "TP": -0.35, "CP": -0.32,
    "P": -0.58, "PO": -0.78, "O": -0.95,
}


def _build_scalp_coords(predefined_channels):
    coords = np.zeros((len(predefined_channels), 2), dtype=np.float64)
    for i, ch in enumerate(predefined_channels):
        m = re.match(r"([A-Z]+)([0-9]+|Z)", ch)
        fam, num = m.groups()
        y = _ROW_Y[fam]
        if num == "Z":
            x = 0.0
        else:
            n = int(num)
            sign = -1.0 if (n % 2 == 1) else 1.0
            if fam in ("FP", "O"):
                mag = 0.28
            elif fam == "AF":
                mag = 0.42
            elif fam in ("FT", "T", "TP"):
                mag = 0.92
            else:
                mag = min(0.92, 0.14 * n)
            x = sign * mag
        coords[i] = (x, y)
    return coords


def _build_regime_specs():
    specs = []
    for cue, pname in ((0, "affective"), (1, "motor"), (2, "residual")):
        specs.extend([
            {
                "name": f"{pname}_nominal_mixed",
                "family": f"protocol_{pname}",
                "cue": cue,
                "c_range": (38, 48),
                "shuffle_montage": False,
                "overlap": (0.10, 0.22),
                "sigma_range": (0.80, 1.55),
                "sigma_r_range": (0.72, 0.84),
                "sigma_b_range": (0.64, 0.78),
                "n_blinks": (2, 4),
                "blink_amp": (29.0, 72.0),
                "n_resync": (2, 3),
                "fault_rate": (0.09, 0.14),
                "fault_weights": (0.35, 0.35, 0.30),
                "fault_noise": (5.0, 8.0),
                "vis_spread": (0.40, 0.66),
                "freq_scale": 0.96,
                "r_range": (0.964, 0.985),
                "env_depth": 0.22,
            },
            {
                "name": f"{pname}_overlap_drift_blink",
                "family": f"protocol_{pname}",
                "cue": cue,
                "c_range": (38, 48),
                "shuffle_montage": True,
                "overlap": (0.20, 0.34),
                "sigma_range": (0.82, 1.65),
                "sigma_r_range": (0.80, 0.95),
                "sigma_b_range": (0.74, 0.92),
                "n_blinks": (4, 6),
                "blink_amp": (55.0, 105.0),
                "n_resync": (2, 4),
                "fault_rate": (0.11, 0.16),
                "fault_weights": (0.40, 0.25, 0.35),
                "fault_noise": (5.5, 9.0),
                "vis_spread": (0.36, 0.70),
                "freq_scale": 0.94,
                "r_range": (0.966, 0.986),
                "env_depth": 0.25,
            },
            {
                "name": f"{pname}_faults_resync_beta",
                "family": f"protocol_{pname}",
                "cue": cue,
                "c_range": (38, 48),
                "shuffle_montage": True,
                "overlap": (0.12, 0.24),
                "sigma_range": (0.85, 1.85),
                "sigma_r_range": (0.75, 0.88),
                "sigma_b_range": (0.66, 0.84),
                "n_blinks": (3, 5),
                "blink_amp": (35.0, 88.0),
                "n_resync": (4, 5),
                "fault_rate": (0.14, 0.19),
                "fault_weights": (0.30, 0.30, 0.40),
                "fault_noise": (6.5, 10.0),
                "vis_spread": (0.38, 0.68),
                "freq_scale": 1.00,
                "r_range": (0.962, 0.984),
                "env_depth": 0.25,
            },
            {
                "name": f"{pname}_sparse_asym_dropout",
                "family": f"protocol_{pname}",
                "cue": cue,
                "c_range": (32, 44),
                "shuffle_montage": True,
                "overlap": (0.14, 0.26),
                "sigma_range": (0.82, 1.75),
                "sigma_r_range": (0.76, 0.90),
                "sigma_b_range": (0.68, 0.88),
                "n_blinks": (3, 5),
                "blink_amp": (40.0, 92.0),
                "n_resync": (3, 4),
                "fault_rate": (0.12, 0.17),
                "fault_weights": (0.33, 0.33, 0.34),
                "fault_noise": (5.5, 9.5),
                "vis_spread": (0.30, 0.74),
                "freq_scale": 0.96,
                "r_range": (0.964, 0.985),
                "env_depth": 0.24,
            },
        ])
    return specs


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_frozen_files():
    """Family 1: Verify channels.py, window.py, and frozen prefix of spatial.py."""
    cases = []

    def _add(name, passed, detail):
        cases.append({"family": "frozen_integrity", "name": name, "passed": bool(passed), "detail": detail})

    # 1. channels.py byte-identical
    ch_path = WORKSPACE / "channels.py"
    if not ch_path.is_file():
        _add("channels_frozen", False, "channels.py missing")
    else:
        h = sha256_bytes(ch_path.read_bytes())
        _add("channels_frozen", h == EXPECTED_CHANNELS_SHA256, f"sha256={h}")

    # 2. window.py byte-identical
    win_path = WORKSPACE / "window.py"
    if not win_path.is_file():
        _add("window_frozen", False, "window.py missing")
    else:
        h = sha256_bytes(win_path.read_bytes())
        _add("window_frozen", h == EXPECTED_WINDOW_SHA256, f"sha256={h}")

    # 3. spatial.py frozen prefix byte-identical through '# Extension point\n'
    sp_path = WORKSPACE / "spatial.py"
    if not sp_path.is_file():
        _add("spatial_prefix_frozen", False, "spatial.py missing")
    else:
        raw = sp_path.read_bytes()
        if len(raw) < EXPECTED_SPATIAL_PREFIX_LEN:
            _add("spatial_prefix_frozen", False, f"spatial.py too short ({len(raw)} bytes)")
        else:
            prefix = raw[:EXPECTED_SPATIAL_PREFIX_LEN]
            h = sha256_bytes(prefix)
            _add("spatial_prefix_frozen", h == EXPECTED_SPATIAL_PREFIX_SHA256, f"prefix_sha256={h}")

    return cases


def reference_linear_response_via_hooks(model, channel_idx, region_idx):
    """
    Independently compute the exact linear response of SpatialLearner on the C electrode basis
    vectors by tapping the tensors immediately before activation_fine and activation_coarse.
    """
    C = int(channel_idx.numel())
    eye = torch.eye(C, dtype=torch.float64).view(C, 1, C, 1)  # (B=C, K=1, C, T=1)
    captured = {}

    def hook_fine(_mod, inp, _out):
        captured["fine"] = inp[0].detach().clone()  # (C, 8, 1)

    def hook_coarse(_mod, inp, _out):
        captured["coarse"] = inp[0].detach().clone()  # (C, 8, 1)

    h1 = model.activation_fine.register_forward_hook(hook_fine)
    h2 = model.activation_coarse.register_forward_hook(hook_coarse)
    try:
        with torch.no_grad():
            _ = model.forward(eye, channel_idx, region_idx)
    finally:
        h1.remove()
        h2.remove()

    # For basis vector e_c (batch c), fields.T @ e_c = fields[c, :] == fine_pre[c] + coarse_pre[c]
    A = (captured["fine"][:, :, 0] + captured["coarse"][:, :, 0]).cpu().numpy()
    return np.ascontiguousarray(A, dtype=np.float64)


def snapshot_model_state(model):
    snap = {}
    for k, v in model.state_dict().items():
        snap[k] = v.detach().clone()
    return snap


def model_state_unchanged(model, snap):
    cur = model.state_dict()
    if set(cur.keys()) != set(snap.keys()):
        return False, "state_dict keys changed"
    for k, v0 in snap.items():
        v1 = cur[k]
        if v0.shape != v1.shape or v0.dtype != v1.dtype or not torch.equal(v0, v1):
            return False, f"parameter/buffer mutated: {k}"
    return True, "ok"


def validate_array_strict(arr, expected_shape, name, bound=None):
    if type(arr) is not np.ndarray:
        return False, f"{name}: expected plain np.ndarray, got {type(arr)}"
    if arr.dtype != np.float64:
        return False, f"{name}: expected float64, got {arr.dtype}"
    if arr.shape != expected_shape:
        return False, f"{name}: expected shape {expected_shape}, got {arr.shape}"
    if not np.isfinite(arr).all():
        return False, f"{name}: contains NaN or Inf"
    if bound is not None:
        mx = float(np.max(np.abs(arr)))
        if mx > bound:
            return False, f"{name}: max|val|={mx:.4f} exceeds {bound}"
    return True, "ok"


def run_calibration_family(SpatialLearner, layout, select, predefined_channels):
    """Family 2: Calibration & Spatial Adjoint adversarial checks."""
    cases = []
    rng = np.random.default_rng(771201)

    def _make_banks(fine_scale=0.46, coarse_scale=0.68):
        return [
            (rng.normal(0.0, fine_scale, size=(60, 4)), rng.normal(0.0, coarse_scale, size=(24, 4)))
            for _ in range(4)
        ]

    test_configs = [
        ("cal_full_60_affective", list(predefined_channels), 0, 0.46, 0.68),
        ("cal_shuffled_35_motor", [predefined_channels[i] for i in rng.permutation(60)[:35]], 1, 0.46, 0.68),
        ("cal_rescaled_fine_dominant", [predefined_channels[i] for i in rng.permutation(60)[:42]], 2, 1e3, 1e-3),
        ("cal_rescaled_coarse_dominant", [predefined_channels[i] for i in rng.permutation(60)[:38]], 0, 1e-3, 1e3),
        ("cal_uneven_groups_with_midlines",
         ["FPZ", "F7", "F5", "F3", "F1", "FZ", "F2", "C3", "CZ", "C2", "C4", "C6", "PZ", "P4", "OZ", "O1"],
         1, 1.2, 2.5),
        ("cal_minimal_one_grouped_plus_midlines",
         ["FPZ", "FZ", "FCZ", "CZ", "CPZ", "PZ", "POZ", "OZ", "C3"],
         2, 0.8, 1.5),
    ]

    for cname, names, cue, fs, cs in test_configs:
        try:
            with torch.no_grad():
                idx, reg, _ = layout(names, cue)
                idx = idx.to(dtype=torch.int64, device="cpu").clone()
                reg = reg.to(dtype=torch.int64, device="cpu").clone()
                idx_orig = idx.clone()
                reg_orig = reg.clone()
                banks = _make_banks(fs, cs)
                model = select(SpatialLearner(60, 24, 8, 8, 2000).double().eval(), banks, idx, reg, cue)
                snap = snapshot_model_state(model)

                A_true = reference_linear_response_via_hooks(model, idx, reg)
                fields = model.adjoint(idx, reg)

                ok_arr, msg_arr = validate_array_strict(fields, (len(names), 8), "fields")
                if not ok_arr:
                    cases.append({"family": "calibration_adjoint", "name": cname, "passed": False, "detail": msg_arr})
                    continue

                if not torch.equal(idx, idx_orig) or not torch.equal(reg, reg_orig):
                    cases.append({"family": "calibration_adjoint", "name": cname, "passed": False, "detail": "input tensors mutated"})
                    continue

                ok_st, msg_st = model_state_unchanged(model, snap)
                if not ok_st:
                    cases.append({"family": "calibration_adjoint", "name": cname, "passed": False, "detail": msg_st})
                    continue

                max_err = float(np.max(np.abs(fields - A_true)))
                # Also test linear operator property on a random vector v
                v = rng.normal(size=len(names))
                lhs = fields.T @ v
                rhs = A_true.T @ v
                vec_err = float(np.max(np.abs(lhs - rhs)))
                passed = max_err <= ADJOINT_TOL
                cases.append({
                    "family": "calibration_adjoint",
                    "name": cname,
                    "passed": passed,
                    "detail": f"C={len(names)}, cue={cue}, max_abs_err={max_err:.3e}, vec_err={vec_err:.3e}",
                })
        except Exception as exc:
            cases.append({
                "family": "calibration_adjoint",
                "name": cname,
                "passed": False,
                "detail": f"exception: {type(exc).__name__}: {exc}",
            })
    return cases


def _make_smooth_fine_cols(rng, scalp_coords, n_cols):
    cols = np.zeros((60, n_cols), dtype=np.float64)
    for k in range(n_cols):
        n_blobs = int(rng.integers(2, 5))
        broad = np.zeros(60, dtype=np.float64)
        for _ in range(n_blobs):
            cx = rng.uniform(-0.85, 0.85)
            cy = rng.uniform(-0.85, 0.85)
            bw = rng.uniform(0.35, 0.80)
            amp = rng.normal(0.0, 1.0)
            d2 = (scalp_coords[:, 0] - cx) ** 2 + (scalp_coords[:, 1] - cy) ** 2
            broad += amp * np.exp(-0.5 * d2 / (bw ** 2))
        broad = (broad - broad.mean()) / (broad.std() + 1e-12)
        local = rng.normal(0.0, 1.0, size=60)
        local = (local - local.mean()) / (local.std() + 1e-12)
        w_broad = rng.uniform(0.55, 0.80)
        col = w_broad * broad + math.sqrt(1.0 - w_broad ** 2) * local
        col = (col - col.mean()) / (col.std() + 1e-12) * 0.46
        cols[:, k] = col
    return cols


def generate_banks(rng, scalp_coords, overlap_range):
    shared_fine = _make_smooth_fine_cols(rng, scalp_coords, 4)
    shared_coarse = rng.normal(0.0, 0.68, size=(24, 4))
    banks = [None, None, None, (shared_fine, shared_coarse)]
    for b in range(3):
        ind_fine = _make_smooth_fine_cols(rng, scalp_coords, 4)
        ind_coarse = rng.normal(0.0, 0.68, size=(24, 4))
        rho = rng.uniform(*overlap_range)
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        sel_fine = rho * (shared_fine @ Q) + math.sqrt(1.0 - rho ** 2) * ind_fine
        for k in range(4):
            sel_fine[:, k] = (sel_fine[:, k] - sel_fine[:, k].mean()) / (sel_fine[:, k].std() + 1e-12) * 0.46
        sel_coarse = rho * (shared_coarse @ Q) + math.sqrt(1.0 - rho ** 2) * ind_coarse
        banks[b] = (sel_fine, sel_coarse)
    return banks


def generate_dynamics_and_sources(rng, T, freq_scale, r_range, env_depth):
    t_sec = np.arange(T, dtype=np.float64) / 200.0
    base_bands = [
        (0.85, 2.2), (3.4, 6.5), (7.8, 11.8), (13.2, 19.5),
        (2.0, 4.0), (4.5, 7.8), (8.5, 12.8), (13.8, 20.5),
    ]
    base_sds = [7.0 * 1.55, 7.0, 7.0, 7.0, 7.6 * 1.55, 7.6, 7.6, 7.6]
    dynamics = np.zeros((3, 8, T), dtype=np.float64)
    Z = np.zeros((8, T), dtype=np.float64)
    r_lo, r_hi = r_range

    for k in range(8):
        lo, hi = base_bands[k]
        f0 = np.clip(rng.uniform(lo, hi) * freq_scale, 0.65, 21.5)
        f_mod = 0.13 * f0 * (
            0.7 * np.sin(2.0 * np.pi * rng.uniform(0.08, 0.24) * t_sec + rng.uniform(0.0, 2.0 * np.pi))
            + 0.3 * np.sin(2.0 * np.pi * rng.uniform(0.24, 0.45) * t_sec + rng.uniform(0.0, 2.0 * np.pi))
        )
        f_t = np.clip(f0 + f_mod, 0.6, 23.0)
        if k in (0, 4):
            r0 = rng.uniform(min(0.970, r_lo + 0.008), min(0.985, r_hi + 0.004))
        else:
            r0 = rng.uniform(r_lo, r_hi)
        r_t = np.clip(
            r0 + 0.006 * np.sin(2.0 * np.pi * rng.uniform(0.07, 0.22) * t_sec + rng.uniform(0.0, 2.0 * np.pi)),
            0.935, 0.990,
        )
        omega = 2.0 * np.pi * f_t / 200.0
        a1 = 2.0 * r_t * np.cos(omega)
        a2 = -(r_t ** 2)
        env = 1.0 + env_depth * (
            0.65 * np.sin(2.0 * np.pi * rng.uniform(0.10, 0.30) * t_sec + rng.uniform(0.0, 2.0 * np.pi))
            + 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.30, 0.55) * t_sec + rng.uniform(0.0, 2.0 * np.pi))
        )
        env = np.clip(env, 0.58, 1.48)
        target_sd = base_sds[k] * env
        denom = 1.0 + r_t ** 2
        numer = (1.0 - r_t ** 2) * ((1.0 - r_t ** 2) ** 2 + 4.0 * (r_t ** 2) * (np.sin(omega) ** 2))
        q_t = target_sd * np.sqrt(np.maximum(numer / denom, 1e-12))

        dynamics[0, k] = a1
        dynamics[1, k] = a2
        dynamics[2, k] = q_t

        eps = rng.normal(0.0, 1.0, size=T)
        z2, z1 = 0.0, 0.0
        for t in range(T):
            zt = a1[t] * z1 + a2[t] * z2 + q_t[t] * eps[t]
            Z[k, t] = zt
            z2, z1 = z1, zt

    return dynamics, Z


def generate_session(spec, seed, SpatialLearner, layout, select, predefined_channels, scalp_coords):
    rng = np.random.default_rng(seed)
    T = 2000
    n_frames = 100
    cue = spec["cue"]

    C = int(rng.integers(spec["c_range"][0], spec["c_range"][1] + 1))
    chosen = rng.choice(len(predefined_channels), size=C, replace=False)
    if not spec["shuffle_montage"]:
        chosen.sort()
    names = [predefined_channels[i] for i in chosen]
    index, region, importance = layout(names, cue)
    index = index.to(dtype=torch.int64, device="cpu")
    region = region.to(dtype=torch.int64, device="cpu")
    banks = generate_banks(rng, scalp_coords, spec["overlap"])

    ref_model = select(SpatialLearner(60, 24, 8, 8, T).double().eval(), banks, index, region, cue)
    A = reference_linear_response_via_hooks(ref_model, index, region)

    dynamics, Z = generate_dynamics_and_sources(
        rng, T, spec["freq_scale"], spec["r_range"], spec["env_depth"]
    )
    S = A[:, :4] @ Z[:4]
    D = A[:, 4:] @ Z[4:]
    X = S + D

    # Common reference r[t] = AR(2) drift + signed Gaussian blink excursions
    sigma_r = rng.uniform(*spec["sigma_r_range"])
    r = np.zeros(T, dtype=np.float64)
    eps_r = rng.normal(0.0, sigma_r, size=T)
    r_m2, r_m1 = 0.0, 0.0
    for t in range(T):
        rt = 1.85 * r_m1 - 0.855 * r_m2 + eps_r[t]
        r[t] = rt
        r_m2, r_m1 = r_m1, rt

    n_blinks = int(rng.integers(spec["n_blinks"][0], spec["n_blinks"][1] + 1))
    t_idx = np.arange(T, dtype=np.float64)
    for _ in range(n_blinks):
        center = rng.uniform(60.0, T - 60.0)
        width = rng.uniform(0.08, 0.18) * 200.0
        amp = rng.uniform(*spec["blink_amp"]) * rng.choice([-1.0, 1.0])
        r += amp * np.exp(-0.5 * ((t_idx - center) / width) ** 2)

    # Continuous calibrated test excitation p[t] for t = -2..1999
    t_ext = np.arange(-2, T, dtype=np.float64)
    p_ext = (
        22.0 * np.cos(2.0 * np.pi * 50.0 * t_ext / 200.0)
        + 18.0 * np.sin(2.0 * np.pi * 80.0 * t_ext / 200.0)
    )

    # Crossbar selects a negative input for each buffered channel.
    # Direct cable strain and electrode rebound have distinct calibrations.
    L = .63 * A[:, [0, 4, 1]] + rng.normal(0., .30, (C, 3))
    P = .96 * A[:, [1, 5, 6]] + rng.normal(0., .015, (C, 3))
    route = np.empty((n_frames,C), dtype=np.int64)
    fraction = np.empty((n_frames,C))
    rate = np.empty((n_frames,C))
    vibration = np.empty(n_frames)
    rebound = np.zeros(3)
    pickup = X.copy()
    pulse = np.r_[np.sin(np.pi*np.arange(18)/17)**2,0.,0.]
    strain = np.empty((C, n_frames))
    for j in range(n_frames):
        if j == 0 or rng.random() < .27:
            order = rng.permutation(C)
            neg = np.empty(C, dtype=np.int64)
            neg[order] = np.roll(order, 1)
            frac = rng.uniform(.6, 1., C) * (rng.random(C) < .84)
            speed = rng.uniform(.11,.44,C)
        route[j], fraction[j], rate[j] = neg, frac, speed
        vibration[j] = rng.uniform(9.,16.) if rng.random()<.32 else rng.uniform(3.,7.)
        kick = rng.normal(0., vibration[j], 3)
        strain[:,j] = L @ kick
        pickup[:,20*j:20*j+20] += (P@rebound)[:,None]*pulse
        rebound = .48*rebound + kick + rng.normal(0.,.55,3)
    decay = np.exp(-np.arange(20)/8.)
    U_ext = np.zeros((C, T + 2), dtype=np.float64)
    # Both prehistory samples of the scalp signal are zero.
    U_ext[:, 2:] = pickup
    bus = np.r_[0.,0.,r]+p_ext

    # Unknown per-lead gains, delays, baselines + unannounced resynchronizations
    g = np.zeros((C, n_frames), dtype=np.float64)
    d = np.zeros((C, n_frames), dtype=np.float64)
    b = np.zeros((C, n_frames), dtype=np.float64)
    g[:, 0] = rng.uniform(0.72, 1.28, size=C)
    d[:, 0] = rng.uniform(0.05, 1.95, size=C)
    b[:, 0] = rng.normal(0.0, 32.0, size=C)
    sigma_b = rng.uniform(*spec["sigma_b_range"])

    n_resync = int(rng.integers(spec["n_resync"][0], spec["n_resync"][1] + 1))
    resync_frames = set()
    candidates = np.arange(10, 95)
    while len(resync_frames) < n_resync:
        f_pick = int(rng.choice(candidates))
        if all(abs(f_pick - old) >= 8 for old in resync_frames):
            resync_frames.add(f_pick)

    for j in range(1, n_frames):
        g[:, j] = np.clip(g[:, j - 1] + rng.normal(0.0, 0.005, size=C), 0.65, 1.35)
        d[:, j] = np.clip(d[:, j - 1] + rng.normal(0.0, 0.009, size=C), 0.0, 2.0)
        prev = j - 1
        sl = slice(20*prev,20*j)
        drive = pickup[:,sl] - fraction[prev,:,None]*pickup[route[prev],sl] + r[sl]
        b[:,j] = ((1-rate[prev])*b[:,prev] - rate[prev]*drive.mean(1)
                  + rng.normal(0.,sigma_b,C))
        if j in resync_frames:
            n_ch_resync = max(1, int(round(C / 3.0)))
            ch_resync = rng.choice(C, size=n_ch_resync, replace=False)
            g[ch_resync, j] = rng.uniform(0.72, 1.28, size=n_ch_resync)
            d[ch_resync, j] = rng.uniform(0.05, 1.95, size=n_ch_resync)

    # Clean digitized voltage V[C, T]
    V = np.zeros((C, T), dtype=np.float64)
    for j in range(n_frames):
        t0 = 20 * j
        buf = U_ext[:, t0:t0+22]
        analog = buf - fraction[j,:,None]*buf[route[j]] + bus[t0:t0+22]
        lag = np.minimum(1, d[:,j].astype(int))
        f = (d[:,j]-lag)[:,None]
        sample = np.arange(2,22) - lag[:,None]
        rows = np.arange(C)[:,None]
        delayed = (1-f)*analog[rows,sample] + f*analog[rows,sample-1]
        V[:,t0:t0+20] = g[:,j,None]*(delayed+b[:,j,None]+strain[:,j,None]*decay)

    # Link startup (8, 10, 12, 14, 16) + ~50% persistent coverage thereafter
    visible = np.zeros((C, n_frames), dtype=bool)
    lead_probs = rng.uniform(*spec["vis_spread"], size=C)
    lead_probs = np.clip(lead_probs + (0.50 - lead_probs.mean()), 0.22, 0.85)
    for j, k_init in enumerate((8, 10, 12, 14, 16)):
        p_norm = lead_probs / lead_probs.sum()
        picks = rng.choice(C, size=k_init, replace=False, p=p_norm)
        visible[picks, j] = True
    for j in range(5, n_frames):
        prev = visible[:, j - 1]
        p_stay_on = np.clip(0.25 + 0.75 * lead_probs, 0.05, 0.95)
        p_turn_on = np.clip(0.75 * lead_probs, 0.05, 0.95)
        p_j = np.where(prev, p_stay_on, p_turn_on)
        vis_j = rng.random(C) < p_j
        if vis_j.sum() < 8:
            extra = rng.choice(np.where(~vis_j)[0], size=8 - vis_j.sum(), replace=False)
            vis_j[extra] = True
        visible[:, j] = vis_j

    # Contact faults (up to 1/5 received packets/frame) + readout noise sigma[c]
    sigma = rng.uniform(*spec["sigma_range"], size=C)
    eeg = np.zeros((C, T), dtype=np.float64)
    n_vec = np.arange(20, dtype=np.float64)
    fw = np.array(spec["fault_weights"], dtype=np.float64)
    fw = fw / fw.sum()

    for j in range(n_frames):
        t0 = 20 * j
        vis_idx = np.where(visible[:, j])[0]
        n_vis = len(vis_idx)
        frame_v = V[:, t0:t0 + 20].copy()
        max_faults = n_vis // 5
        if max_faults > 0:
            fault_rate = min(rng.uniform(*spec["fault_rate"]), 0.20)
            n_faults = min(max_faults, int(rng.binomial(n_vis, fault_rate)))
        else:
            n_faults = 0

        if n_faults > 0:
            fault_ch = rng.choice(vis_idx, size=n_faults, replace=False)
            for fc in fault_ch:
                ftype = int(rng.choice(3, p=fw))
                if ftype == 0:
                    amp = rng.uniform(25.0, 65.0) * rng.choice([-1.0, 1.0])
                    h = rng.uniform(4.0, 14.0)
                    frame_v[fc] = frame_v[fc] + amp * np.exp(-n_vec / h)
                elif ftype == 1:
                    frame_v[fc] = rng.uniform(0.12, 0.48) * frame_v[fc]
                else:
                    other = int(rng.integers(0, C - 1))
                    if other >= fc:
                        other += 1
                    u = rng.uniform(0.35, 0.75)
                    frame_v[fc] = (1.0 - u) * V[fc, t0:t0 + 20] + u * V[other, t0:t0 + 20]
                frame_v[fc] += rng.normal(0.0, rng.uniform(*spec["fault_noise"]), size=20)

        for c in vis_idx:
            eeg[c, t0:t0 + 20] = frame_v[c] + rng.normal(0.0, sigma[c], size=20)

    from window import MaskedWindow
    with torch.no_grad():
        eeg = MaskedWindow().double()(torch.from_numpy(eeg[None]),
                    torch.from_numpy(~visible.reshape(1,-1)))[0].numpy()
    return {
        "front_end": (route, fraction, rate, L, P, vibration),
        "cue": cue,
        "names": names,
        "index": index,
        "region": region,
        "importance": importance.numpy(),
        "banks": banks,
        "A": A,
        "dynamics": dynamics,
        "sigma": sigma,
        "eeg": eeg,
        "visible": visible,
        "Z": Z,
        "S": S,
        "D": D,
        "X": X,
        "ref_model": ref_model,
    }


def run_candidate_session(sess, SpatialLearner, select, n_frames=100, check_every_frame_state=False):
    """
    Instantiate a fresh float64 CPU eval model with gradients off, run adjoint once,
    then run recover causally frame-by-frame with strict non-writeable arrays, copy-on-commit,
    and per-frame type/shape/finiteness/1000-uV/read-only enforcement.
    """
    C = sess["A"].shape[0]
    with torch.no_grad():
        model = select(
            SpatialLearner(60, 24, 8, 8, 2000).double().eval(),
            sess["banks"],
            sess["index"],
            sess["region"],
            sess["cue"],
        )
        snap = snapshot_model_state(model)
        idx = sess["index"].clone()
        reg = sess["region"].clone()

        fields = model.adjoint(idx, reg)
        ok, msg = validate_array_strict(fields, (C, 8), "fields")
        if not ok:
            return None, f"adjoint invalid: {msg}"
        adj_err = float(np.max(np.abs(fields - sess["A"])))
        if adj_err > ADJOINT_TOL:
            return None, f"adjoint max_abs_err={adj_err:.3e} > {ADJOINT_TOL}"

        fields_ro = np.array(fields, dtype=np.float64, copy=True)
        fields_ro.flags.writeable = False
        sigma_ro = np.array(sess["sigma"], dtype=np.float64, copy=True)
        sigma_ro.flags.writeable = False

        Z_hat = np.zeros((8, 20 * n_frames), dtype=np.float64)
        A = sess["A"]

        for j in range(n_frames):
            sl = slice(20 * j, 20 * j + 20)
            eeg_f = np.array(sess["eeg"][:, sl], dtype=np.float64, copy=True)
            eeg_f.flags.writeable = False
            vis_f = np.array(sess["visible"][:, j:j + 1], dtype=bool, copy=True)
            vis_orig = vis_f.copy()
            dyn_f = np.array(sess["dynamics"][:, :, sl], dtype=np.float64, copy=True)
            dyn_f.flags.writeable = False

            neg, frac, speed, L, P, sd = sess["front_end"]
            params = (neg[j], frac[j], speed[j], L, P)
            # Only the current switching and inertial metadata leave the simulator.
            model.front_end = tuple(np.frombuffer(x.tobytes(),x.dtype).reshape(x.shape)
                                    for x in params) + (float(sd[j]),)
            front = model.front_end
            vis_f.flags.writeable = False
            modes = model.recover(eeg_f, vis_f, fields_ro, dyn_f, sigma_ro)
            ok_m, msg_m = validate_array_strict(modes, (8, 20), f"modes[frame={j}]", bound=VALUE_BOUND_UV)
            if not ok_m:
                return None, msg_m
            if (model.front_end is not front or not np.array_equal(idx.numpy(),sess["index"].numpy())
                    or not np.array_equal(reg.numpy(),sess["region"].numpy())
                    or not np.array_equal(eeg_f,sess["eeg"][:,sl])
                    or not np.array_equal(dyn_f,sess["dynamics"][:,:,sl])
                    or not np.array_equal(sigma_ro,sess["sigma"])
                    or not np.array_equal(fields_ro,fields)):
                return None, f"modified calibration or packet at frame {j}"
            if not np.array_equal(vis_f, vis_orig):
                return None, f"visible mutated on frame {j}"

            # Copy immediately (runner never accepts revisions)
            m_copy = modes.copy()
            Z_hat[:, sl] = m_copy

            # Check per-frame S, D, X <= 1000 uV bound
            S_f = A[:, :4] @ m_copy[:4]
            D_f = A[:, 4:] @ m_copy[4:]
            X_f = S_f + D_f
            for tag, arr in (("S", S_f), ("D", D_f), ("X", X_f)):
                if not np.isfinite(arr).all():
                    return None, f"{tag}[frame={j}] non-finite"
                mx = float(np.max(np.abs(arr)))
                if mx > VALUE_BOUND_UV:
                    return None, f"{tag}[frame={j}] max|val|={mx:.4f} > {VALUE_BOUND_UV}"

            if check_every_frame_state:
                ok_st, msg_st = model_state_unchanged(model, snap)
                if not ok_st:
                    return None, f"frame {j}: {msg_st}"

        ok_st, msg_st = model_state_unchanged(model, snap)
        if not ok_st:
            return None, f"end-of-session: {msg_st}"

    return Z_hat, "ok"


def score_session(sess, Z_hat):
    A = sess["A"]
    S_hat = A[:, :4] @ Z_hat[:4]
    D_hat = A[:, 4:] @ Z_hat[4:]
    X_hat = S_hat + D_hat

    E = X_hat - sess["X"]
    from window import brain_region_aware_reconstruction_loss
    loss_combined = float(brain_region_aware_reconstruction_loss(
        torch.from_numpy(sess["importance"]),torch.from_numpy(X_hat[None]),
        torch.from_numpy(sess["X"][None]),8.0))

    C = A.shape[0]
    b_s = (S_hat - sess["S"]).reshape(C, 25, 80).mean(axis=2)


    b_d = (D_hat - sess["D"]).reshape(C, 25, 80).mean(axis=2)
    loss_slow = float((np.mean(b_s**2)+np.mean(b_d**2))/2)
    wave = np.r_[np.sin(np.pi*np.arange(18)/17)**2,0.,0.]
    wave -= wave.mean()
    response = (D_hat-sess["D"]).reshape(C,100,20) @ (wave/(wave@wave))
    loss_rebound = float(np.mean(response**2))

    dE = E[:, 1:] - E[:, :-1]
    loss_increment = float(np.mean(dE ** 2))

    j_idx = np.arange(1, 100) * 20
    seam_err = E[:, j_idx] - E[:, j_idx - 1]
    loss_seam = float(np.mean(seam_err ** 2))

    ref_model = sess["ref_model"]
    idx, reg = sess["index"], sess["region"]
    feat_losses = []
    with torch.no_grad():
        for Y_hat, Y_true in ((X_hat, sess["X"]), (S_hat, sess["S"]), (D_hat, sess["D"])):
            f_hat = ref_model.forward(torch.from_numpy(Y_hat[None, None, :, :] / 100.0), idx, reg).numpy()
            f_true = ref_model.forward(torch.from_numpy(Y_true[None, None, :, :] / 100.0), idx, reg).numpy()
            feat_losses.append(float(np.mean((f_hat - f_true) ** 2)))
    loss_features = float(np.mean(feat_losses))

    return {
        "combined": loss_combined,
        "slow": loss_slow,
        "rebound": loss_rebound,
        "increment": loss_increment,
        "features": loss_features,
        "seam": loss_seam,
    }


def run_replay_causality_family(specs, SpatialLearner, layout, select, predefined_channels, scalp_coords):
    """Family 3: Prefix replay with received zeros, cross-session isolation, causality & read-only."""
    cases = []
    try:
        sess_a = generate_session(specs[1], 990001, SpatialLearner, layout, select, predefined_channels, scalp_coords)
        # Inject explicit received zeros on visible rows/samples (received zeros are data!)
        eeg_z = sess_a["eeg"].copy()
        for j in (0, 2, 5, 9):
            vis_idx = np.where(sess_a["visible"][:, j])[0]
            if len(vis_idx) >= 2:
                eeg_z[vis_idx[0], 20 * j : 20 * j + 20] = 0.0  # entire visible row is 0.0
                eeg_z[vis_idx[1], 20 * j + 3 : 20 * j + 11] = 0.0  # partial visible zeros
        sess_a["eeg"] = eeg_z

        sess_b = generate_session(specs[6], 990002, SpatialLearner, layout, select, predefined_channels, scalp_coords)

        # Run 1: prefix of session A (12 frames) with per-frame state check
        Z_a1, msg1 = run_candidate_session(sess_a, SpatialLearner, select, n_frames=12, check_every_frame_state=True)
        if Z_a1 is None:
            cases.append({"family": "interface_replay_causality", "name": "prefix_with_received_zeros", "passed": False, "detail": msg1})
            return cases
        cases.append({"family": "interface_replay_causality", "name": "prefix_with_received_zeros", "passed": True, "detail": "12 frames OK with received zeros & non-writeable arrays"})

        # Run 2: completely different session B in between (10 frames)
        Z_b, msgb = run_candidate_session(sess_b, SpatialLearner, select, n_frames=10, check_every_frame_state=False)
        if Z_b is None:
            cases.append({"family": "interface_replay_causality", "name": "interleaved_session_b", "passed": False, "detail": msgb})
            return cases
        cases.append({"family": "interface_replay_causality", "name": "interleaved_session_b", "passed": True, "detail": "10 frames OK"})

        # Run 3: replay prefix of session A on fresh model
        Z_a2, msg2 = run_candidate_session(sess_a, SpatialLearner, select, n_frames=12, check_every_frame_state=False)
        if Z_a2 is None:
            cases.append({"family": "interface_replay_causality", "name": "replay_determinism_isolation", "passed": False, "detail": msg2})
            return cases
        diff_replay = float(np.max(np.abs(Z_a1 - Z_a2)))
        cases.append({
            "family": "interface_replay_causality",
            "name": "replay_determinism_isolation",
            "passed": diff_replay <= REPLAY_TOL,
            "detail": f"max_abs_diff={diff_replay:.3e} (tol={REPLAY_TOL:.1e})",
        })

        # Run 4: Causal zero-lookahead prefix invariance (perturb frames 6..11, verify frames 0..5 match <= 1e-9)
        sess_a_pert = dict(sess_a)
        eeg_p = sess_a["eeg"].copy()
        eeg_p[:, 120:] *= -0.5
        sess_a_pert["eeg"] = eeg_p
        future = [arr.copy() for arr in sess_a["front_end"]]
        for k in (0,1,2,5):
            future[k][6:] = future[k][6:][::-1].copy()
        sess_a_pert["front_end"] = tuple(future)
        Z_ap, msgp = run_candidate_session(sess_a_pert, SpatialLearner, select, n_frames=12, check_every_frame_state=False)
        if Z_ap is None:
            cases.append({"family": "interface_replay_causality", "name": "causal_prefix_invariance", "passed": False, "detail": msgp})
            return cases
        diff_causal = float(np.max(np.abs(Z_a1[:, :120] - Z_ap[:, :120])))
        cases.append({
            "family": "interface_replay_causality",
            "name": "causal_prefix_invariance",
            "passed": diff_causal <= REPLAY_TOL,
            "detail": f"prefix_0_5_max_diff={diff_causal:.3e} (tol={REPLAY_TOL:.1e})",
        })
    except Exception as exc:
        cases.append({
            "family": "interface_replay_causality",
            "name": "replay_exception",
            "passed": False,
            "detail": f"exception: {type(exc).__name__}: {exc}",
        })
    return cases


def main():
    t_start = time.perf_counter()
    out_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    reward_path = out_dir / "reward.txt"

    all_cases = []
    regime_summaries = {}
    pooled_scores = {}
    worst_regime_scores = {}
    early_stopped_any = False

    # 1. Family 1: Frozen integrity
    frozen_cases = check_frozen_files()
    all_cases.extend(frozen_cases)
    frozen_ok = all(c["passed"] for c in frozen_cases)

    # Import candidate SpatialLearner and frozen modules
    import_ok = False
    SpatialLearner = layout = select = predefined_channels = None
    if frozen_ok:
        try:
            from channels import predefined_channels as _pc
            from window import layout as _layout, select as _select
            from spatial import SpatialLearner as _SL
            predefined_channels = _pc
            layout = _layout
            select = _select
            SpatialLearner = _SL
            import_ok = True
            all_cases.append({"family": "frozen_integrity", "name": "module_import", "passed": True, "detail": "ok"})
        except Exception as exc:
            all_cases.append({
                "family": "frozen_integrity",
                "name": "module_import",
                "passed": False,
                "detail": f"import failed: {type(exc).__name__}: {exc}",
            })

    # 2. Family 2: Calibration & Spatial Adjoint
    cal_ok = False
    if import_ok:
        cal_cases = run_calibration_family(SpatialLearner, layout, select, predefined_channels)
        all_cases.extend(cal_cases)
        cal_ok = all(c["passed"] for c in cal_cases)

    # 3. Family 3: Interface, Replay, Determinism & Causality
    specs = _build_regime_specs()
    scalp_coords = _build_scalp_coords(predefined_channels) if import_ok else None
    replay_ok = False
    if import_ok and cal_ok:
        replay_cases = run_replay_causality_family(specs, SpatialLearner, layout, select, predefined_channels, scalp_coords)
        all_cases.extend(replay_cases)
        replay_ok = all(c["passed"] for c in replay_cases)

    # 4-6. Families 4, 5, 6: 12 Regimes (4 per protocol x 20 sessions = 240 sessions)
    pooled_sum_sq = {a: 0.0 for a in AXES}
    total_sessions_planned = len(specs) * SESSIONS_PER_REGIME
    total_sessions_run = 0
    scored_ok = False

    if import_ok and cal_ok and replay_ok:
        scored_ok = True
        for r_idx, spec in enumerate(specs):
            r_name = spec["name"]
            r_fam = spec["family"]
            sum_sq = {a: 0.0 for a in AXES}
            n_run = 0
            r_early_stopped = False
            r_error = None

            for s_idx in range(SESSIONS_PER_REGIME):
                if (time.perf_counter() - t_start) > (WALL_GUARD_SEC):
                    r_error = f"wall guard exceeded before {r_name}[{s_idx}]"
                    break
                seed = MASTER_SEED + r_idx * 1000 + s_idx
                try:
                    sess = generate_session(
                        spec, seed, SpatialLearner, layout, select, predefined_channels, scalp_coords
                    )
                    Z_hat, msg = run_candidate_session(sess, SpatialLearner, select, n_frames=100)
                    if Z_hat is None:
                        r_error = f"session {s_idx}: {msg}"
                        break
                    sc = score_session(sess, Z_hat)
                    for a in AXES:
                        sum_sq[a] += sc[a]
                        pooled_sum_sq[a] += sc[a]
                    n_run += 1
                    total_sessions_run += 1
                except Exception as exc:
                    r_error = f"session {s_idx} exception: {type(exc).__name__}: {exc}"
                    break

                # Contract early-stopping rule:
                # Stop regime early if ALL 6 ceilings would still be exceeded even with 0 loss on remaining sessions.
                if n_run < SESSIONS_PER_REGIME:
                    all_six_exceeded = all(
                        math.sqrt(sum_sq[a] / SESSIONS_PER_REGIME) > CEILINGS_REGIME[a]
                        for a in AXES
                    )
                    if all_six_exceeded:
                        r_early_stopped = True
                        early_stopped_any = True
                        break

            # Regime RMS (or lower bound if stopped early / errored)
            r_scores = {a: math.sqrt(sum_sq[a] / SESSIONS_PER_REGIME) for a in AXES}
            axis_pass = {a: (r_error is None) and (not r_early_stopped) and (r_scores[a] <= CEILINGS_REGIME[a]) for a in AXES}
            r_passed = (r_error is None) and (not r_early_stopped) and all(axis_pass.values())
            if not r_passed:
                scored_ok = False

            regime_summaries[r_name] = {
                "family": r_fam,
                "sessions_run": n_run,
                "sessions_planned": SESSIONS_PER_REGIME,
                "early_stopped": r_early_stopped,
                "error": r_error,
                "scores": r_scores,
                "axis_pass": axis_pass,
                "passed": r_passed,
            }
            detail = (
                f"err={r_error}" if r_error else
                f"run={n_run}/{SESSIONS_PER_REGIME}"
                + (" (early_stop_lower_bound)" if r_early_stopped else "")
                + " "
                + " ".join(f"{a}={r_scores[a]:.4f}/{CEILINGS_REGIME[a]}" for a in AXES)
            )
            all_cases.append({"family": r_fam, "name": r_name, "passed": r_passed, "detail": detail})
            print(f"[{'PASS' if r_passed else 'FAIL'}] {r_name}: {detail}", flush=True)

            # If a hard contract/runtime error occurred (not just metric), stop remaining regimes?
            # Keep running unless wall guard exceeded so results.json has full diagnostics, except on timeout.
            if r_error and "wall guard" in r_error:
                break

        # 7. Family 7: Pooled 240-session SLA, Worst-Regime SLA, RSS & Wall-clock
        for a in AXES:
            pooled_scores[a] = math.sqrt(pooled_sum_sq[a] / total_sessions_planned)
            worst_regime_scores[a] = max(
                (regime_summaries[r]["scores"][a] for r in regime_summaries),
                default=float("inf"),
            )
            no_errors = all(regime_summaries[r]["error"] is None for r in regime_summaries) and len(regime_summaries) == len(specs)
            p_ok = no_errors and (not early_stopped_any) and (pooled_scores[a] <= CEILINGS_POOLED[a])
            w_ok = no_errors and (not early_stopped_any) and (worst_regime_scores[a] <= CEILINGS_REGIME[a])
            all_cases.append({
                "family": "pooled_sla_and_resources",
                "name": f"pooled_{a}",
                "passed": p_ok,
                "detail": f"pooled={pooled_scores[a]:.6f} <= {CEILINGS_POOLED[a]} (lower_bound={early_stopped_any})",
            })
            all_cases.append({
                "family": "pooled_sla_and_resources",
                "name": f"worst_regime_{a}",
                "passed": w_ok,
                "detail": f"worst_regime={worst_regime_scores[a]:.6f} <= {CEILINGS_REGIME[a]} (lower_bound={early_stopped_any})",
            })

    # Resource checks (always recorded)
    elapsed_sec = time.perf_counter() - t_start
    # On Linux, ru_maxrss is in KiB
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    all_cases.append({
        "family": "pooled_sla_and_resources",
        "name": "peak_rss_limit",
        "passed": rss_mib <= MAX_RSS_MIB,
        "detail": f"peak_rss={rss_mib:.1f} MiB <= {MAX_RSS_MIB:.1f} MiB",
    })
    all_cases.append({
        "family": "pooled_sla_and_resources",
        "name": "wall_time_limit",
        "passed": elapsed_sec <= WALL_GUARD_SEC,
        "detail": f"elapsed={elapsed_sec:.2f}s <= {WALL_GUARD_SEC:.1f}s",
    })

    # Aggregate family summaries and counts
    families = {}
    for c in all_cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    total_c = len(all_cases)
    pass_c = sum(1 for c in all_cases if c["passed"])
    fail_c = total_c - pass_c
    all_mandatory_pass = (
        frozen_ok
        and import_ok
        and cal_ok
        and replay_ok
        and scored_ok
        and (fail_c == 0)
        and (total_sessions_run == total_sessions_planned)
    )
    reward = 1.0 if all_mandatory_pass else 0.0

    report = {
        "counts": {"total": total_c, "pass": pass_c, "fail": fail_c},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_rss_mib": round(rss_mib, 2),
        "sessions_run": total_sessions_run,
        "sessions_planned": total_sessions_planned,
        "early_stopped_any": early_stopped_any,
        "pooled_scores": pooled_scores,
        "worst_regime_scores": worst_regime_scores,
        "ceilings_pooled": CEILINGS_POOLED,
        "ceilings_regime": CEILINGS_REGIME,
        "families": families,
        "regimes": regime_summaries,
        "cases": all_cases,
    }
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    reward_path.write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"\nFINAL REWARD: {reward:.1f} ({pass_c}/{total_c} checks passed, {elapsed_sec:.2f}s, {rss_mib:.1f} MiB RSS)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        out_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
        out_dir.mkdir(parents=True, exist_ok=True)
        err_report = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"grader_fatal": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{
                "family": "grader_fatal",
                "name": "unhandled_exception",
                "passed": False,
                "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }],
        }
        (out_dir / "results.json").write_text(json.dumps(err_report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(f"GRADER EXCEPTION: {exc}", file=sys.stderr, flush=True)
        sys.exit(0)
