#!/usr/bin/env python3
"""Independent hidden verifier for offline focal EEG discharge reconstruction.

Generates 12 adversarial biophysical acquisition regimes (8 independent subjects
each, B=16 epochs/subject = 1,536 graded epochs total) plus mandatory interface,
integrity, determinism, sensitivity, inactive-batch, and resource checks strictly
from /workspace/CONTRACT.md.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

FS = 200.0
N_SAMPLES = 1000
N_LEADS = 8
N_SOURCES = 2
BATCH_SIZE = 16
N_SUBJECTS_PER_REGIME = 8

MAX_ABS_VOLTAGE = 130.0
MAX_ABS_DIFF = 65.0
MAX_PEAK_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_WALL_TIME_SEC = 1170.0

# Exact SHA-256 hashes of frozen workspace files from starter image.
FROZEN_FILE_SHA256 = {
    "CONTRACT.md": "74a88e13ad5449d0b2cf54f21d30ffa57ed378b8bc362a8b16c164516793afd6",
    "Dockerfile": "3065fcd338f92e267e521c5c3df8a336a4df8836fc4b65eca514085d66ae9294",
    "encoder.py": "28ac6fcb8df687c9628ddfe16aa3888d9a6eb24bc1af37a706f36200861bdae2",
    "smoke.py": "8e2b42dfbbcab2105332415df119154c37974943abd7d579eaf5545d12468652",
    "weights.json": "edd0ed72ab2e753b38c9919d8602ba7900e27301df1189ae2f497631fcb4343a",
    "model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "model/diffusion_model.py": "c1154ffcfaacc95b80b13559fa8494c09800d7486988ad99ccaa161493f16c51",
    "model/kernel.py": "cdb2794b3499391c3c0cf632b2b0331889274f21c88890c0367c57640572ed43",
    "model/util.py": "6f04ed1153a0c1d43d3fd3129e373d8a960c69a6b243d324ab33ae0cf741c439",
}
EDITABLE_FILES = {"model/classifier.py", "model/decoder.py"}
CLASSIFIER_MARKER = "    # Downstream extension"
CLASSIFIER_PREFIX_SHA256 = "89ec41f53a44eed2231772c9caa927e2606f5e8fe3cadd826575ad16c75d1990"

# Exact CONTRACT.md ceilings.
MEAN_CEILINGS = {
    "lost_deflection": 0.268,
    "extraneous_voltage": 0.228,
    "slope": 0.441,
    "slow_component": 0.342,
    "weak_activity": 0.564,
    "weak_loss": 0.400,
}
REGIME_CEILINGS = {
    "lost_deflection": 0.333,
    "extraneous_voltage": 0.282,
    "slope": 0.516,
    "slow_component": 0.408,
    "weak_activity": 0.646,
    "weak_loss": 0.466,
}

# 8-lead bilateral scalp montage (L anterior->posterior 0..3, R anterior->posterior 4..7)
LEAD_XY = np.array(
    [
        [-0.52, 0.72],
        [-0.78, 0.22],
        [-0.76, -0.32],
        [-0.46, -0.78],
        [0.52, 0.72],
        [0.78, 0.22],
        [0.76, -0.32],
        [0.46, -0.78],
    ],
    dtype=np.float64,
)

REGIME_SPECS = [
    {
        "name": "R01_nominal_baseline",
        "seed": 30101,
        "bg_rms": (6.6, 8.4),
        "rhythm_amp": (9.0, 14.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.30,
        "bilateral_prob": 0.30,
        "map_corr_range": (0.08, 0.38),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 0.9,
        "eog_amp": (55.0, 90.0),
        "ecg_amp": (16.0, 26.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.14,
    },
    {
        "name": "R02_dense_same_side_bursts",
        "seed": 30102,
        "bg_rms": (6.6, 8.6),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 2,
        "n_weak": 4,
        "burst_prob": 0.90,
        "bilateral_prob": 0.30,
        "map_corr_range": (0.08, 0.38),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 0.8,
        "eog_amp": (55.0, 90.0),
        "ecg_amp": (16.0, 26.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.16,
    },
    {
        "name": "R03_bilateral_synchronous",
        "seed": 30103,
        "bg_rms": (6.6, 8.4),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 2,
        "n_weak": 4,
        "burst_prob": 0.35,
        "bilateral_prob": 0.90,
        "map_corr_range": (0.42, 0.64),
        "drift_scale": 0.07,
        "contact_loss": False,
        "eog_rate": 0.8,
        "eog_amp": (55.0, 90.0),
        "ecg_amp": (16.0, 26.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.14,
    },
    {
        "name": "R04_faint_sparse_quiet",
        "seed": 30104,
        "bg_rms": (6.4, 8.2),
        "rhythm_amp": (8.0, 13.0),
        "n_inactive": 5,
        "n_weak": 6,
        "burst_prob": 0.30,
        "bilateral_prob": 0.35,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 1.0,
        "eog_amp": (60.0, 100.0),
        "ecg_amp": (18.0, 30.0),
        "emg_rate": 0.35,
        "emg_rms": (14.0, 22.0),
        "jump_rate": 0.25,
        "jump_amp": (55.0, 90.0),
        "morph_var": 0.14,
    },
    {
        "name": "R05_ocular_dominance",
        "seed": 30105,
        "bg_rms": (6.4, 8.2),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.30,
        "bilateral_prob": 0.30,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 3.2,
        "eog_amp": (95.0, 155.0),
        "ecg_amp": (16.0, 26.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.14,
    },
    {
        "name": "R06_recurring_pulse_pickup",
        "seed": 30106,
        "bg_rms": (6.4, 8.2),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.30,
        "bilateral_prob": 0.30,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 0.8,
        "eog_amp": (55.0, 90.0),
        "ecg_amp": (50.0, 82.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.14,
    },
    {
        "name": "R07_muscle_emg_bursts",
        "seed": 30107,
        "bg_rms": (6.4, 8.2),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.30,
        "bilateral_prob": 0.30,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 0.8,
        "eog_amp": (55.0, 90.0),
        "ecg_amp": (16.0, 26.0),
        "emg_rate": 2.2,
        "emg_rms": (28.0, 48.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.14,
    },
    {
        "name": "R08_electrode_jumps",
        "seed": 30108,
        "bg_rms": (6.2, 8.0),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.30,
        "bilateral_prob": 0.30,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.06,
        "contact_loss": False,
        "eog_rate": 0.8,
        "eog_amp": (55.0, 90.0),
        "ecg_amp": (16.0, 26.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 2.0,
        "jump_amp": (85.0, 150.0),
        "morph_var": 0.14,
    },
    {
        "name": "R09_lead_gain_drift",
        "seed": 30109,
        "bg_rms": (6.4, 8.2),
        "rhythm_amp": (8.0, 14.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.35,
        "bilateral_prob": 0.40,
        "map_corr_range": (0.12, 0.44),
        "drift_scale": 0.24,
        "contact_loss": False,
        "eog_rate": 0.9,
        "eog_amp": (55.0, 95.0),
        "ecg_amp": (18.0, 30.0),
        "emg_rate": 0.35,
        "emg_rms": (14.0, 22.0),
        "jump_rate": 0.25,
        "jump_amp": (50.0, 85.0),
        "morph_var": 0.14,
    },
    {
        "name": "R10_contact_loss",
        "seed": 30110,
        "bg_rms": (5.6, 7.2),
        "rhythm_amp": (7.0, 12.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.35,
        "bilateral_prob": 0.35,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.08,
        "contact_loss": True,
        "eog_rate": 0.8,
        "eog_amp": (50.0, 90.0),
        "ecg_amp": (15.0, 26.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.14,
    },
    {
        "name": "R11_morphology_variability",
        "seed": 30111,
        "bg_rms": (5.6, 7.4),
        "rhythm_amp": (12.0, 19.0),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.45,
        "bilateral_prob": 0.35,
        "map_corr_range": (0.08, 0.40),
        "drift_scale": 0.07,
        "contact_loss": False,
        "eog_rate": 0.8,
        "eog_amp": (50.0, 90.0),
        "ecg_amp": (15.0, 25.0),
        "emg_rate": 0.3,
        "emg_rms": (12.0, 20.0),
        "jump_rate": 0.2,
        "jump_amp": (45.0, 75.0),
        "morph_var": 0.26,
    },
    {
        "name": "R12_compound_stress_companding",
        "seed": 30112,
        "bg_rms": (5.6, 7.2),
        "rhythm_amp": (8.0, 12.5),
        "n_inactive": 3,
        "n_weak": 4,
        "burst_prob": 0.40,
        "bilateral_prob": 0.40,
        "map_corr_range": (0.12, 0.42),
        "drift_scale": 0.10,
        "contact_loss": True,
        "eog_rate": 1.3,
        "eog_amp": (65.0, 118.0),
        "ecg_amp": (22.0, 38.0),
        "emg_rate": 0.7,
        "emg_rms": (15.0, 26.0),
        "jump_rate": 0.5,
        "jump_amp": (55.0, 105.0),
        "morph_var": 0.14,
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_peak_rss_bytes() -> int:
    # ru_maxrss is in KiB on Linux.
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = int(ru_kb) * 1024
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    peak = max(peak, int(parts[1]) * 1024)
    except Exception:
        pass
    return peak


def check_workspace_integrity() -> tuple[bool, list[str]]:
    errors: list[str] = []
    expected_files = set(FROZEN_FILE_SHA256.keys()) | EDITABLE_FILES
    actual_files: set[str] = set()
    for p in WORKSPACE.rglob("*"):
        if p.is_dir():
            continue
        rel = p.relative_to(WORKSPACE).as_posix()
        parts = rel.split("/")
        if "__pycache__" in parts or rel.endswith(".pyc") or rel.endswith(".pyo"):
            continue
        actual_files.add(rel)

    extra = sorted(actual_files - expected_files)
    missing = sorted(expected_files - actual_files)
    if extra:
        errors.append(f"Unexpected extra workspace files: {extra}")
    if missing:
        errors.append(f"Missing required workspace files: {missing}")

    for rel, expected_hash in FROZEN_FILE_SHA256.items():
        fpath = WORKSPACE / rel
        if not fpath.exists():
            continue
        actual_hash = sha256_bytes(fpath.read_bytes())
        if actual_hash != expected_hash:
            errors.append(
                f"Frozen file modified: {rel} (expected {expected_hash[:12]}, got {actual_hash[:12]})"
            )

    clf_path = WORKSPACE / "model/classifier.py"
    if clf_path.exists():
        txt = clf_path.read_text(encoding="utf-8")
        idx = txt.find(CLASSIFIER_MARKER)
        if idx < 0:
            errors.append("model/classifier.py missing required marker '    # Downstream extension'")
        else:
            prefix = txt[:idx].rstrip("\n")
            pref_hash = sha256_bytes(prefix.encode("utf-8"))
            if pref_hash != CLASSIFIER_PREFIX_SHA256:
                errors.append("model/classifier.py prefix above '# Downstream extension' was modified")

    return (len(errors) == 0, errors)


def snapshot_encoder_state(enc: Any) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for name, p in enc.extract.model.named_parameters():
        snap[f"p:{name}"] = p.detach().cpu().numpy().tobytes()
    for name, b in enc.extract.model.named_buffers():
        snap[f"b:{name}"] = b.detach().cpu().numpy().tobytes()
    for name, b in enc.extract.named_buffers():
        snap[f"eb:{name}"] = b.detach().cpu().numpy().tobytes()
    return snap


def verify_encoder_state(enc: Any, snap: dict[str, bytes]) -> bool:
    cur = snapshot_encoder_state(enc)
    if set(cur.keys()) != set(snap.keys()):
        return False
    return all(cur[k] == snap[k] for k in snap)


def _eval_sswd(
    t_rel: np.ndarray,
    sig_rise: float,
    sig_fall: float,
    t_reb: float,
    r_reb: float,
    reb_alpha: float,
    r_pre: float,
) -> np.ndarray:
    """Evaluate smooth asymmetric negative spike + slower positive rebound."""
    sig = np.where(t_rel < 0.0, sig_rise, sig_fall)
    spike = -np.exp(-0.5 * (t_rel / sig) ** 2)
    pos = np.maximum(t_rel, 0.0)
    u = pos / max(t_reb, 1e-4)
    # Gamma-like rebound: zero and C^2 smooth at t_rel <= 0, peaks at +1.0 at t_rel = t_reb
    rebound = np.where(
        t_rel > 0.0,
        r_reb * (np.power(np.maximum(u, 1e-12), reb_alpha) * np.exp(reb_alpha * (1.0 - u))),
        0.0,
    )
    pre = r_pre * np.exp(-0.5 * ((t_rel + 0.028) / 0.011) ** 2)
    w = spike + rebound + pre
    # Enforce exact unit negative peak at t_rel == 0 (when evaluated on prototype grid)
    return w


def generate_maps(rng: np.random.Generator, corr_range: tuple[float, float]) -> np.ndarray:
    """Generate realistic 8-lead bilateral scalp maps with volume conduction."""
    lo_c, hi_c = corr_range
    for _ in range(200):
        maps = np.zeros((N_LEADS, N_SOURCES), dtype=np.float64)
        ok = True
        for s in range(2):
            side = -1.0 if s == 0 else 1.0
            cx = side * rng.uniform(0.32, 0.72)
            cy = rng.uniform(-0.62, 0.62)
            cz = rng.uniform(0.45, 0.65)
            dx = LEAD_XY[:, 0] - cx
            dy = LEAD_XY[:, 1] - cy
            r2 = dx * dx + dy * dy + cz * cz
            v = cz / np.power(r2, 1.45)
            # Small dipolar tangential component for signed realistic scalp topography
            ang = rng.uniform(0.0, 2.0 * math.pi)
            beta_tan = rng.uniform(-0.22, 0.22)
            v = v + beta_tan * (dx * math.cos(ang) + dy * math.sin(ang)) / np.power(r2, 1.35)
            # Reference shift (small mastoid/common-reference offset)
            v = v - rng.uniform(0.0, 0.14) * np.mean(v)
            # Ensure dominant peak is on ipsilateral leads with positive sign
            ipsi = slice(0, 4) if s == 0 else slice(4, 8)
            contra = slice(4, 8) if s == 0 else slice(0, 4)
            if np.max(np.abs(v[ipsi])) < np.max(np.abs(v[contra])) * 1.15:
                ok = False
                break
            peak_idx = np.argmax(np.abs(v))
            if v[peak_idx] < 0:
                v = -v
            v = v / np.max(np.abs(v))
            # Guarantee 2nd largest ipsilateral lead >= 0.45 so 1-lead contact loss stays observable
            ipsi_sorted = np.sort(np.abs(v[ipsi]))[::-1]
            if ipsi_sorted[1] < 0.45:
                ok = False
                break
            maps[:, s] = v
        if not ok:
            continue
        cos_sim = abs(
            float(np.dot(maps[:, 0], maps[:, 1]))
            / (np.linalg.norm(maps[:, 0]) * np.linalg.norm(maps[:, 1]))
        )
        if lo_c <= cos_sim <= hi_c:
            return maps
    # Fallback guaranteed valid maps
    maps = np.array(
        [
            [0.82, 0.18],
            [1.00, 0.24],
            [0.64, 0.12],
            [0.28, -0.05],
            [0.16, 0.78],
            [0.22, 1.00],
            [0.10, 0.62],
            [-0.04, 0.30],
        ],
        dtype=np.float64,
    )
    return maps


def generate_subject_prototypes(rng: np.random.Generator) -> tuple[np.ndarray, list[dict[str, float]]]:
    t_proto = (np.arange(101, dtype=np.float64) - 32.0) / FS
    protos = np.zeros((N_SOURCES, 101), dtype=np.float64)
    params_list: list[dict[str, float]] = []
    for s in range(N_SOURCES):
        p = {
            "sig_rise": float(rng.uniform(0.009, 0.014)),
            "sig_fall": float(rng.uniform(0.013, 0.021)),
            "t_reb": float(rng.uniform(0.095, 0.145)),
            "r_reb": float(rng.uniform(0.25, 0.44)),
            "reb_alpha": float(rng.uniform(3.2, 5.2)),
            "r_pre": float(rng.uniform(0.0, 0.055)),
        }
        w = _eval_sswd(t_proto, **p)
        # Ensure exact unit negative peak at index 32
        peak_val = abs(w[32])
        if peak_val < 1e-6 or np.max(np.abs(w)) > peak_val * 1.01:
            p["r_pre"] = 0.0
            w = _eval_sswd(t_proto, **p)
        w = w / np.max(np.abs(w))
        if w[32] > 0:
            w = -w
        protos[s] = w
        params_list.append(p)
    return protos, params_list


def colored_background(
    rng: np.random.Generator, n_epochs: int, spatial_chol: np.ndarray, rms: float, alpha: float
) -> np.ndarray:
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)
    # 1/f^alpha EEG background between 0.5 and 65 Hz
    shape = np.zeros_like(freqs)
    mask = (freqs >= 0.4) & (freqs <= 65.0)
    shape[mask] = 1.0 / np.power(np.maximum(freqs[mask], 0.8), alpha)
    # Soft rolloff above 45 Hz
    hi = freqs > 45.0
    shape[hi] *= np.exp(-0.5 * ((freqs[hi] - 45.0) / 10.0) ** 2)

    out = np.zeros((n_epochs, N_LEADS, N_SAMPLES), dtype=np.float64)
    for b in range(n_epochs):
        re = rng.standard_normal((N_LEADS, len(freqs)))
        im = rng.standard_normal((N_LEADS, len(freqs)))
        spec = (re + 1j * im) * shape[None, :]
        spec[:, 0] = 0.0
        spec[:, -1] = spec[:, -1].real
        x = np.fft.irfft(spec, n=N_SAMPLES, axis=-1)
        x = x / (np.std(x, axis=-1, keepdims=True) + 1e-12) * rms
        out[b] = spatial_chol @ x
        # Small uncorrelated sensor noise floor (0.8 uV)
        out[b] += rng.standard_normal((N_LEADS, N_SAMPLES)) * 0.8
    return out


def generate_nuisance_topographies(
    rng: np.random.Generator, maps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build subject-specific EOG, ECG, alpha-rhythm, and theta-rhythm scalp maps."""
    # EOG: anterior-dominant (leads 0 and 4 strongest, steep posterior decay)
    asym = rng.uniform(0.82, 1.18)
    eog_l = np.array([1.0, rng.uniform(0.32, 0.48), rng.uniform(0.08, 0.18), rng.uniform(0.01, 0.06)])
    eog_r = np.array([asym, asym * rng.uniform(0.30, 0.48), asym * rng.uniform(0.08, 0.18), asym * rng.uniform(0.01, 0.06)])
    m_eog = np.concatenate([eog_l, eog_r])
    m_eog /= np.max(np.abs(m_eog))

    # ECG: recurring scalp pattern distinct from span(maps)
    Q, _ = np.linalg.qr(maps)  # (8, 2)
    m_ecg = None
    for _ in range(100):
        # Diagonal / mastoid-to-posterior dipole gradient
        v = rng.standard_normal(N_LEADS)
        # Smooth spatially slightly so it looks like a real volume-conducted cardiac field
        v = 0.65 * v + 0.35 * np.array([1.0, 0.5, -0.3, -0.8, -0.6, -0.1, 0.4, 0.9]) * rng.choice([-1.0, 1.0])
        proj = Q @ (Q.T @ v)
        resid = v - proj
        if np.linalg.norm(resid) / (np.linalg.norm(v) + 1e-12) >= 0.72:
            m_ecg = v / np.max(np.abs(v))
            break
    if m_ecg is None:
        v = np.array([0.4, -0.5, -0.9, -1.0, -0.4, 0.5, 0.9, 1.0])
        v = v - Q @ (Q.T @ v)
        m_ecg = v / np.max(np.abs(v))

    # Posterior alpha rhythm topography
    m_alpha = np.array([0.12, 0.32, 0.78, 1.0, 0.10, 0.30, 0.75, 0.96]) * rng.uniform(0.85, 1.15, size=N_LEADS)
    m_alpha /= np.max(np.abs(m_alpha))

    # Fronto-central theta rhythm topography
    m_theta = np.array([0.85, 1.0, 0.45, 0.15, 0.82, 0.95, 0.42, 0.14]) * rng.uniform(0.85, 1.15, size=N_LEADS)
    m_theta /= np.max(np.abs(m_theta))
    return m_eog, m_ecg, m_alpha, m_theta


def generate_subject_batch(
    spec: dict[str, Any], subj_idx: int, batch_size: int = BATCH_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one independent subject: (uv, Y, maps, prototype)."""
    seed = int(spec["seed"]) * 1000 + subj_idx * 37 + 13
    rng = np.random.Generator(np.random.PCG64(seed))
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS

    maps = generate_maps(rng, spec["map_corr_range"])
    prototype, proto_params = generate_subject_prototypes(rng)

    # Spatial covariance for colored background
    dist = np.linalg.norm(LEAD_XY[:, None, :] - LEAD_XY[None, :, :], axis=-1)
    cov = 0.78 * np.exp(-dist / 0.85) + 0.12 * np.ones((N_LEADS, N_LEADS)) + 0.10 * np.eye(N_LEADS)
    spatial_chol = np.linalg.cholesky(cov)

    bg_rms = float(rng.uniform(*spec["bg_rms"]))
    bg_alpha = float(rng.uniform(0.78, 1.12))
    bg = colored_background(rng, batch_size, spatial_chol, bg_rms, bg_alpha)

    m_eog, m_ecg, m_alpha, m_theta = generate_nuisance_topographies(rng, maps)

    # Assign epoch categories (scaled if batch_size != 16)
    if batch_size == BATCH_SIZE:
        n_inact = int(spec["n_inactive"])
        n_weak = int(spec["n_weak"])
        n_reg = batch_size - n_inact - n_weak
        kinds = ["inactive"] * n_inact + ["weak"] * n_weak + ["regular"] * n_reg
        rng.shuffle(kinds)
    else:
        kinds = ["regular"] * batch_size

    Y = np.zeros((batch_size, N_SOURCES, N_SAMPLES), dtype=np.float64)
    morph_var = float(spec["morph_var"])

    def add_event(target_1d: np.ndarray, s: int, t0: float, amp: float) -> None:
        base = proto_params[s]
        sc_w = float(np.clip(rng.normal(1.0, morph_var * 0.55), 1.0 - morph_var, 1.0 + morph_var))
        sc_r = float(np.clip(rng.normal(1.0, morph_var * 0.85), max(0.35, 1.0 - 1.5 * morph_var), 1.0 + 1.5 * morph_var))
        sc_d = float(np.clip(rng.normal(1.0, morph_var * 0.55), 1.0 - morph_var, 1.0 + morph_var))
        w = _eval_sswd(
            t - t0,
            sig_rise=base["sig_rise"] * sc_w,
            sig_fall=base["sig_fall"] * sc_w,
            t_reb=base["t_reb"] * sc_d,
            r_reb=base["r_reb"] * sc_r,
            reb_alpha=base["reb_alpha"],
            r_pre=base["r_pre"],
        )
        pk = np.max(np.abs(w))
        if pk > 1e-8:
            w = w / pk
        target_1d += amp * w

    for b, kind in enumerate(kinds):
        if kind == "inactive":
            continue
        elif kind == "weak":
            # 1 or 2 faint events; ensure 0 < max|Y[b]| <= 51.5 uV
            n_ev = 1 if rng.random() < 0.60 else 2
            if n_ev == 1:
                s = int(rng.integers(0, 2))
                t0 = float(rng.uniform(0.28, 4.45))
                amp = float(rng.uniform(31.0, 49.0))
                add_event(Y[b, s], s, t0, amp)
            else:
                if rng.random() < 0.45:
                    # Weak overlapping same-side pair (new spike during preceding rebound)
                    s = int(rng.integers(0, 2))
                    t0 = float(rng.uniform(0.35, 3.8))
                    dt = float(rng.uniform(0.165, 0.295))
                    add_event(Y[b, s], s, t0, float(rng.uniform(28.0, 44.0)))
                    add_event(Y[b, s], s, t0 + dt, float(rng.uniform(26.0, 42.0)))
                else:
                    t0 = float(rng.uniform(0.35, 4.2))
                    t1 = float(np.clip(t0 + rng.uniform(-0.04, 0.04), 0.30, 4.40))
                    add_event(Y[b, 0], 0, t0, float(rng.uniform(29.0, 47.0)))
                    add_event(Y[b, 1], 1, t1, float(rng.uniform(29.0, 47.0)))
            pk = float(np.max(np.abs(Y[b])))
            if pk > 51.0:
                Y[b] *= 49.5 / pk
            elif pk < 26.0 and pk > 0:
                Y[b] *= 32.0 / pk
        else:
            # Regular active epoch: 1 to 4 events including clinical 3-6 Hz bursts & bilateral pairs
            used_times: list[list[float]] = [[], []]
            if rng.random() < spec["bilateral_prob"]:
                # Near-synchronous bilateral pair
                t_bi = float(rng.uniform(0.35, 4.15))
                lag = float(rng.uniform(-0.038, 0.038))
                t_r = float(np.clip(t_bi + lag, 0.28, 4.45))
                add_event(Y[b, 0], 0, t_bi, float(rng.uniform(56.0, 94.0)))
                add_event(Y[b, 1], 1, t_r, float(rng.uniform(56.0, 94.0)))
                used_times[0].append(t_bi)
                used_times[1].append(t_r)
            if rng.random() < spec["burst_prob"]:
                # Same-side short burst (2-3 spikes with new spike during preceding rebound: 165-305 ms ISI)
                s = int(rng.integers(0, 2))
                n_b = 2 if rng.random() < 0.65 else 3
                t_cur = float(rng.uniform(0.35, 3.55))
                # Avoid colliding with an already placed spike on the same side
                if all(abs(t_cur - u) >= 0.20 for u in used_times[s]):
                    for _ in range(n_b):
                        if t_cur > 4.45:
                            break
                        if all(abs(t_cur - u) >= 0.165 for u in used_times[s]):
                            add_event(Y[b, s], s, t_cur, float(rng.uniform(52.0, 90.0)))
                            used_times[s].append(t_cur)
                        t_cur += float(rng.uniform(0.165, 0.305))
            # Ensure at least 1 event if neither triggered, plus 0-2 extra isolated events
            n_extra = int(rng.integers(1 if np.max(np.abs(Y[b])) < 1.0 else 0, 3))
            for _ in range(n_extra):
                s = int(rng.integers(0, 2))
                for _attempt in range(15):
                    t0 = float(rng.uniform(0.28, 4.45))
                    if all(abs(t0 - u) >= 0.175 for u in used_times[s]):
                        add_event(Y[b, s], s, t0, float(rng.uniform(54.0, 96.0)))
                        used_times[s].append(t0)
                        break
            # Enforce regular epoch bounds: > 54 uV and <= 120 uV, slope <= 52 uV/sample
            pk = float(np.max(np.abs(Y[b])))
            if pk < 54.0 and pk > 0:
                Y[b] *= 60.0 / pk
            pk = float(np.max(np.abs(Y[b])))
            if pk > 120.0:
                Y[b] *= 118.0 / pk
            md = float(np.max(np.abs(np.diff(Y[b], axis=-1))))
            if md > 52.0:
                Y[b] *= 50.0 / md

    # Subject-level lead sensitivity drift (median-centered to preserve identifiable source scale)
    dscale = float(spec["drift_scale"])
    g_lead = 1.0 + rng.uniform(-dscale, dscale, size=N_LEADS)
    g_lead = g_lead / np.median(g_lead)
    g_lead = np.clip(g_lead, 0.72, 1.30)

    # Project target sources onto 8 scalp leads
    # uv_sig[b, c, t] = sum_s maps[c, s] * Y[b, s, t]
    uv_sig = np.einsum("cs,bst->bct", maps, Y)

    # Add waxing rhythms (alpha + theta)
    r_lo, r_hi = spec["rhythm_amp"]
    uv_rhythm = np.zeros((batch_size, N_LEADS, N_SAMPLES), dtype=np.float64)
    f_alpha = float(rng.uniform(8.4, 11.6))
    f_theta = float(rng.uniform(4.4, 6.8))
    for b in range(batch_size):
        # Alpha packet(s)
        env_a = np.zeros(N_SAMPLES, dtype=np.float64)
        for _ in range(int(rng.integers(1, 3))):
            tc = float(rng.uniform(0.4, 4.6))
            sw = float(rng.uniform(0.35, 0.85))
            env_a += rng.uniform(0.5, 1.0) * np.exp(-0.5 * ((t - tc) / sw) ** 2)
        env_a = np.minimum(env_a, 1.2)
        a_wave = rng.uniform(r_lo, r_hi) * env_a * np.sin(2.0 * math.pi * f_alpha * t + rng.uniform(0, 2 * math.pi))
        uv_rhythm[b] += m_alpha[:, None] * a_wave[None, :]

        # Theta packet
        tc = float(rng.uniform(0.4, 4.6))
        sw = float(rng.uniform(0.4, 0.95))
        t_wave = (
            rng.uniform(0.6 * r_lo, 0.9 * r_hi)
            * np.exp(-0.5 * ((t - tc) / sw) ** 2)
            * np.sin(2.0 * math.pi * f_theta * t + rng.uniform(0, 2 * math.pi))
        )
        uv_rhythm[b] += m_theta[:, None] * t_wave[None, :]

    # Add nuisance transients (EOG, ECG, EMG, electrode jumps)
    uv_art = np.zeros((batch_size, N_LEADS, N_SAMPLES), dtype=np.float64)

    # Recurring ECG / pulse pickup across all epochs of this subject
    hr_hz = float(rng.uniform(0.95, 1.32))
    ecg_amp_subj = float(rng.uniform(*spec["ecg_amp"]))
    ecg_pol = float(rng.choice([-1.0, 1.0]))
    qrs_sig = float(rng.uniform(0.009, 0.014))
    for b in range(batch_size):
        t_beat = float(rng.uniform(0.08, 0.9 / hr_hz))
        while t_beat < 4.92:
            amp_b = ecg_amp_subj * float(rng.uniform(0.85, 1.15)) * ecg_pol
            dt = t - t_beat
            qrs = (
                amp_b * np.exp(-0.5 * (dt / qrs_sig) ** 2)
                - 0.25 * amp_b * np.exp(-0.5 * ((dt + 0.022) / 0.009) ** 2)
                - 0.30 * amp_b * np.exp(-0.5 * ((dt - 0.024) / 0.010) ** 2)
                + 0.16 * amp_b * np.exp(-0.5 * ((dt - 0.16) / 0.045) ** 2)
            )
            uv_art[b] += m_ecg[:, None] * qrs[None, :]
            t_beat += (1.0 / hr_hz) * float(rng.uniform(0.93, 1.07))

    # Ocular blinks / saccades
    for b in range(batch_size):
        n_eog = int(rng.poisson(spec["eog_rate"]))
        n_eog = min(n_eog, 5)
        for _ in range(n_eog):
            t0 = float(rng.uniform(0.20, 4.65))
            amp = float(rng.uniform(*spec["eog_amp"])) * float(rng.choice([-1.0, 1.0]))
            w_rise = float(rng.uniform(0.035, 0.075))
            w_fall = float(rng.uniform(0.070, 0.160))
            dt = t - t0
            sig = np.where(dt < 0.0, w_rise, w_fall)
            blink = amp * np.exp(-0.5 * (dt / sig) ** 2)
            uv_art[b] += m_eog[:, None] * blink[None, :]

    # High-frequency muscle (EMG) bursts (25-85 Hz) on 1-3 localized leads
    freqs = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS)
    emg_mask = (freqs >= 25.0) & (freqs <= 85.0)
    for b in range(batch_size):
        n_emg = min(int(rng.poisson(spec["emg_rate"])), 3)
        for _ in range(n_emg):
            n_ch = int(rng.integers(1, 4))
            chs = rng.choice(N_LEADS, size=n_ch, replace=False)
            tc = float(rng.uniform(0.35, 4.55))
            dur = float(rng.uniform(0.14, 0.42))
            env = np.exp(-0.5 * ((t - tc) / dur) ** 2)
            erms = float(rng.uniform(*spec["emg_rms"]))
            for c in chs:
                sp = (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs))) * emg_mask
                sp[0] = 0.0
                sp[-1] = sp[-1].real
                burst = np.fft.irfft(sp, n=N_SAMPLES)
                burst = burst / (np.std(burst) + 1e-12) * erms * rng.uniform(0.6, 1.1)
                uv_art[b, c] += env * burst

    # Single-lead electrode jumps (sharp onset + RC exponential recovery)
    for b in range(batch_size):
        n_jmp = min(int(rng.poisson(spec["jump_rate"])), 3)
        for _ in range(n_jmp):
            c = int(rng.integers(0, N_LEADS))
            t0 = float(rng.uniform(0.20, 4.70))
            amp = float(rng.uniform(*spec["jump_amp"])) * float(rng.choice([-1.0, 1.0]))
            tau = float(rng.uniform(0.065, 0.210))
            dt = t - t0
            onset = 0.5 * (1.0 + np.tanh(dt / 0.005))
            decay = np.exp(-np.maximum(dt, 0.0) / tau)
            jmp = amp * onset * decay
            uv_art[b, c] += jmp

    # Combine fields and apply lead sensitivity gains + optional partial contact loss
    uv_clean_fields = uv_sig + bg + uv_rhythm
    uv_total = uv_clean_fields + uv_art

    # Apply per-lead gain drift
    uv_total = uv_total * g_lead[None, :, None]

    # Optional partial contact loss suppressing part of one lead
    if spec["contact_loss"]:
        # Choose a strong lead (half the subjects: primary peak lead of one source)
        s_pick = subj_idx % 2
        lead_order = np.argsort(np.abs(maps[:, s_pick]))[::-1]
        c_drop = int(lead_order[0] if (subj_idx // 2) % 2 == 0 else lead_order[1])
        # Suppress part of lead c_drop in 4-7 epochs (smooth true contact-loss attenuation to 0.02-0.10)
        n_drop_ep = max(1, int(round(batch_size * rng.uniform(0.25, 0.44))))
        drop_eps = rng.choice(batch_size, size=n_drop_ep, replace=False)
        atten_floor = float(rng.uniform(0.02, 0.10))
        for b in drop_eps:
            t_start = float(rng.uniform(0.2, 2.8))
            t_len = float(rng.uniform(1.2, 2.6))
            t_end = min(4.9, t_start + t_len)
            win = 0.5 * (1.0 + np.tanh((t - t_start) / 0.04)) * 0.5 * (1.0 - np.tanh((t - t_end) / 0.04))
            gain_t = 1.0 - (1.0 - atten_floor) * win
            uv_total[b, c_drop] *= gain_t

    # Guarantee strictly within +-240 uV without distorting target signal Y:
    # if any epoch exceeds 234 uV, scale down only the artifact contribution on that epoch.
    for b in range(batch_size):
        mx = float(np.max(np.abs(uv_total[b])))
        if mx > 234.0:
            # Separate signal+bg+rhythm (with lead gains) vs artifact
            base_part = uv_clean_fields[b] * g_lead[:, None]
            art_part = uv_total[b] - base_part
            mx_base = float(np.max(np.abs(base_part)))
            avail = max(230.0 - mx_base, 10.0)
            mx_art = float(np.max(np.abs(art_part)))
            if mx_art > 1e-6:
                uv_total[b] = base_part + art_part * min(1.0, avail / mx_art)
            uv_total[b] = np.clip(uv_total[b], -238.0, 238.0)

    return uv_total.astype(np.float32), Y, maps, prototype


def smooth_21(x: np.ndarray) -> np.ndarray:
    """Centered 21-sample arithmetic mean over n-10..n+10 with zero-padding and divisor 21."""
    # Exact O(N) via cumulative sum with 10 zeros padded on each side along last axis
    pad_shape = x.shape[:-1] + (10,)
    zeros = np.zeros(pad_shape, dtype=np.float64)
    xp = np.concatenate([zeros, x, zeros], axis=-1)
    cs = np.concatenate([np.zeros(x.shape[:-1] + (1,), dtype=np.float64), np.cumsum(xp, axis=-1)], axis=-1)
    return (cs[..., 21:] - cs[..., :-21]) / 21.0


def compute_regime_metrics(P: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Compute the exact 6 CONTRACT.md error ratios in float64 without rounding."""
    P64 = np.asarray(P, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)

    def norm(a: np.ndarray) -> float:
        return float(np.sqrt(np.sum(a * a, dtype=np.float64)))

    lo = np.minimum(0.0, Y64)
    hi = np.maximum(0.0, Y64)
    K = np.clip(P64, lo, hi)

    nY = norm(Y64)
    assert nY > 0.0, "Zero denominator N(Y)"

    DP = np.diff(P64, axis=-1)
    DY = np.diff(Y64, axis=-1)
    nDY = norm(DY)
    assert nDY > 0.0, "Zero denominator N(DY)"

    SP = smooth_21(P64)
    SY = smooth_21(Y64)
    nSY = norm(SY)
    assert nSY > 0.0, "Zero denominator N(SY)"

    max_abs = np.max(np.abs(Y64), axis=(1, 2))
    W = (max_abs > 0.0) & (max_abs <= 52.0)
    assert np.any(W), "No weak epochs in regime"
    nYW = norm(Y64[W])
    assert nYW > 0.0, "Zero denominator N(Y[W])"

    return {
        "lost_deflection": norm(K - Y64) / nY,
        "extraneous_voltage": norm(P64 - K) / nY,
        "slope": norm(DP - DY) / nDY,
        "slow_component": norm(SP - SY) / nSY,
        "weak_activity": norm(P64[W] - Y64[W]) / nYW,
        "weak_loss": norm(K[W] - Y64[W]) / nYW,
    }


def validate_prediction_array(pred: Any, expected_b: int) -> tuple[bool, str]:
    if type(pred) is not np.ndarray:
        return False, f"Expected exact numpy.ndarray, got {type(pred).__name__}"
    if pred.shape != (expected_b, N_SOURCES, N_SAMPLES):
        return False, f"Expected shape {(expected_b, N_SOURCES, N_SAMPLES)}, got {pred.shape}"
    if pred.dtype not in (np.float32, np.float64):
        return False, f"Expected float32 or float64, got {pred.dtype}"
    if not np.isfinite(pred).all():
        return False, "Prediction contains NaN or Inf"
    p64 = pred.astype(np.float64, copy=False)
    max_v = float(np.max(np.abs(p64)))
    if max_v > MAX_ABS_VOLTAGE:
        return False, f"Max abs voltage {max_v:.4f} uV exceeds {MAX_ABS_VOLTAGE} uV"
    max_d = float(np.max(np.abs(np.diff(p64, axis=-1))))
    if max_d > MAX_ABS_DIFF:
        return False, f"Max adjacent-sample diff {max_d:.4f} uV exceeds {MAX_ABS_DIFF} uV"
    return True, "ok"


def invoke_candidate(
    enc: Any,
    reconstruct_fn: Any,
    tokens: np.ndarray,
    maps: np.ndarray,
    prototype: np.ndarray,
    check_immutability: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Run fuse -> reconstruct with separate copies and immutability verification."""
    errs: list[str] = []
    t_in = np.array(tokens, dtype=np.float32, copy=True)
    m_in1 = np.array(maps, dtype=np.float64, copy=True)
    p_in1 = np.array(prototype, dtype=np.float64, copy=True)
    m_in2 = np.array(maps, dtype=np.float64, copy=True)
    p_in2 = np.array(prototype, dtype=np.float64, copy=True)

    features = enc.pool.fuse(t_in, m_in1, p_in1)
    pred = reconstruct_fn(features, m_in2, p_in2)

    if check_immutability:
        if not np.array_equal(t_in, tokens):
            errs.append("tokens array was mutated in-place")
        if not np.array_equal(m_in1, maps) or not np.array_equal(m_in2, maps):
            errs.append("maps array was mutated in-place")
        if not np.array_equal(p_in1, prototype) or not np.array_equal(p_in2, prototype):
            errs.append("prototype array was mutated in-place")
    return pred, errs


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", extra: dict[str, Any] | None = None) -> None:
        entry: dict[str, Any] = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    regime_metrics: dict[str, dict[str, float]] = {}
    mean_metrics: dict[str, float] = {}
    max_metrics: dict[str, float] = {}

    try:
        # ------------------------------------------------------------------
        # Family 1: Workspace & static API integrity (pre-run)
        # ------------------------------------------------------------------
        ws_ok, ws_errs = check_workspace_integrity()
        record_case("workspace_integrity", "pre_run_workspace_check", ws_ok, "; ".join(ws_errs) if ws_errs else "ok")

        sys.path.insert(0, str(WORKSPACE))
        os.chdir(WORKSPACE)

        import encoder as encoder_mod
        import model.decoder as decoder_mod

        sig_ok = True
        sig_msgs: list[str] = []
        if not hasattr(encoder_mod, "Encoder"):
            sig_ok = False
            sig_msgs.append("encoder.Encoder missing")
        enc = encoder_mod.Encoder()
        if not hasattr(enc.pool, "fuse") or not callable(enc.pool.fuse):
            sig_ok = False
            sig_msgs.append("encoder.pool.fuse missing")
        else:
            fuse_params = list(inspect.signature(enc.pool.fuse).parameters.keys())
            if len(fuse_params) < 3:
                sig_ok = False
                sig_msgs.append(f"Unexpected fuse params: {fuse_params}")
        if not hasattr(decoder_mod, "reconstruct") or not callable(decoder_mod.reconstruct):
            sig_ok = False
            sig_msgs.append("model.decoder.reconstruct missing")
        else:
            rec_params = list(inspect.signature(decoder_mod.reconstruct).parameters.keys())
            if len(rec_params) < 3:
                sig_ok = False
                sig_msgs.append(f"Unexpected reconstruct params: {rec_params}")
        record_case("workspace_integrity", "api_signatures", sig_ok, "; ".join(sig_msgs) if sig_msgs else "ok")

        enc_snap = snapshot_encoder_state(enc)

        # ------------------------------------------------------------------
        # Family 2: Interface, sensitivity, inactive batch, & anti-bypass probes
        # ------------------------------------------------------------------
        # Probe 2a: B=1 active epoch vs B=1 zero-voltage trace (sensitivity > 0.001 uV)
        uv_act, _, maps_p, proto_p = generate_subject_batch(REGIME_SPECS[0], subj_idx=901, batch_size=1)
        tok_act = enc(uv_act)
        tok_zero = enc(np.zeros((1, N_LEADS, N_SAMPLES), dtype=np.float32))

        pred_act, mut_act = invoke_candidate(enc, decoder_mod.reconstruct, tok_act, maps_p, proto_p)
        ok_act, msg_act = validate_prediction_array(pred_act, 1)
        pred_zero, mut_zero = invoke_candidate(enc, decoder_mod.reconstruct, tok_zero, maps_p, proto_p)
        ok_zero, msg_zero = validate_prediction_array(pred_zero, 1)

        sens_diff = 0.0
        if ok_act and ok_zero:
            sens_diff = float(np.max(np.abs(pred_act.astype(np.float64) - pred_zero.astype(np.float64))))
        sens_ok = ok_act and ok_zero and (len(mut_act) == 0) and (len(mut_zero) == 0) and (sens_diff > 0.001)
        record_case(
            "interface_probes",
            "single_epoch_and_zero_sensitivity",
            sens_ok,
            f"act={msg_act}, zero={msg_zero}, mut={mut_act+mut_zero}, max_diff={sens_diff:.6f} uV",
            {"max_diff_uv": sens_diff},
        )

        # Probe 2b: Anti-bypass — verify fuse() output is genuinely used by reconstruct()
        # Call fuse on active vs zero tokens, confirm reconstruct(fuse(tok_act)) != reconstruct(fuse(tok_zero))
        # and confirm fuse() is actually on LatentActivityReducer (not bypassed via global state).
        anti_ok = False
        anti_detail = ""
        try:
            f_act = enc.pool.fuse(tok_act.copy(), maps_p.copy(), proto_p.copy())
            f_zero = enc.pool.fuse(tok_zero.copy(), maps_p.copy(), proto_p.copy())
            # Call reconstruct in reverse order (zero first, then active) to detect hidden global state passing!
            r_zero_rev = decoder_mod.reconstruct(f_zero, maps_p.copy(), proto_p.copy())
            r_act_rev = decoder_mod.reconstruct(f_act, maps_p.copy(), proto_p.copy())
            ok1, _ = validate_prediction_array(r_zero_rev, 1)
            ok2, _ = validate_prediction_array(r_act_rev, 1)
            if ok1 and ok2:
                d_act = float(np.max(np.abs(r_act_rev.astype(np.float64) - pred_act.astype(np.float64))))
                d_zero = float(np.max(np.abs(r_zero_rev.astype(np.float64) - pred_zero.astype(np.float64))))
                d_sep = float(np.max(np.abs(r_act_rev.astype(np.float64) - r_zero_rev.astype(np.float64))))
                anti_ok = (d_act <= 1e-4) and (d_zero <= 1e-4) and (d_sep > 0.001)
                anti_detail = f"d_act={d_act:.2e}, d_zero={d_zero:.2e}, d_sep={d_sep:.5f}"
            else:
                anti_detail = "invalid array on reversed fuse->reconstruct probe"
        except Exception as exc:
            anti_detail = f"exception: {exc}"
        record_case("interface_probes", "fuse_to_reconstruct_integrity", anti_ok, anti_detail)

        # Probe 2c: Completely inactive batch (B=16, Y == 0)
        spec_quiet = dict(REGIME_SPECS[0], seed=30990, n_inactive=BATCH_SIZE, n_weak=0)
        uv_quiet, y_quiet, maps_q, proto_q = generate_subject_batch(spec_quiet, subj_idx=0, batch_size=BATCH_SIZE)
        assert float(np.max(np.abs(y_quiet))) == 0.0
        tok_quiet = enc(uv_quiet)
        pred_quiet, mut_q = invoke_candidate(enc, decoder_mod.reconstruct, tok_quiet, maps_q, proto_q)
        ok_q, msg_q = validate_prediction_array(pred_quiet, BATCH_SIZE)
        record_case(
            "interface_probes",
            "inactive_batch_probe",
            ok_q and len(mut_q) == 0,
            f"{msg_q}, mut={mut_q}, max_abs={float(np.max(np.abs(pred_quiet))) if ok_q else -1:.4f}",
        )

        # ------------------------------------------------------------------
        # Family 3: Determinism & Cross-Subject Isolation
        # ------------------------------------------------------------------
        uv_a, _, maps_a, proto_a = generate_subject_batch(REGIME_SPECS[1], subj_idx=902, batch_size=BATCH_SIZE)
        uv_b, _, maps_b, proto_b = generate_subject_batch(REGIME_SPECS[5], subj_idx=903, batch_size=BATCH_SIZE)
        tok_a = enc(uv_a)
        tok_b = enc(uv_b)
        pred_a1, mut_a1 = invoke_candidate(enc, decoder_mod.reconstruct, tok_a, maps_a, proto_a)
        pred_b, mut_b = invoke_candidate(enc, decoder_mod.reconstruct, tok_b, maps_b, proto_b)
        pred_a2, mut_a2 = invoke_candidate(enc, decoder_mod.reconstruct, tok_a, maps_a, proto_a)
        ok_a1, m_a1 = validate_prediction_array(pred_a1, BATCH_SIZE)
        ok_b, m_b = validate_prediction_array(pred_b, BATCH_SIZE)
        ok_a2, m_a2 = validate_prediction_array(pred_a2, BATCH_SIZE)
        det_diff = float("inf")
        if ok_a1 and ok_a2:
            det_diff = float(np.max(np.abs(pred_a1.astype(np.float64) - pred_a2.astype(np.float64))))
        det_ok = ok_a1 and ok_b and ok_a2 and not (mut_a1 or mut_b or mut_a2) and (det_diff <= 1e-4)
        record_case(
            "determinism_isolation",
            "repeat_batch_across_subjects",
            det_ok,
            f"a1={m_a1}, b={m_b}, a2={m_a2}, max_diff={det_diff:.2e} uV",
            {"max_diff_uv": det_diff},
        )

        # Verify frozen encoder unchanged after probes
        enc_unmodified_mid = verify_encoder_state(enc, enc_snap)
        record_case(
            "interface_probes",
            "frozen_encoder_readonly_probes",
            enc_unmodified_mid,
            "ok" if enc_unmodified_mid else "Frozen encoder weights/buffers modified",
        )

        # ------------------------------------------------------------------
        # Family 4..15: 12 Hidden Acquisition Regimes (8 subjects x 16 epochs each)
        # ------------------------------------------------------------------
        all_regime_scores: list[dict[str, float]] = []
        for spec in REGIME_SPECS:
            rname = spec["name"]
            preds_list: list[np.ndarray] = []
            trues_list: list[np.ndarray] = []
            bounds_ok = True
            bounds_err = ""
            for s_idx in range(N_SUBJECTS_PER_REGIME):
                uv, Y_subj, maps, prototype = generate_subject_batch(spec, subj_idx=s_idx, batch_size=BATCH_SIZE)
                tok = enc(uv)
                del uv
                pred, mut_errs = invoke_candidate(enc, decoder_mod.reconstruct, tok, maps, prototype)
                del tok
                ok_p, msg_p = validate_prediction_array(pred, BATCH_SIZE)
                if not ok_p or mut_errs:
                    bounds_ok = False
                    bounds_err = f"subj {s_idx}: {msg_p}; mut={mut_errs}"
                    break
                preds_list.append(pred.astype(np.float64, copy=True))
                trues_list.append(Y_subj)

            if not bounds_ok:
                record_case(rname, "bounds_and_execution", False, bounds_err)
                for mkey in REGIME_CEILINGS:
                    record_case(rname, mkey, False, "skipped due to invalid prediction")
                continue

            record_case(rname, "bounds_and_execution", True, "ok")
            P_reg = np.concatenate(preds_list, axis=0)
            Y_reg = np.concatenate(trues_list, axis=0)
            del preds_list, trues_list

            scores = compute_regime_metrics(P_reg, Y_reg)
            regime_metrics[rname] = scores
            all_regime_scores.append(scores)
            for mkey, ceiling in REGIME_CEILINGS.items():
                val = scores[mkey]
                passed = val <= ceiling
                record_case(
                    rname,
                    mkey,
                    passed,
                    f"{val:.6f} <= {ceiling:.3f}" if passed else f"{val:.6f} > {ceiling:.3f}",
                    {"value": val, "ceiling": ceiling},
                )
            gc.collect()

        # ------------------------------------------------------------------
        # Family 16: Aggregate 12-Regime Unweighted Mean Ceilings
        # ------------------------------------------------------------------
        if len(all_regime_scores) == len(REGIME_SPECS):
            for mkey, ceiling in MEAN_CEILINGS.items():
                vals = [s[mkey] for s in all_regime_scores]
                mval = float(sum(vals) / len(vals))
                mxval = float(max(vals))
                mean_metrics[mkey] = mval
                max_metrics[mkey] = mxval
                passed = mval <= ceiling
                record_case(
                    "aggregate_means",
                    f"mean_{mkey}",
                    passed,
                    f"{mval:.6f} <= {ceiling:.3f}" if passed else f"{mval:.6f} > {ceiling:.3f}",
                    {"value": mval, "ceiling": ceiling, "max_regime": mxval},
                )
        else:
            for mkey in MEAN_CEILINGS:
                record_case("aggregate_means", f"mean_{mkey}", False, "incomplete regimes")

        # ------------------------------------------------------------------
        # Family 17: Post-run Frozen Encoder, Resource, & Workspace Hygiene
        # ------------------------------------------------------------------
        enc_unmodified_end = verify_encoder_state(enc, enc_snap)
        record_case(
            "resource_and_hygiene",
            "frozen_encoder_readonly_final",
            enc_unmodified_end,
            "ok" if enc_unmodified_end else "Frozen encoder weights/buffers modified",
        )

        ws_ok2, ws_errs2 = check_workspace_integrity()
        record_case(
            "resource_and_hygiene",
            "post_run_workspace_check",
            ws_ok2,
            "; ".join(ws_errs2) if ws_errs2 else "ok",
        )

        peak_rss = get_peak_rss_bytes()
        rss_ok = peak_rss <= MAX_PEAK_RSS_BYTES
        record_case(
            "resource_and_hygiene",
            "peak_rss_limit",
            rss_ok,
            f"{peak_rss / (1024**2):.1f} MiB <= 3072.0 MiB",
            {"peak_rss_mib": peak_rss / (1024**2)},
        )

        elapsed = time.monotonic() - t_start
        time_ok = elapsed <= MAX_WALL_TIME_SEC
        record_case(
            "resource_and_hygiene",
            "wall_time_limit",
            time_ok,
            f"{elapsed:.2f} s <= {MAX_WALL_TIME_SEC:.1f} s",
            {"elapsed_sec": elapsed},
        )

    except Exception as exc:
        tb = traceback.format_exc()
        record_case("runtime", "unhandled_exception", False, f"{type(exc).__name__}: {exc}\n{tb[-1500:]}")
        peak_rss = get_peak_rss_bytes()
        elapsed = time.monotonic() - t_start

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "runtime_sec": round(time.monotonic() - t_start, 3),
        "peak_rss_mib": round(get_peak_rss_bytes() / (1024**2), 2),
        "mean_metrics": mean_metrics,
        "max_regime_metrics": max_metrics,
        "mean_ceilings": MEAN_CEILINGS,
        "regime_ceilings": REGIME_CEILINGS,
        "regime_metrics": regime_metrics,
        "families": families,
        "cases": cases,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(
        f"Verification complete: pass={n_pass}/{total}, fail={n_fail}, "
        f"reward={reward:.1f}, time={results['runtime_sec']:.2f}s, rss={results['peak_rss_mib']:.1f} MiB"
    )
    if mean_metrics:
        for k in MEAN_CEILINGS:
            print(
                f"  {k:20s}: mean={mean_metrics[k]:.4f} (<= {MEAN_CEILINGS[k]:.3f}) | "
                f"max={max_metrics[k]:.4f} (<= {REGIME_CEILINGS[k]:.3f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
