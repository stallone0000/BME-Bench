"""Exact acoustic synthesis, pristine frozen decoder loader, and CONTRACT.md metrics."""
from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import torch

# Exact SHA-256 hashes of frozen assets and byte-identical prefixes through '# EDIT BELOW\n'
EXPECTED_SHA256 = {
    "bank.py": "2f256bd5f674141750db76c47289ba3a4c74aff1716e8867e26850bb1260992f",
    "bank.npz": "2482bb7fe483f23379150dfae7caec118e9c7344b17538940bb4e9ba4b16cc2e",
}
EXPECTED_PREFIX = {
    "model.py": (12526, "d05c574e01a79065f9a9d46e7fe22188de8c2d2f6c835e5dae891419e6e5f743"),
    "transport.py": (6609, "8fb9d310899ad9440d1cb026b9b2674e7234ed64970f977249b8be050d324259"),
}

MEAN_CEILINGS = {
    "spec_rel_rms": 0.0484,
    "log_spec_db_rms": 0.604,
    "diff_rel_rms": 0.0915,
    "hi_band_rel_rms": 0.050,
    "drift_rmse": 0.0118,
}

INDIV_CEILINGS = {
    "spec_rel_rms": 0.0585,
    "log_spec_db_rms": 0.680,
    "diff_rel_rms": 0.126,
    "hi_band_rel_rms": 0.0665,
    "drift_rmse": 0.0234,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pristine_bank(workspace: Path):
    """Load the frozen decoder using ONLY the verified unmodified prefixes + bank.py + bank.npz.

    This guarantees that no code added below '# EDIT BELOW' can monkey-patch
    JointTransformer.forward, Transport.generate, or bank.render during grading.
    """
    model_bytes = (workspace / "model.py").read_bytes()
    transport_bytes = (workspace / "transport.py").read_bytes()
    bank_bytes = (workspace / "bank.py").read_bytes()
    npz_path = workspace / "bank.npz"

    m_len, m_hash = EXPECTED_PREFIX["model.py"]
    t_len, t_hash = EXPECTED_PREFIX["transport.py"]
    assert len(model_bytes) >= m_len and sha256_bytes(model_bytes[:m_len]) == m_hash
    assert len(transport_bytes) >= t_len and sha256_bytes(transport_bytes[:t_len]) == t_hash
    assert sha256_bytes(bank_bytes) == EXPECTED_SHA256["bank.py"]
    assert sha256_bytes(npz_path.read_bytes()) == EXPECTED_SHA256["bank.npz"]

    # Build isolated pristine modules from the verified prefixes only
    model_mod = types.ModuleType("model")
    exec(compile(model_bytes[:m_len].decode("utf-8"), "<pristine:model.py>", "exec"), model_mod.__dict__)

    transport_mod = types.ModuleType("transport")
    old_model = sys.modules.get("model")
    old_transport = sys.modules.get("transport")
    try:
        sys.modules["model"] = model_mod
        exec(
            compile(transport_bytes[:t_len].decode("utf-8"), "<pristine:transport.py>", "exec"),
            transport_mod.__dict__,
        )
        sys.modules["transport"] = transport_mod
        bank_mod = types.ModuleType("bank_pristine")
        bank_mod.__file__ = str(workspace / "bank.py")
        exec(compile(bank_bytes.decode("utf-8"), str(workspace / "bank.py"), "exec"), bank_mod.__dict__)
        net = bank_mod.load()
    finally:
        if old_model is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = old_model
        if old_transport is None:
            sys.modules.pop("transport", None)
        else:
            sys.modules["transport"] = old_transport

    return bank_mod, net


def synthesize_stft(a: np.ndarray) -> np.ndarray:
    """Exact 4096 Hz harmonic synthesis and 256-pt Hann rFFT magnitude S(a) from CONTRACT.md."""
    a = np.asarray(a, dtype=np.float64)
    n_t = a.shape[1]
    t_idx = np.arange(128 * n_t, dtype=np.int64)
    k = np.minimum(t_idx // 128, n_t - 2)
    frac = np.where(t_idx < 128 * (n_t - 1), (t_idx % 128) / 128.0, 1.0)
    gain = (1.0 - frac)[None, :] * a[:, k] + frac[None, :] * a[:, k + 1]
    phi = 2.0 * np.pi * (t_idx % 32) / 32.0
    q = np.array([1.0, 4.0, 8.0, 12.0], dtype=np.float64)[:, None]
    carriers = np.sin(q * phi[None, :]) + 0.5 * np.sin((q + 1.0) * phi[None, :])
    wav = np.sum(gain * carriers, axis=0)
    starts = np.arange(n_t - 1, dtype=np.int64) * 128
    idx = starts[:, None] + np.arange(256, dtype=np.int64)[None, :]
    frames = wav[idx] * np.hanning(256)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1)) / 64.0


def rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(arr, dtype=np.float64), dtype=np.float64)))


def compute_recording_metrics(
    bank_mod,
    net,
    x_hat: np.ndarray,
    d_hat: np.ndarray,
    noise: np.ndarray,
    g_true: np.ndarray,
    d_true: np.ndarray,
) -> tuple[dict[str, float], bool]:
    """Render x_hat through pristine bank.render and compute all 5 CONTRACT.md errors."""
    torch.set_num_threads(2)
    y = bank_mod.render(net, x_hat, noise)
    if not (isinstance(y, np.ndarray) and y.shape == g_true.shape and np.isfinite(y).all()):
        return {k: float("inf") for k in INDIV_CEILINGS}, False
    y = y.astype(np.float64, copy=False)
    sy = synthesize_stft(y)
    sg = synthesize_stft(g_true)

    m_spec = rms(sy - sg) / rms(sg)
    m_logdb = rms(20.0 * np.log10((sy + 0.01) / (sg + 0.01)))
    m_diff = rms(np.diff(y - g_true, axis=1)) / rms(np.diff(g_true, axis=1))
    m_hi = rms(y[2:4] - g_true[2:4]) / rms(g_true[2:4])
    m_drift = rms(d_hat - d_true)

    metrics = {
        "spec_rel_rms": m_spec,
        "log_spec_db_rms": m_logdb,
        "diff_rel_rms": m_diff,
        "hi_band_rel_rms": m_hi,
        "drift_rmse": m_drift,
    }
    return metrics, True
