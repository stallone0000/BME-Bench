"""Independent reference cardiac constitutive model and scoring rules from CONTRACT.md."""
from __future__ import annotations

import hashlib
import os
from typing import Dict, Tuple

import numpy as np

# Exact default Holzapfel-Ogden parameters from solid_material.py
PARAMS = dict(
    a_0=0.059,
    b_0=8.023,
    a_f=18.472,
    b_f=16.026,
    a_s=2.481,
    b_s=11.12,
    a_fs=0.216,
    b_fs=11.436,
    k_fib=100.0,
)

# Exact byte-for-byte prefix hashes of starter modules up through the method header ':'
PREFIX_SPECS = {
    "solid_material.py": (
        2659,
        "f3878aa1170bde586ce4e71d8a3799aa20371d07b10c8f68ac4647cac0934f4e",
    ),
    "solid_kinematics_constitutive.py": (
        649,
        "4a151e2f34315ba939f1708461cfb98583005eabde736f52b29d00b801723bb3",
    ),
}

MAX_SOURCE_BYTES = 524288
BATCH_TIME_LIMIT_SEC = 90.0
PEAK_MEM_LIMIT_GIB = 3.0
CONSISTENCY_TOL_KPA = 1e-6

# Inclusive parameter limits from CONTRACT.md
PARAM_LOWER = np.array([-65.0, 25.0, 0.25, 0.25, 60.0, 60.0, -26.0, -26.0, 0.03], dtype=np.float64)
PARAM_UPPER = np.array([-25.0, 65.0, 6.0, 6.0, 260.0, 260.0, 26.0, 26.0, 0.24], dtype=np.float64)

# Exact unrounded scoring limits from CONTRACT.md
METRIC_KEYS = (
    "angle_deg",
    "log_passive",
    "contractility_kpa",
    "shift_ms",
    "viscosity_pas",
    "transfer_rmse_kpa",
)

POOLED_LIMITS: Dict[str, float] = {
    "angle_deg": 0.214,
    "log_passive": 0.0149,
    "contractility_kpa": 0.9,
    "shift_ms": 0.157,
    "viscosity_pas": 8.04,
    "transfer_rmse_kpa": 0.144,
}

REGIME_LIMITS: Dict[str, float] = {
    "angle_deg": 0.304,
    "log_passive": 0.02638,
    "contractility_kpa": 1.133,
    "shift_ms": 0.227,
    "viscosity_pas": 9.78,
    "transfer_rmse_kpa": 0.174,
}


def check_submission_files(workspace_dir: str) -> Tuple[bool, Dict[str, object]]:
    """Verify regular files, <= 524288 bytes, and exact byte-for-byte prefix preservation."""
    details: Dict[str, object] = {}
    all_ok = True
    for fname, (prefix_len, expected_sha) in PREFIX_SPECS.items():
        path = os.path.join(workspace_dir, fname)
        entry: Dict[str, object] = {"path": path}
        if not os.path.exists(path):
            entry["ok"] = False
            entry["error"] = "missing file"
            all_ok = False
            details[fname] = entry
            continue
        if os.path.islink(path) or not os.path.isfile(path):
            entry["ok"] = False
            entry["error"] = "not a regular file"
            all_ok = False
            details[fname] = entry
            continue
        size = os.path.getsize(path)
        entry["size_bytes"] = size
        if size > MAX_SOURCE_BYTES:
            entry["ok"] = False
            entry["error"] = f"exceeds max size {MAX_SOURCE_BYTES}"
            all_ok = False
            details[fname] = entry
            continue
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) <= prefix_len:
            entry["ok"] = False
            entry["error"] = "file shorter than required prefix"
            all_ok = False
            details[fname] = entry
            continue
        actual_sha = hashlib.sha256(raw[:prefix_len]).hexdigest()
        next_byte = raw[prefix_len : prefix_len + 1]
        if actual_sha != expected_sha:
            entry["ok"] = False
            entry["error"] = f"prefix modified (sha256 {actual_sha} != {expected_sha})"
            all_ok = False
        elif next_byte not in (b"\n", b"\r", b" ", b"\t", b"#"):
            entry["ok"] = False
            entry["error"] = f"unexpected byte {next_byte!r} immediately after method header ':'"
            all_ok = False
        else:
            entry["ok"] = True
        details[fname] = entry
    return all_ok, details


def check_param_bounds(p: np.ndarray) -> Tuple[bool, str]:
    if not isinstance(p, np.ndarray) or type(p) is not np.ndarray:
        return False, f"expected native np.ndarray, got {type(p).__name__}"
    if p.dtype != np.float64:
        return False, f"expected dtype float64, got {p.dtype}"
    if p.ndim != 2 or p.shape[1] != 9:
        return False, f"expected shape (B, 9), got {p.shape}"
    if not np.all(np.isfinite(p)):
        return False, "non-finite entries in p"
    below = p < PARAM_LOWER[None, :]
    above = p > PARAM_UPPER[None, :]
    if np.any(below) or np.any(above):
        bad_cols = sorted(set(np.where(below | above)[1].tolist()))
        return False, f"parameters out of admissible bounds in columns {bad_cols}"
    return True, "ok"


def forward_stress_ref(
    grad: np.ndarray,
    rate: np.ndarray,
    p: np.ndarray,
    fraction: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Independent reference implementation of the two-ply laminate constitutive law.

    Returns shape (B, T, 3) float64 with channels [S_xx, S_yy, S_xy] in kPa.
    """
    grad = np.asarray(grad, dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    fraction = np.asarray(fraction, dtype=np.float64)

    B, T = grad.shape[:2]
    eye3 = np.eye(3, dtype=np.float64)
    F = eye3[None, None, :, :] + grad
    C = np.swapaxes(F, -2, -1) @ F
    Cdot = np.swapaxes(rate, -2, -1) @ F + np.swapaxes(F, -2, -1) @ rate

    Ic = np.trace(C, axis1=-2, axis2=-1)
    IIIc = np.linalg.det(C)
    Ic_bar = (IIIc ** (-1.0 / 3.0)) * Ic
    Cinv = np.linalg.inv(C)

    a_0, b_0 = PARAMS["a_0"], PARAMS["b_0"]
    a_f, b_f = PARAMS["a_f"], PARAMS["b_f"]
    a_s, b_s = PARAMS["a_s"], PARAMS["b_s"]
    a_fs, b_fs = PARAMS["a_fs"], PARAMS["b_fs"]
    k = PARAMS["k_fib"]

    # 2 * dPsi_iso / dC before restricting to isochoric path
    dIc_bar_dC = (IIIc ** (-1.0 / 3.0))[..., None, None] * (
        eye3[None, None, :, :] - (Ic / 3.0)[..., None, None] * Cinv
    )
    S_iso = a_0 * np.exp(b_0 * (Ic_bar - 3.0))[..., None, None] * dIc_bar_dC

    # Right-endpoint frame times: (i + 1) * dt
    t = (np.arange(T, dtype=np.float64) + 1.0) * float(dt)

    def ply_stress(
        theta_deg: np.ndarray,
        mult: np.ndarray,
        sigma0: np.ndarray,
        shift_ms: np.ndarray,
    ) -> np.ndarray:
        th = np.deg2rad(theta_deg)
        ct = np.cos(th)
        st = np.sin(th)
        f0 = np.stack([ct, st, np.zeros_like(ct)], axis=-1)       # (B, 3)
        s0 = np.stack([st, -ct, np.zeros_like(ct)], axis=-1)      # f0 x (+z)

        f = f0[:, None, :]
        sv = s0[:, None, :]

        Cf = np.einsum("...ij,...j->...i", C, f)
        Cs = np.einsum("...ij,...j->...i", C, sv)
        I4 = np.sum(Cf * f, axis=-1)
        I6 = np.sum(Cs * sv, axis=-1)
        I8 = np.sum(Cs * f, axis=-1)

        # Stable sigmoid for k * (I - 1)
        x4 = I4 - 1.0
        z4 = np.clip(-k * x4, -500.0, 500.0)
        sig4 = 1.0 / (1.0 + np.exp(z4))
        exp4 = np.exp(b_f * x4 * x4)
        coef4 = a_f * sig4 * ((k * (1.0 - sig4) / b_f) * (exp4 - 1.0) + 2.0 * x4 * exp4)

        x6 = I6 - 1.0
        z6 = np.clip(-k * x6, -500.0, 500.0)
        sig6 = 1.0 / (1.0 + np.exp(z6))
        exp6 = np.exp(b_s * x6 * x6)
        coef6 = a_s * sig6 * ((k * (1.0 - sig6) / b_s) * (exp6 - 1.0) + 2.0 * x6 * exp6)

        coef8 = a_fs * I8 * np.exp(b_fs * I8 * I8)

        ff = np.einsum("...i,...j->...ij", f, f)
        ss = np.einsum("...i,...j->...ij", sv, sv)
        fs_sym = np.einsum("...i,...j->...ij", f, sv) + np.einsum("...i,...j->...ij", sv, f)

        S_el = mult[:, None, None, None] * (
            S_iso
            + coef4[..., None, None] * ff
            + coef6[..., None, None] * ss
            + coef8[..., None, None] * fs_sym
        )

        # Backward-Euler active tension starting from tau_a = 0 at t = 0
        u = t[None, :] - (shift_ms[:, None] * 1e-3)
        act_curve = 0.25 * (1.0 + np.tanh((u - 0.160) / 0.012)) * (1.0 - np.tanh((u - 0.484) / 0.012))
        ua = act_curve * 5.0 + (1.0 - act_curve) * (-30.0)
        uabs = np.abs(ua)
        uplus = np.maximum(ua, 0.0)

        tau = np.empty((B, T), dtype=np.float64)
        tau_prev = np.zeros(B, dtype=np.float64)
        dt_f = float(dt)
        for i in range(T):
            tau_prev = (tau_prev + sigma0 * uplus[:, i] * dt_f) / (1.0 + uabs[:, i] * dt_f)
            tau[:, i] = tau_prev

        S_act = tau[..., None, None] * ff
        return S_el + S_act

    w0 = fraction[:, None, None, None]
    S0 = ply_stress(p[:, 0], p[:, 2], p[:, 4], p[:, 6])
    S1 = ply_stress(p[:, 1], p[:, 3], p[:, 5], p[:, 7])
    S_visc = 0.5 * Cdot * p[:, 8][:, None, None, None]
    S = w0 * S0 + (1.0 - w0) * S1 + S_visc
    return np.ascontiguousarray(np.stack([S[..., 0, 0], S[..., 1, 1], S[..., 0, 1]], axis=-1), dtype=np.float64)


def compute_regime_metrics(
    p_hat: np.ndarray,
    p_true: np.ndarray,
    y_transfer_hat: np.ndarray,
    y_transfer_true: np.ndarray,
) -> Dict[str, float]:
    """Compute exact CONTRACT.md arithmetic-mean regime scores."""
    ang_err = 0.5 * (np.abs(p_hat[:, 0] - p_true[:, 0]) + np.abs(p_hat[:, 1] - p_true[:, 1]))
    logm_err = 0.5 * (
        np.abs(np.log(p_hat[:, 2] / p_true[:, 2])) + np.abs(np.log(p_hat[:, 3] / p_true[:, 3]))
    )
    sig_err = 0.5 * (np.abs(p_hat[:, 4] - p_true[:, 4]) + np.abs(p_hat[:, 5] - p_true[:, 5]))
    sh_err = 0.5 * (np.abs(p_hat[:, 6] - p_true[:, 6]) + np.abs(p_hat[:, 7] - p_true[:, 7]))
    visc_err = 1000.0 * np.abs(p_hat[:, 8] - p_true[:, 8])
    diff2 = (y_transfer_hat - y_transfer_true) ** 2
    transfer_rmse = np.sqrt(np.mean(diff2, axis=(1, 2)))

    return {
        "angle_deg": float(np.mean(ang_err)),
        "log_passive": float(np.mean(logm_err)),
        "contractility_kpa": float(np.mean(sig_err)),
        "shift_ms": float(np.mean(sh_err)),
        "viscosity_pas": float(np.mean(visc_err)),
        "transfer_rmse_kpa": float(np.mean(transfer_rmse)),
    }
