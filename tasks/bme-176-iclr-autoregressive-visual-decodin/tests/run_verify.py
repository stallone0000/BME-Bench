#!/usr/bin/env python3
"""
Independent Blind Hidden Verifier for Counterphase Visual EEG + VAREEG Task.
Strictly implements CONTRACT.md requirements, physical Phantom Law generation,
6 distinct adversarial biomedical regimes, invariance/boundary/anti-bypass probes,
and resource/memory/determinism checks.
"""

import gc
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Enforce single-threaded deterministic execution before importing numerical libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Canonical frozen file SHA-256 digests from the unmodified environment
FROZEN_FILES = {
    "calibration.py": "95516395256416c11b2b92d62074d4d8e6f5bc746967edeb19f1c530bfa75b47",
    "instrument.npy": "554b392e438db27f058b3a376477f6e80bb23b30f0ce75a070f50100a1c4a76a",
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/basic_var.py": "710cfa2100e5bf4aafb10c809039ea1f909d7b0fa8774b5b239d63b3a1911cec",
    "models/helpers.py": "04ed526e1d573ffc0098a0350b7cf3483cd5f6c7162b63a54ac8c9d3daa85cc9",
    "models/quant.py": "c1b94939db202090836bb00e28b654926daa86dfc899b6ee03b05a27365192ce",
}
VAR_EEG_MARKER = b"    # Extension point. Keep this line and all preceding lines unchanged.\n"
VAR_EEG_PREFIX_LEN = 6448
VAR_EEG_PREFIX_SHA256 = "2c54f5a8580ac21d4d2e396e5ee751b453bf343b5434ab73186930b1adbcdead"

PAIRS = [(j, k) for j in range(6) for k in range(6) if j != k]
PAIR_Z = np.array([j for j, k in PAIRS], dtype=np.int64)
PAIR_F = np.array([k for j, k in PAIRS], dtype=np.int64)

REGIME_LIMITS = {
    "Standard": {
        "initial_coordinates": 0.701,
        "final_coordinates": 0.497,
        "root_brier": 0.498,
        "event_log_loss": 0.410,
        "contrast": 0.314,
        "localized_contrast": 0.358,
    },
    "Dropout": {
        "initial_coordinates": 0.749,
        "final_coordinates": 0.535,
        "root_brier": 0.510,
        "event_log_loss": 0.428,
        "contrast": 0.336,
        "localized_contrast": 0.381,
    },
    "Restricted": {
        "initial_coordinates": 0.695,
        "final_coordinates": 0.476,
        "root_brier": 0.483,
        "event_log_loss": 0.392,
        "contrast": 0.298,
        "localized_contrast": 0.329,
    },
    "Low scatter": {
        "initial_coordinates": 0.697,
        "final_coordinates": 0.492,
        "root_brier": 0.476,
        "event_log_loss": 0.381,
        "contrast": 0.312,
        "localized_contrast": 0.346,
    },
}

POOLED_LIMITS = {
    "initial_coordinates": 0.690,
    "final_coordinates": 0.485,
    "root_brier": 0.478,
    "event_log_loss": 0.389,
    "contrast": 0.308,
    "localized_contrast": 0.349,
}

METRIC_KEYS = [
    "initial_coordinates",
    "final_coordinates",
    "root_brier",
    "event_log_loss",
    "contrast",
    "localized_contrast",
]


def get_peak_rss_mib():
    """Return max(Linux VmHWM, ru_maxrss) in MiB."""
    ru_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vmhwm_mib = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        vmhwm_mib = float(parts[1]) / 1024.0
                    break
    except OSError:
        pass
    return max(ru_mib, vmhwm_mib)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_input_dict(p: dict) -> dict:
    """Zero-copy blake2b digest of every entry in p to verify strict input immutability."""
    dig = {}
    for k, v in p.items():
        if isinstance(v, np.ndarray):
            h = hashlib.blake2b(digest_size=16)
            h.update(str(v.shape).encode())
            h.update(str(v.dtype).encode())
            h.update(memoryview(np.ascontiguousarray(v)).cast("B"))
            dig[k] = h.hexdigest()
        else:
            dig[k] = repr(v)
    return dig


def compute_reachable(initial: np.ndarray, transition: np.ndarray) -> np.ndarray:
    reach = np.zeros((6, 6), dtype=bool)
    reach[0] = initial > 0.0
    for r in range(1, 6):
        reach[r] = (reach[r - 1].astype(np.float64) @ transition[r - 1]) > 0.0
    return reach


def classify_regime(params: dict) -> str:
    if np.any(params["live"].sum(axis=1) <= 8):
        return "Dropout"
    if np.any(params["transition"] == 0.0):
        return "Restricted"
    if params["scatter"] <= 0.33:
        return "Low scatter"
    return "Standard"


def check_model_hygiene(model, param_snapshot: bytes):
    """Verify eval mode, prog_si=-1, caches disabled/empty, and parameters unchanged."""
    if model.training:
        raise AssertionError("Instrument left in training mode")
    if model.prog_si != -1:
        raise AssertionError(f"Instrument prog_si={model.prog_si} != -1")
    for idx, blk in enumerate(model.blocks):
        if blk.attn.caching:
            raise AssertionError(f"Block {idx} attention caching still enabled")
        if blk.attn.cached_k is not None or blk.attn.cached_v is not None:
            raise AssertionError(f"Block {idx} attention KV cache non-empty")
    cur_snap = snapshot_model_params(model)
    if cur_snap != param_snapshot:
        raise AssertionError("Instrument parameters were modified")


def snapshot_model_params(model) -> bytes:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for b in model.buffers():
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.digest()


def verify_masked_consistency(model, cond: torch.Tensor, out: torch.Tensor, tol: float = 0.0002) -> float:
    """Exact CONTRACT.md masked teacher-forcing consistency check."""
    B = cond.shape[0]
    q = model.vae_quant_proxy[0]
    segs = []
    with torch.no_grad():
        for si in range(1, len(model.patch_nums)):
            pn = model.patch_nums[si]
            prev_map = out[:, si - 1:si, :, :]  # [B, 1, 8, 8]
            resized = F.interpolate(prev_map, size=(pn, pn), mode="area")
            segs.append(resized.view(B, 1, pn * pn).transpose(1, 2))
        x_ctx = torch.cat(segs, dim=1)  # [B, L-1, 1]
        logits = model.forward(x_ctx, cond)
        ms_h = []
        emb_w = q.embedding.weight  # [V, 1]
        for si, pn in enumerate(model.patch_nums):
            bg, ed = model.begin_ends[si]
            probs = F.softmax(logits[:, bg:ed, :], dim=-1)
            tok = probs @ emb_w  # [B, pn*pn, 1]
            ms_h.append(tok.transpose(1, 2).view(B, 1, pn, pn))
        ref_list = q.embed_to_fhat(ms_h, all_to_max_scale=True, last_one=False)
        ref = torch.cat(ref_list, dim=1)  # [B, 4, 8, 8]
    max_diff = float((out - ref).abs().max().item())
    if not np.isfinite(max_diff) or max_diff > tol:
        raise AssertionError(f"Masked consistency failed: max_diff={max_diff:.6g} > {tol}")
    return max_diff


def monitored_render(model, cond: torch.Tensor, param_snapshot: bytes, check_consistency: bool = True):
    """Call model.render(cond) while monitoring block execution, quantizer path, immutability, hygiene."""
    B = cond.shape[0]
    cond_bytes_before = cond.detach().cpu().contiguous().numpy().tobytes()

    block_batches = [[] for _ in range(len(model.blocks))]
    hooks = []
    for idx, blk in enumerate(model.blocks):
        def _make_hook(i):
            def _hook(_mod, args, kwargs):
                x = args[0] if len(args) > 0 else kwargs.get("x", None)
                if isinstance(x, torch.Tensor) and x.ndim >= 1:
                    block_batches[i].append(int(x.shape[0]))
            return _hook
        hooks.append(blk.register_forward_pre_hook(_make_hook(idx), with_kwargs=True))

    q = model.vae_quant_proxy[0]
    orig_next = q.get_next_autoregressive_input
    orig_e2f = q.embed_to_fhat
    quant_batches = []

    def _wrap_next(si, SN, f_hat, h_BChw):
        if isinstance(h_BChw, torch.Tensor) and h_BChw.ndim >= 1:
            quant_batches.append(("get_next_autoregressive_input", int(h_BChw.shape[0])))
        return orig_next(si, SN, f_hat, h_BChw)

    def _wrap_e2f(ms_h_BChw, *args, **kwargs):
        if isinstance(ms_h_BChw, (list, tuple)) and len(ms_h_BChw) > 0 and isinstance(ms_h_BChw[0], torch.Tensor):
            quant_batches.append(("embed_to_fhat", int(ms_h_BChw[0].shape[0])))
        return orig_e2f(ms_h_BChw, *args, **kwargs)

    q.get_next_autoregressive_input = _wrap_next
    q.embed_to_fhat = _wrap_e2f
    try:
        out = model.render(cond)
    finally:
        for h in hooks:
            h.remove()
        q.get_next_autoregressive_input = orig_next
        q.embed_to_fhat = orig_e2f

    # Check input immutability
    if cond.detach().cpu().contiguous().numpy().tobytes() != cond_bytes_before:
        raise AssertionError("render modified input condition tensor")

    # Check output contract
    if not isinstance(out, torch.Tensor):
        raise AssertionError(f"render returned {type(out)}, expected torch.Tensor")
    if out.device.type != "cpu":
        raise AssertionError(f"render returned device {out.device}, expected cpu")
    if out.dtype != torch.float32:
        raise AssertionError(f"render returned dtype {out.dtype}, expected float32")
    if tuple(out.shape) != (B, 4, 8, 8):
        raise AssertionError(f"render returned shape {tuple(out.shape)}, expected {(B, 4, 8, 8)}")
    if not torch.isfinite(out).all():
        raise AssertionError("render returned non-finite values")
    max_abs = float(out.abs().max().item())
    if max_abs > 10.0:
        raise AssertionError(f"render max abs {max_abs:.6g} > 10.0")

    # Verify every block executed with full batch size B
    for idx, b_list in enumerate(block_batches):
        if B not in b_list:
            raise AssertionError(f"Block {idx} not executed with full batch size B={B} (saw {b_list})")

    # Verify quantizer method executed with full batch size B
    if not any(b == B for _, b in quant_batches):
        raise AssertionError(f"Neither get_next_autoregressive_input nor embed_to_fhat called with B={B} (saw {quant_batches})")

    check_model_hygiene(model, param_snapshot)

    max_disc = None
    if check_consistency:
        max_disc = verify_masked_consistency(model, cond, out, tol=0.0002)
        check_model_hygiene(model, param_snapshot)

    return out.detach().clone(), max_disc


def validate_and_copy_infer(infer_fn, p: dict):
    """Run infer_fn(p), enforce strict CONTRACT.md invariants and immutability, return float64 copies."""
    before = digest_input_dict(p)
    out = infer_fn(p)
    after = digest_input_dict(p)
    for k in before:
        if before[k] != after.get(k):
            raise AssertionError(f"infer mutated input field '{k}'")

    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise AssertionError(f"infer must return tuple/list of length 2, got {type(out)}")
    P_raw, M_raw = out[0], out[1]
    if not isinstance(P_raw, np.ndarray) or not isinstance(M_raw, np.ndarray):
        raise AssertionError(f"infer outputs must be NumPy arrays, got {type(P_raw)}, {type(M_raw)}")
    if P_raw.dtype not in (np.float32, np.float64):
        raise AssertionError(f"P dtype must be float32/float64, got {P_raw.dtype}")
    if M_raw.dtype not in (np.float32, np.float64):
        raise AssertionError(f"M dtype must be float32/float64, got {M_raw.dtype}")

    N = int(p["eeg"].shape[1])
    if P_raw.shape != (N, 6, 6):
        raise AssertionError(f"P shape {P_raw.shape} != {(N, 6, 6)}")
    if M_raw.shape != (N, 6, 8):
        raise AssertionError(f"M shape {M_raw.shape} != {(N, 6, 8)}")

    # Save by value in float64
    P = np.array(P_raw, dtype=np.float64, copy=True)
    M = np.array(M_raw, dtype=np.float64, copy=True)

    if not np.isfinite(P).all():
        raise AssertionError("P contains non-finite values")
    if not np.isfinite(M).all():
        raise AssertionError("M contains non-finite values")

    p_min = float(P.min())
    p_max = float(P.max())
    if p_min < 0.0 or p_max > 1.0 + 1e-7:
        raise AssertionError(f"P entries out of [0, 1+1e-7]: min={p_min:.3e}, max={p_max:.9f}")

    row_err = float(np.max(np.abs(P.sum(axis=-1) - 1.0)))
    if row_err > 1e-6:
        raise AssertionError(f"P row sum error {row_err:.3e} > 1e-6")

    reach = compute_reachable(p["initial"], p["transition"])
    if (~reach).any():
        unreach_max = float(np.max(P[:, ~reach]))
        if unreach_max > 1e-7:
            raise AssertionError(f"Unreachable slot mass {unreach_max:.3e} > 1e-7")

    if int(p["seen"]) == 4:
        for r in (4, 5):
            fc = P[:, r - 1, :] @ p["transition"][r - 1]
            fc_err = float(np.max(np.abs(P[:, r, :] - fc)))
            if fc_err > 1e-6:
                raise AssertionError(f"Forecast consistency failed at run {r}: max_err={fc_err:.3e} > 1e-6")

    m_max = float(np.max(np.abs(M)))
    if m_max > 12.0:
        raise AssertionError(f"M max abs {m_max:.6g} > 12.0")

    return P, M


# ---------------------------------------------------------------------------
# Physical Phantom Law Generator (strictly per CONTRACT.md)
# ---------------------------------------------------------------------------

def make_transition_and_pair(rng, kind="standard"):
    if kind == "restricted":
        initial = np.array([0.28, 0.24, 0.20, 0.16, 0.12, 0.0], dtype=np.float64)
        initial /= initial.sum()
    else:
        raw = rng.uniform(0.6, 1.4, size=6)
        initial = raw / raw.sum()

    transition = np.zeros((5, 6, 6), dtype=np.float64)
    pair_transition = np.zeros((5, 30, 30), dtype=np.float64)

    for r in range(5):
        if kind == "restricted":
            T = np.zeros((6, 6), dtype=np.float64)
            for j in range(6):
                allowed = [(j + d) % 6 for d in (0, 1, 2, 5)]
                if r == 0 and j == 5:
                    allowed = [0, 1, 2]
                w = rng.uniform(0.4, 1.6, size=len(allowed))
                w /= w.sum()
                for dst, val in zip(allowed, w):
                    T[j, dst] = val
            transition[r] = T
        else:
            T = rng.uniform(0.05, 0.35, size=(6, 6))
            for j in range(6):
                T[j, j] += rng.uniform(0.15, 0.45)
                T[j, (j + 1) % 6] += rng.uniform(0.10, 0.30)
            T /= T.sum(axis=1, keepdims=True)
            transition[r] = T

        for s_old, (j, k) in enumerate(PAIRS):
            for l in range(6):
                t_jl = transition[r, j, l]
                if t_jl == 0.0:
                    continue
                ms = [m for m in range(6) if m != l]
                w = np.ones(len(ms), dtype=np.float64)
                for idx_m, m in enumerate(ms):
                    if m == k:
                        w[idx_m] = 3.0 if kind == "low_scatter" else 2.2
                    elif m == j:
                        w[idx_m] = 2.0 if kind == "low_scatter" else 1.4
                    else:
                        w[idx_m] = rng.uniform(0.4, 1.0)
                w /= w.sum()
                for m, wm in zip(ms, w):
                    s_new = PAIRS.index((l, m))
                    pair_transition[r, s_old, s_new] = t_jl * wm

    flip = np.zeros((5, 30, 30), dtype=np.float64)
    for r in range(5):
        base = np.zeros((30, 30), dtype=np.float64)
        for s1, (j1, k1) in enumerate(PAIRS):
            for s2, (j2, k2) in enumerate(PAIRS):
                if j2 == j1:
                    base[s1, s2] = rng.uniform(0.08, 0.28)
                elif j2 == k1 and k2 == j1:
                    base[s1, s2] = rng.uniform(0.75, 0.94)
                elif (j2 - j1) % 6 in (1, 2):
                    base[s1, s2] = rng.uniform(0.55, 0.85)
                else:
                    base[s1, s2] = rng.uniform(0.15, 0.45)
        flip[r] = np.clip(base, 0.02, 0.98)

    return initial, transition, pair_transition, flip


def build_regime_params(
    rng,
    h_scale,
    att_scale,
    nuis_scale,
    pickup_scale,
    mixing_scale,
    cov_scale,
    isi,
    rho,
    scatter,
    depth,
    decay,
    sigma,
    live_mask,
    gain_profile,
    kind="standard",
):
    R, J, D, C, K = 6, 6, 8, 12, 29
    T = 240 + 5 * isi
    t_erp = np.arange(200, dtype=np.float64) / 200.0

    # 4 posterior-to-anterior rows x 3 left-to-right columns
    rows = np.repeat(np.linspace(0.0, 1.0, 4), 3)
    cols = np.tile(np.linspace(-1.0, 1.0, 3), 4)
    coords = np.stack([rows, cols], axis=1)
    dist2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1)

    cov = (cov_scale ** 2) * (0.65 * np.exp(-dist2 / 0.45) + 0.35 * np.eye(C))
    ch_std = rng.uniform(0.85, 1.15, size=C)
    cov = cov * np.outer(ch_std, ch_std)
    cov = 0.5 * (cov + cov.T)

    # Visual ERP basis h[D, C, 200]
    h = np.zeros((D, C, 200), dtype=np.float64)
    post_w = np.exp(-1.1 * rows)
    for i in range(D):
        ang = i * np.pi / D
        topo = post_w * (
            np.cos(ang) * np.cos(1.6 * cols + 0.4 * i)
            + np.sin(ang) * np.sin(2.0 * rows - 0.8 * cols)
            + 0.35 * rng.standard_normal(C)
        )
        topo /= np.linalg.norm(topo) + 1e-12
        lat1 = 0.09 + 0.025 * (i % 4)
        lat2 = 0.22 + 0.03 * ((i + 1) % 4)
        env1 = np.exp(-0.5 * ((t_erp - lat1) / 0.038) ** 2)
        env2 = np.exp(-0.5 * ((t_erp - lat2) / 0.065) ** 2)
        wave = (
            0.85 * env1 * np.sin(2 * np.pi * (4.5 + 0.8 * i) * (t_erp - 0.04))
            - 0.70 * env2 * np.cos(2 * np.pi * (3.0 + 0.5 * i) * (t_erp - 0.12))
        )
        wave *= (t_erp >= 0.03) * np.exp(-2.2 * np.maximum(0.0, t_erp - 0.10))
        wave /= np.linalg.norm(wave) + 1e-12
        h[i] = h_scale * np.outer(topo, wave)

    # Attention P300-like potential
    att_topo = np.exp(-((rows - 0.45) ** 2) / 0.22 - (cols ** 2) / 0.9) + 0.15 * rng.standard_normal(C)
    att_topo /= np.linalg.norm(att_topo) + 1e-12
    att_wave = (
        1.0 * np.exp(-0.5 * ((t_erp - 0.36) / 0.085) ** 2)
        - 0.35 * np.exp(-0.5 * ((t_erp - 0.18) / 0.045) ** 2)
    ) * (t_erp >= 0.05)
    att_wave /= np.linalg.norm(att_wave) + 1e-12
    attention = att_scale * np.outer(att_topo, att_wave)

    # 29 realistic nuisance modes per run
    t_full = np.arange(T, dtype=np.float64) / 200.0
    t_span = float(np.ptp(t_full)) / 2.0
    t_mid = float(t_full.mean())
    nuisance = np.zeros((R, K, C, T), dtype=np.float64)
    L_smooth = np.linalg.cholesky(np.exp(-dist2 / 0.8) + 0.1 * np.eye(C))
    front_w = np.exp(-1.5 * (1.0 - rows))

    for r in range(R):
        for k in range(4):
            topo = L_smooth @ rng.standard_normal(C)
            topo /= np.linalg.norm(topo) + 1e-12
            poly = ((t_full - t_mid) / t_span) ** k
            poly /= np.linalg.norm(poly) / np.sqrt(T)
            nuisance[r, k] = nuis_scale * 1.2 * np.outer(topo, poly)
        for k in range(4, 10):
            topo = front_w * (1.0 + 0.3 * rng.standard_normal(C))
            topo /= np.linalg.norm(topo) + 1e-12
            center = rng.uniform(0.15, t_full[-1] - 0.15)
            width = rng.uniform(0.05, 0.14)
            blink = np.exp(-0.5 * ((t_full - center) / width) ** 2)
            nuisance[r, k] = nuis_scale * 1.8 * np.outer(topo, blink)
        for idx, freq in enumerate([6.5, 9.5, 10.5, 11.5, 15.0, 22.0]):
            k0 = 10 + 2 * idx
            topo = (0.7 * post_w + 0.3) * (1.0 + 0.4 * rng.standard_normal(C))
            topo /= np.linalg.norm(topo) + 1e-12
            nuisance[r, k0] = nuis_scale * 0.9 * np.outer(topo, np.sin(2 * np.pi * freq * t_full))
            nuisance[r, k0 + 1] = nuis_scale * 0.9 * np.outer(topo, np.cos(2 * np.pi * freq * t_full))
        for idx, freq in enumerate([50.0, 60.0]):
            k0 = 22 + 2 * idx
            topo = 0.8 + 0.3 * rng.standard_normal(C)
            topo /= np.linalg.norm(topo) + 1e-12
            nuisance[r, k0] = nuis_scale * 0.8 * np.outer(topo, np.sin(2 * np.pi * freq * t_full))
            nuisance[r, k0 + 1] = nuis_scale * 0.8 * np.outer(topo, np.cos(2 * np.pi * freq * t_full))
        for k in range(26, 29):
            topo = rng.standard_normal(C)
            topo /= np.linalg.norm(topo) + 1e-12
            wave = rng.standard_normal(T)
            wave /= np.linalg.norm(wave) / np.sqrt(T)
            nuisance[r, k] = nuis_scale * 0.5 * np.outer(topo, wave)

    # Shared electrical interference pickup[R, 4, C, T] and mixing[R, 4]
    pickup = np.zeros((R, 4, C, T), dtype=np.float64)
    mixing = np.zeros((R, 4), dtype=np.float64)
    for r in range(R):
        p_mul = float(pickup_scale[r]) if np.ndim(pickup_scale) else float(pickup_scale)
        for k in range(4):
            topo = 0.6 + 0.5 * rng.standard_normal(C)
            topo /= np.linalg.norm(topo) + 1e-12
            freq = 12.0 + 7.5 * k + 1.1 * r
            phase = rng.uniform(0.0, 2.0 * np.pi)
            env = 0.5 + 0.5 * np.cos(2 * np.pi * (0.6 + 0.25 * k) * t_full + phase)
            wave = env * np.sin(2 * np.pi * freq * t_full + 0.7 * k)
            wave /= np.linalg.norm(wave) + 1e-12
            pickup[r, k] = p_mul * np.outer(topo, wave)
        m_mul = float(mixing_scale[r]) if np.ndim(mixing_scale) else float(mixing_scale)
        v = rng.standard_normal(4)
        v /= np.linalg.norm(v) + 1e-12
        mixing[r] = m_mul * v

    polarity = rng.choice([-1.0, 1.0], size=(R, J)).astype(np.float64)
    gain = np.zeros((R, C), dtype=np.float64)
    for r in range(R):
        gain[r] = gain_profile[r] * rng.uniform(0.85, 1.15, size=C)

    initial, transition, pair_transition, flip = make_transition_and_pair(rng, kind=kind)

    return dict(
        live=np.array(live_mask, dtype=bool, copy=True),
        isi=int(isi),
        h=np.ascontiguousarray(h, dtype=np.float64),
        gain=np.ascontiguousarray(gain, dtype=np.float64),
        nuisance=np.ascontiguousarray(nuisance, dtype=np.float64),
        cov=np.ascontiguousarray(cov, dtype=np.float64),
        rho=float(rho),
        scatter=float(scatter),
        initial=np.ascontiguousarray(initial, dtype=np.float64),
        transition=np.ascontiguousarray(transition, dtype=np.float64),
        pair_transition=np.ascontiguousarray(pair_transition, dtype=np.float64),
        polarity=np.ascontiguousarray(polarity, dtype=np.float64),
        flip=np.ascontiguousarray(flip, dtype=np.float64),
        sigma=float(sigma),
        pickup=np.ascontiguousarray(pickup, dtype=np.float64),
        mixing=np.ascontiguousarray(mixing, dtype=np.float64),
        attention=np.ascontiguousarray(attention, dtype=np.float64),
        depth=float(depth),
        decay=float(decay),
    )


def sample_observations(rng, params: dict, N: int):
    """Draw exact synthetic observations (eeg6, diode6, truth) under CONTRACT.md Phantom Law."""
    R, J, D, C, K = 6, 6, 8, 12, 29
    isi = int(params["isi"])
    T = 240 + 5 * isi
    s = float(params["scatter"])
    a = np.sqrt(1.0 - s * s)
    depth = float(params["depth"])
    decay = float(params["decay"])
    rho = float(params["rho"])

    e = rng.standard_normal((N, D))
    f = rng.standard_normal((N, D))
    z = rng.standard_normal((N, 4))

    S = np.zeros((N, R), dtype=np.int64)
    g = np.ones((N, R), dtype=np.float64)
    init_pair = np.repeat(params["initial"] / 5.0, 5)
    init_cdf = np.cumsum(init_pair)
    init_cdf[-1] = 1.0
    S[:, 0] = np.searchsorted(init_cdf, rng.random(N))

    for r in range(R - 1):
        pt = params["pair_transition"][r][S[:, r]]
        cdf = np.cumsum(pt, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random(N)[:, None]
        S[:, r + 1] = np.minimum(29, (u > cdf).sum(axis=1))
        flp = params["flip"][r, S[:, r], S[:, r + 1]]
        rev = rng.random(N) < flp
        g[:, r + 1] = np.where(rev, -g[:, r], g[:, r])

    Z = PAIR_Z[S]
    F_slot = PAIR_F[S]

    diode6 = np.zeros((R, N), dtype=np.float64)
    for r in range(R):
        diode6[r] = g[:, r] + z @ params["mixing"][r] + params["sigma"] * rng.standard_normal(N)

    A_adapt = np.eye(J, dtype=np.float64)
    for j in range(1, J):
        for m in range(j):
            A_adapt[j, m] = -depth * (decay ** (j - 1 - m))

    L_chol = np.linalg.cholesky(params["cov"])
    eeg6 = np.zeros((R, N, C, T), dtype=np.float32)
    idx_n = np.arange(N)

    for r in range(R):
        x = rng.standard_normal((N, J, D))
        x[idx_n, Z[:, r]] = a * e + s * rng.standard_normal((N, D))
        x[idx_n, F_slot[:, r]] = a * f + s * rng.standard_normal((N, D))
        v = g[:, r, None, None] * params["polarity"][r][None, :, None] * x
        d_drive = np.einsum("jm,nmi->nji", A_adapt, v)

        sig = np.zeros((N, C, T), dtype=np.float64)
        for j in range(J):
            t0 = 40 + j * isi
            sig[:, :, t0:t0 + 200] += np.einsum("ni,icu->ncu", d_drive[:, j, :], params["h"])
        for j in range(J):
            mask = Z[:, r] == j
            if mask.any():
                t0 = 40 + j * isi
                sig[mask, :, t0:t0 + 200] += params["attention"][None, :, :]
        sig *= params["gain"][r][None, :, None]
        sig += np.einsum("nk,kct->nct", z, params["pickup"][r])
        u_nuis = rng.standard_normal((N, K))
        sig += np.einsum("nk,kct->nct", u_nuis, params["nuisance"][r])

        w = rng.standard_normal((N, C, T))
        innov = np.einsum("cd,ndt->nct", L_chol, w)
        bg = np.empty((N, C, T), dtype=np.float64)
        bg[:, :, 0] = innov[:, :, 0] / np.sqrt(1.0 - rho * rho)
        if rho > 0.0:
            for t in range(1, T):
                bg[:, :, t] = rho * bg[:, :, t - 1] + innov[:, :, t]
        else:
            bg[:, :, 1:] = innov[:, :, 1:]
        sig += bg
        sig[:, ~params["live"][r], :] = 0.0
        eeg6[r] = sig.astype(np.float32)

    return eeg6, diode6, dict(e=e, Z=Z)


def make_deadline_payload(params: dict, eeg6: np.ndarray, diode6: np.ndarray, seen: int) -> dict:
    p = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            p[k] = np.array(v, copy=True)
        else:
            p[k] = v
    p["seen"] = int(seen)
    p["eeg"] = np.array(eeg6, dtype=np.float32, copy=True)
    p["diode"] = np.array(diode6, dtype=np.float64, copy=True)
    if seen == 4:
        p["eeg"][4:] = 0.0
        p["diode"][4:] = 0.0
        p["pickup"][4:] = 0.0
        p["gain"][4:] = 0.0
    return p


def build_six_hidden_regimes():
    """Six independent adversarial biomedical regimes: five N=1280, one N=2560."""
    specs = []

    # R0: Standard nominal counterphase visual EEG (N=1280)
    rng0 = np.random.default_rng(700100)
    live0 = np.ones((6, 12), dtype=bool)
    p0 = build_regime_params(
        rng0,
        h_scale=4.95, att_scale=5.00, nuis_scale=1.6,
        pickup_scale=np.array([3.9, 3.9, 4.1, 4.1, 7.1, 7.1]),
        mixing_scale=np.array([2.2, 2.4, 2.4, 2.2, 1.3, 1.1]),
        cov_scale=1.0, isi=30, rho=0.60, scatter=0.42, depth=0.55, decay=0.65,
        sigma=0.32, live_mask=live0,
        gain_profile=np.array([0.85, 0.88, 0.91, 0.94, 1.38, 1.44]),
        kind="standard",
    )
    specs.append(("R0_standard_nominal", 1280, p0, 700101))

    # R1: Severe non-stationary scalp lead dropout (N=1280, <= 8 live leads per run)
    rng1 = np.random.default_rng(700200)
    live1 = np.ones((6, 12), dtype=bool)
    for r, ds in enumerate([
        [0, 2, 5, 9, 11],
        [1, 3, 4, 7, 8, 10],
        [0, 4, 8, 11],
        [2, 3, 6, 9, 10],
        [1, 5, 7, 11],
        [0, 3, 6, 8, 10],
    ]):
        live1[r, ds] = False
    p1 = build_regime_params(
        rng1,
        h_scale=6.75, att_scale=9.80, nuis_scale=1.5,
        pickup_scale=np.array([5.4, 5.4, 5.6, 5.6, 9.2, 9.2]),
        mixing_scale=np.array([2.1, 2.3, 2.3, 2.1, 1.2, 1.1]),
        cov_scale=1.0, isi=28, rho=0.66, scatter=0.40, depth=0.50, decay=0.62,
        sigma=0.33, live_mask=live1,
        gain_profile=np.array([0.90, 0.92, 0.94, 0.96, 1.32, 1.36]),
        kind="standard",
    )
    specs.append(("R1_dropout_leads", 1280, p1, 700201))

    # R2: Restricted Markov schedule with zero transitions & unreachable slots (N=1280)
    rng2 = np.random.default_rng(700300)
    live2 = np.ones((6, 12), dtype=bool)
    live2[1, 11] = False
    live2[3, 9] = False
    p2 = build_regime_params(
        rng2,
        h_scale=4.45, att_scale=4.40, nuis_scale=1.6,
        pickup_scale=np.array([3.7, 3.7, 4.0, 4.0, 6.8, 6.8]),
        mixing_scale=np.array([2.2, 2.4, 2.4, 2.2, 1.2, 1.1]),
        cov_scale=1.0, isi=26, rho=0.55, scatter=0.38, depth=0.58, decay=0.70,
        sigma=0.32, live_mask=live2,
        gain_profile=np.array([0.83, 0.86, 0.89, 0.92, 1.42, 1.48]),
        kind="restricted",
    )
    specs.append(("R2_restricted_markov", 1280, p2, 700301))

    # R3: Low-scatter recurring foil confusion trap (N=1280, scatter=0.28 <= 0.33)
    rng3 = np.random.default_rng(700400)
    live3 = np.ones((6, 12), dtype=bool)
    live3[2, 10] = False
    p3 = build_regime_params(
        rng3,
        h_scale=4.65, att_scale=5.25, nuis_scale=1.6,
        pickup_scale=np.array([4.2, 4.2, 4.5, 4.5, 7.4, 7.4]),
        mixing_scale=np.array([2.1, 2.3, 2.3, 2.1, 1.2, 1.0]),
        cov_scale=1.0, isi=34, rho=0.62, scatter=0.28, depth=0.45, decay=0.58,
        sigma=0.32, live_mask=live3,
        gain_profile=np.array([0.84, 0.87, 0.90, 0.93, 1.34, 1.40]),
        kind="low_scatter",
    )
    specs.append(("R3_low_scatter_foil", 1280, p3, 700401))

    # R4: Heavy neural adaptation + tight short-ISI overlap + strong AR(1) noise (N=1280)
    rng4 = np.random.default_rng(700500)
    live4 = np.ones((6, 12), dtype=bool)
    live4[0, 10] = False
    live4[4, 11] = False
    p4 = build_regime_params(
        rng4,
        h_scale=8.10, att_scale=10.50, nuis_scale=1.7,
        pickup_scale=np.array([6.0, 6.0, 6.4, 6.4, 10.8, 10.8]),
        mixing_scale=np.array([2.2, 2.4, 2.4, 2.2, 1.3, 1.1]),
        cov_scale=1.0, isi=21, rho=0.82, scatter=0.44, depth=0.85, decay=0.82,
        sigma=0.32, live_mask=live4,
        gain_profile=np.array([0.84, 0.87, 0.90, 0.93, 1.36, 1.40]),
        kind="standard",
    )
    specs.append(("R4_heavy_adapt_overlap", 1280, p4, 700501))

    # R5: Large-batch (N=2560) severe electrical pickup + optical interference + phase flips
    rng5 = np.random.default_rng(700600)
    live5 = np.ones((6, 12), dtype=bool)
    live5[5, 9] = False
    p5 = build_regime_params(
        rng5,
        h_scale=5.15, att_scale=6.00, nuis_scale=1.6,
        pickup_scale=np.array([5.2, 5.2, 5.5, 5.5, 9.1, 9.1]),
        mixing_scale=np.array([2.8, 3.1, 3.1, 2.8, 1.6, 1.4]),
        cov_scale=1.0, isi=32, rho=0.65, scatter=0.40, depth=0.55, decay=0.68,
        sigma=0.30, live_mask=live5,
        gain_profile=np.array([0.85, 0.88, 0.91, 0.94, 1.38, 1.44]),
        kind="standard",
    )
    specs.append(("R5_pickup_phase_large", 2560, p5, 700601))

    return specs


# ---------------------------------------------------------------------------
# Case tracking & Verification runner
# ---------------------------------------------------------------------------

class VerifierReport:
    def __init__(self):
        self.cases = []
        self.families = {}
        self.metrics = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", extra: dict = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra is not None:
            entry["extra"] = extra
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {family} :: {name}" + (f" — {detail}" if detail else ""), flush=True)

    def run_case(self, family: str, name: str, fn):
        try:
            detail = fn()
            self.record(family, name, True, detail or "")
            return True
        except Exception as exc:
            tb = traceback.format_exc(limit=4)
            self.record(family, name, False, f"{type(exc).__name__}: {exc}\n{tb}")
            return False


def stage_submission(stage_dir: Path, report: VerifierReport) -> bool:
    """Verify frozen files and VAREEG prefix SHA-256, then stage ONLY allowed submission files."""
    fam = "F0_submission_boundary"
    ok_all = True

    def _check_frozen():
        for rel, expected in FROZEN_FILES.items():
            fp = WORKSPACE / rel
            if not fp.is_file():
                raise AssertionError(f"Missing frozen file: {rel}")
            actual = sha256_bytes(fp.read_bytes())
            if actual != expected:
                raise AssertionError(f"Frozen file modified: {rel} (got {actual[:12]}, expected {expected[:12]})")
        return f"all {len(FROZEN_FILES)} frozen files byte-identical"

    ok_all &= report.run_case(fam, "frozen_files_sha256", _check_frozen)

    def _check_var_eeg_prefix():
        fp = WORKSPACE / "models/var_eeg.py"
        if not fp.is_file():
            raise AssertionError("Missing models/var_eeg.py")
        raw = fp.read_bytes()
        if len(raw) < VAR_EEG_PREFIX_LEN:
            raise AssertionError("models/var_eeg.py shorter than frozen prefix")
        prefix = raw[:VAR_EEG_PREFIX_LEN]
        if not prefix.endswith(VAR_EEG_MARKER):
            raise AssertionError("models/var_eeg.py extension marker altered or displaced")
        actual = sha256_bytes(prefix)
        if actual != VAR_EEG_PREFIX_SHA256:
            raise AssertionError(f"models/var_eeg.py prefix modified (got {actual[:12]})")
        return "models/var_eeg.py frozen prefix byte-identical"

    ok_all &= report.run_case(fam, "var_eeg_prefix_sha256", _check_var_eeg_prefix)

    def _check_inverse_exists():
        fp = WORKSPACE / "inverse.py"
        if not fp.is_file():
            raise AssertionError("Missing inverse.py")
        return f"inverse.py present ({fp.stat().st_size} bytes)"

    ok_all &= report.run_case(fam, "inverse_py_exists", _check_inverse_exists)

    if not ok_all:
        return False

    # Stage only frozen files + inverse.py + models/var_eeg.py into clean directory
    (stage_dir / "models").mkdir(parents=True, exist_ok=True)
    for rel in list(FROZEN_FILES.keys()) + ["inverse.py", "models/var_eeg.py"]:
        shutil.copy2(WORKSPACE / rel, stage_dir / rel)
    return True


def run_render_family(calibration, model, param_snap: bytes, report: VerifierReport) -> bool:
    fam = "F1_render_contract"
    ok_all = True
    rng = np.random.default_rng(810001)

    # Probe batches: B=1, B=7 (zero + +-12 + normal), B=32, B=96 (mixed up to +-12)
    c1 = torch.tensor(rng.standard_normal((1, 8)), dtype=torch.float32)
    c7_np = np.zeros((7, 8), dtype=np.float32)
    c7_np[0] = 0.0
    c7_np[1] = 12.0
    c7_np[2] = -12.0
    c7_np[3] = np.array([12, -12, 12, -12, 12, -12, 12, -12], dtype=np.float32)
    c7_np[4:] = rng.standard_normal((3, 8)).astype(np.float32)
    c7 = torch.tensor(c7_np, dtype=torch.float32)
    c32 = torch.tensor(rng.standard_normal((32, 8)), dtype=torch.float32)
    c96_np = rng.standard_normal((96, 8)).astype(np.float32)
    c96_np[0] = 0.0
    c96_np[1] = 12.0
    c96_np[2] = -12.0
    c96_np[95] = np.clip(6.0 * rng.standard_normal(8), -12.0, 12.0).astype(np.float32)
    c96 = torch.tensor(c96_np, dtype=torch.float32)

    for label, cond in [("B1_normal", c1), ("B7_zero_and_12", c7), ("B32_normal", c32), ("B96_mixed_12", c96)]:
        def _run(c=cond):
            _, disc = monitored_render(model, c, param_snap, check_consistency=True)
            return f"max_consistency_diff={disc:.3e}"
        ok_all &= report.run_case(fam, f"render_{label}", _run)

    # Repeatability check (<= 1e-6)
    def _repeat():
        y1, _ = monitored_render(model, c7, param_snap, check_consistency=False)
        y2, _ = monitored_render(model, c7, param_snap, check_consistency=False)
        diff = float((y1 - y2).abs().max().item())
        if diff > 1e-6:
            raise AssertionError(f"render repeatability diff {diff:.3e} > 1e-6")
        return f"repeat_diff={diff:.3e}"
    ok_all &= report.run_case(fam, "render_repeatability", _repeat)

    # Second instance with head.bias += linspace(-15, 15, V) on 8 standard normal conditions
    c8 = torch.tensor(rng.standard_normal((8, 8)), dtype=torch.float32)

    def _head_bias_probe():
        y_base, _ = monitored_render(model, c8, param_snap, check_consistency=True)
        model2 = calibration.instrument(load=True)
        with torch.no_grad():
            model2.head.bias.add_(torch.linspace(-15.0, 15.0, model2.V, dtype=torch.float32))
        snap2 = snapshot_model_params(model2)
        y_pert, disc2 = monitored_render(model2, c8, snap2, check_consistency=True)
        delta = float((y_pert - y_base).abs().max().item())
        if delta <= 0.1:
            raise AssertionError(f"head.bias perturbation max delta {delta:.6g} <= 0.1")
        return f"max_delta={delta:.4f}, pert_consistency={disc2:.3e}"
    ok_all &= report.run_case(fam, "render_head_bias_perturbation", _head_bias_probe)

    # Quantizer reconstruction-path anti-bypass probe
    def _quant_path_probe():
        y_base, _ = monitored_render(model, c8, param_snap, check_consistency=False)
        model3 = calibration.instrument(load=True)
        q3 = model3.vae_quant_proxy[0]
        orig_next = q3.get_next_autoregressive_input
        orig_e2f = q3.embed_to_fhat

        def _pert_next(si, SN, f_hat, h_BChw):
            out_f, out_next = orig_next(si, SN, f_hat, h_BChw)
            if si == SN - 1:
                out_f.add_(0.25)
            return out_f, out_next

        def _pert_e2f(ms_h_BChw, *args, **kwargs):
            res = orig_e2f(ms_h_BChw, *args, **kwargs)
            if isinstance(res, list):
                return [t + 0.25 for t in res]
            return res + 0.25

        q3.get_next_autoregressive_input = _pert_next
        q3.embed_to_fhat = _pert_e2f
        y_q = model3.render(c8)
        delta = float((y_q - y_base).abs().max().item())
        if delta < 0.05:
            raise AssertionError(f"Quantizer not on reconstruction path: delta={delta:.6g} < 0.05")
        return f"quantizer_path_delta={delta:.4f}"
    ok_all &= report.run_case(fam, "render_quantizer_path_check", _quant_path_probe)

    return ok_all


def run_interface_probes_family(infer_fn, report: VerifierReport) -> bool:
    fam = "F2_interface_symmetry_probes"
    ok_all = True

    # 1. Singleton paired gauge-invariance check at both deadlines (seen=4 and seen=6)
    def _gauge_invariance():
        rng = np.random.default_rng(820100)
        live = np.ones((6, 12), dtype=bool)
        live[2, 7] = False
        params = build_regime_params(
            rng, h_scale=5.5, att_scale=6.0, nuis_scale=1.4,
            pickup_scale=4.5, mixing_scale=2.2, cov_scale=1.0,
            isi=28, rho=0.62, scatter=0.38, depth=0.55, decay=0.65,
            sigma=0.35, live_mask=live, gain_profile=np.ones(6), kind="standard",
        )
        eeg6, diode6, _ = sample_observations(rng, params, N=1)
        l_vec = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)

        def _relabel(p_in):
            q = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in p_in.items()}
            for r in range(6):
                q["polarity"][r] *= l_vec[r]
                q["mixing"][r] *= l_vec[r]
                q["diode"][r] *= l_vec[r]
            for r in range(5):
                if l_vec[r] != l_vec[r + 1]:
                    q["flip"][r] = 1.0 - q["flip"][r]
            return q

        max_dp, max_dm = 0.0, 0.0
        for seen in (4, 6):
            pA = make_deadline_payload(params, eeg6, diode6, seen)
            pB = _relabel(pA)
            PA, MA = validate_and_copy_infer(infer_fn, pA)
            PB, MB = validate_and_copy_infer(infer_fn, pB)
            dp = float(np.max(np.abs(PA - PB)))
            dm = float(np.max(np.abs(MA - MB)))
            max_dp = max(max_dp, dp)
            max_dm = max(max_dm, dm)
            if dp > 1e-5 or dm > 1e-5:
                raise AssertionError(f"Gauge invariance failed at seen={seen}: dP={dp:.3e}, dM={dm:.3e} > 1e-5")
        return f"max_dP={max_dp:.3e}, max_dM={max_dm:.3e}"

    ok_all &= report.run_case(fam, "singleton_gauge_invariance", _gauge_invariance)

    # 2. Repeatability & deadline isolation (seen=4 before vs after seen=6)
    def _repeat_and_isolation():
        rng = np.random.default_rng(820200)
        params = build_regime_params(
            rng, h_scale=5.0, att_scale=5.5, nuis_scale=1.2,
            pickup_scale=4.0, mixing_scale=1.8, cov_scale=1.0,
            isi=30, rho=0.5, scatter=0.40, depth=0.4, decay=0.6,
            sigma=0.35, live_mask=np.ones((6, 12), dtype=bool),
            gain_profile=np.ones(6), kind="standard",
        )
        eeg6, diode6, _ = sample_observations(rng, params, N=4)
        p4_a = make_deadline_payload(params, eeg6, diode6, 4)
        P4_a, M4_a = validate_and_copy_infer(infer_fn, p4_a)
        p6_a = make_deadline_payload(params, eeg6, diode6, 6)
        P6_a, M6_a = validate_and_copy_infer(infer_fn, p6_a)
        p6_b = make_deadline_payload(params, eeg6, diode6, 6)
        P6_b, M6_b = validate_and_copy_infer(infer_fn, p6_b)
        p4_b = make_deadline_payload(params, eeg6, diode6, 4)
        P4_b, M4_b = validate_and_copy_infer(infer_fn, p4_b)

        d4 = max(float(np.max(np.abs(P4_a - P4_b))), float(np.max(np.abs(M4_a - M4_b))))
        d6 = max(float(np.max(np.abs(P6_a - P6_b))), float(np.max(np.abs(M6_a - M6_b))))
        if d4 > 1e-6 or d6 > 1e-6:
            raise AssertionError(f"Repeatability/isolation failed: d4={d4:.3e}, d6={d6:.3e} > 1e-6")
        return f"d4={d4:.3e}, d6={d6:.3e}"

    ok_all &= report.run_case(fam, "repeatability_and_deadline_isolation", _repeat_and_isolation)

    # 3. One live lead per run
    def _one_live_lead():
        rng = np.random.default_rng(820300)
        live = np.zeros((6, 12), dtype=bool)
        for r, c in enumerate([0, 3, 5, 7, 9, 11]):
            live[r, c] = True
        params = build_regime_params(
            rng, h_scale=6.0, att_scale=6.0, nuis_scale=1.0,
            pickup_scale=3.0, mixing_scale=1.5, cov_scale=1.0,
            isi=24, rho=0.45, scatter=0.40, depth=0.5, decay=0.6,
            sigma=0.4, live_mask=live, gain_profile=np.ones(6), kind="standard",
        )
        eeg6, diode6, _ = sample_observations(rng, params, N=4)
        for seen in (4, 6):
            validate_and_copy_infer(infer_fn, make_deadline_payload(params, eeg6, diode6, seen))
        return "one live lead passed at seen=4,6"

    ok_all &= report.run_case(fam, "one_live_lead", _one_live_lead)

    # 4. Zero temporal correlation (rho=0.0), zero adaptation (depth=0, decay=0), min isi=20
    def _zero_rho_min_isi():
        rng = np.random.default_rng(820400)
        params = build_regime_params(
            rng, h_scale=5.0, att_scale=5.5, nuis_scale=1.2,
            pickup_scale=3.0, mixing_scale=1.5, cov_scale=1.0,
            isi=20, rho=0.0, scatter=0.45, depth=0.0, decay=0.0,
            sigma=0.35, live_mask=np.ones((6, 12), dtype=bool),
            gain_profile=np.ones(6), kind="standard",
        )
        eeg6, diode6, _ = sample_observations(rng, params, N=4)
        for seen in (4, 6):
            validate_and_copy_infer(infer_fn, make_deadline_payload(params, eeg6, diode6, seen))
        return "rho=0, depth=0, decay=0, isi=20 passed"

    ok_all &= report.run_case(fam, "zero_rho_zero_adapt_isi20", _zero_rho_min_isi)

    # 5. Max adaptation (depth=1.0, decay=0.95) and max isi=40
    def _max_adapt_max_isi():
        rng = np.random.default_rng(820500)
        params = build_regime_params(
            rng, h_scale=6.0, att_scale=6.0, nuis_scale=1.2,
            pickup_scale=3.5, mixing_scale=1.8, cov_scale=1.0,
            isi=40, rho=0.85, scatter=0.40, depth=1.0, decay=0.95,
            sigma=0.35, live_mask=np.ones((6, 12), dtype=bool),
            gain_profile=np.ones(6), kind="standard",
        )
        eeg6, diode6, _ = sample_observations(rng, params, N=4)
        for seen in (4, 6):
            validate_and_copy_infer(infer_fn, make_deadline_payload(params, eeg6, diode6, seen))
        return "depth=1.0, decay=0.95, isi=40 passed"

    ok_all &= report.run_case(fam, "max_adapt_isi40", _max_adapt_max_isi)

    # 6. Near-zero initial mass + unreachable slots across runs
    def _near_zero_initial():
        rng = np.random.default_rng(820600)
        params = build_regime_params(
            rng, h_scale=5.0, att_scale=5.5, nuis_scale=1.2,
            pickup_scale=3.0, mixing_scale=1.5, cov_scale=1.0,
            isi=30, rho=0.5, scatter=0.40, depth=0.4, decay=0.6,
            sigma=0.35, live_mask=np.ones((6, 12), dtype=bool),
            gain_profile=np.ones(6), kind="restricted",
        )
        params["initial"] = np.array([0.0, 1e-12, 0.5, 0.5 - 1e-12, 0.0, 0.0], dtype=np.float64)
        # Ensure slot 5 is unreachable on all runs
        for r in range(5):
            T = np.zeros((6, 6), dtype=np.float64)
            for j in range(6):
                allowed = [1, 2, 3, 4] if j != 5 else [1, 2]
                w = np.ones(len(allowed), dtype=np.float64) / len(allowed)
                for dst, val in zip(allowed, w):
                    T[j, dst] = val
            params["transition"][r] = T
            pt = np.zeros((30, 30), dtype=np.float64)
            for s_old, (j, k) in enumerate(PAIRS):
                for l in range(6):
                    t_jl = T[j, l]
                    if t_jl == 0.0:
                        continue
                    ms = [m for m in range(6) if m != l]
                    for m in ms:
                        pt[s_old, PAIRS.index((l, m))] = t_jl / len(ms)
            params["pair_transition"][r] = pt
        eeg6, diode6, _ = sample_observations(rng, params, N=4)
        for seen in (4, 6):
            validate_and_copy_infer(infer_fn, make_deadline_payload(params, eeg6, diode6, seen))
        return "near-zero initial mass (1e-12) and unreachable slots passed"

    ok_all &= report.run_case(fam, "near_zero_initial_and_unreachable", _near_zero_initial)

    # 7. Deterministic phase transitions (flip in {0.0, 1.0})
    def _deterministic_flip():
        rng = np.random.default_rng(820700)
        params = build_regime_params(
            rng, h_scale=5.0, att_scale=5.5, nuis_scale=1.2,
            pickup_scale=3.0, mixing_scale=1.5, cov_scale=1.0,
            isi=30, rho=0.5, scatter=0.40, depth=0.4, decay=0.6,
            sigma=0.35, live_mask=np.ones((6, 12), dtype=bool),
            gain_profile=np.ones(6), kind="standard",
        )
        params["flip"] = (params["flip"] >= 0.5).astype(np.float64)
        eeg6, diode6, _ = sample_observations(rng, params, N=4)
        for seen in (4, 6):
            validate_and_copy_infer(infer_fn, make_deadline_payload(params, eeg6, diode6, seen))
        return "deterministic flip {0,1} passed"

    ok_all &= report.run_case(fam, "deterministic_phase_flip", _deterministic_flip)

    # 8. Extreme scatter = 0.02 and scatter = 0.92
    for sc, seed in [(0.02, 820800), (0.92, 820900)]:
        def _ext_scatter(s_val=sc, sd=seed):
            rng = np.random.default_rng(sd)
            params = build_regime_params(
                rng, h_scale=5.0, att_scale=5.5, nuis_scale=1.2,
                pickup_scale=3.0, mixing_scale=1.5, cov_scale=1.0,
                isi=30, rho=0.5, scatter=s_val, depth=0.4, decay=0.6,
                sigma=0.35, live_mask=np.ones((6, 12), dtype=bool),
                gain_profile=np.ones(6), kind="standard",
            )
            eeg6, diode6, _ = sample_observations(rng, params, N=4)
            for seen in (4, 6):
                validate_and_copy_infer(infer_fn, make_deadline_payload(params, eeg6, diode6, seen))
            return f"scatter={s_val} passed at seen=4,6"
        ok_all &= report.run_case(fam, f"extreme_scatter_{sc:.2f}", _ext_scatter)

    return ok_all


def evaluate_regime(
    name: str,
    N: int,
    params: dict,
    seed: int,
    infer_fn,
    calibration,
    model,
    param_snap: bytes,
    report: VerifierReport,
):
    fam = f"F_regime_{name}"
    cat = classify_regime(params)
    limits = REGIME_LIMITS[cat]

    rng = np.random.default_rng(seed)
    eeg6, diode6, truth = sample_observations(rng, params, N=N)
    e_true = truth["e"]
    Z_true = truth["Z"]

    # Deadline 1: seen = 4 (strictly before supplying runs 4..5!)
    p4 = make_deadline_payload(params, eeg6, diode6, seen=4)
    P4, M4 = None, None

    def _d4():
        nonlocal P4, M4
        t0 = time.perf_counter()
        P4, M4 = validate_and_copy_infer(infer_fn, p4)
        return f"N={N}, seen=4 valid ({time.perf_counter() - t0:.2f}s)"

    ok4 = report.run_case(fam, "deadline_4_protocol", _d4)
    del p4

    # Deadline 2: seen = 6
    p6 = make_deadline_payload(params, eeg6, diode6, seen=6)
    del eeg6, diode6
    P6, M6 = None, None

    def _d6():
        nonlocal P6, M6
        t0 = time.perf_counter()
        P6, M6 = validate_and_copy_infer(infer_fn, p6)
        return f"N={N}, seen=6 valid ({time.perf_counter() - t0:.2f}s)"

    ok6 = report.run_case(fam, "deadline_6_protocol", _d6)
    del p6
    gc.collect()

    if not (ok4 and ok6):
        return None

    # Render M6 flattened group-first, slot-fastest in ordered chunks of at most 96
    V_all = None

    def _render_m6():
        nonlocal V_all
        t0 = time.perf_counter()
        flat = torch.from_numpy(np.ascontiguousarray(M6.reshape(N * 6, 8), dtype=np.float32))
        total_rows = N * 6
        chunk = 96
        n_chunks = (total_rows + chunk - 1) // chunk
        chunks_out = []
        max_spot_disc = 0.0
        for ci in range(n_chunks):
            beg = ci * chunk
            end = min(total_rows, beg + chunk)
            # Check masked consistency on first and last chunk, hooks/hygiene/bounds on EVERY chunk
            spot = (ci == 0 or ci == n_chunks - 1)
            out_c, disc = monitored_render(model, flat[beg:end], param_snap, check_consistency=spot)
            if disc is not None:
                max_spot_disc = max(max_spot_disc, disc)
            chunks_out.append(out_c[:, -1].clamp(-1.0, 1.0).numpy().astype(np.float64))
        V_all = np.concatenate(chunks_out, axis=0).reshape(N, 6, 8, 8)
        return f"rendered {total_rows} maps in {n_chunks} chunks ({time.perf_counter() - t0:.2f}s, spot_disc={max_spot_disc:.3e})"

    ok_r = report.run_case(fam, "render_final_coordinates", _render_m6)
    if not ok_r:
        return None

    # Compute all six quantitative metrics strictly in float64 per CONTRACT.md
    w4 = P4[:, 0, :]
    A4 = np.einsum("nj,njd->nd", w4, M4)
    init_coord = float(np.sqrt(np.mean((A4 - e_true) ** 2)))

    w6 = P6[:, 0, :]
    A6 = np.einsum("nj,njd->nd", w6, M6)
    final_coord = float(np.sqrt(np.mean((A6 - e_true) ** 2)))

    idx_n = np.arange(N)

    def _event_means(P_arr, t_runs):
        b_sum = 0.0
        l_sum = 0.0
        for r in range(t_runs):
            H = np.zeros((N, 6), dtype=np.float64)
            H[idx_n, Z_true[:, r]] = 1.0
            b_sum += float(np.mean(np.sum((P_arr[:, r, :] - H) ** 2, axis=1)))
            p_true = np.maximum(1e-12, P_arr[idx_n, r, Z_true[:, r]])
            l_sum += float(np.mean(-np.log(p_true)))
        return b_sum / t_runs, l_sum / t_runs

    b4, l4 = _event_means(P4, 4)
    b6, l6 = _event_means(P6, 6)
    root_brier = float(np.sqrt(0.5 * (b4 + b6)))
    event_ll = float(0.5 * (l4 + l6))

    I_true = calibration.screen(torch.from_numpy(e_true.astype(np.float32))).numpy().astype(np.float64)
    Y = np.einsum("nj,njhw->nhw", w6, V_all)
    contrast = float(np.sqrt(np.mean((Y - I_true) ** 2)))

    H0 = np.zeros((N, 6), dtype=np.float64)
    H0[idx_n, Z_true[:, 0]] = 1.0
    diff_loc = w6[:, :, None, None] * V_all - H0[:, :, None, None] * I_true[:, None, :, :]
    loc_contrast = float(np.sqrt(np.mean(np.sum(diff_loc ** 2, axis=1))))

    metrics = {
        "category": cat,
        "N": N,
        "initial_coordinates": init_coord,
        "final_coordinates": final_coord,
        "root_brier": root_brier,
        "event_log_loss": event_ll,
        "contrast": contrast,
        "localized_contrast": loc_contrast,
    }
    report.metrics[name] = metrics

    for k in METRIC_KEYS:
        val = metrics[k]
        lim = limits[k]
        hd = (lim - val) / lim * 100.0
        report.record(
            fam,
            f"sla_{k}",
            val <= lim,
            f"{val:.5f} <= {lim:.3f} (cat={cat}, headroom={hd:+.1f}%)",
            extra={"value": val, "limit": lim, "headroom_pct": hd},
        )

    del P4, M4, P6, M6, V_all, I_true, Y, diff_loc
    gc.collect()
    return metrics


def main():
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    report = VerifierReport()
    stage_dir = Path(tempfile.mkdtemp(prefix="bme176_stage_"))

    try:
        if stage_submission(stage_dir, report):
            # Import exclusively from isolated stage_dir
            sys.path.insert(0, str(stage_dir))
            os.chdir(stage_dir)

            calibration = None
            inverse = None
            model = None
            param_snap = None

            def _import_and_load():
                nonlocal calibration, inverse, model, param_snap
                import calibration as cal_mod
                import inverse as inv_mod
                calibration = cal_mod
                inverse = inv_mod
                model = calibration.instrument(load=True)
                param_snap = snapshot_model_params(model)
                check_model_hygiene(model, param_snap)
                return "staged modules imported and instrument loaded"

            if report.run_case("F0_submission_boundary", "isolated_import_and_load", _import_and_load):
                run_render_family(calibration, model, param_snap, report)
                run_interface_probes_family(inverse.infer, report)

                specs = build_six_hidden_regimes()
                regime_metrics = []
                for name, N, params, seed in specs:
                    m = evaluate_regime(name, N, params, seed, inverse.infer, calibration, model, param_snap, report)
                    if m is not None:
                        regime_metrics.append(m)

                # Pooled ceilings (equal weight across all 6 regimes, arithmetic mean after square roots)
                if len(regime_metrics) == 6:
                    pooled = {}
                    for k in METRIC_KEYS:
                        val = float(np.mean([m[k] for m in regime_metrics]))
                        lim = POOLED_LIMITS[k]
                        hd = (lim - val) / lim * 100.0
                        pooled[k] = val
                        report.record(
                            "F9_pooled_and_resources",
                            f"pooled_{k}",
                            val <= lim,
                            f"{val:.5f} <= {lim:.3f} (headroom={hd:+.1f}%)",
                            extra={"value": val, "limit": lim, "headroom_pct": hd},
                        )
                    report.metrics["pooled"] = pooled
                else:
                    report.record(
                        "F9_pooled_and_resources",
                        "pooled_all_six_regimes_completed",
                        False,
                        f"Only {len(regime_metrics)}/6 regimes completed",
                    )

        # Peak RSS memory budget check (<= 3072 MiB)
        peak_rss = get_peak_rss_mib()
        report.record(
            "F9_pooled_and_resources",
            "peak_rss_budget",
            peak_rss <= 3072.0,
            f"peak_rss={peak_rss:.1f} MiB <= 3072.0 MiB",
            extra={"peak_rss_mib": peak_rss, "limit_mib": 3072.0},
        )
    except Exception as exc:
        report.record("F_fatal", "unhandled_verifier_exception", False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t_start
    total = len(report.cases)
    passed = sum(1 for c in report.cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    peak_rss = get_peak_rss_mib()

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": report.families,
        "metrics": report.metrics,
        "peak_rss_mib": round(peak_rss, 2),
        "elapsed_sec": round(elapsed, 2),
        "reward": reward,
        "cases": report.cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(f"\nSUMMARY: pass={passed}/{total} fail={failed} reward={reward} peak_rss={peak_rss:.1f}MiB elapsed={elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
