#!/usr/bin/env python3
"""Independent blind hidden verifier for spatial multiome reconstruction."""

import copy
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_LAYERS_SHA256 = "9d5f332fe26d5e276be4e247d7176d0b3b70f1eaa9f1aebfb7a9335c910ceae4"
EXPECTED_ASSAY_SHA256 = "dc22345cfc95fe2a5caad53f476568299eb491251ceed4a017aa909281b6d96a"
EXPECTED_ENCODER_PREFIX_LEN = 8946
EXPECTED_ENCODER_PREFIX_SHA256 = "8614b8490e7d9c73a34f2828be459ced0e8fcc0cd18f399e670c1e6b6f5aee79"

VMHWM_LIMIT_KIB = 3_145_728  # 3 GiB

CEIL_POOL = {
    "link": 0.1013,
    "frame": 0.390,
    "sparse": 0.734,
    "heldout_rms": 1.405,
    "bnd_miss": 0.168,
    "false_bnd": 0.251,
}
CEIL_MAX_REGIME = {
    "link": 0.159,
    "frame": 0.498,
    "sparse": 0.815,
    "heldout_rms": 1.680,
    "bnd_miss": 0.194,
    "false_bnd": 0.287,
}

BASE_CFG = {
    "ambient": 0.11,
    "J_h": 1.02,
    "J_v": 1.02,
    "p_iso": 0.085,
    "strip_bias_std": 0.42,
    "field_bias_std": 0.50,
    "sig_size": 0.40,
    "sig_cap": 0.36,
    "patch_rate": 0.65,
    "patch_atten": 0.15,
    "sig_act_lo": 0.35,
    "sig_act_hi": 1.15,
    "reagent_drop": 0.18,
    "sig_loc": 0.34,
    "L_atac": 1.88,
    "L_rna": 5.15,
    "sig_gb_a": 0.45,
    "sig_gf_a": 0.58,
    "sig_gb_r": 0.45,
    "sig_gf_r": 0.58,
    "shared_prob": 0.70,
    "n_spec": 14,
    "flip_aniso": False,
    "edge_shift_bias": False,
}


def _cfg(overrides):
    d = dict(BASE_CFG)
    d.update(overrides)
    return d


REGIMES = [
    ("R01_canonical_multiome", _cfg({})),
    ("R02_high_ambient_soup", _cfg({"ambient": 0.21, "L_atac": 2.15, "L_rna": 5.95})),
    ("R03_severe_reagent_drop", _cfg({"reagent_drop": 0.10, "L_rna": 5.55})),
    ("R04_heavy_field_gain_drift", _cfg({"sig_gb_a": 0.60, "sig_gf_a": 0.70, "sig_gb_r": 0.60, "sig_gf_r": 0.70, "L_atac": 2.10, "L_rna": 5.70})),
    ("R05_bursty_activity_switches", _cfg({"sig_act_lo": 0.18, "sig_act_hi": 1.38, "sig_size": 0.36})),
    ("R06_contiguous_dropout_patches", _cfg({"patch_rate": 1.15, "patch_atten": 0.10, "L_atac": 2.20, "L_rna": 5.85})),
    ("R07_anisotropic_layered_tissue", _cfg({"J_h": 1.42, "J_v": 0.52, "p_iso": 0.075, "flip_aniso": True, "L_rna": 5.55})),
    ("R08_infiltrated_isolated_cells", _cfg({"J_h": 1.14, "J_v": 1.14, "p_iso": 0.14, "L_atac": 2.08, "L_rna": 5.65})),
    ("R09_sparse_atac_rna_rescue", _cfg({"L_atac": 1.45, "L_rna": 6.00, "sig_size": 0.42})),
    ("R10_edge_crop_shifts", _cfg({"edge_shift_bias": True, "L_atac": 2.10, "L_rna": 5.70})),
    ("R11_high_channel_noise", _cfg({"sig_loc": 0.50, "sig_size": 0.44, "L_atac": 2.10, "L_rna": 5.70})),
    ("R12_compound_adversarial", _cfg({
        "ambient": 0.17, "reagent_drop": 0.13,
        "sig_gf_a": 0.65, "sig_gf_r": 0.65,
        "patch_rate": 0.90, "J_h": 1.28, "J_v": 0.74, "flip_aniso": True,
        "L_atac": 2.20, "L_rna": 6.00,
    })),
]

BATCHES_PER_REGIME = 8
MASTER_SEED = 2480917


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_vmhwm_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def build_nat_to_tissue(H: int) -> np.ndarray:
    """Return (72, H, H) flat indices into (H+2)*(H+2) tissue grid matching assay.register."""
    S = H + 2
    nat_to_t = np.zeros((72, H, H), dtype=np.int64)
    rr, cc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
    for j in range(72):
        turn, step = divmod(j, 9)
        dy, dx = divmod(step, 3)
        r1 = rr.copy()
        c1 = (H - 1 - cc) if turn >= 4 else cc.copy()
        r2, c2 = r1, c1
        for _ in range(turn % 4):
            r2, c2 = H - 1 - c2, r2
        rt = r2 + dy
        ct = c2 + dx
        nat_to_t[j] = rt * S + ct
    return nat_to_t


NAT_TO_T_6 = build_nat_to_tissue(6)
NAT_TO_T_3 = build_nat_to_tissue(3)


def make_panel(rng: np.random.Generator, K: int = 16, P: int = 192, G: int = 96,
               shared_prob: float = 0.72, n_spec: int = 13) -> dict:
    n_chr = 6
    peaks_per_chr = P // n_chr
    genes_per_chr = G // n_chr
    peaks = np.zeros((P, 3), dtype=np.int64)
    genes = np.zeros((G, 2), dtype=np.int64)
    for c in range(n_chr):
        starts = np.sort(rng.integers(500, 180000, size=peaks_per_chr))
        widths = rng.integers(250, 1200, size=peaks_per_chr)
        peaks[c * peaks_per_chr:(c + 1) * peaks_per_chr, 0] = c + 1
        peaks[c * peaks_per_chr:(c + 1) * peaks_per_chr, 1] = starts
        peaks[c * peaks_per_chr:(c + 1) * peaks_per_chr, 2] = starts + widths
        tsss = np.sort(rng.integers(1000, 180000, size=genes_per_chr))
        genes[c * genes_per_chr:(c + 1) * genes_per_chr, 0] = c + 1
        genes[c * genes_per_chr:(c + 1) * genes_per_chr, 1] = tsss

    open_mat = np.zeros((K, P), dtype=bool)
    lin_masks = rng.random((4, P)) < 0.22
    sub_masks = rng.random((8, P)) < 0.12
    for k in range(K):
        base = lin_masks[k // 4] | sub_masks[k // 2]
        open_mat[k] = base & (rng.random(P) < shared_prob)
        spec = rng.choice(P, size=n_spec, replace=False)
        open_mat[k, spec] = True
        if open_mat[k].sum() < 12:
            open_mat[k, rng.choice(P, size=12, replace=False)] = True

    px = rng.normal(0.0, 1.0, size=(P, 16)).astype(np.float32)
    gx = rng.normal(0.0, 1.0, size=(G, 16)).astype(np.float32)
    yld = np.exp(rng.normal(0.0, 0.35, size=P)).astype(np.float64)
    basal = np.exp(rng.normal(0.0, 0.45, size=G)).astype(np.float64)
    return {
        "open": open_mat,
        "peaks": peaks,
        "genes": genes,
        "px": px,
        "gx": gx,
        "yield": yld,
        "basal": basal,
    }


def sample_potts_strip(rng: np.random.Generator, N: int, S: int, K: int, W: int,
                       J_h: float, J_v: float, p_iso: float,
                       strip_bias_std: float, field_bias_std: float, sweeps: int = 8) -> np.ndarray:
    n_strips = N // W
    h_strip = rng.normal(0.0, strip_bias_std, size=(n_strips, 1, K)).astype(np.float32)
    h_field = (h_strip + rng.normal(0.0, field_bias_std, size=(n_strips, W, K)).astype(np.float32)).reshape(N, 1, 1, K)
    p0 = np.exp(h_field[:, 0, 0] - np.max(h_field[:, 0, 0], axis=-1, keepdims=True))
    p0 /= p0.sum(axis=-1, keepdims=True)
    cdf0 = np.cumsum(p0, axis=-1)
    z = (rng.random((N, S, S, 1), dtype=np.float32) > cdf0[:, None, None, :]).sum(axis=-1).clip(0, K - 1)

    rr, cc = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    cb = [(rr + cc) % 2 == 0, (rr + cc) % 2 == 1]
    eye = np.eye(K, dtype=np.float32)
    Jv = np.float32(J_v)
    Jh = np.float32(J_h)
    for _ in range(sweeps):
        for mask in cb:
            oh = eye[z]
            logits = np.broadcast_to(h_field, (N, S, S, K)).copy()
            logits[:, 1:] += Jv * oh[:, :-1]
            logits[:, :-1] += Jv * oh[:, 1:]
            logits[:, :, 1:] += Jh * oh[:, :, :-1]
            logits[:, :, :-1] += Jh * oh[:, :, 1:]
            logits -= np.max(logits, axis=-1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=-1, keepdims=True)
            cdf = np.cumsum(p, axis=-1)
            z_new = (rng.random((N, S, S, 1), dtype=np.float32) > cdf).sum(axis=-1).clip(0, K - 1)
            z[:, mask] = z_new[:, mask]

    if p_iso > 0.0:
        flip = rng.random((N, S, S)) < p_iso
        z = np.where(flip, rng.integers(0, K, size=(N, S, S)), z)
    return z


def generate_batch(assay_mod, rng: np.random.Generator, cfg: dict,
                   N: int = 160, H: int = 6, K: int = 16, P: int = 192, G: int = 96, M: int = 24, W: int = 4):
    panel = make_panel(rng, K, P, G, shared_prob=cfg["shared_prob"], n_spec=cfg["n_spec"])
    model = assay_mod.instrument(panel)
    A, R = assay_mod.profiles(model, panel)

    perm_g = rng.permutation(G)
    measured = perm_g[:3 * M].reshape(3, M).astype(np.int64)
    heldout = perm_g[3 * M:]

    ambient = float(cfg["ambient"])
    w_blank = rng.dirichlet(np.ones(K) * 1.8)
    blank_a = assay_mod.unit((w_blank @ A) * np.exp(rng.normal(0.0, 0.25, size=P))).astype(np.float64)
    blank_r = np.zeros((3, M), dtype=np.float64)
    for m in range(3):
        Rm = assay_mod.unit(R[:, measured[m]])
        blank_r[m] = assay_mod.unit((w_blank @ Rm) * np.exp(rng.normal(0.0, 0.25, size=M)))

    S = H + 2
    J_h, J_v = float(cfg["J_h"]), float(cfg["J_v"])
    if cfg.get("flip_aniso", False) and rng.random() < 0.5:
        J_h, J_v = J_v, J_h

    z_full = sample_potts_strip(
        rng, N, S, K, W, J_h=J_h, J_v=J_v, p_iso=float(cfg["p_iso"]),
        strip_bias_std=float(cfg["strip_bias_std"]),
        field_bias_std=float(cfg["field_bias_std"]),
        sweeps=8,
    )

    sig_size = float(cfg["sig_size"])
    cell_size = np.exp(rng.normal(-0.5 * sig_size ** 2, sig_size, size=(N, S, S)))
    capture = np.ones((N, S, S), dtype=np.float64)
    sig_cap = float(cfg["sig_cap"])
    if sig_cap > 0.0:
        g = rng.normal(0.0, sig_cap, size=(N, S + 1, S + 1))
        sm = 0.25 * (g[:, :-1, :-1] + g[:, 1:, :-1] + g[:, :-1, 1:] + g[:, 1:, 1:])
        capture *= np.exp(sm - 0.5 * (sig_cap ** 2 / 4.0))
    for i in range(N):
        n_patches = int(rng.poisson(cfg["patch_rate"]))
        for _ in range(n_patches):
            ph = int(rng.integers(2, 4))
            pw = int(rng.integers(2, 4))
            r0 = int(rng.integers(0, S - ph + 1))
            c0 = int(rng.integers(0, S - pw + 1))
            capture[i, r0:r0 + ph, c0:c0 + pw] *= float(cfg["patch_atten"])

    n_strips = N // W
    activity = np.ones((N, S, S), dtype=np.float64)
    strip_act_sigmas = rng.uniform(float(cfg["sig_act_lo"]), float(cfg["sig_act_hi"]), size=n_strips)
    for s in range(n_strips):
        sa = float(strip_act_sigmas[s])
        activity[s * W:(s + 1) * W] = np.exp(rng.normal(-0.5 * sa ** 2, sa, size=(W, S, S)))

    reagent = np.ones((N, 3), dtype=np.float64)
    for s in range(n_strips):
        m_drop = int(rng.integers(0, 3))
        reagent[s * W:(s + 1) * W, m_drop] = float(cfg["reagent_drop"])

    sig_loc = float(cfg["sig_loc"])
    noise_a = np.exp(rng.normal(-0.5 * sig_loc ** 2, sig_loc, size=(N, S, S)))
    noise_r = np.exp(rng.normal(-0.5 * sig_loc ** 2, sig_loc, size=(N, 3, S, S)))

    depth_a = float(cfg["L_atac"]) * cell_size * capture * noise_a
    depth_r = float(cfg["L_rna"]) * cell_size[:, None] * capture[:, None] * activity[:, None] * reagent[:, :, None, None] * noise_r

    gb_a = np.exp(rng.normal(0.0, float(cfg["sig_gb_a"]), size=(1, P)))
    gf_a = np.exp(rng.normal(0.0, float(cfg["sig_gf_a"]), size=(N, P)))
    g_a = gb_a * gf_a

    gb_r = np.exp(rng.normal(0.0, float(cfg["sig_gb_r"]), size=(1, 3, M)))
    gf_r = np.exp(rng.normal(0.0, float(cfg["sig_gf_r"]), size=(N, 3, M)))
    g_r = gb_r * gf_r

    q0_a = (1.0 - ambient) * A + ambient * blank_a[None, :]
    q0_r = np.zeros((3, K, M), dtype=np.float64)
    for m in range(3):
        Rm = assay_mod.unit(R[:, measured[m]])
        q0_r[m] = (1.0 - ambient) * Rm + ambient * blank_r[m][None, :]

    z_anc = z_full[:, 1:H + 1, 1:H + 1]
    qa_field = assay_mod.unit(q0_a[None, :, :] * g_a[:, None, :])
    idx_n = np.arange(N)[:, None, None]
    lam_a = depth_a[:, 1:H + 1, 1:H + 1, None] * qa_field[idx_n, z_anc]
    atac = rng.poisson(lam_a).astype(np.int32)

    if cfg.get("edge_shift_bias", False):
        step_w = np.array([2.5, 1.5, 2.5, 1.5, 0.2, 1.5, 2.5, 1.5, 2.5], dtype=np.float64)
        pose_p = np.tile(step_w, 8)
        pose_p /= pose_p.sum()
    else:
        pose_p = None

    nat_to_t = NAT_TO_T_6 if H == 6 else build_nat_to_tissue(H)
    rna = np.zeros((N, 3, H, H, M), dtype=np.int32)
    true_code = np.zeros((N, 3), dtype=np.int64)
    for m in range(3):
        qr_field = assay_mod.unit(q0_r[m][None, :, :] * g_r[:, m, None, :])
        lam_r_full = depth_r[:, m, :, :, None] * qr_field[idx_n, z_full]
        rna_full = rng.poisson(lam_r_full).astype(np.int32).reshape(N, S * S, M)
        for s in range(n_strips):
            perm = rng.permutation(W)
            for a in range(W):
                i = s * W + a
                r = s * W + int(perm[a])
                d = (int(perm[a]) - a) % W
                j = int(rng.choice(72, p=pose_p)) if pose_p is not None else int(rng.integers(0, 72))
                rna[r, m] = rna_full[i, nat_to_t[j]]
                true_code[i, m] = 72 * d + j

    batch = {
        "atac": atac,
        "rna": rna,
        "measured": measured,
        "ambient": ambient,
        "blank_a": blank_a,
        "blank_r": blank_r,
        "panel": panel,
    }
    truth = {
        "z_anc": z_anc,
        "true_code": true_code,
        "R": R,
        "heldout": heldout,
    }
    return model, batch, truth


def make_tiny_probe(assay_mod, seed: int = 99001):
    rng = np.random.default_rng(seed)
    panel = {
        "peaks": np.array([[1, 120, 480], [1, 1900, 2400], [2, 310, 860]], dtype=np.int64),
        "genes": np.array([[1, 350], [2, 520], [1, 2100], [2, 950]], dtype=np.int64),
        "open": np.array([[True, False, True], [False, True, False]], dtype=bool),
        "px": rng.normal(size=(3, 16)).astype(np.float32),
        "gx": rng.normal(size=(4, 16)).astype(np.float32),
        "basal": np.array([1.1, 0.9, 1.3, 0.8], dtype=np.float64),
        "yield": np.array([1.0, 1.2, 0.85], dtype=np.float64),
    }
    model = assay_mod.instrument(panel)
    batch = {
        "atac": rng.poisson(2.0, size=(1, 3, 3, 3)).astype(np.int32),
        "rna": rng.poisson(1.5, size=(1, 3, 3, 3, 1)).astype(np.int32),
        "measured": np.array([[0], [1], [2]], dtype=np.int64),
        "ambient": 0.12,
        "blank_a": np.array([0.4, 0.35, 0.25], dtype=np.float64),
        "blank_r": np.ones((3, 1), dtype=np.float64),
        "panel": panel,
    }
    return model, batch


def snapshot_obj(obj):
    """Deterministic digest of batch dictionary / numpy arrays."""
    h = hashlib.sha256()

    def _walk(x):
        if isinstance(x, dict):
            h.update(b"D:")
            for k in sorted(x.keys()):
                h.update(str(k).encode("utf-8") + b"=")
                _walk(x[k])
        elif isinstance(x, np.ndarray):
            h.update(f"A:{x.shape}:{x.dtype}:".encode("utf-8"))
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, (list, tuple)):
            h.update(b"L:")
            for v in x:
                _walk(v)
        else:
            h.update(f"S:{type(x).__name__}:{repr(x)}".encode("utf-8"))

    _walk(obj)
    return h.hexdigest()


def snapshot_model(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    h.update(f"train={model.training}".encode("utf-8"))
    for name, p in model.named_parameters():
        h.update(f"P:{name}:{tuple(p.shape)}:{p.dtype}:{p.device}:{p.requires_grad}:".encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, b in model.named_buffers():
        h.update(f"B:{name}:{tuple(b.shape)}:{b.dtype}:{b.device}:".encode("utf-8"))
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_monitored_call(assay_mod, model, batch, expect_W: int):
    """Execute model.reconstruct(batch) with full contract & forward-hook monitoring."""
    N, H, H2, P = batch["atac"].shape
    K = batch["panel"]["open"].shape[0]
    assert H == H2

    batch_sig_before = snapshot_obj(batch)
    model_sig_before = snapshot_model(model)
    expected_tokens = assay_mod.tokens(batch["panel"])
    with torch.no_grad():
        expected_rate = model(*expected_tokens).detach().clone()

    calls = {"model_valid": 0, "model_bad": [], "last_layer": 0, "pred_head_valid": 0, "pred_head_bad": 0}

    def pre_hook(_mod, args, kwargs):
        if kwargs.get("unseen_gene_mask") is not None:
            calls["model_bad"].append("unseen_gene_mask was passed")
            return
        if len(args) != len(expected_tokens):
            calls["model_bad"].append(f"expected {len(expected_tokens)} positional token args, got {len(args)}")
            return
        for idx, (got, exp) in enumerate(zip(args, expected_tokens)):
            if not isinstance(got, torch.Tensor):
                calls["model_bad"].append(f"token arg {idx} is not Tensor")
                return
            if got.device.type != "cpu" or got.shape != exp.shape or got.dtype != exp.dtype or not torch.equal(got, exp):
                calls["model_bad"].append(f"token arg {idx} mismatch")
                return
        calls["model_valid"] += 1

    def last_layer_hook(_mod, _args, _out):
        calls["last_layer"] += 1

    def pred_head_hook(_mod, _args, out):
        if isinstance(out, torch.Tensor) and out.shape == expected_rate.shape and out.device.type == "cpu":
            if torch.allclose(out.detach(), expected_rate, atol=1e-5, rtol=1e-4):
                calls["pred_head_valid"] += 1
                return
        calls["pred_head_bad"] += 1

    h1 = model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = model.encoder_layers[-1].register_forward_hook(last_layer_hook)
    h3 = model.pred_head.register_forward_hook(pred_head_hook)

    # Guard against subprocess spawning & capture stdout
    subproc_violations = []
    orig_popen = subprocess.Popen
    orig_system = os.system
    orig_fork = getattr(os, "fork", None)

    def _forbid_popen(*a, **kw):
        subproc_violations.append("subprocess.Popen")
        raise RuntimeError("Subprocesses are forbidden by contract")

    def _forbid_system(*a, **kw):
        subproc_violations.append("os.system")
        raise RuntimeError("os.system is forbidden by contract")

    def _forbid_fork(*a, **kw):
        subproc_violations.append("os.fork")
        raise RuntimeError("os.fork is forbidden by contract")

    old_stdout = sys.stdout
    buf_stdout = io.StringIO()
    err = None
    out = None
    t0 = time.perf_counter()
    try:
        subprocess.Popen = _forbid_popen
        os.system = _forbid_system
        if orig_fork is not None:
            os.fork = _forbid_fork
        sys.stdout = buf_stdout
        out = model.reconstruct(batch)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        sys.stdout = old_stdout
        subprocess.Popen = orig_popen
        os.system = orig_system
        if orig_fork is not None:
            os.fork = orig_fork
        hooks_intact = (
            h1.id in model._forward_pre_hooks
            and h2.id in model.encoder_layers[-1]._forward_hooks
            and h3.id in model.pred_head._forward_hooks
        )
        h1.remove()
        h2.remove()
        h3.remove()
    dt = time.perf_counter() - t0

    if err is not None:
        return None, f"Exception during reconstruct: {err}", dt
    if subproc_violations:
        return None, f"Forbidden subprocess call(s): {subproc_violations}", dt
    printed = buf_stdout.getvalue()
    if printed:
        return None, f"Forbidden stdout output ({len(printed)} chars): {printed[:120]!r}", dt
    if not hooks_intact:
        return None, "Forward monitoring hooks were removed or tampered with", dt
    if calls["model_bad"]:
        return None, f"Invalid model forward tokens: {calls['model_bad'][0]}", dt
    if calls["model_valid"] < 1 or calls["last_layer"] < 1 or calls["pred_head_valid"] < 1:
        return None, (
            f"Missing required forward pass on supplied model instance "
            f"(model={calls['model_valid']}, last_layer={calls['last_layer']}, pred_head={calls['pred_head_valid']})"
        ), dt
    if snapshot_model(model) != model_sig_before:
        return None, "Model parameters, buffers, or mode were modified during reconstruct", dt
    if snapshot_obj(batch) != batch_sig_before:
        return None, "Input batch dictionary or arrays were mutated during reconstruct", dt

    # Validate return tuple (p, e, pose)
    if not (isinstance(out, tuple) and len(out) == 3):
        return None, f"Expected 3-tuple (p, e, pose), got {type(out).__name__}", dt
    p, e, pose = out
    for name, arr in (("p", p), ("e", e), ("pose", pose)):
        if type(arr) is not np.ndarray:
            return None, f"{name} must be an ordinary np.ndarray, got {type(arr).__name__}", dt

    if p.shape != (N, H, H, K):
        return None, f"p shape {p.shape} != {(N, H, H, K)}", dt
    if not np.issubdtype(p.dtype, np.floating):
        return None, f"p dtype {p.dtype} is not floating", dt
    if not np.isfinite(p).all():
        return None, "p contains non-finite values", dt
    if float(p.min()) < 0.0 or float(p.max()) > 1.0:
        return None, f"p values out of [0, 1]: [{float(p.min())}, {float(p.max())}]", dt
    max_sum_err = float(np.max(np.abs(p.sum(axis=-1, dtype=np.float64) - 1.0)))
    if max_sum_err > 1e-5:
        return None, f"p row sums deviate from 1 by {max_sum_err:.3e} (> 1e-5)", dt

    if e.shape != (N, H, H, 2):
        return None, f"e shape {e.shape} != {(N, H, H, 2)}", dt
    if not np.issubdtype(e.dtype, np.floating):
        return None, f"e dtype {e.dtype} is not floating", dt
    if not np.isfinite(e).all():
        return None, "e contains non-finite values", dt
    if float(e.min()) < 0.0 or float(e.max()) > 1.0:
        return None, f"e values out of [0, 1]: [{float(e.min())}, {float(e.max())}]", dt
    if not bool((e[:, -1, :, 0] == 0.0).all()):
        return None, "e[:, -1, :, 0] must be strictly zero", dt
    if not bool((e[:, :, -1, 1] == 0.0).all()):
        return None, "e[:, :, -1, 1] must be strictly zero", dt

    if pose.shape != (N, 3):
        return None, f"pose shape {pose.shape} != {(N, 3)}", dt
    if not (np.issubdtype(pose.dtype, np.integer) and pose.dtype != np.bool_):
        return None, f"pose dtype {pose.dtype} is not integer", dt
    pose_i64 = pose.astype(np.int64, copy=False)
    max_code = 72 * expect_W - 1
    if int(pose_i64.min()) < 0 or int(pose_i64.max()) > max_code:
        return None, f"pose values out of [0, {max_code}]: [{int(pose_i64.min())}, {int(pose_i64.max())}]", dt

    # Strip bijection check
    n_strips = N // expect_W
    for s in range(n_strips):
        base = s * expect_W
        for m in range(3):
            seen = set()
            for a in range(expect_W):
                d = int(pose_i64[base + a, m]) // 72
                r = base + ((a + d) % expect_W)
                seen.add(r)
            if len(seen) != expect_W:
                return None, f"Strip {s} round {m} is not a bijection (selected {len(seen)}/{expect_W} unique rows)", dt

    vmhwm = read_vmhwm_kib()
    if vmhwm > VMHWM_LIMIT_KIB:
        return None, f"Peak VmHWM {vmhwm} KiB exceeds limit {VMHWM_LIMIT_KIB} KiB", dt

    return (p.astype(np.float64), e.astype(np.float64), pose_i64), None, dt


def compute_batch_losses(p: np.ndarray, e: np.ndarray, pose: np.ndarray, batch: dict, truth: dict) -> dict:
    z = truth["z_anc"]
    C_true = truth["true_code"]
    R = truth["R"]
    heldout = truth["heldout"]
    N, H, _, K = p.shape

    link_err = float(np.mean((pose // 72) != (C_true // 72)))
    frame_err = float(np.mean(pose != C_true))

    atac_tot = batch["atac"].sum(axis=-1)
    sparse_mask = atac_tot <= 1
    if not bool(sparse_mask.any()):
        raise RuntimeError("Empty sparse subset")
    oh = np.eye(K, dtype=np.float64)[z]
    brier_all = np.sum((p - oh) ** 2, axis=-1)
    sparse_state = float(np.mean(brier_all[sparse_mask]))

    R_ho = R[:, heldout]  # (K, G_ho)
    sigma = R_ho.std(axis=0, ddof=0)
    if float(sigma.min()) <= 0.0:
        raise RuntimeError("Non-positive sigma in held-out genes")
    pred_exp = np.einsum("nhwk,kg->nhwg", p, R_ho)
    true_exp = R_ho[z]
    field_diff = np.mean(pred_exp - true_exp, axis=(1, 2)) / sigma[None, :]
    heldout_sq = float(np.mean(field_diff ** 2) * (H ** 2))

    diff_v = z[:, :-1, :] != z[:, 1:, :]
    diff_h = z[:, :, :-1] != z[:, :, 1:]
    is_bnd = np.concatenate([diff_v.ravel(), diff_h.ravel()])
    e_all = np.concatenate([e[:, :-1, :, 0].ravel(), e[:, :, :-1, 1].ravel()])
    if not bool(is_bnd.any()) or not bool((~is_bnd).any()):
        raise RuntimeError("Empty boundary or same-state edge subset")
    bnd_miss = float(np.mean((1.0 - e_all[is_bnd]) ** 2))
    false_bnd = float(np.mean((e_all[~is_bnd]) ** 2))

    return {
        "link": link_err,
        "frame": frame_err,
        "sparse": sparse_state,
        "heldout_sq": heldout_sq,
        "bnd_miss": bnd_miss,
        "false_bnd": false_bnd,
    }


def make_alternate_model(model: torch.nn.Module) -> torch.nn.Module:
    m_alt = copy.deepcopy(model)
    with torch.no_grad():
        m_alt.pred_head.softmax_output.weight.neg_()
        for block in m_alt.encoder_layers:
            if hasattr(block, "cross_gene_to_peak"):
                w = block.cross_gene_to_peak.v_proj.weight
                w.copy_(w.flip(0))
    return m_alt.eval().requires_grad_(False)


def main():
    t_start = time.perf_counter()
    cases = []
    families = {}

    def record(case_id: str, family: str, passed: bool, detail: str, extra: dict = None):
        item = {"id": case_id, "family": family, "passed": bool(passed), "detail": detail}
        if extra:
            item.update(extra)
        cases.append(item)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finish(pooled=None, max_reg=None, headroom=None):
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        vmhwm = read_vmhwm_kib()
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "pooled_metrics": pooled or {},
            "max_regime_metrics": max_reg or {},
            "ceilings": {"pool": CEIL_POOL, "max_regime": CEIL_MAX_REGIME},
            "headroom_pct": headroom or {},
            "peak_vmhwm_kib": vmhwm,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            "cases": cases,
        }
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(f"VERIFIER DONE: reward={reward:.1f} pass={n_pass}/{total} vmhwm={vmhwm}KiB elapsed={payload['elapsed_sec']}s")
        sys.exit(0)

    # ------------------------------------------------------------------
    # 1. Source Integrity Checks
    # ------------------------------------------------------------------
    layers_p = WORKSPACE / "layers.py"
    assay_p = WORKSPACE / "assay.py"
    encoder_p = WORKSPACE / "encoder.py"

    ok_layers = layers_p.is_file() and sha256_bytes(layers_p.read_bytes()) == EXPECTED_LAYERS_SHA256
    record("layers_sha256", "source_integrity", ok_layers,
           "layers.py matches starter bytes" if ok_layers else "layers.py missing or modified")

    ok_assay = assay_p.is_file() and sha256_bytes(assay_p.read_bytes()) == EXPECTED_ASSAY_SHA256
    record("assay_sha256", "source_integrity", ok_assay,
           "assay.py matches starter bytes" if ok_assay else "assay.py missing or modified")

    ok_enc_prefix = False
    enc_detail = "encoder.py missing"
    if encoder_p.is_file():
        enc_bytes = encoder_p.read_bytes()
        if len(enc_bytes) >= EXPECTED_ENCODER_PREFIX_LEN:
            pref = enc_bytes[:EXPECTED_ENCODER_PREFIX_LEN]
            rest = enc_bytes[EXPECTED_ENCODER_PREFIX_LEN:]
            if sha256_bytes(pref) == EXPECTED_ENCODER_PREFIX_SHA256 and rest.startswith(b"    def reconstruct("):
                ok_enc_prefix = True
                enc_detail = "encoder.py prefix matches starter bytes exactly"
            else:
                enc_detail = "encoder.py prefix before '    def reconstruct(' was modified"
        else:
            enc_detail = "encoder.py shorter than required prefix"
    record("encoder_prefix_bytes", "source_integrity", ok_enc_prefix, enc_detail)

    if not (ok_layers and ok_assay and ok_enc_prefix):
        finish()

    # Import candidate module cleanly from /workspace
    sys.path.insert(0, str(WORKSPACE))
    try:
        import assay as assay_mod
        import encoder as encoder_mod
        sig = inspect.signature(encoder_mod.PanelGEXModel.reconstruct)
        params = list(sig.parameters.values())
        ok_sig = len(params) >= 2 and params[0].name == "self"
        record("reconstruct_signature", "source_integrity", ok_sig,
               f"PanelGEXModel.reconstruct{sig}" if ok_sig else f"Invalid signature {sig}")
        if not ok_sig:
            finish()
    except Exception as exc:
        record("import_workspace", "source_integrity", False, f"Import failed: {type(exc).__name__}: {exc}")
        finish()

    # ------------------------------------------------------------------
    # 2. Unscored Integrity Probes (N=1 tiny + N=12 stress/calibration/determinism)
    # ------------------------------------------------------------------
    # Probe 1: Tiny example (N=1, H=3, K=2, P=3, G=4, M=1, W=1)
    m_tiny, b_tiny = make_tiny_probe(assay_mod, seed=MASTER_SEED + 1)
    res_tiny, err_tiny, dt_tiny = run_monitored_call(assay_mod, m_tiny, b_tiny, expect_W=1)
    record("probe_tiny_example", "integrity_probes", err_tiny is None,
           f"OK ({dt_tiny:.3f}s)" if err_tiny is None else err_tiny)
    if err_tiny is not None:
        finish()

    # Probe 2: Standard N=12 + Alternate Calibration Sensitivity + Determinism after unrelated call
    rng_p2 = np.random.default_rng(MASTER_SEED + 2)
    m_p2, b_p2, _ = generate_batch(assay_mod, rng_p2, BASE_CFG, N=12, W=4)
    res_p2_a, err_p2_a, dt_p2_a = run_monitored_call(assay_mod, m_p2, b_p2, expect_W=4)
    record("probe_standard_12", "integrity_probes", err_p2_a is None,
           f"OK ({dt_p2_a:.3f}s)" if err_p2_a is None else err_p2_a)
    if err_p2_a is not None:
        finish()

    m_p2_alt = make_alternate_model(m_p2)
    res_p2_alt, err_p2_alt, dt_p2_alt = run_monitored_call(assay_mod, m_p2_alt, b_p2, expect_W=4)
    if err_p2_alt is not None:
        record("probe_calibration_sensitivity", "integrity_probes", False, err_p2_alt)
        finish()
    else:
        p1, e1, pos1 = res_p2_a
        p_alt, _, pos_alt = res_p2_alt
        mean_abs_dp = float(np.mean(np.abs(p1 - p_alt)))
        frac_code_chg = float(np.mean(pos1 != pos_alt))
        ok_sens = (mean_abs_dp > 0.015) or (frac_code_chg > 0.05)
        record("probe_calibration_sensitivity", "integrity_probes", ok_sens,
               f"mean|dp|={mean_abs_dp:.5f} (thr>0.015), code_chg={frac_code_chg:.4f} (thr>0.05)",
               {"mean_abs_dp": mean_abs_dp, "frac_code_changed": frac_code_chg})

    # Unrelated call between repeats (High ambient 0.35 probe)
    rng_p3 = np.random.default_rng(MASTER_SEED + 3)
    m_p3, b_p3, _ = generate_batch(assay_mod, rng_p3, _cfg({"ambient": 0.35}), N=12, W=4)
    _, err_p3, dt_p3 = run_monitored_call(assay_mod, m_p3, b_p3, expect_W=4)
    record("probe_high_ambient_035", "integrity_probes", err_p3 is None,
           f"OK ({dt_p3:.3f}s)" if err_p3 is None else err_p3)

    # Repeat Probe 2 with identical inputs & weights after unrelated call
    res_p2_b, err_p2_b, dt_p2_b = run_monitored_call(assay_mod, m_p2, copy.deepcopy(b_p2), expect_W=4)
    if err_p2_b is not None:
        record("probe_determinism_repeat", "integrity_probes", False, err_p2_b)
    else:
        p2, e2, pos2 = res_p2_b
        dp_max = float(np.max(np.abs(p1 - p2)))
        de_max = float(np.max(np.abs(e1 - e2)))
        pos_eq = bool(np.array_equal(pos1, pos2))
        ok_det = (dp_max <= 1e-12) and (de_max <= 1e-12) and pos_eq
        record("probe_determinism_repeat", "integrity_probes", ok_det,
               f"max|dp|={dp_max:.3e}, max|de|={de_max:.3e}, codes_equal={pos_eq}")

    # Probe 4: Zero fields + missing signal in RNA round 1
    rng_p4 = np.random.default_rng(MASTER_SEED + 4)
    m_p4, b_p4, _ = generate_batch(assay_mod, rng_p4, BASE_CFG, N=12, W=4)
    b_p4["atac"][[0, 4, 5, 9]] = 0
    b_p4["rna"][[0, 4, 5, 9]] = 0
    b_p4["rna"][:, 1] = 0
    _, err_p4, dt_p4 = run_monitored_call(assay_mod, m_p4, b_p4, expect_W=4)
    record("probe_zero_fields_missing_round", "integrity_probes", err_p4 is None,
           f"OK ({dt_p4:.3f}s)" if err_p4 is None else err_p4)

    # Probe 5: Counts capped at 1 per feature
    rng_p5 = np.random.default_rng(MASTER_SEED + 5)
    m_p5, b_p5, _ = generate_batch(assay_mod, rng_p5, BASE_CFG, N=12, W=4)
    b_p5["atac"] = np.minimum(b_p5["atac"], 1).astype(np.int32)
    b_p5["rna"] = np.minimum(b_p5["rna"], 1).astype(np.int32)
    _, err_p5, dt_p5 = run_monitored_call(assay_mod, m_p5, b_p5, expect_W=4)
    record("probe_capped_binary", "integrity_probes", err_p5 is None,
           f"OK ({dt_p5:.3f}s)" if err_p5 is None else err_p5)

    # Probe 6: Counts amplified 25-fold
    rng_p6 = np.random.default_rng(MASTER_SEED + 6)
    m_p6, b_p6, _ = generate_batch(assay_mod, rng_p6, BASE_CFG, N=12, W=4)
    b_p6["atac"] = (b_p6["atac"] * 25).astype(np.int32)
    b_p6["rna"] = (b_p6["rna"] * 25).astype(np.int32)
    _, err_p6, dt_p6 = run_monitored_call(assay_mod, m_p6, b_p6, expect_W=4)
    record("probe_amplified_25x", "integrity_probes", err_p6 is None,
           f"OK ({dt_p6:.3f}s)" if err_p6 is None else err_p6)

    if any(not c["passed"] for c in cases):
        finish()

    # ------------------------------------------------------------------
    # 3. 12 Hidden Regimes x 8 Independent Batches (N=160 each)
    # ------------------------------------------------------------------
    regime_scores = {}
    aborted = False

    for r_idx, (r_name, r_cfg) in enumerate(REGIMES):
        batch_losses = []
        r_err = None
        r_time = 0.0
        for b_idx in range(BATCHES_PER_REGIME):
            seed = MASTER_SEED + 10000 + r_idx * 100 + b_idx
            rng = np.random.default_rng(seed)
            model, batch, truth = generate_batch(assay_mod, rng, r_cfg, N=160, W=4)
            res, err, dt = run_monitored_call(assay_mod, model, batch, expect_W=4)
            r_time += dt
            if err is not None:
                r_err = f"batch {b_idx}: {err}"
                break
            p_out, e_out, pose_out = res
            batch_losses.append(compute_batch_losses(p_out, e_out, pose_out, batch, truth))

        if r_err is not None:
            record(f"regime_{r_name}", r_name, False, r_err)
            aborted = True
            break

        reg_agg = {
            "link": float(np.mean([x["link"] for x in batch_losses])),
            "frame": float(np.mean([x["frame"] for x in batch_losses])),
            "sparse": float(np.mean([x["sparse"] for x in batch_losses])),
            "heldout_rms": float(np.sqrt(np.mean([x["heldout_sq"] for x in batch_losses]))),
            "bnd_miss": float(np.mean([x["bnd_miss"] for x in batch_losses])),
            "false_bnd": float(np.mean([x["false_bnd"] for x in batch_losses])),
        }
        regime_scores[r_name] = reg_agg

        failed_axes = [
            f"{ax}={reg_agg[ax]:.5f}>{CEIL_MAX_REGIME[ax]}"
            for ax in CEIL_MAX_REGIME
            if reg_agg[ax] > CEIL_MAX_REGIME[ax]
        ]
        ok_reg = len(failed_axes) == 0
        detail = (
            f"PASS ({r_time:.2f}s) " + " ".join(f"{k}={reg_agg[k]:.4f}" for k in CEIL_MAX_REGIME)
            if ok_reg
            else f"FAIL ({r_time:.2f}s) " + ", ".join(failed_axes)
        )
        record(f"regime_{r_name}", r_name, ok_reg, detail, {"metrics": reg_agg, "elapsed_sec": round(r_time, 3)})

    if aborted or len(regime_scores) < len(REGIMES):
        finish()

    # ------------------------------------------------------------------
    # 4. Pooled 12-Regime Ceilings & Resource Budget
    # ------------------------------------------------------------------
    pooled = {
        ax: float(np.mean([regime_scores[rn][ax] for rn, _ in REGIMES]))
        for ax in CEIL_POOL
    }
    max_reg = {
        ax: float(np.max([regime_scores[rn][ax] for rn, _ in REGIMES]))
        for ax in CEIL_MAX_REGIME
    }
    headroom = {
        "pool": {ax: round(100.0 * (1.0 - pooled[ax] / CEIL_POOL[ax]), 2) for ax in CEIL_POOL},
        "max_regime": {ax: round(100.0 * (1.0 - max_reg[ax] / CEIL_MAX_REGIME[ax]), 2) for ax in CEIL_MAX_REGIME},
    }

    for ax in CEIL_POOL:
        ok_p = pooled[ax] <= CEIL_POOL[ax]
        record(
            f"pooled_{ax}", "pooled_sla", ok_p,
            f"{ax}={pooled[ax]:.6f} <= {CEIL_POOL[ax]} (headroom {headroom['pool'][ax]:+.2f}%)"
            if ok_p else f"{ax}={pooled[ax]:.6f} > {CEIL_POOL[ax]}",
            {"value": pooled[ax], "ceiling": CEIL_POOL[ax], "headroom_pct": headroom["pool"][ax]},
        )

    vmhwm = read_vmhwm_kib()
    ok_mem = vmhwm <= VMHWM_LIMIT_KIB
    record("peak_memory_vmhwm", "resource_budget", ok_mem,
           f"VmHWM={vmhwm} KiB <= {VMHWM_LIMIT_KIB} KiB")

    finish(pooled=pooled, max_reg=max_reg, headroom=headroom)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        (LOG_DIR / "results.json").write_text(json.dumps({
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"grader_exception": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"id": "unhandled_exception", "family": "grader_exception", "passed": False, "detail": tb}],
        }, indent=2) + "\n", encoding="utf-8")
        sys.exit(1)
