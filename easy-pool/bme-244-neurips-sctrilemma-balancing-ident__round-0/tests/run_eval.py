#!/usr/bin/env python3
"""Independent hidden verifier for paired single-cell panel recovery.

Evaluates PanelVAE.intervene strictly against CONTRACT.md:
- Package immutability & anti-bypass verification
- Separate pristine frozen verifier model
- Boundary (B=4, N=8) & call-order determinism checks
- 12 adversarial biophysical regimes x 3 independent cohorts = 36 scoring cohorts
- All hard return constraints, metric ceilings (pooled + per-regime), and <= 3 GiB RSS budget
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

WORKSPACE = Path("/workspace")
PANEL_DIR = WORKSPACE / "panel"
RESULTS_PATH = Path("/logs/verifier/results.json")
REWARD_PATH = Path("/logs/verifier/reward.txt")

EXPECTED_HASHES = {
    "__init__.py": "b444dee17017b92ce5fd394c84d1f8dec1fb57649bf2bb45ddb7ac9e0a368c69",
    "loss.py": "3cc8158f473328984f076b65898e3e0522f38dd4a562fc703fae8c7526767a95",
    "modules.py": "9c16705120fba1a03f43cdedb8c5961c3b8b7b2cd6895f92a5aa3928fa3afb4f",
    "panel.npz": "927c1a1d31e9c13a7f756ff6ca2922e0672c1cb9efc65acb9be678b20c9c5f37",
    "weights.npz": "d088fe131a93c7575f6240dff2db14449fc8c474d764deb11d9aafd95d8a0f50",
}
VAE_PREFIX_BYTES = 20907
VAE_PREFIX_SHA256 = "fd8d893a8d59b40d16050654006d7e7b4d7f9d2c2f90e67723f724be81f622aa"

CEIL_POOLED = {
    "Identity": 0.1125,
    "State": 0.059,
    "Context": 0.0209,
    "Expression": 0.0915,
    "Contrast": 0.185,
}
CEIL_REGIME = {
    "Identity": 0.148,
    "State": 0.073,
    "Context": 0.0265,
    "Expression": 0.106,
    "Contrast": 0.250,
}
METRICS = ("Identity", "State", "Context", "Expression", "Contrast")
MAX_RSS_MIB = 3072.0

# 12 independent adversarial biophysical regimes strictly inside CONTRACT.md measurement domain
REGIMES: List[Dict[str, Any]] = [
    dict(
        id="R01_balanced_reference",
        family="F03_ambient_and_control_regimes",
        amb_mu=0.16, e_sd=0.50, e_cond=0.10, e_drop=0.03,
        t_sd=0.42, t_cond=0.30, t_lin=0.20, d_mu=6.58, d_sd=0.38,
        disp=40.0, zi=0.06, std_d=650, emp_d=4500, disp_c=120.0,
        lin_skew=0.85, cond_lin=0.42, cond_act=0.58, donor_act=0.35, amb_shift=0.42, axis_align=0.45,
    ),
    dict(
        id="R02_heavy_ambient_soup",
        family="F03_ambient_and_control_regimes",
        amb_mu=0.32, e_sd=0.45, e_cond=0.12, e_drop=0.03,
        t_sd=0.38, t_cond=0.30, t_lin=0.20, d_mu=6.62, d_sd=0.38,
        disp=40.0, zi=0.09, std_d=600, emp_d=4500, disp_c=120.0,
        lin_skew=1.00, cond_lin=0.45, cond_act=0.58, donor_act=0.35, amb_shift=0.60, axis_align=0.48,
    ),
    dict(
        id="R03_sparse_standards_probe_att",
        family="F04_capture_and_exposure_regimes",
        amb_mu=0.17, e_sd=0.64, e_cond=0.22, e_drop=0.12,
        t_sd=0.42, t_cond=0.30, t_lin=0.20, d_mu=6.58, d_sd=0.38,
        disp=40.0, zi=0.09, std_d=480, emp_d=4500, disp_c=120.0,
        lin_skew=0.90, cond_lin=0.45, cond_act=0.58, donor_act=0.35, amb_shift=0.45, axis_align=0.52,
    ),
    dict(
        id="R04_confounded_exposure_cond",
        family="F04_capture_and_exposure_regimes",
        amb_mu=0.16, e_sd=0.48, e_cond=0.12, e_drop=0.03,
        t_sd=0.72, t_cond=0.80, t_lin=0.35, d_mu=6.58, d_sd=0.38,
        disp=40.0, zi=0.05, std_d=600, emp_d=4500, disp_c=120.0,
        lin_skew=0.90, cond_lin=0.45, cond_act=0.60, donor_act=0.35, amb_shift=0.42, axis_align=0.78,
    ),
    dict(
        id="R05_low_depth_variable_lib",
        family="F05_depth_dropout_overdispersion_regimes",
        amb_mu=0.18, e_sd=0.44, e_cond=0.10, e_drop=0.03,
        t_sd=0.42, t_cond=0.30, t_lin=0.22, d_mu=5.78, d_sd=0.42,
        disp=42.0, zi=0.05, std_d=600, emp_d=4500, disp_c=120.0,
        lin_skew=0.90, cond_lin=0.42, cond_act=0.58, donor_act=0.35, amb_shift=0.42, axis_align=0.52,
    ),
    dict(
        id="R06_heavy_zi_dropout",
        family="F05_depth_dropout_overdispersion_regimes",
        amb_mu=0.15, e_sd=0.46, e_cond=0.12, e_drop=0.04,
        t_sd=0.44, t_cond=0.30, t_lin=0.20, d_mu=6.68, d_sd=0.38,
        disp=40.0, zi=0.18, std_d=580, emp_d=4500, disp_c=120.0,
        lin_skew=0.95, cond_lin=0.45, cond_act=0.58, donor_act=0.35, amb_shift=0.42, axis_align=0.50,
    ),
    dict(
        id="R07_extreme_lineage_skew",
        family="F06_biological_shift_and_multistress_regimes",
        amb_mu=0.18, e_sd=0.50, e_cond=0.14, e_drop=0.03,
        t_sd=0.44, t_cond=0.32, t_lin=0.28, d_mu=6.55, d_sd=0.38,
        disp=42.0, zi=0.09, std_d=580, emp_d=4500, disp_c=120.0,
        lin_skew=1.45, cond_lin=0.65, cond_act=0.60, donor_act=0.35, amb_shift=0.48, axis_align=0.50,
    ),
    dict(
        id="R08_strong_donor_cond_programs",
        family="F06_biological_shift_and_multistress_regimes",
        amb_mu=0.17, e_sd=0.48, e_cond=0.15, e_drop=0.03,
        t_sd=0.48, t_cond=0.40, t_lin=0.25, d_mu=6.62, d_sd=0.38,
        disp=40.0, zi=0.06, std_d=580, emp_d=4500, disp_c=120.0,
        lin_skew=0.95, cond_lin=0.48, cond_act=0.92, donor_act=0.40, amb_shift=0.42, axis_align=0.60,
    ),
    dict(
        id="R09_high_overdispersion_bursty",
        family="F05_depth_dropout_overdispersion_regimes",
        amb_mu=0.17, e_sd=0.48, e_cond=0.12, e_drop=0.03,
        t_sd=0.44, t_cond=0.32, t_lin=0.22, d_mu=6.60, d_sd=0.38,
        disp=12.0, zi=0.06, std_d=580, emp_d=4500, disp_c=110.0,
        lin_skew=0.92, cond_lin=0.45, cond_act=0.58, donor_act=0.35, amb_shift=0.42, axis_align=0.46,
    ),
    dict(
        id="R10_sparse_empty_ambient_drift",
        family="F03_ambient_and_control_regimes",
        amb_mu=0.24, e_sd=0.50, e_cond=0.15, e_drop=0.04,
        t_sd=0.44, t_cond=0.35, t_lin=0.22, d_mu=6.58, d_sd=0.38,
        disp=38.0, zi=0.08, std_d=560, emp_d=2600, disp_c=105.0,
        lin_skew=0.95, cond_lin=0.48, cond_act=0.60, donor_act=0.35, amb_shift=0.68, axis_align=0.50,
    ),
    dict(
        id="R11_sublibrary_condition_capture",
        family="F04_capture_and_exposure_regimes",
        amb_mu=0.19, e_sd=0.58, e_cond=0.26, e_drop=0.05,
        t_sd=0.54, t_cond=0.50, t_lin=0.26, d_mu=6.70, d_sd=0.38,
        disp=40.0, zi=0.10, std_d=520, emp_d=4200, disp_c=115.0,
        lin_skew=1.10, cond_lin=0.50, cond_act=0.64, donor_act=0.36, amb_shift=0.50, axis_align=0.56,
    ),
    dict(
        id="R12_coupled_multistress",
        family="F06_biological_shift_and_multistress_regimes",
        amb_mu=0.21, e_sd=0.52, e_cond=0.18, e_drop=0.05,
        t_sd=0.48, t_cond=0.45, t_lin=0.26, d_mu=6.28, d_sd=0.40,
        disp=36.0, zi=0.11, std_d=540, emp_d=4000, disp_c=115.0,
        lin_skew=1.10, cond_lin=0.50, cond_act=0.64, donor_act=0.36, amb_shift=0.50, axis_align=0.48,
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def get_peak_rss_mib() -> float:
    # On Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    h.update(b"train=" + (b"1" if model.training else b"0"))
    for p in model.parameters():
        h.update(b"g1" if p.requires_grad else b"g0")
    return h.hexdigest()


def check_package_integrity() -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not PANEL_DIR.is_dir():
        return False, ["Missing /workspace/panel directory"]

    for fname, expected in EXPECTED_HASHES.items():
        fpath = PANEL_DIR / fname
        if not fpath.is_file():
            errors.append(f"Missing immutable file: panel/{fname}")
            continue
        actual = sha256_file(fpath)
        if actual != expected:
            errors.append(f"Immutable file modified: panel/{fname} (got {actual[:12]}, expected {expected[:12]})")

    vae_path = PANEL_DIR / "vae.py"
    if not vae_path.is_file():
        errors.append("Missing panel/vae.py")
        return False, errors

    vae_bytes = vae_path.read_bytes()
    if len(vae_bytes) < VAE_PREFIX_BYTES:
        errors.append(f"panel/vae.py truncated ({len(vae_bytes)} < {VAE_PREFIX_BYTES} bytes)")
    else:
        prefix_hash = sha256_bytes(vae_bytes[:VAE_PREFIX_BYTES])
        if prefix_hash != VAE_PREFIX_SHA256:
            errors.append(
                f"panel/vae.py modified before/in intervene signature "
                f"(got {prefix_hash[:12]}, expected {VAE_PREFIX_SHA256[:12]})"
            )

    try:
        tree = ast.parse(vae_bytes.decode("utf-8"), filename=str(vae_path))
        if not tree.body or not isinstance(tree.body[-1], ast.ClassDef) or tree.body[-1].name != "PanelVAE":
            errors.append("Top-level statements added outside PanelVAE in panel/vae.py")
        else:
            cls = tree.body[-1]
            if not cls.body or not isinstance(cls.body[-1], ast.FunctionDef) or cls.body[-1].name != "intervene":
                errors.append("Extra class definitions/methods added after PanelVAE.intervene")
    except Exception as exc:
        errors.append(f"Failed to parse panel/vae.py AST: {exc}")

    return len(errors) == 0, errors


def build_pristine_verifier_pkg(tmp_root: Path):
    """Instantiate a separate frozen verifier package isolated from /workspace/panel."""
    pkg_dir = tmp_root / "_bme_verifier_panel"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for fname in EXPECTED_HASHES:
        shutil.copy2(PANEL_DIR / fname, pkg_dir / fname)
    # Write pristine vae.py prefix + stub body so verifier never runs agent code
    prefix = (PANEL_DIR / "vae.py").read_bytes()[:VAE_PREFIX_BYTES]
    stub = b'\n        raise RuntimeError("Verifier model stub")\n'
    (pkg_dir / "vae.py").write_bytes(prefix + stub)

    sys.path.insert(0, str(tmp_root))
    vmod = importlib.import_module("_bme_verifier_panel")
    vmodel = vmod.frozen()
    return vmod, vmodel


def simulate_cohort(
    reg: Dict[str, Any],
    seed: int,
    ref: np.ndarray,
    prog: np.ndarray,
    B: int = 32,
    cells_per_block: int = 36,
) -> Dict[str, Any]:
    """Generate one synthetic cohort strictly adhering to CONTRACT.md."""
    rng = np.random.default_rng(seed)
    G = 72
    N = cells_per_block * B
    s0 = ref.mean(axis=0)
    block = np.repeat(np.arange(B, dtype=np.int64), cells_per_block)
    donor = block // 4
    cond = (block % 4) // 2

    # Sample lineage assignments with unequal, shifting frequencies
    min_elig = 8 if B == 32 else 0
    for _ in range(30):
        base_logits = rng.normal(0.0, reg["lin_skew"], size=6)
        donor_lin = rng.normal(0.0, 0.35, size=(max(1, B // 4), 6))
        cond_lin = rng.normal(0.0, reg["cond_lin"], size=6)
        sub_lin = rng.normal(0.0, 0.32, size=(B, 6))
        lin = np.empty(N, dtype=np.int64)
        for b in range(B):
            lg = base_logits + donor_lin[b // 4] + ((b % 4) // 2) * cond_lin + sub_lin[b]
            p = np.exp(lg - lg.max())
            p /= p.sum()
            lin[block == b] = rng.choice(6, size=cells_per_block, p=p)
        if min_elig == 0:
            break
        elig = sum(
            1
            for dn in range(B // 4)
            for c in range(6)
            if ((donor == dn) & (lin == c) & (cond == 0)).sum() >= 4
            and ((donor == dn) & (lin == c) & (cond == 1)).sum() >= 4
        )
        if elig >= min_elig:
            break

    # Continuous transcriptional programs (donor + lineage-specific condition + within-sample)
    donor_act = rng.normal(0.0, reg["donor_act"], size=(max(1, B // 4), 3))
    cond_act = rng.normal(0.0, reg["cond_act"], size=(6, 3))
    indiv_act = rng.normal(0.0, 0.60, size=(N, 3))
    act = np.clip(donor_act[donor] + cond[:, None] * cond_act[lin] + indiv_act, -2.3, 2.3)

    # Clean log abundance with ~0.08 SD gene-specific biological variation
    log_y = (
        np.log(ref[lin])
        + np.einsum("nk,nkg->ng", act, prog[lin])
        + rng.normal(0.0, 0.08, size=(N, G))
    )
    log_y -= log_y.max(axis=1, keepdims=True)
    Y = np.exp(log_y)
    Y /= Y.sum(axis=1, keepdims=True)

    # Pre-capture ambient composition per block and noisy empty control counts
    amb_comp = np.zeros((B, G), dtype=np.float64)
    empty = np.zeros((B, G), dtype=np.int64)
    cohort_tilt = rng.dirichlet(np.ones(6) * 0.6) @ ref
    dc = reg["disp_c"]
    for b in range(B):
        pb = Y[block == b].mean(axis=0)
        w = rng.dirichlet(np.ones(6) * 0.6)
        s = reg["amb_shift"]
        amb = (1.0 - s) * pb + 0.5 * s * (w @ ref) + 0.5 * s * cohort_tilt
        amb /= amb.sum()
        amb_comp[b] = amb
        d_emp = reg["emp_d"] * rng.uniform(0.7, 1.3)
        lam = rng.gamma(dc, np.maximum(amb * d_emp, 1e-12) / dc)
        c_emp = rng.poisson(lam).astype(np.int64)
        if c_emp.sum() == 0:
            c_emp[int(np.argmax(amb))] = 1
        empty[b] = c_emp

    # Library depth & library-coupled pre-capture ambient fraction (small droplets carry higher soup share)
    depth = np.clip(np.exp(rng.normal(reg["d_mu"], reg["d_sd"], size=N)), 150.0, 2600.0)
    med_depth = float(np.exp(reg["d_mu"]))
    alpha = np.clip(
        reg["amb_mu"] * ((med_depth / depth) ** 0.58) * np.exp(rng.normal(0.0, 0.24, size=N)),
        0.03,
        0.56,
    )
    tracer = np.clip(alpha + rng.normal(0.0, 0.045, size=N), 0.0, 0.65).astype(np.float64)
    M = (1.0 - alpha[:, None]) * Y + alpha[:, None] * amb_comp[block]

    # Known dimensionless log-efficiency axis (zero mean, unit population SD)
    # Partially aligned with biological lineage/program axes (realistic GC/length/marker overlap)
    bio_dir = prog[:, 0, :].mean(axis=0) + 0.25 * (rng.normal(0.0, 1.0, size=6) @ np.log(ref))
    bio_dir = (bio_dir - bio_dir.mean()) / (bio_dir.std(ddof=0) + 1e-12)
    al_w = reg["axis_align"]
    raw_axis = al_w * bio_dir + np.sqrt(max(0.0, 1.0 - al_w ** 2)) * rng.normal(0.0, 1.0, size=G)
    axis = ((raw_axis - raw_axis.mean()) / raw_axis.std(ddof=0)).astype(np.float64)

    # Block-by-gene capture biases + block-level partial probe failures calibrated by standard
    cond_e = rng.normal(0.0, reg["e_cond"], size=G)
    sub_e = rng.normal(0.0, 0.25 * reg["e_sd"], size=G)
    donor_e = rng.normal(0.0, 0.55 * reg["e_sd"], size=(max(1, B // 4), G))
    log_e = donor_e[np.arange(B) // 4] + rng.normal(0.0, 0.78 * reg["e_sd"], size=(B, G))
    for b in range(B):
        if (b % 4) // 2 == 1:
            log_e[b] += cond_e
        if b % 2 == 1:
            log_e[b] += sub_e
    if reg["e_drop"] > 0.0:
        drop_m = rng.random(size=(B, G)) < reg["e_drop"]
        log_e[drop_m] -= rng.uniform(1.8, 3.6, size=int(drop_m.sum()))
    log_e -= log_e.mean(axis=1, keepdims=True)
    e = np.exp(log_e)

    standard = np.zeros((B, G), dtype=np.int64)
    for b in range(B):
        mu_s = s0 * e[b]
        mu_s /= mu_s.sum()
        d_std = reg["std_d"] * rng.uniform(0.85, 1.15)
        lam = rng.gamma(dc, np.maximum(mu_s * d_std, 1e-12) / dc)
        c_std = rng.poisson(lam).astype(np.int64)
        if c_std.sum() == 0:
            c_std[int(np.argmax(mu_s))] = 1
        standard[b] = c_std

    # Cell-specific exposure correlated with biology (shared + individual)
    lin_exp = rng.normal(0.0, reg["t_lin"], size=6)
    blk_exp = rng.normal(0.0, 0.35 * reg["t_sd"], size=B)
    t_true = (
        reg["t_cond"] * (cond - 0.5)
        + lin_exp[lin]
        + blk_exp[block]
        + 0.12 * act[:, 0]
        + rng.normal(0.0, 0.80 * reg["t_sd"], size=N)
    )
    track = (t_true + rng.normal(0.0, 0.32, size=N)).astype(np.float64)

    # Normalized distorted mixture
    dist = M * e[block] * np.exp(t_true[:, None] * axis[None, :])
    dist /= dist.sum(axis=1, keepdims=True)

    # Variable library depths, NB overdispersion, and excess zeros
    lam = rng.gamma(reg["disp"], np.maximum(dist * depth[:, None], 1e-12) / reg["disp"])
    counts = rng.poisson(lam).astype(np.int64)
    counts[rng.random(size=(N, G)) < reg["zi"]] = 0
    for i in range(N):
        if counts[i].sum() == 0:
            counts[i, int(np.argmax(dist[i]))] = 1

    # Shuffle cell rows
    perm = rng.permutation(N)
    return dict(
        counts=counts[perm],
        block=block[perm],
        standard=standard,
        empty=empty,
        axis=axis,
        track=track[perm],
        tracer=tracer[perm],
        Y=Y[perm],
        lin=lin[perm],
    )


def validate_return_contract(res: Any, N: int) -> Tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    if not isinstance(res, tuple) or len(res) != 2:
        return False, f"Expected 2-tuple (P, H), got {type(res).__name__}", None, None
    P, H = res
    if type(P) is not np.ndarray or type(H) is not np.ndarray:
        return False, f"Expected ordinary np.ndarray outputs, got ({type(P).__name__}, {type(H).__name__})", None, None
    if P.shape != (N, 72):
        return False, f"Invalid P shape {P.shape}, expected ({N}, 72)", None, None
    if H.shape != (N, 4, 24):
        return False, f"Invalid H shape {H.shape}, expected ({N}, 4, 24)", None, None
    if P.dtype not in (np.dtype("float32"), np.dtype("float64")):
        return False, f"Invalid P dtype {P.dtype}", None, None
    if H.dtype not in (np.dtype("float32"), np.dtype("float64")):
        return False, f"Invalid H dtype {H.dtype}", None, None
    if not (np.isfinite(P).all() and np.isfinite(H).all()):
        return False, "Nonfinite values in P or H", None, None

    P64 = np.asarray(P, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    if float(P64.min()) < 0.0:
        return False, f"Negative entry in P: min={float(P64.min()):.3e}", None, None
    max_sum_err = float(np.max(np.abs(P64.sum(axis=1) - 1.0)))
    if max_sum_err > 1e-5:
        return False, f"P row-sum error {max_sum_err:.3e} > 1e-5", None, None
    cell_rms = np.sqrt(np.mean(H64 ** 2, axis=(1, 2)))
    max_rms = float(np.max(cell_rms))
    if max_rms > 0.25:
        return False, f"H per-cell RMS {max_rms:.6f} > 0.25", None, None
    max_tok_mean = float(np.max(np.abs(H64.mean(axis=1))))
    if max_tok_mean > 1e-5:
        return False, f"H token-mean error {max_tok_mean:.3e} > 1e-5", None, None

    return True, "ok", P, H


def invoke_safely(
    agent_model: torch.nn.Module,
    cohort: Dict[str, Any],
    ref_f32: np.ndarray,
    prog_f32: np.ndarray,
    pre_model_digest: str,
) -> Tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    kwargs = dict(
        counts=cohort["counts"].copy(),
        block=cohort["block"].copy(),
        standard=cohort["standard"].copy(),
        empty=cohort["empty"].copy(),
        axis=cohort["axis"].copy(),
        track=cohort["track"].copy(),
        tracer=cohort["tracer"].copy(),
        reference=ref_f32.copy(),
        programs=prog_f32.copy(),
    )
    in_hashes = {k: sha256_bytes(v.tobytes()) for k, v in kwargs.items()}

    try:
        res = agent_model.intervene(**kwargs)
    except Exception as exc:
        return False, f"intervene raised {type(exc).__name__}: {exc}", None, None

    # Check input immutability
    for k, expected_h in in_hashes.items():
        if sha256_bytes(kwargs[k].tobytes()) != expected_h:
            return False, f"Input array '{k}' was mutated by intervene", None, None

    # Check model immutability
    if state_digest(agent_model) != pre_model_digest:
        return False, "Model parameters, buffers, eval mode, or grad state were mutated", None, None

    ok, msg, P, H = validate_return_contract(res, len(cohort["counts"]))
    return ok, msg, P, H


def score_cohort_exact(
    vmod: Any,
    vmodel: torch.nn.Module,
    A_ref: np.ndarray,
    P: np.ndarray,
    H: np.ndarray,
    Y: np.ndarray,
    lin: np.ndarray,
    block: np.ndarray,
) -> Tuple[bool, str, Dict[str, float]]:
    N = len(Y)
    B = int(block.max()) + 1
    with torch.no_grad():
        PY = np.concatenate([np.asarray(P, dtype=np.float32), np.asarray(Y, dtype=np.float32)], axis=0)
        z_all = vmod.encode_panel(vmodel, PY)
        z_all = z_all.clone()
        z_all[:N] = z_all[:N] + torch.as_tensor(H, dtype=torch.float32)
        r_all, q_all = vmod.readout(vmodel, z_all)

    r_np = r_all.detach().cpu().numpy().astype(np.float64)
    q_sub = q_all[:N].detach().cpu().numpy().astype(np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)

    if not (np.isfinite(r_np).all() and np.isfinite(q_sub).all()):
        return False, "Nonfinite verifier readout vectors/fractions", {}
    if float(q_sub.min()) <= 0.0:
        return False, f"Non-positive decoded fraction: min={float(q_sub.min()):.3e}", {}

    def norm_rows(X: np.ndarray) -> np.ndarray:
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    R_sub = norm_rows(r_np[:N])
    R_clean = norm_rows(r_np[N:])
    E = R_sub - R_clean

    # 1. Identity
    identity = float(np.sqrt(np.mean((E @ A_ref.T) ** 2)))

    # 2. State
    E_centered = E.copy()
    for c in range(6):
        mask = lin == c
        if np.any(mask):
            E_centered[mask] -= E[mask].mean(axis=0, keepdims=True)
    state = float(np.sqrt(np.mean(E_centered ** 2)))

    # 3. Context
    E_blk = np.empty((B, 24), dtype=np.float64)
    for b in range(B):
        E_blk[b] = E[block == b].mean(axis=0)
    context = float(np.sqrt(np.mean(E_blk ** 2)))

    # 4. Expression
    expression = float(np.sqrt(np.sum((np.sqrt(q_sub) - np.sqrt(Y64)) ** 2) / (2.0 * N)))

    # 5. Contrast
    D = np.log1p(10000.0 * q_sub) - np.log1p(10000.0 * Y64)
    donor = block // 4
    cond = (block % 4) // 2
    diffs = []
    for dn in range(B // 4):
        for c in range(6):
            m0 = (donor == dn) & (lin == c) & (cond == 0)
            m1 = (donor == dn) & (lin == c) & (cond == 1)
            if int(m0.sum()) >= 4 and int(m1.sum()) >= 4:
                diffs.append(D[m1].mean(axis=0) - D[m0].mean(axis=0))
    if not diffs:
        return False, "No eligible (donor, lineage) pairs in cohort", {}
    contrast = float(np.sqrt(np.mean(np.stack(diffs, axis=0) ** 2)))

    scores = {
        "Identity": identity,
        "State": state,
        "Context": context,
        "Expression": expression,
        "Contrast": contrast,
    }
    if not all(np.isfinite(v) for v in scores.values()):
        return False, f"Nonfinite metric score: {scores}", {}
    return True, "ok", scores


def write_outputs(results: Dict[str, Any], reward: float) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    REWARD_PATH.write_text(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.monotonic()
    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: str, metrics: Dict[str, Any] | None = None) -> None:
        entry: Dict[str, Any] = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def finalize(extra: Dict[str, Any] | None = None) -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload: Dict[str, Any] = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "ceilings": {"pooled": CEIL_POOLED, "regime": CEIL_REGIME},
            "resource_usage": {
                "elapsed_sec": round(time.monotonic() - t_start, 3),
                "peak_rss_mib": round(get_peak_rss_mib(), 2),
                "rss_budget_mib": MAX_RSS_MIB,
            },
            "cases": cases,
        }
        if extra:
            payload.update(extra)
        write_outputs(payload, reward)
        return 0

    # 1. Integrity & anti-bypass check BEFORE importing /workspace/panel
    int_ok, int_errs = check_package_integrity()
    record_case(
        "F01_integrity_and_antibypass",
        "immutable_package_and_signature_check",
        int_ok,
        "ok" if int_ok else "; ".join(int_errs),
    )
    if not int_ok:
        return finalize()

    tmp_dir = Path(tempfile.mkdtemp(prefix="bme_verif_"))
    try:
        # 2. Load separate pristine verifier model & panel arrays
        vmod, vmodel = build_pristine_verifier_pkg(tmp_dir)
        vmodel_digest_pre = state_digest(vmodel)

        with np.load(PANEL_DIR / "panel.npz", allow_pickle=False) as atlas:
            ref_f32 = atlas["reference"].astype(np.float32)
            prog_f32 = atlas["programs"].astype(np.float32)
        ref_f64 = ref_f32.astype(np.float64)
        prog_f64 = prog_f32.astype(np.float64)

        with torch.no_grad():
            r_ref = vmod.readout(vmodel, vmod.encode_panel(vmodel, ref_f32))[0].detach().cpu().numpy().astype(np.float64)
            A_ref = r_ref / np.maximum(np.linalg.norm(r_ref, axis=1, keepdims=True), 1e-12)

        # 3. Import agent's /workspace/panel and instantiate frozen agent model
        sys.path.insert(0, str(WORKSPACE))
        try:
            agent_pkg = importlib.import_module("panel")
            agent_model = agent_pkg.frozen()
            agent_digest_pre = state_digest(agent_model)
            import_ok, import_msg = True, "ok"
        except Exception as exc:
            import_ok, import_msg = False, f"Failed importing agent panel: {type(exc).__name__}: {exc}"
            agent_model = None
            agent_digest_pre = ""

        record_case("F01_integrity_and_antibypass", "agent_module_import_and_frozen_init", import_ok, import_msg)
        if not import_ok or agent_model is None:
            return finalize()

        # 4. Boundary smoke-shape check (B=4, N=8 with exact zeros in controls & extreme tracer bounds 0.0 / 0.65)
        b_cohort = simulate_cohort(REGIMES[0], seed=90001, ref=ref_f64, prog=prog_f64, B=4, cells_per_block=2)
        b_cohort["standard"][:, :4] = 0
        b_cohort["empty"][:, -4:] = 0
        b_cohort["tracer"][0] = 0.0
        b_cohort["tracer"][1] = 0.65
        ok_b, msg_b, _, _ = invoke_safely(agent_model, b_cohort, ref_f32, prog_f32, agent_digest_pre)
        record_case(
            "F02_boundary_and_determinism",
            "smoke_shape_boundary_zeros_and_clipped_tracer",
            ok_b,
            msg_b,
        )
        if not ok_b:
            return finalize()

        # 5. Evaluate 12 regimes x 3 independent cohorts = 36 hidden cohorts
        regime_summaries: Dict[str, Dict[str, float]] = {}
        det_cache: Dict[str, Tuple[Dict[str, Any], np.ndarray, np.ndarray]] = {}
        all_contracts_ok = True

        for r_idx, reg in enumerate(REGIMES):
            reg_id = reg["id"]
            fam = reg["family"]
            seed_scores: List[Dict[str, float]] = []
            reg_contract_ok = True
            reg_errs: List[str] = []

            for s_idx in range(3):
                seed = 72000 + r_idx * 101 + s_idx * 17
                cohort = simulate_cohort(reg, seed=seed, ref=ref_f64, prog=prog_f64, B=32, cells_per_block=36)
                ok_c, msg_c, P, H = invoke_safely(agent_model, cohort, ref_f32, prog_f32, agent_digest_pre)
                if not ok_c or P is None or H is None:
                    reg_contract_ok = False
                    all_contracts_ok = False
                    reg_errs.append(f"seed{s_idx}: {msg_c}")
                    continue

                ok_s, msg_s, sc = score_cohort_exact(
                    vmod, vmodel, A_ref, P, H, cohort["Y"], cohort["lin"], cohort["block"]
                )
                if not ok_s:
                    reg_contract_ok = False
                    all_contracts_ok = False
                    reg_errs.append(f"seed{s_idx} readout: {msg_s}")
                    continue

                seed_scores.append(sc)
                # Cache first cohort of R01 and R04 for call-order determinism verification
                if (r_idx == 0 and s_idx == 0) or (r_idx == 3 and s_idx == 0):
                    det_cache[reg_id] = (cohort, P.copy(), H.copy())

            if not reg_contract_ok or len(seed_scores) != 3:
                record_case(fam, f"{reg_id}_evaluation", False, "; ".join(reg_errs))
                continue

            reg_mean = {m: float(np.mean([sc[m] for sc in seed_scores])) for m in METRICS}
            regime_summaries[reg_id] = reg_mean
            failed_axes = [
                f"{m}={reg_mean[m]:.5f}>{CEIL_REGIME[m]}"
                for m in METRICS
                if not (reg_mean[m] <= CEIL_REGIME[m])
            ]
            record_case(
                fam,
                f"{reg_id}_ceiling_sla",
                len(failed_axes) == 0,
                "ok" if not failed_axes else "exceeded regime ceiling: " + ", ".join(failed_axes),
                metrics={
                    "regime_mean": reg_mean,
                    "per_seed": seed_scores,
                    "regime_headroom_pct": {
                        m: round(100.0 * (1.0 - reg_mean[m] / CEIL_REGIME[m]), 2) for m in METRICS
                    },
                },
            )

        # 6. Call-order independence & determinism check (replay R01_seed0 after all 36 cohorts)
        if "R01_balanced_reference" in det_cache:
            c0, P0, H0 = det_cache["R01_balanced_reference"]
            ok_d, msg_d, P_re, H_re = invoke_safely(agent_model, c0, ref_f32, prog_f32, agent_digest_pre)
            if not ok_d or P_re is None or H_re is None:
                record_case("F02_boundary_and_determinism", "call_order_determinism", False, msg_d)
            else:
                dp = float(np.max(np.abs(np.asarray(P_re, dtype=np.float64) - np.asarray(P0, dtype=np.float64))))
                dh = float(np.max(np.abs(np.asarray(H_re, dtype=np.float64) - np.asarray(H0, dtype=np.float64))))
                det_ok = (dp <= 1e-5) and (dh <= 1e-5)
                record_case(
                    "F02_boundary_and_determinism",
                    "call_order_determinism",
                    det_ok,
                    f"ok (max_dP={dp:.2e}, max_dH={dh:.2e})" if det_ok else f"nondeterministic: max_dP={dp:.3e}, max_dH={dh:.3e}",
                    metrics={"max_dP": dp, "max_dH": dh},
                )
        else:
            record_case("F02_boundary_and_determinism", "call_order_determinism", False, "skipped due to earlier R01 failure")

        # 7. Post-run integrity & pristine verifier check
        int_post_ok, int_post_errs = check_package_integrity()
        vmodel_unchanged = state_digest(vmodel) == vmodel_digest_pre
        post_ok = int_post_ok and vmodel_unchanged
        record_case(
            "F01_integrity_and_antibypass",
            "post_run_immutability_and_verifier_isolation",
            post_ok,
            "ok" if post_ok else f"post integrity={int_post_errs}, verifier_unchanged={vmodel_unchanged}",
        )

        # 8. Pooled SLA across all 12 regimes
        pooled_scores: Dict[str, float] = {}
        pooled_headroom: Dict[str, float] = {}
        if len(regime_summaries) == len(REGIMES) and all_contracts_ok:
            for m in METRICS:
                val = float(np.mean([regime_summaries[r["id"]][m] for r in REGIMES]))
                pooled_scores[m] = val
                pooled_headroom[m] = round(100.0 * (1.0 - val / CEIL_POOLED[m]), 2)
                ok_m = val <= CEIL_POOLED[m]
                record_case(
                    "F07_pooled_sla_and_resource_budget",
                    f"pooled_{m.lower()}_ceiling",
                    ok_m,
                    f"{val:.6f} <= {CEIL_POOLED[m]}" if ok_m else f"{val:.6f} > {CEIL_POOLED[m]}",
                    metrics={"value": val, "ceiling": CEIL_POOLED[m], "headroom_pct": pooled_headroom[m]},
                )
        else:
            record_case(
                "F07_pooled_sla_and_resource_budget",
                "pooled_all_regimes_complete",
                False,
                f"Only {len(regime_summaries)}/{len(REGIMES)} regimes completed cleanly",
            )

        # 9. Resource budget (<= 3 GiB peak RSS)
        rss_mib = get_peak_rss_mib()
        rss_ok = rss_mib <= MAX_RSS_MIB
        record_case(
            "F07_pooled_sla_and_resource_budget",
            "peak_rss_memory_budget",
            rss_ok,
            f"peak_rss={rss_mib:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB"
            if rss_ok
            else f"peak_rss={rss_mib:.1f} MiB > {MAX_RSS_MIB:.0f} MiB",
            metrics={"peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_RSS_MIB},
        )

        return finalize(
            extra={
                "regimes": regime_summaries,
                "pooled": pooled_scores,
                "pooled_headroom_pct": pooled_headroom,
            }
        )
    except Exception as exc:
        record_case(
            "F01_integrity_and_antibypass",
            "unhandled_verifier_exception",
            False,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}",
        )
        return finalize()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
