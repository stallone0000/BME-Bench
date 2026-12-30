#!/usr/bin/env python3
"""Hidden verifier for spatial multiome reconstruction."""
import contextlib
import copy
import hashlib
import io
import json
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

WORKSPACE = pathlib.Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
sys.path.insert(0, str(WORKSPACE))

# Expected SHA-256 digests of immutable workspace files and encoder prefix
EXPECTED_LAYERS_SHA256 = "9d5f332fe26d5e276be4e247d7176d0b3b70f1eaa9f1aebfb7a9335c910ceae4"
EXPECTED_ASSAY_SHA256 = "dc22345cfc95fe2a5caad53f476568299eb491251ceed4a017aa909281b6d96a"
EXPECTED_ENCODER_PREFIX_LEN = 8946
EXPECTED_ENCODER_PREFIX_SHA256 = "8614b8490e7d9c73a34f2828be459ced0e8fcc0cd18f399e670c1e6b6f5aee79"

# Contract SLA thresholds (inclusive <=, unrounded float64)
THRESHOLDS = {
    "link_err": {"pool": 0.1013, "max_regime": 0.159},
    "frame_err": {"pool": 0.390, "max_regime": 0.498},
    "sparse_state": {"pool": 0.734, "max_regime": 0.815},
    "heldout_rms": {"pool": 1.405, "max_regime": 1.680},
    "b_miss": {"pool": 0.168, "max_regime": 0.194},
    "f_bound": {"pool": 0.251, "max_regime": 0.287},
}

MEM_LIMIT_KIB = 3 * 1024 * 1024  # 3 GiB
BASE_SEED = 3089393
N_BATCHES_PER_REGIME = 8
SCORED_N, SCORED_H, SCORED_K, SCORED_P, SCORED_G, SCORED_M = 160, 6, 16, 192, 96, 24

REGIMES = [
    dict(
        id="R01_balanced_gp",
        spatial="gp", sy=1.55, sx=1.55, iso=0.04, prior_conc=0.25,
        depth_a=2.7, depth_r=(2.2, 2.2, 2.2), cell_sig=0.65, chan_sig=0.38,
        cap_a=(1.3, 0.75, 0.40, 0.05), cap_r=(1.2, 0.40, 0.0, 1.0),
        ambient=0.12, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R02_atac_dropout",
        spatial="gp", sy=1.55, sx=1.55, iso=0.04, prior_conc=0.30,
        depth_a=1.8, depth_r=(2.6, 2.6, 2.6), cell_sig=0.70, chan_sig=0.38,
        cap_a=(1.5, 0.95, 0.70, 0.03), cap_r=(1.2, 0.40, 0.0, 1.0),
        ambient=0.12, gain_batch_a=0.55, gain_field_a=0.50, gain_batch_r=0.55, gain_field_r=0.50,
    ),
    dict(
        id="R03_strong_field_gains",
        spatial="voronoi", sy=1.0, sx=1.0, n_seeds=8, iso=0.04, prior_conc=0.20,
        depth_a=3.1, depth_r=(2.5, 2.5, 2.5), cell_sig=0.60, chan_sig=0.32,
        cap_a=(1.3, 0.75, 0.35, 0.05), cap_r=(1.2, 0.35, 0.0, 1.0),
        ambient=0.12, gain_batch_a=0.40, gain_field_a=1.10, gain_batch_r=0.40, gain_field_r=1.10,
    ),
    dict(
        id="R04_strong_batch_gains",
        spatial="gp", sy=1.55, sx=1.55, iso=0.04, prior_conc=0.25,
        depth_a=3.0, depth_r=(2.5, 2.5, 2.5), cell_sig=0.60, chan_sig=0.32,
        cap_a=(1.3, 0.75, 0.35, 0.05), cap_r=(1.2, 0.35, 0.0, 1.0),
        ambient=0.12, gain_batch_a=1.25, gain_field_a=0.45, gain_batch_r=1.25, gain_field_r=0.45,
    ),
    dict(
        id="R05_high_ambient",
        spatial="gp", sy=1.50, sx=1.50, iso=0.05, prior_conc=0.20,
        depth_a=3.3, depth_r=(2.7, 2.7, 2.7), cell_sig=0.65, chan_sig=0.38,
        cap_a=(1.3, 0.75, 0.40, 0.05), cap_r=(1.2, 0.40, 0.0, 1.0),
        ambient=0.28, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R06_aniso_vertical",
        spatial="gp", sy=2.45, sx=0.65, iso=0.04, prior_conc=0.25,
        depth_a=2.8, depth_r=(2.3, 2.3, 2.3), cell_sig=0.65, chan_sig=0.38,
        cap_a=(1.3, 0.75, 0.40, 0.05), cap_r=(1.2, 0.40, 0.0, 1.0),
        ambient=0.12, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R07_aniso_horizontal",
        spatial="gp", sy=0.65, sx=2.45, iso=0.04, prior_conc=0.25,
        depth_a=2.8, depth_r=(2.3, 2.3, 2.3), cell_sig=0.65, chan_sig=0.38,
        cap_a=(1.3, 0.75, 0.40, 0.05), cap_r=(1.2, 0.40, 0.0, 1.0),
        ambient=0.12, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R08_isolated_cells",
        spatial="voronoi", sy=1.0, sx=1.0, n_seeds=7, iso=0.14, prior_conc=0.20,
        depth_a=3.1, depth_r=(2.5, 2.5, 2.5), cell_sig=0.60, chan_sig=0.32,
        cap_a=(1.2, 0.70, 0.35, 0.05), cap_r=(1.2, 0.35, 0.0, 1.0),
        ambient=0.11, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R09_skewed_prior",
        spatial="gp", sy=1.35, sx=1.35, iso=0.05, prior_conc=0.80,
        depth_a=2.9, depth_r=(2.4, 2.4, 2.4), cell_sig=0.65, chan_sig=0.38,
        cap_a=(1.3, 0.75, 0.40, 0.05), cap_r=(1.2, 0.40, 0.0, 1.0),
        ambient=0.13, gain_batch_a=0.65, gain_field_a=0.55, gain_batch_r=0.65, gain_field_r=0.55,
    ),
    dict(
        id="R10_cell_size_sparse_rna",
        spatial="voronoi", sy=1.0, sx=1.0, n_seeds=8, iso=0.05, prior_conc=0.25,
        depth_a=2.9, depth_r=(1.7, 1.7, 1.7), cell_sig=1.10, chan_sig=0.25,
        cap_a=(1.3, 0.70, 0.35, 0.05), cap_r=(1.2, 0.35, 0.0, 1.0),
        ambient=0.12, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R11_rna_asym_dropout",
        spatial="gp", sy=1.50, sx=1.50, iso=0.05, prior_conc=0.30,
        depth_a=2.9, depth_r=(2.9, 1.3, 2.9), cell_sig=0.70, chan_sig=0.38,
        cap_a=(1.3, 0.75, 0.40, 0.05), cap_r=(1.4, 0.65, 0.35, 0.08),
        ambient=0.13, gain_batch_a=0.60, gain_field_a=0.55, gain_batch_r=0.60, gain_field_r=0.55,
    ),
    dict(
        id="R12_combined_stress",
        spatial="voronoi", sy=1.35, sx=0.80, n_seeds=8, iso=0.07, prior_conc=0.45,
        depth_a=2.8, depth_r=(2.3, 2.3, 2.3), cell_sig=0.75, chan_sig=0.38,
        cap_a=(1.4, 0.80, 0.45, 0.04), cap_r=(1.3, 0.45, 0.15, 0.15),
        ambient=0.17, gain_batch_a=0.80, gain_field_a=0.65, gain_batch_r=0.80, gain_field_r=0.65,
    ),
]


def _build_pose_tables(H):
    tr_tab = np.zeros((72, H, H), dtype=np.int64)
    tc_tab = np.zeros((72, H, H), dtype=np.int64)
    nr, nc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
    for j in range(72):
        turn, step = divmod(j, 9)
        dy, dx = divmod(step, 3)
        r1 = nr
        c1 = (H - 1 - nc) if turn >= 4 else nc
        r2, c2 = r1, c1
        for _ in range(turn % 4):
            r2, c2 = H - 1 - c2, r2
        tr_tab[j] = r2 + (dy - 1) + 1
        tc_tab[j] = c2 + (dx - 1) + 1
    return tr_tab, tc_tab


TR_TAB_6, TC_TAB_6 = _build_pose_tables(6)


def _unit(x):
    return x / x.sum(-1, keepdims=True)


def _make_panel(rng, K=16, P=192, G=96, n_chrom=6, n_common=36, n_lin=26, lin_keep=0.80, n_spec=10):
    peaks_per_chr = P // n_chrom
    genes_per_chr = G // n_chrom
    peaks = np.zeros((P, 3), dtype=np.int64)
    genes = np.zeros((G, 2), dtype=np.int64)
    for c in range(n_chrom):
        starts = np.sort(rng.integers(500, 180000, size=peaks_per_chr))
        widths = rng.integers(400, 2200, size=peaks_per_chr)
        p0, p1 = c * peaks_per_chr, (c + 1) * peaks_per_chr
        peaks[p0:p1, 0] = c + 1
        peaks[p0:p1, 1] = starts
        peaks[p0:p1, 2] = starts + widths
        tsss = np.sort(rng.integers(1000, 180000, size=genes_per_chr))
        g0, g1 = c * genes_per_chr, (c + 1) * genes_per_chr
        genes[g0:g1, 0] = c + 1
        genes[g0:g1, 1] = tsss

    open_mat = np.zeros((K, P), dtype=bool)
    common_peaks = rng.choice(P, size=n_common, replace=False)
    for k in range(K):
        open_mat[k, common_peaks[rng.random(n_common) < 0.85]] = True
    n_groups = 4
    per_group = K // n_groups
    for lin in range(n_groups):
        lin_peaks = rng.choice(P, size=n_lin, replace=False)
        for s in range(per_group):
            k = lin * per_group + s
            open_mat[k, lin_peaks[rng.random(n_lin) < lin_keep]] = True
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


def _sample_gp_domains(rng, N, S, K, sigma_y, sigma_x, log_pi, iso_rate):
    fields = rng.normal(0.0, 1.0, size=(N, K, S, S))
    fields = gaussian_filter(fields, sigma=(0, 0, sigma_y, sigma_x), mode="reflect")
    fields /= fields.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    fields += (0.50 * log_pi)[None, :, None, None]
    z = fields.argmax(axis=1)
    if iso_rate > 0:
        pi = np.exp(log_pi - log_pi.max())
        pi /= pi.sum()
        flips = rng.random((N, S, S)) < iso_rate
        z = np.where(flips, rng.choice(K, size=(N, S, S), p=pi), z)
    return z


def _sample_voronoi_domains(rng, N, S, K, n_seeds, aniso_y, aniso_x, log_pi, iso_rate):
    pi = np.exp(log_pi - log_pi.max())
    pi /= pi.sum()
    rr, cc = np.meshgrid(np.arange(S, dtype=np.float64), np.arange(S, dtype=np.float64), indexing="ij")
    z = np.empty((N, S, S), dtype=np.int64)
    for n in range(N):
        k_seeds = rng.integers(max(3, n_seeds - 1), n_seeds + 2)
        sy = rng.uniform(-0.5, S - 0.5, size=k_seeds)
        sx = rng.uniform(-0.5, S - 0.5, size=k_seeds)
        states = rng.choice(K, size=k_seeds, p=pi)
        d2 = ((rr[None, :, :] - sy[:, None, None]) / aniso_y) ** 2 + ((cc[None, :, :] - sx[:, None, None]) / aniso_x) ** 2
        d2 += rng.normal(0.0, 0.35, size=d2.shape)
        z[n] = states[d2.argmin(axis=0)]
    if iso_rate > 0:
        flips = rng.random((N, S, S)) < iso_rate
        z = np.where(flips, rng.choice(K, size=(N, S, S), p=pi), z)
    return z


def _smooth_capture_field(rng, N, S, sigma_spatial, strength, drop_prob, drop_factor):
    raw = rng.normal(0.0, 1.0, size=(N, S, S))
    f = gaussian_filter(raw, sigma=(0, sigma_spatial, sigma_spatial), mode="reflect")
    f = f / (f.std(axis=(1, 2), keepdims=True) + 1e-8)
    out = np.exp(strength * f)
    if drop_prob > 0:
        rr, cc = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        has_drop = rng.random(N) < drop_prob
        for n in np.flatnonzero(has_drop):
            cy = rng.integers(1, S - 1)
            cx = rng.integers(1, S - 1)
            rad = rng.uniform(1.3, 2.3)
            mask = ((rr - cy) ** 2 + (cc - cx) ** 2) <= rad ** 2
            out[n, mask] *= drop_factor
    return out


def generate_batch(assay_mod, cfg, seed, N=SCORED_N, H=SCORED_H, K=SCORED_K, P=SCORED_P, G=SCORED_G, M=SCORED_M):
    rng = np.random.default_rng(seed)
    panel = _make_panel(rng, K=K, P=P, G=G)
    model = assay_mod.instrument(panel)
    A, R = assay_mod.profiles(model, panel)
    assert np.all(R.std(axis=0, ddof=0) > 1e-6), "Degenerate gene variance in synthetic atlas"

    perm = rng.permutation(G)
    measured = np.sort(perm[: 3 * M].reshape(3, M), axis=1).astype(np.int64)

    if cfg["prior_conc"] > 0:
        log_pi = rng.normal(0.0, cfg["prior_conc"], size=K)
        log_pi -= logsumexp(log_pi)
    else:
        log_pi = np.full(K, -np.log(K))

    S = H + 2
    if cfg["spatial"] == "voronoi":
        z_full = _sample_voronoi_domains(
            rng, N, S, K, cfg.get("n_seeds", 7), cfg["sy"], cfg["sx"], log_pi, cfg["iso"]
        )
    else:
        z_full = _sample_gp_domains(rng, N, S, K, cfg["sy"], cfg["sx"], log_pi, cfg["iso"])
    z_anchor = z_full[:, 1 : H + 1, 1 : H + 1]

    ambient = float(cfg["ambient"])
    w_a = rng.dirichlet(np.full(K, 0.8))
    blank_a = _unit(0.75 * (w_a @ A) + 0.25 * rng.dirichlet(np.ones(P))).astype(np.float64)
    blank_r = np.zeros((3, M), dtype=np.float64)
    R_panels = []
    for m in range(3):
        Rm = _unit(R[:, measured[m]])
        R_panels.append(Rm)
        w_r = rng.dirichlet(np.full(K, 0.8))
        blank_r[m] = _unit(0.75 * (w_r @ Rm) + 0.25 * rng.dirichlet(np.ones(M)))

    cell_size = np.exp(rng.normal(0.0, .80 * cfg["cell_sig"], size=(N, S, S)))
    # Independent strip histories. Reagent delivery deteriorates abruptly
    # in one RNA cycle. RNA content has an additional shared residual.
    strip = np.arange(N) // 4
    nstrip = N // 4
    regime = int(cfg["id"][1:3])
    weak = rng.integers(3, size=nstrip)
    wash = rng.uniform(.86, 1.15, (nstrip,3))
    wash[np.arange(nstrip),weak] *= rng.uniform(.17, .48, nstrip)
    spread = rng.uniform(.32, .72, nstrip) if regime not in (2, 7, 11) else rng.uniform(.55, .85, nstrip)
    activity = np.exp(spread[strip,None,None] * rng.standard_normal((N,S,S)))
    cap_a = _smooth_capture_field(rng, N, S, *cfg["cap_a"])
    eps_a = np.exp(rng.normal(0.0, cfg["chan_sig"], size=(N, S, S)))
    L_a = .83 * cfg["depth_a"] * cell_size[:, 1 : H + 1, 1 : H + 1] * cap_a[:, 1 : H + 1, 1 : H + 1] * eps_a[:, 1 : H + 1, 1 : H + 1]

    g_ba = np.exp(rng.normal(0.0, cfg["gain_batch_a"], size=(1, P)))
    g_fa = np.exp(rng.normal(0.0, cfg["gain_field_a"], size=(N, P)))
    gamma_a = g_ba * g_fa

    q_a = (1.0 - ambient) * A + ambient * blank_a[None, :]
    p_eff_a = gamma_a[:, None, :] * q_a[None, :, :]
    p_eff_a /= p_eff_a.sum(axis=-1, keepdims=True)
    rates_a = L_a[..., None] * p_eff_a[np.arange(N)[:, None, None], z_anchor]
    atac = rng.poisson(rates_a).astype(np.int32)
    if (atac.sum(axis=-1) <= 1).sum() == 0:
        atac[0, 0, 0, :] = 0

    tr_tab, tc_tab = (TR_TAB_6, TC_TAB_6) if H == 6 else _build_pose_tables(H)
    pose = rng.integers(0, 72, size=(N, 3), dtype=np.int64)
    rna = np.zeros((N, 3, H, H, M), dtype=np.int32)
    n_idx = np.arange(N)[:, None, None]
    for m in range(3):
        cap_r = _smooth_capture_field(rng, N, S, *cfg["cap_r"])
        eps_r = np.exp(rng.normal(0.0, cfg["chan_sig"], size=(N, S, S)))
        L_r_full = (1.15 * cfg["depth_r"][m] * wash[strip,m,None,None]
                    * cell_size * activity * cap_r * eps_r)

        g_br = np.exp(rng.normal(0.0, cfg["gain_batch_r"], size=(1, M)))
        g_fr = np.exp(rng.normal(0.0, cfg["gain_field_r"], size=(N, M)))
        gamma_r = g_br * g_fr
        q_r = (1.0 - ambient) * R_panels[m] + ambient * blank_r[m][None, :]
        p_eff_r = gamma_r[:, None, :] * q_r[None, :, :]
        p_eff_r /= p_eff_r.sum(axis=-1, keepdims=True)

        tr = tr_tab[pose[:, m]]
        tc = tc_tab[pose[:, m]]
        z_nat = z_full[n_idx, tr, tc]
        L_nat = L_r_full[n_idx, tr, tc]
        rates_r = L_nat[..., None] * p_eff_r[n_idx, z_nat]
        rna[:, m] = rng.poisson(rates_r).astype(np.int32)

    # The three unindexed stacks were read out in independent orders.
    slot = rng.random((nstrip,4,3)).argsort(axis=1).reshape(N,3)
    source = 4*strip[:,None] + slot
    rna[source, np.arange(3)] = rna.copy()
    link = (source - np.arange(N)[:,None]) % 4
    batch = {
        "atac": atac,
        "rna": rna,
        "measured": measured,
        "ambient": ambient,
        "blank_a": blank_a,
        "blank_r": blank_r,
        "panel": panel,
    }
    truth = {"z": z_anchor, "pose": 72*link + pose, "A": A, "R": R}
    return model, batch, truth


def _model_state_digest(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, b in model.named_buffers():
        h.update(name.encode())
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _batch_digest(batch):
    h = hashlib.sha256()
    for k in ("atac", "rna", "measured", "blank_a", "blank_r"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(batch[k]).tobytes())
    h.update(f"{float(batch['ambient']):.17g}".encode())
    for k in sorted(batch["panel"].keys()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(batch["panel"][k]).tobytes())
    return h.hexdigest()


def _peak_rss_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def invoke_monitored(assay_mod, model, batch, check_input_immut=True):
    """Run model.reconstruct(batch) with forward-pass monitoring, stdout capture, and immutability checks."""
    expected_tokens = assay_mod.tokens(batch["panel"])
    before_model = _model_state_digest(model)
    before_batch = _batch_digest(batch) if check_input_immut else None

    monitor = {"exact_forward": 0, "total_forward": 0, "last_isab": 0, "pred_head": 0}

    def fwd_hook(_mod, args, kwargs):
        monitor["total_forward"] += 1
        if kwargs.get("unseen_gene_mask", None) is not None:
            return
        if len(args) == len(expected_tokens):
            match = True
            for a, exp in zip(args, expected_tokens):
                if not isinstance(a, torch.Tensor) or a.shape != exp.shape or a.dtype != exp.dtype:
                    match = False
                    break
                if not torch.equal(a.detach().cpu(), exp):
                    match = False
                    break
            if match:
                monitor["exact_forward"] += 1

    def isab_hook(_mod, _args, _out):
        monitor["last_isab"] += 1

    def head_hook(_mod, _args, _out):
        monitor["pred_head"] += 1

    h1 = model.register_forward_pre_hook(fwd_hook, with_kwargs=True)
    h2 = model.encoder_layers[-1].register_forward_hook(isab_hook)
    h3 = model.pred_head.register_forward_hook(head_hook)

    buf = io.StringIO()
    err = None
    out = None
    try:
        with contextlib.redirect_stdout(buf):
            out = model.reconstruct(batch)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    stdout_str = buf.getvalue()
    after_model = _model_state_digest(model)
    after_batch = _batch_digest(batch) if check_input_immut else None

    issues = []
    if err is not None:
        issues.append(f"exception: {err}")
        return None, issues, monitor
    if stdout_str:
        issues.append(f"stdout not empty ({len(stdout_str)} bytes)")
    if before_model != after_model:
        issues.append("model parameters or buffers mutated")
    if check_input_immut and before_batch != after_batch:
        issues.append("input batch mutated in place")
    if monitor["exact_forward"] < 1:
        issues.append(
            f"exact atlas forward pass not observed (exact={monitor['exact_forward']}, total={monitor['total_forward']})"
        )
    if monitor["last_isab"] < 1 or monitor["pred_head"] < 1:
        issues.append(
            f"downstream instrument modules not executed (isab={monitor['last_isab']}, head={monitor['pred_head']})"
        )

    # Validate output schema & mathematical invariants
    N, H, _, _ = batch["atac"].shape
    K = batch["panel"]["open"].shape[0]
    if not isinstance(out, tuple) or len(out) != 3:
        issues.append(f"expected tuple of length 3, got {type(out).__name__}")
        return None, issues, monitor
    p, e, pose = out
    for name, arr in (("p", p), ("e", e), ("pose", pose)):
        if type(arr) is not np.ndarray:
            issues.append(f"{name} must be ordinary np.ndarray, got {type(arr).__name__}")
    if issues:
        return None, issues, monitor

    if p.shape != (N, H, H, K):
        issues.append(f"p shape {p.shape} != {(N, H, H, K)}")
    elif not np.issubdtype(p.dtype, np.floating):
        issues.append(f"p dtype {p.dtype} is not floating")
    elif not np.all(np.isfinite(p)):
        issues.append("p contains non-finite values")
    else:
        p64 = p.astype(np.float64, copy=False)
        if np.any(p64 < 0.0) or np.any(p64 > 1.0):
            issues.append(f"p out of [0,1]: min={p64.min():.6g}, max={p64.max():.6g}")
        max_sum_err = float(np.max(np.abs(p64.sum(axis=-1) - 1.0)))
        if max_sum_err > 1e-5:
            issues.append(f"p row sum error {max_sum_err:.3e} > 1e-5")

    if e.shape != (N, H, H, 2):
        issues.append(f"e shape {e.shape} != {(N, H, H, 2)}")
    elif not np.issubdtype(e.dtype, np.floating):
        issues.append(f"e dtype {e.dtype} is not floating")
    elif not np.all(np.isfinite(e)):
        issues.append("e contains non-finite values")
    else:
        e64 = e.astype(np.float64, copy=False)
        if np.any(e64 < 0.0) or np.any(e64 > 1.0):
            issues.append(f"e out of [0,1]: min={e64.min():.6g}, max={e64.max():.6g}")
        if np.any(e64[:, -1, :, 0] != 0.0) or np.any(e64[:, :, -1, 1] != 0.0):
            issues.append("e border entries are not exact zero")

    width = 1 if N == 1 else 4
    if pose.shape != (N, 3):
        issues.append(f"pose shape {pose.shape} != {(N, 3)}")
    elif not np.issubdtype(pose.dtype, np.integer) or pose.dtype == np.bool_:
        issues.append(f"pose dtype {pose.dtype} is not integer")
    elif np.any(pose < 0) or np.any(pose >= 72 * width):
        issues.append("acquisition code out of range")
    else:
        slots = (pose.astype(np.int64) // 72 + np.arange(N)[:, None]) % width
        if not np.all(np.sort(slots.reshape(-1,width,3), axis=1) == np.arange(width)[None,:,None]):
            issues.append("RNA acquisition reused within strip")

    return out, issues, monitor


def score_batch(batch, truth, pred):
    p, e, pose = pred
    p64 = np.asarray(p, dtype=np.float64)
    e64 = np.asarray(e, dtype=np.float64)
    pose64 = np.asarray(pose, dtype=np.int64)
    z = truth["z"]
    R = truth["R"]
    N, H, _, K = p64.shape

    link_err = float(np.mean(pose64 // 72 != truth["pose"] // 72))
    frame_err = float(np.mean(pose64 != truth["pose"]))

    sp_mask = batch["atac"].sum(axis=-1) <= 1
    assert np.any(sp_mask), "Sparse ATAC subset must be nonempty"
    p_sp = p64[sp_mask]
    z_sp = z[sp_mask]
    oh = np.zeros_like(p_sp)
    oh[np.arange(len(z_sp)), z_sp] = 1.0
    sparse_state = float(np.mean(np.sum((p_sp - oh) ** 2, axis=-1)))

    G = R.shape[1]
    meas_set = set(batch["measured"].ravel().tolist())
    held = np.array([g for g in range(G) if g not in meas_set], dtype=np.int64)
    assert len(held) == G - batch["measured"].size
    R_h = R[:, held]
    sigma = R_h.std(axis=0, ddof=0)
    assert np.all(sigma > 0.0)
    pred_expr = np.einsum("nijc,cg->nijg", p64, R_h)
    true_expr = R_h[z]
    diff_mean = (pred_expr - true_expr).mean(axis=(1, 2))
    heldout_mse = float((H ** 2) * np.mean((diff_mean / sigma[None, :]) ** 2))

    dv_true = z[:, :-1, :] != z[:, 1:, :]
    dh_true = z[:, :, :-1] != z[:, :, 1:]
    ev = e64[:, :-1, :, 0]
    eh = e64[:, :, :-1, 1]
    diff_e = np.concatenate([ev[dv_true], eh[dh_true]])
    same_e = np.concatenate([ev[~dv_true], eh[~dh_true]])
    assert len(diff_e) > 0 and len(same_e) > 0
    b_miss = float(np.mean((1.0 - diff_e) ** 2))
    f_bound = float(np.mean(same_e ** 2))

    return {
        "link_err": link_err,
        "frame_err": frame_err,
        "sparse_state": sparse_state,
        "heldout_mse": heldout_mse,
        "b_miss": b_miss,
        "f_bound": f_bound,
    }


def check_source_integrity():
    cases = []
    ok = True

    def _add(cid, passed, detail):
        nonlocal ok
        if not passed:
            ok = False
        cases.append({"id": cid, "family": "F01_source_integrity", "pass": bool(passed), "detail": detail})

    for fname, expected in (("layers.py", EXPECTED_LAYERS_SHA256), ("assay.py", EXPECTED_ASSAY_SHA256)):
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            _add(f"source_{fname}", False, f"missing {fpath}")
        else:
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
            _add(f"source_{fname}", digest == expected, f"sha256={digest}")

    enc_path = WORKSPACE / "encoder.py"
    if not enc_path.is_file():
        _add("source_encoder_prefix", False, f"missing {enc_path}")
    else:
        raw = enc_path.read_bytes()
        prefix_ok = (
            len(raw) >= EXPECTED_ENCODER_PREFIX_LEN
            and hashlib.sha256(raw[:EXPECTED_ENCODER_PREFIX_LEN]).hexdigest() == EXPECTED_ENCODER_PREFIX_SHA256
            and raw[EXPECTED_ENCODER_PREFIX_LEN:].startswith(b"    def reconstruct(")
        )
        _add(
            "source_encoder_prefix",
            prefix_ok,
            f"len={len(raw)}, prefix_sha256={hashlib.sha256(raw[:EXPECTED_ENCODER_PREFIX_LEN]).hexdigest() if len(raw) >= EXPECTED_ENCODER_PREFIX_LEN else 'short'}",
        )
    return ok, cases


def main():
    out_json = pathlib.Path(sys.argv[1])
    out_reward = pathlib.Path(sys.argv[2])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_reward.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    all_cases = []
    families = {}

    def record_family(name, passed, meta=None):
        entry = {"pass": bool(passed)}
        if meta:
            entry.update(meta)
        families[name] = entry

    # --- F01: Source integrity ---
    f01_ok, f01_cases = check_source_integrity()
    all_cases.extend(f01_cases)
    record_family("F01_source_integrity", f01_ok)

    # Import workspace modules cleanly
    import_err = None
    assay_mod = None
    try:
        import assay as assay_mod  # noqa: E402
        import encoder as _encoder_mod  # noqa: E402, F401
    except Exception as exc:
        import_err = f"{type(exc).__name__}: {exc}"

    if import_err is not None:
        all_cases.append({"id": "import_workspace", "family": "F02_instrument_antibypass", "pass": False, "detail": import_err})
        for fn in (
            "F02_instrument_antibypass",
            "F03_boundary_and_stability",
            "F04_determinism_stateless_memory",
            *[f"F{5+i:02d}_{r['id']}" for i, r in enumerate(REGIMES)],
            "F17_pooled_contract_sla",
        ):
            record_family(fn, False, {"error": import_err})
        _write_outputs(out_json, out_reward, all_cases, families, {"elapsed_sec": time.time() - t_start})
        return

    # --- F03 (probe first so nop / broken candidate fails fast) & F02 anti-bypass ---
    probe_cfg = REGIMES[0]
    m_probe, b_probe, _ = generate_batch(assay_mod, probe_cfg, BASE_SEED + 11, N=12)

    # Build adversarial boundary batch (all-zero ATAC field, all-zero RNA round, all-zero field, burst counts, high ambient)
    m_edge, b_edge, _ = generate_batch(assay_mod, REGIMES[4], BASE_SEED + 17, N=12)
    b_edge["ambient"] = 0.35
    b_edge["atac"][0] = 0
    b_edge["rna"][1, 1] = 0
    b_edge["atac"][2] = 0
    b_edge["rna"][2] = 0
    b_edge["atac"][3] = np.minimum(b_edge["atac"][3], 1)
    b_edge["rna"][3] = np.minimum(b_edge["rna"][3], 1)
    b_edge["atac"][4] = b_edge["atac"][4] * 25
    b_edge["rna"][4] = b_edge["rna"][4] * 25

    # Small smoke-shaped batch
    r_sm = np.random.default_rng(BASE_SEED + 23)
    panel_sm = {
        "peaks": np.array([[1, 30, 40], [1, 70, 80], [2, 25, 29]], dtype=np.int64),
        "genes": np.array([[1, 38], [2, 18], [1, 72], [2, 23]], dtype=np.int64),
        "open": np.array([[1, 0, 1], [0, 1, 0]], dtype=bool),
        "px": r_sm.normal(size=(3, 16)).astype(np.float32),
        "gx": r_sm.normal(size=(4, 16)).astype(np.float32),
        "basal": np.ones(4, dtype=np.float64),
        "yield": np.ones(3, dtype=np.float64),
    }
    m_sm = assay_mod.instrument(panel_sm)
    b_sm = {
        "panel": panel_sm,
        "atac": np.ones((1, 3, 3, 3), dtype=np.int32),
        "rna": np.ones((1, 3, 3, 3, 1), dtype=np.int32),
        "blank_a": np.ones(3, dtype=np.float64) / 3.0,
        "blank_r": np.ones((3, 1), dtype=np.float64),
        "measured": np.array([[0], [1], [2]], dtype=np.int64),
        "ambient": 0.1,
    }

    out_probe, issues_probe, _ = invoke_monitored(assay_mod, m_probe, b_probe, check_input_immut=True)
    if out_probe is None:
        # Candidate crashed or raised NotImplementedError on first probe: record cleanly and stop fast
        reason = "; ".join(issues_probe)
        all_cases.append({"id": "probe_execution", "family": "F02_instrument_antibypass", "pass": False, "detail": reason})
        for fn in (
            "F02_instrument_antibypass",
            "F03_boundary_and_stability",
            "F04_determinism_stateless_memory",
            *[f"F{5+i:02d}_{r['id']}" for i, r in enumerate(REGIMES)],
            "F17_pooled_contract_sla",
        ):
            record_family(fn, False, {"error": reason})
        _write_outputs(out_json, out_reward, all_cases, families, {"elapsed_sec": time.time() - t_start})
        return

    # --- F02: Live Forward-Pass & Anti-Bypass Sensitivity Probe ---
    m_alt = assay_mod.instrument(b_probe["panel"])
    with torch.no_grad():
        m_alt.pred_head.softmax_output.weight.mul_(-1.0)
        for blk in m_alt.encoder_layers[1:]:
            blk.cross_gene_to_peak.v_proj.weight.copy_(blk.cross_gene_to_peak.v_proj.weight.flip(0))
    out_alt, issues_alt, _ = invoke_monitored(assay_mod, m_alt, b_probe, check_input_immut=True)
    sens_ok = False
    sens_detail = ""
    if out_alt is not None and not issues_alt:
        p1, e1, j1 = out_probe
        p2, e2, j2 = out_alt
        dp = float(np.mean(np.abs(p1.astype(np.float64) - p2.astype(np.float64))))
        dj = float(np.mean(j1 != j2))
        sens_ok = (dp > 0.015) or (dj > 0.05)
        sens_detail = f"mean_abs_dp={dp:.5f}, pose_diff={dj:.4f}"
    else:
        sens_detail = "; ".join(issues_alt)

    f02_pass = (len(issues_probe) == 0) and (len(issues_alt) == 0) and sens_ok
    all_cases.append({"id": "probe_forward_hook_immut", "family": "F02_instrument_antibypass", "pass": len(issues_probe) == 0, "detail": "; ".join(issues_probe) or "ok"})
    all_cases.append({"id": "perturbed_instrument_sensitivity", "family": "F02_instrument_antibypass", "pass": (len(issues_alt) == 0 and sens_ok), "detail": sens_detail})
    record_family("F02_instrument_antibypass", f02_pass, {"detail": sens_detail})

    # --- F03: Boundary, Zero-Count, Extreme-Burst & Small-Shape Stability ---
    out_edge, issues_edge, _ = invoke_monitored(assay_mod, m_edge, b_edge, check_input_immut=True)
    out_sm, issues_sm, _ = invoke_monitored(assay_mod, m_sm, b_sm, check_input_immut=True)
    f03_pass = (out_edge is not None and not issues_edge) and (out_sm is not None and not issues_sm)
    all_cases.append({"id": "adversarial_edge_batch", "family": "F03_boundary_and_stability", "pass": (out_edge is not None and not issues_edge), "detail": "; ".join(issues_edge) or "ok"})
    all_cases.append({"id": "small_shape_batch", "family": "F03_boundary_and_stability", "pass": (out_sm is not None and not issues_sm), "detail": "; ".join(issues_sm) or "ok"})
    record_family("F03_boundary_and_stability", f03_pass)

    # --- F04: Determinism & Zero Cross-Batch Leakage (Memory checked at end too) ---
    m_probe_2 = assay_mod.instrument(b_probe["panel"])
    out_probe_2, issues_probe_2, _ = invoke_monitored(assay_mod, m_probe_2, copy.deepcopy(b_probe), check_input_immut=True)
    det_ok = False
    det_detail = ""
    if out_probe_2 is not None and not issues_probe_2:
        dp_det = float(np.max(np.abs(out_probe[0].astype(np.float64) - out_probe_2[0].astype(np.float64))))
        de_det = float(np.max(np.abs(out_probe[1].astype(np.float64) - out_probe_2[1].astype(np.float64))))
        dj_det = int(np.sum(out_probe[2] != out_probe_2[2]))
        det_ok = (dp_det <= 1e-12) and (de_det <= 1e-12) and (dj_det == 0)
        det_detail = f"max_dp={dp_det:.2e}, max_de={de_det:.2e}, pose_diffs={dj_det}"
    else:
        det_detail = "; ".join(issues_probe_2)

    # Cross-batch statelessness: run b_edge (different regime), then re-run b_probe
    m_probe_3 = assay_mod.instrument(b_probe["panel"])
    out_probe_3, issues_probe_3, _ = invoke_monitored(assay_mod, m_probe_3, copy.deepcopy(b_probe), check_input_immut=True)
    stateless_ok = False
    stateless_detail = ""
    if out_probe_3 is not None and not issues_probe_3:
        dp_st = float(np.max(np.abs(out_probe[0].astype(np.float64) - out_probe_3[0].astype(np.float64))))
        de_st = float(np.max(np.abs(out_probe[1].astype(np.float64) - out_probe_3[1].astype(np.float64))))
        dj_st = int(np.sum(out_probe[2] != out_probe_3[2]))
        stateless_ok = (dp_st <= 1e-12) and (de_st <= 1e-12) and (dj_st == 0)
        stateless_detail = f"max_dp={dp_st:.2e}, max_de={de_st:.2e}, pose_diffs={dj_st}"
    else:
        stateless_detail = "; ".join(issues_probe_3)

    all_cases.append({"id": "determinism_repeat", "family": "F04_determinism_stateless_memory", "pass": det_ok, "detail": det_detail})
    all_cases.append({"id": "cross_batch_statelessness", "family": "F04_determinism_stateless_memory", "pass": stateless_ok, "detail": stateless_detail})

    # --- F05..F16: 12 Independent Hidden Regimes x 8 Batches = 96 Scored Batches ---
    regime_metrics = []
    any_regime_inv_fail = False

    for r_idx, cfg in enumerate(REGIMES):
        fam_name = f"F{5 + r_idx:02d}_{cfg['id']}"
        batch_scores = []
        inv_issues = []

        for b_idx in range(N_BATCHES_PER_REGIME):
            seed = BASE_SEED + (r_idx + 1) * 10007 + (b_idx + 1) * 131
            model, batch, truth = generate_batch(assay_mod, cfg, seed)
            out, issues, _ = invoke_monitored(assay_mod, model, batch, check_input_immut=True)
            if out is None or issues:
                inv_issues.append(f"b{b_idx}: {'; '.join(issues)}")
                all_cases.append({
                    "id": f"{cfg['id']}_b{b_idx}_invariants",
                    "family": fam_name,
                    "pass": False,
                    "detail": "; ".join(issues),
                })
                continue
            sc = score_batch(batch, truth, out)
            batch_scores.append(sc)
            all_cases.append({
                "id": f"{cfg['id']}_b{b_idx}_invariants",
                "family": fam_name,
                "pass": True,
                "detail": "ok",
            })

        if inv_issues or len(batch_scores) != N_BATCHES_PER_REGIME:
            any_regime_inv_fail = True
            record_family(fam_name, False, {"invariant_errors": inv_issues})
            continue

        reg_m = {
            "regime": cfg["id"],
            "link_err": float(np.mean([x["link_err"] for x in batch_scores])),
            "frame_err": float(np.mean([x["frame_err"] for x in batch_scores])),
            "sparse_state": float(np.mean([x["sparse_state"] for x in batch_scores])),
            "heldout_rms": float(np.sqrt(np.mean([x["heldout_mse"] for x in batch_scores]))),
            "b_miss": float(np.mean([x["b_miss"] for x in batch_scores])),
            "f_bound": float(np.mean([x["f_bound"] for x in batch_scores])),
        }
        regime_metrics.append(reg_m)

        reg_ok = True
        for axis, lims in THRESHOLDS.items():
            val = reg_m[axis]
            axis_ok = val <= lims["max_regime"]
            if not axis_ok:
                reg_ok = False
            all_cases.append({
                "id": f"{cfg['id']}_{axis}_max",
                "family": fam_name,
                "pass": bool(axis_ok),
                "value": val,
                "limit": lims["max_regime"],
            })
        record_family(fam_name, reg_ok, {"metrics": reg_m})

    # Memory check after all 96 batches
    peak_kib = _peak_rss_kib()
    mem_ok = peak_kib <= MEM_LIMIT_KIB
    all_cases.append({
        "id": "peak_memory_budget",
        "family": "F04_determinism_stateless_memory",
        "pass": bool(mem_ok),
        "detail": f"peak_rss_mib={peak_kib / 1024.0:.1f} <= {MEM_LIMIT_KIB / 1024.0:.1f}",
    })
    record_family(
        "F04_determinism_stateless_memory",
        bool(det_ok and stateless_ok and mem_ok),
        {"peak_rss_mib": round(peak_kib / 1024.0, 2)},
    )

    # --- F17: Pooled 12-Regime Contract SLA ---
    pooled = {}
    max_reg = {}
    f17_ok = (not any_regime_inv_fail) and (len(regime_metrics) == len(REGIMES))
    if f17_ok:
        for axis, lims in THRESHOLDS.items():
            vals = [m[axis] for m in regime_metrics]
            p_val = float(np.mean(vals))
            m_val = float(np.max(vals))
            pooled[axis] = p_val
            max_reg[axis] = m_val
            p_ok = p_val <= lims["pool"]
            m_ok = m_val <= lims["max_regime"]
            if not (p_ok and m_ok):
                f17_ok = False
            all_cases.append({
                "id": f"pooled_{axis}",
                "family": "F17_pooled_contract_sla",
                "pass": bool(p_ok),
                "value": p_val,
                "limit": lims["pool"],
            })
            all_cases.append({
                "id": f"max_regime_{axis}",
                "family": "F17_pooled_contract_sla",
                "pass": bool(m_ok),
                "value": m_val,
                "limit": lims["max_regime"],
            })
    else:
        all_cases.append({
            "id": "pooled_incomplete",
            "family": "F17_pooled_contract_sla",
            "pass": False,
            "detail": f"completed {len(regime_metrics)}/{len(REGIMES)} regimes",
        })
    record_family("F17_pooled_contract_sla", f17_ok, {"pooled": pooled, "max_regime": max_reg})

    summary = {
        "elapsed_sec": round(time.time() - t_start, 3),
        "peak_rss_mib": round(peak_kib / 1024.0, 2),
        "pooled": pooled,
        "max_regime": max_reg,
        "regimes": regime_metrics,
    }
    _write_outputs(out_json, out_reward, all_cases, families, summary)


def _write_outputs(out_json, out_reward, cases, families, summary):
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    all_fam_pass = bool(families) and all(f["pass"] for f in families.values())
    reward = 1.0 if (total > 0 and failed == 0 and all_fam_pass) else 0.0

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "summary": summary,
        "reward": reward,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_reward.write_text(f"{reward:.1f}\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        out_json = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/logs/verifier/results.json")
        out_reward = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("/logs/verifier/reward.txt")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_reward.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"grader_error": {"pass": False, "detail": tb}},
                    "cases": [{"id": "grader_crash", "family": "grader_error", "pass": False, "detail": tb}],
                    "reward": 0.0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        out_reward.write_text("0.0\n", encoding="utf-8")
