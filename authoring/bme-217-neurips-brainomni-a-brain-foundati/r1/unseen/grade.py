"""Independent hidden verifier for mixed-array telemetry reconstruction and coding."""
import ast
import json
import os
import pwd
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.fft import idct
import torch

OPT_DIR = "/opt/array"
WORKSPACE_DIR = "/workspace"
LOG_DIR = "/logs/verifier"
HARNESS_PATH = "/tests/worker_harness.py"

sys.path.insert(0, OPT_DIR)
from device import field as ref_field
from codec import RVQ as RefRVQ
from losses import get_frequency_domain_loss, get_time_loss

BEGIN_MARKER = "    # BEGIN EDIT\n"
END_MARKER = "    # END EDIT\n"

THRESH_POOLED = {
    "rms_z": 0.068,
    "rms_h": 0.0575,
    "mae_p": 0.183,
    "mae_f": 0.106,
    "mae_event": 0.06,
}
THRESH_REGIME = {
    "rms_z": 0.088,
    "rms_h": 0.074,
    "mae_p": 0.19,
    "mae_f": 0.113,
    "mae_event": 0.068,
}

REPEATS = 10
REGIMES = [
    dict(switches=2, sensitivity=0.26, leakage=0.16, name="R01_nominal_balanced",      kinds=(22, 21, 21), rs=1.09, sigma=(0.040, 0.076), tap=(0.12, 0.35), lags=(1, 2, 3),    er=0.12, burst=False, fr=0.22, fstd=(0.6, 1.5), budget=(1120, 1216), psd="standard",        ref=(2.5, 1.5),  col_sp=1.95, cond=(5.8, 7.8), absent="random"),
    dict(switches=3, sensitivity=0.23, leakage=0.12, name="R02_high_memory_lag",       kinds=(22, 21, 21), rs=1.09, sigma=(0.032, 0.058), tap=(0.35, 0.48), lags=(1, 2, 3, 4), er=0.10, burst=False, fr=0.18, fstd=(0.6, 1.5), budget=(1184, 1280), psd="fast_beta_gamma", ref=(2.5, 1.5),  col_sp=1.95, cond=(5.8, 7.8), absent="random"),
    dict(switches=2, sensitivity=0.2, leakage=0.08, name="R03_severe_broadband_ref",  kinds=(22, 21, 21), rs=1.09, sigma=(0.040, 0.076), tap=(0.15, 0.40), lags=(1, 2, 3, 4), er=0.12, burst=False, fr=0.24, fstd=(0.7, 1.6), budget=(1120, 1216), psd="standard",        ref=(15.0, 9.0), col_sp=1.95, cond=(5.8, 7.8), absent="random"),
    dict(switches=2, sensitivity=0.27, leakage=0.15, name="R04_heavy_block_faults",    kinds=(22, 21, 21), rs=1.09, sigma=(0.027, 0.050), tap=(0.10, 0.35), lags=(1, 2, 3),    er=0.10, burst=False, fr=0.32, fstd=(0.9, 2.0), budget=(1152, 1248), psd="standard",        ref=(2.5, 1.5),  col_sp=1.95, cond=(5.8, 7.8), absent="random"),
    dict(switches=2, sensitivity=0.27, leakage=0.18, name="R05_heavy_burst_erasures",  kinds=(22, 21, 21), rs=1.09, sigma=(0.032, 0.058), tap=(0.20, 0.42), lags=(1, 2, 3, 4), er=0.23, burst=True,  fr=0.20, fstd=(0.6, 1.6), budget=(1152, 1248), psd="standard",        ref=(2.5, 1.5),  col_sp=1.95, cond=(5.8, 7.8), absent="random"),
    dict(switches=3, sensitivity=0.22, leakage=0.2, name="R06_tight_budget_1024",     kinds=(22, 21, 21), rs=1.03, sigma=(0.036, 0.066), tap=(0.15, 0.35), lags=(1, 2, 3),    er=0.12, burst=False, fr=0.20, fstd=(0.6, 1.5), budget=(1024, 1024), psd="standard",        ref=(2.5, 1.5),  col_sp=2.20, cond=(6.0, 8.0), absent="random"),
    dict(switches=3, sensitivity=0.3, leakage=0.14, name="R07_narrowband_sparse",     kinds=(22, 21, 21), rs=1.09, sigma=(0.052, 0.098), tap=(0.15, 0.40), lags=(1, 2, 3, 4), er=0.14, burst=False, fr=0.26, fstd=(0.6, 1.8), budget=(1088, 1216), psd="narrowband",      ref=(3.0, 2.0),  col_sp=2.05, cond=(5.8, 7.8), absent="random"),
    dict(switches=2, sensitivity=0.31, leakage=0.12, name="R08_deep_hetero_combined",  kinds=(22, 21, 21), rs=1.09, sigma=(0.025, 0.082), tap=(0.25, 0.45), lags=(1, 2, 3, 4), er=0.16, burst=False, fr=0.28, fstd=(0.6, 1.9), budget=(1120, 1216), psd="standard",        ref=(5.0, 3.0),  col_sp=2.15, cond=(6.0, 8.0), absent="random"),
]

REF_RVQ = RefRVQ().eval()


def validate_edit_region(filename, expected_name, expected_args):
    opt_path = os.path.join(OPT_DIR, filename)
    ws_path = os.path.join(WORKSPACE_DIR, filename)
    if not os.path.isfile(ws_path):
        return False, None, f"missing {ws_path}"
    with open(opt_path, "r", encoding="utf-8") as f:
        ref_src = f.read()
    with open(ws_path, "r", encoding="utf-8") as f:
        cand_src = f.read()

    if ref_src.count(BEGIN_MARKER) != 1 or ref_src.count(END_MARKER) != 1:
        return False, None, "reference template marker error"
    if cand_src.count(BEGIN_MARKER) != 1 or cand_src.count(END_MARKER) != 1:
        return False, None, f"{filename}: edit markers missing or duplicated"

    ref_pre, ref_rest = ref_src.split(BEGIN_MARKER, 1)
    _, ref_post = ref_rest.split(END_MARKER, 1)

    cand_pre, cand_rest = cand_src.split(BEGIN_MARKER, 1)
    cand_body, cand_post = cand_rest.split(END_MARKER, 1)

    if cand_pre != ref_pre or cand_post != ref_post:
        return False, None, f"{filename}: bytes outside edit region modified"

    # Check 4-space definition line and AST single FunctionDef with exact signature & no decorators
    non_empty = [ln for ln in cand_body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not non_empty or not non_empty[0].startswith(f"    def {expected_name}("):
        return False, None, f"{filename}: edit region must start with four-space 'def {expected_name}(...)'"

    wrapped = "class _Check:\n" + cand_body
    try:
        tree = ast.parse(wrapped)
    except SyntaxError as exc:
        return False, None, f"{filename}: syntax error in edit region: {exc}"

    cls_body = tree.body[0].body
    if len(tree.body) != 1 or len(cls_body) != 1 or not isinstance(cls_body[0], ast.FunctionDef):
        return False, None, f"{filename}: edit region must contain exactly one method definition"

    fn = cls_body[0]
    if fn.name != expected_name:
        return False, None, f"{filename}: method name '{fn.name}' != '{expected_name}'"
    if fn.decorator_list:
        return False, None, f"{filename}: decorators are forbidden"
    args = fn.args
    arg_names = [a.arg for a in args.args]
    if (
        arg_names != expected_args
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg is not None
        or args.kwarg is not None
        or args.defaults
    ):
        return False, None, f"{filename}: signature mismatch, got {arg_names}"

    assembled = ref_pre + BEGIN_MARKER + cand_body + END_MARKER + ref_post
    return True, assembled, "ok"


def check_frozen_files():
    diffs = []
    for fname in ("device.py", "losses.py", "run.py"):
        opt_p = os.path.join(OPT_DIR, fname)
        ws_p = os.path.join(WORKSPACE_DIR, fname)
        if not os.path.isfile(ws_p):
            diffs.append(f"missing {fname}")
            continue
        with open(opt_p, "rb") as f1, open(ws_p, "rb") as f2:
            if f1.read() != f2.read():
                diffs.append(f"modified {fname}")
    return len(diffs) == 0, "; ".join(diffs) if diffs else "ok"


def make_leadfield(rng, kind_counts, row_scale, r_range=(0.54, 0.78),
                   sens_spread=(0.75, 1.28), col_spread=1.85, min_cond=4.5, max_cond=6.5):
    C, S = 64, 16
    best = None
    best_dist = 1e9
    for _ in range(80):
        idx = np.arange(S) + 0.5
        phi = np.arccos(1.0 - 1.50 * idx / S)
        theta = np.pi * (1.0 + 5.0 ** 0.5) * idx + rng.uniform(0.0, 2.0 * np.pi)
        dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
        dirs += rng.normal(0.0, 0.14, size=dirs.shape)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        radii = rng.uniform(r_range[0], r_range[1], size=(S, 1))
        src_pos = dirs * radii

        ori = np.zeros((S, 3), dtype=np.float64)
        for s in range(S):
            u = dirs[s]
            tmp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            t1 = np.cross(u, tmp)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(u, t1)
            ang = rng.uniform(0.0, 2.0 * np.pi)
            o = np.cos(ang) * t1 + np.sin(ang) * t2 + rng.uniform(-0.65, 0.65) * u
            ori[s] = o / np.linalg.norm(o)

        kind = np.concatenate([np.full(n, k, dtype=np.int64) for k, n in enumerate(kind_counts)])
        L = np.zeros((C, S), dtype=np.float64)
        sens_pos = np.zeros((C, 3), dtype=np.float64)
        for k in range(3):
            idxs = np.where(kind == k)[0]
            nk = len(idxs)
            ii = np.arange(nk) + 0.5
            phi_s = np.arccos(1.0 - 1.35 * ii / nk)
            theta_s = np.pi * (1.0 + 5.0 ** 0.5) * ii + rng.uniform(0.0, 2.0 * np.pi)
            u = np.stack([np.sin(phi_s) * np.cos(theta_s), np.sin(phi_s) * np.sin(theta_s), np.cos(phi_s)], axis=1)
            u += rng.normal(0.0, 0.06, size=u.shape)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            sens_pos[idxs] = u
            for c, uc in zip(idxs, u):
                if k == 0:
                    diff = 1.0 * uc[None, :] - src_pos
                    dist = np.linalg.norm(diff, axis=1)
                    L[c] = np.sum(ori * diff, axis=1) / (dist ** 3 + 1e-6)
                elif k == 2:
                    diff = 1.08 * uc[None, :] - src_pos
                    dist = np.linalg.norm(diff, axis=1)
                    cross = np.cross(ori, src_pos)
                    L[c] = np.sum(cross * uc[None, :], axis=1) / (dist ** 3 + 1e-6)
                else:
                    cross = np.cross(ori, src_pos)
                    d1 = np.linalg.norm(1.08 * uc[None, :] - src_pos, axis=1)
                    d2 = np.linalg.norm(1.18 * uc[None, :] - src_pos, axis=1)
                    L[c] = np.sum(cross * uc[None, :], axis=1) * (1.0 / (d1 ** 3 + 1e-6) - 1.0 / (d2 ** 3 + 1e-6))

        cn = np.linalg.norm(L, axis=0, keepdims=True)
        L = L / np.maximum(cn, 1e-8)
        if col_spread > 1.0:
            cw = np.exp(rng.uniform(-0.5 * np.log(col_spread), 0.5 * np.log(col_spread), size=S))
            L *= cw[None, :]

        rn = np.linalg.norm(L, axis=1, keepdims=True)
        L = L / np.maximum(rn, 1e-8) * rng.uniform(sens_spread[0], sens_spread[1], size=(C, 1))
        for k in range(3):
            m = (kind == k)
            L[m] -= L[m].mean(axis=0, keepdims=True)
        cur_rms = np.sqrt(np.mean(np.sum(L ** 2, axis=1)))
        L *= row_scale / cur_rms

        svals = np.linalg.svd(L, compute_uv=False)
        cond = svals[0] / svals[-1]
        if min_cond <= cond <= max_cond:
            best = (L, kind, sens_pos)
            break
        dist_c = abs(cond - 0.5 * (min_cond + max_cond))
        if dist_c < best_dist:
            best_dist = dist_c
            best = (L, kind, sens_pos)

    L, kind, sens_pos = best
    perm = rng.permutation(C)
    L = L[perm]
    kind = kind[perm]
    sens_pos = sens_pos[perm]

    L_pos = np.maximum(L, 0.0) + 0.02
    L_neg = np.maximum(-L, 0.0) + 0.02
    S_c = np.maximum(L_pos.sum(axis=1), L_neg.sum(axis=1)) + 0.5
    gain = S_c.astype(np.float64)
    p0 = np.zeros((C, 17), dtype=np.float64)
    p1 = np.zeros((C, 17), dtype=np.float64)
    p0[:, :16] = L_pos / S_c[:, None]
    p0[:, 16] = 1.0 - p0[:, :16].sum(axis=1)
    p1[:, :16] = L_neg / S_c[:, None]
    p1[:, 16] = 1.0 - p1[:, :16].sum(axis=1)
    query = np.concatenate([np.sqrt(17.0) * np.log(p0), np.sqrt(17.0) * np.log(p1)], axis=1)
    L_auth = ref_field(query, gain)
    return L_auth, query, gain, kind, sens_pos


def make_psd(rng, mode, S=16, T=512):
    freqs = np.arange(T, dtype=np.float64) / 4.0
    psd = np.zeros((S, T), dtype=np.float64)
    for s in range(S):
        if mode == "standard":
            w = 1.0 / (1.0 + (freqs / rng.uniform(3.5, 9.0)) ** 2.2)
            f0 = rng.uniform(8.0, 24.0)
            bw = rng.uniform(1.5, 4.5)
            w += rng.uniform(0.6, 2.8) * np.exp(-0.5 * ((freqs - f0) / bw) ** 2)
            w[freqs > rng.uniform(30.0, 44.0)] = 0.0
            w[0] = 0.0
        elif mode == "fast_beta_gamma":
            w = 0.5 / (1.0 + (freqs / rng.uniform(6.0, 14.0)) ** 2)
            f1 = rng.uniform(14.0, 28.0)
            f2 = rng.uniform(28.0, 48.0)
            w += rng.uniform(1.0, 3.0) * np.exp(-0.5 * ((freqs - f1) / 3.5) ** 2)
            w += rng.uniform(0.8, 2.2) * np.exp(-0.5 * ((freqs - f2) / 4.5) ** 2)
            w[freqs > 54.0] = 0.0
            w[0] = 0.0
        elif mode == "broadband":
            w = 1.0 / (1.0 + (freqs / rng.uniform(10.0, 20.0)) ** 1.7)
            f0 = rng.uniform(18.0, 50.0)
            w += rng.uniform(0.5, 2.0) * np.exp(-0.5 * ((freqs - f0) / 5.5) ** 2)
            w[freqs > 60.0] = 0.0
            w[0] = 0.0
        elif mode == "narrowband":
            f1 = rng.uniform(3.0, 14.0)
            f2 = rng.uniform(14.0, 30.0)
            w = np.exp(-0.5 * ((freqs - f1) / 1.5) ** 2) + 0.7 * np.exp(-0.5 * ((freqs - f2) / 2.0) ** 2)
            w[w < 0.02 * np.max(w)] = 0.0
            w[0] = 0.0
        elif mode == "ultra_sparse":
            w = np.zeros(T, dtype=np.float64)
            bins = rng.choice(np.arange(4, 160), size=12, replace=False)
            w[bins] = rng.uniform(0.5, 2.0, size=12)
        else:
            raise ValueError(mode)
        psd[s] = w * (float(T) / w.sum())
    return psd


def synthesize_recording(cfg, seed):
    rng = np.random.default_rng(seed)
    C, S, T = 64, 16, 512
    L, query, gain, kind, sens_pos = make_leadfield(
        rng, cfg["kinds"], row_scale=cfg["rs"], col_spread=cfg["col_sp"],
        min_cond=cfg["cond"][0], max_cond=cfg["cond"][1],
    )
    psd = make_psd(rng, cfg["psd"], S=S, T=T)
    J = idct(rng.standard_normal((S, T)) * np.sqrt(psd), type=2, norm="ortho", axis=1)
    Y = L @ J

    if cfg.get("tap_mode") == "extreme_split":
        tap = np.where(np.arange(C) % 2 == 0, 0.0, 0.5).astype(np.float64)
        lag = np.where(np.arange(C) % 2 == 0, 1, 4).astype(np.int64)
    else:
        tap = rng.uniform(cfg["tap"][0], cfg["tap"][1], size=C)
        lag = rng.choice(np.array(cfg["lags"], dtype=np.int64), size=C)
    idx_lag = np.maximum(0, np.arange(T)[None, :] - lag[:, None])
    Y_mem = (1.0 - tap[:, None]) * Y + tap[:, None] * Y[np.arange(C)[:, None], idx_lag]

    t_ax = np.arange(T, dtype=np.float64) / 256.0
    ref = np.zeros((3, T), dtype=np.float64)
    for k in range(3):
        drift = np.cumsum(rng.normal(0.0, 0.08 * cfg["ref"][0], size=T)) + cfg["ref"][0] * np.sin(
            2.0 * np.pi * rng.uniform(0.3, 1.8) * t_ax + rng.uniform(0.0, 2.0 * np.pi)
        )
        broad = rng.normal(0.0, cfg["ref"][1], size=T)
        ref[k] = drift + broad

    sigma = rng.uniform(cfg["sigma"][0], cfg["sigma"][1], size=C)

    if cfg["absent"] == "clustered":
        d0 = rng.standard_normal(3)
        d0[2] = abs(d0[2])
        d0 /= np.linalg.norm(d0)
        order = np.argsort(-(sens_pos @ d0))
        counts = np.bincount(kind, minlength=3).copy()
        H_list = []
        for c in order:
            if len(H_list) == 16:
                break
            if counts[kind[c]] > 5:
                H_list.append(int(c))
                counts[kind[c]] -= 1
        H_idx = np.sort(np.array(H_list, dtype=np.int64))
    else:
        H_idx = None
        for _ in range(200):
            cand = rng.choice(C, size=16, replace=False)
            rem_mask = np.ones(C, dtype=bool)
            rem_mask[cand] = False
            if np.all(np.bincount(kind[rem_mask], minlength=3) >= 5):
                H_idx = np.sort(cand.astype(np.int64))
                break
        assert H_idx is not None

    H_mask = np.zeros(C, dtype=bool)
    H_mask[H_idx] = True
    obs_idx = np.where(~H_mask)[0]

    n_blocks = T // 16
    block_valid = np.zeros((C, n_blocks), dtype=bool)
    for c in obs_idx:
        if cfg["burst"]:
            bv = np.ones(n_blocks, dtype=bool)
            b = 0
            while b < n_blocks:
                if rng.random() < cfg["er"] / 2.2:
                    run_len = int(rng.integers(2, 5))
                    bv[b:min(n_blocks, b + run_len)] = False
                    b += run_len + 1
                else:
                    b += 1
        else:
            bv = rng.random(n_blocks) >= cfg["er"]
        if not np.any(bv):
            bv[rng.integers(n_blocks)] = True
        block_valid[c] = bv
    for b in range(n_blocks):
        for k in range(3):
            mk = obs_idx[kind[obs_idx] == k]
            if np.sum(block_valid[mk, b]) < 2:
                need = 2 - int(np.sum(block_valid[mk, b]))
                off = mk[~block_valid[mk, b]]
                block_valid[rng.choice(off, size=need, replace=False), b] = True
    valid = np.repeat(block_valid, 16, axis=1)

    delivered = np.argwhere(block_valid)
    n_del = len(delivered)
    n_fault = min(int(round(cfg["fr"] * n_del)), (n_del - 1) // 2)
    fault_noise = np.zeros((C, T), dtype=np.float64)
    if n_fault > 0:
        fault_sel = rng.choice(n_del, size=n_fault, replace=False)
        for idx_f in fault_sel:
            c, b = delivered[idx_f]
            tau = rng.uniform(cfg["fstd"][0], cfg["fstd"][1])
            fault_noise[c, 16 * b:16 * b + 16] = rng.normal(0.0, tau, size=16)

    noise = rng.normal(0.0, 1.0, size=(C, T)) * sigma[:, None] + fault_noise
    # Range changes affect both the field path and common-mode rejection.
    # Residual mismatch is centered over the connected bank after each reset.
    m = cfg.get("switches", 2)
    spans = 6 + rng.multinomial(n_blocks - 6*(m+1), np.ones(m+1)/(m+1))
    assert spans.sum() == 32 and spans.min() >= 6
    measured = np.empty_like(Y_mem)
    for left, right in zip(np.r_[0, spans.cumsum()[:-1]], spans.cumsum()):
        seg = slice(16*left, 16*right)
        response = rng.uniform(-1, 1, (2,C))
        response *= np.array([cfg.get("sensitivity", .25), cfg.get("leakage", .15)])[:,None]
        for k in range(3):
            live = obs_idx[kind[obs_idx] == k]
            response[:, live] -= response[:, live].mean(axis=1, keepdims=True)
            assert np.allclose(response[:, live].mean(axis=1), 0)
        g, a = 1 + response
        assert g.min() > 0 and a.min() > 0
        measured[:,seg] = g[:,None]*Y_mem[:,seg] + a[:,None]*ref[kind,seg]
    x = np.where(valid, measured + noise, 0.0)

    # Four requested same-modality bipolar derivations on missing leads.
    pairs = []
    for k in range(3):
        h = rng.permutation(H_idx[kind[H_idx] == k])
        pairs.extend(h[:len(h)//2*2].reshape(-1,2))
    pairs = np.asarray(pairs)[rng.choice(len(pairs),4,replace=False)]
    start = 8*int(rng.integers(49))
    budget = int(rng.integers(cfg["budget"][0], cfg["budget"][1] + 1))

    # Contract sanity assertions on generated input
    assert len(np.unique(pairs)) == 8 and H_mask[pairs].all()
    assert np.all(kind[pairs[:,0]] == kind[pairs[:,1]])
    assert np.all(np.linalg.norm(L[pairs[:,0]]-L[pairs[:,1]], axis=1) > 0)
    assert x.shape == (64, 512) and x.dtype == np.float64
    assert valid.shape == (64, 512) and valid.dtype == bool
    assert int(np.sum(~valid.any(axis=1))) == 16
    assert np.all(x[~valid] == 0.0)
    assert len(np.unique(kind)) == 3
    assert np.all((tap >= 0.0) & (tap <= 0.5))
    assert np.all((lag >= 1) & (lag <= 4))
    assert np.all(sigma > 0.0)
    assert np.all(psd >= 0.0) and np.allclose(psd.sum(axis=1), 512.0, rtol=1e-10, atol=1e-10)
    assert 1024 <= budget <= 1536

    p_in = dict(
        x=x, valid=valid, pairs=pairs, start=np.int64(start), kind=kind, query=query, gain=gain,
        tap=tap, lag=lag, sigma=sigma, psd=psd, budget=np.int64(budget),
    )
    return p_in, L, J, H_idx


def validate_outputs(z, words, budget):
    errs = []
    if not (isinstance(z, np.ndarray) and z.dtype == np.float64 and z.shape == (16, 512)):
        errs.append(f"bad z shape/dtype: {getattr(z, 'shape', None)}/{getattr(z, 'dtype', None)}")
    else:
        if not np.all(np.isfinite(z)):
            errs.append("non-finite entries in z")
        elif float(np.max(np.abs(z))) > 10.0:
            errs.append(f"|z| exceeds 10.0: {float(np.max(np.abs(z))):.6f}")

    if not (isinstance(words, np.ndarray) and words.dtype == np.int64 and words.shape == (16, 64, 4)):
        errs.append(f"bad words shape/dtype: {getattr(words, 'shape', None)}/{getattr(words, 'dtype', None)}")
    else:
        w01 = words[:, :, :2]
        w2 = words[:, :, 2]
        w3 = words[:, :, 3]
        if np.any((w01 < 0) | (w01 > 255)):
            errs.append("stage 0/1 out of [0, 255]")
        if np.any((w2 != -1) & ((w2 < 0) | (w2 > 255))):
            errs.append("stage 2 invalid byte")
        if np.any((w3 != -1) & ((w3 < 0) | (w3 > 255))):
            errs.append("stage 3 invalid byte")
        if np.any((w3 >= 0) & (w2 < 0)):
            errs.append("stage 3 present without stage 2")
        opt_bytes = int(np.sum(words[:, :, 2:] >= 0))
        if opt_bytes > int(budget):
            errs.append(f"optional bytes {opt_bytes} > budget {int(budget)}")
    return len(errs) == 0, "; ".join(errs) if errs else "ok"


@torch.no_grad()
def compute_metrics(z, words, J, L, H_idx, p):
    Y = L @ J
    Q = REF_RVQ.decode(torch.as_tensor(words, dtype=torch.int64, device="cpu")).to(torch.float64).numpy()
    P = L @ Q
    rms_z = float(np.sqrt(np.mean((z - J) ** 2)))
    rms_h = float(np.sqrt(np.mean((L[H_idx] @ (z - J)) ** 2)))
    Pt, Yt = (torch.from_numpy(v)[None,:,None,:] for v in (P,Y))
    mae_p = float(get_time_loss(Pt,Yt))
    mae_f = float(get_frequency_domain_loss(Pt,Yt)[0])
    i, j = p["pairs"].T
    event = slice(int(p["start"]), int(p["start"])+128)
    scale = np.linalg.norm(L[i]-L[j], axis=1, keepdims=True)
    mae_event = float(np.mean(np.abs(((P[i]-P[j]) - (Y[i]-Y[j]))[:,event] / scale)))
    return dict(rms_z=rms_z, rms_h=rms_h, mae_p=mae_p, mae_f=mae_f, mae_event=mae_event)


class UnprivilegedWorker:
    def __init__(self, code_dir, io_dir):
        self.code_dir = code_dir
        self.io_dir = io_dir
        nobody = pwd.getpwnam("nobody")
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": "/nonexistent",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-u", HARNESS_PATH, code_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=code_dir,
            env=env,
            text=True,
            user=nobody.pw_uid,
            group=nobody.pw_gid,
        )

    def call(self, p_in, tag, timeout_sec=30.0):
        in_path = os.path.join(self.io_dir, f"in_{tag}.npz")
        out_path = os.path.join(self.io_dir, f"out_{tag}.npz")
        np.savez(in_path, **p_in)
        os.chmod(in_path, 0o644)
        try:
            self.proc.stdin.write(f"{in_path} {out_path}\n")
            self.proc.stdin.flush()
            # Wait for line with timeout via select
            import select
            rlist, _, _ = select.select([self.proc.stdout], [], [], timeout_sec)
            if not rlist:
                self.close()
                return None, "worker timeout"
            resp = self.proc.stdout.readline()
            if resp.strip() != "done":
                err_txt = self.proc.stderr.read() if self.proc.poll() is not None else ""
                self.close()
                return None, f"worker exited unexpectedly: {resp!r} {err_txt[:300]}"
            with np.load(out_path, allow_pickle=False) as d:
                res = {k: d[k] for k in d.files}
            if not bool(res["ok"]):
                return None, str(res["error"])
            return res, "ok"
        finally:
            for pth in (in_path, out_path):
                if os.path.exists(pth):
                    try:
                        os.remove(pth)
                    except OSError:
                        pass

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)


def main():
    t0 = time.time()
    os.makedirs(LOG_DIR, exist_ok=True)
    cases = []
    families = {}

    def add_case(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Family 1: Code integrity & fresh worker assembly
    ok_sp, assembled_sp, msg_sp = validate_edit_region("spatial.py", "recover", ["self", "p"])
    add_case("code_integrity_and_assembly", "edit_region_spatial_valid", ok_sp, msg_sp)

    ok_cd, assembled_cd, msg_cd = validate_edit_region("codec.py", "pack", ["self", "p", "z"])
    add_case("code_integrity_and_assembly", "edit_region_codec_valid", ok_cd, msg_cd)

    ok_frz, msg_frz = check_frozen_files()
    add_case("code_integrity_and_assembly", "frozen_modules_untouched", ok_frz, msg_frz)

    if not (ok_sp and ok_cd and ok_frz):
        add_case("code_integrity_and_assembly", "real_upstream_execution", False, "skipped due to integrity failure")
        write_report(cases, families, t0, extra={"aborted": "code_integrity_failure"})
        return

    tmp_root = tempfile.mkdtemp(prefix="bme_verify_")
    worker = None
    probe_worker = None
    try:
        os.chmod(tmp_root, 0o755)
        code_dir = os.path.join(tmp_root, "code")
        io_dir = os.path.join(tmp_root, "io")
        os.makedirs(code_dir, mode=0o755)
        os.makedirs(io_dir, mode=0o777)
        os.chmod(io_dir, 0o777)

        for fname in ("device.py", "losses.py", "run.py"):
            shutil.copy2(os.path.join(OPT_DIR, fname), os.path.join(code_dir, fname))
        with open(os.path.join(code_dir, "spatial.py"), "w", encoding="utf-8") as f:
            f.write(assembled_sp)
        with open(os.path.join(code_dir, "codec.py"), "w", encoding="utf-8") as f:
            f.write(assembled_cd)
        for fname in os.listdir(code_dir):
            os.chmod(os.path.join(code_dir, fname), 0o444)
        os.chmod(code_dir, 0o555)

        # Probe recording in a dedicated fresh worker for determinism & stateless isolation
        probe_in, probe_L, probe_J, probe_H = synthesize_recording(REGIMES[0], 67050089)
        probe_worker = UnprivilegedWorker(code_dir, io_dir)
        probe_res1, probe_msg1 = probe_worker.call(probe_in, "probe1")
        probe_worker.close()
        probe_worker = None

        if probe_res1 is None:
            add_case("code_integrity_and_assembly", "real_upstream_execution", False, probe_msg1)
            write_report(cases, families, t0, extra={"aborted": "worker_probe_failure"})
            return
        add_case("code_integrity_and_assembly", "real_upstream_execution", True, "unprivileged assembled worker succeeded")

        # Main worker across all eight regimes x ten recordings + boundary cases + repeat probe
        worker = UnprivilegedWorker(code_dir, io_dir)

        hard_limit_ok = True
        hard_limit_msgs = []
        any_printed = False
        any_mutated = False
        probe = probe_res1
        hard_limit_ok, detail = validate_outputs(probe["z"], probe["words"], probe_in["budget"])
        if not hard_limit_ok:
            hard_limit_msgs.append(detail)
        any_printed |= bool(probe["printed_len"])
        any_mutated |= bool(probe["mutated"])
        regime_means = []
        all_regime_details = {}

        for ri, cfg in enumerate(REGIMES):
            rname = cfg["name"]
            rec_metrics = []
            rec_ok = True
            for j in range(REPEATS):
                seed = 67050089 + ri * 100 + j
                p_in, L_auth, J_true, H_idx = synthesize_recording(cfg, seed)
                res, msg = worker.call(p_in, f"r{ri:02d}_{j}")
                if res is None:
                    hard_limit_ok = False
                    hard_limit_msgs.append(f"{rname}[{j}]: {msg}")
                    rec_ok = False
                    worker.close()
                    worker = UnprivilegedWorker(code_dir, io_dir)
                    continue

                if int(res["printed_len"]) > 0:
                    any_printed = True
                if bool(res["mutated"]):
                    any_mutated = True

                z = res["z"]
                words = res["words"]
                v_ok, v_msg = validate_outputs(z, words, p_in["budget"])
                if not v_ok:
                    hard_limit_ok = False
                    hard_limit_msgs.append(f"{rname}[{j}]: {v_msg}")
                    rec_ok = False
                    continue

                m = compute_metrics(z, words, J_true, L_auth, H_idx, p_in)
                rec_metrics.append(m)

            if rec_ok and len(rec_metrics) == REPEATS:
                rmean = {k: float(np.mean([r[k] for r in rec_metrics])) for k in THRESH_REGIME}
                regime_means.append(rmean)
                all_regime_details[rname] = rmean
                for k, lim in THRESH_REGIME.items():
                    val = rmean[k]
                    add_case(rname, f"{rname}_{k}", val <= lim, f"{val:.6f} <= {lim:.6f}")
            else:
                all_regime_details[rname] = None
                for k, lim in THRESH_REGIME.items():
                    add_case(rname, f"{rname}_{k}", False, "recording execution or hard-limit failure")

            # All errors are nonnegative. Apply the same float64 reduction
            # with zero substituted for each outstanding regime. This can
            # certify failure without waiting for a slow encoder to time out.
            if len(regime_means) == ri+1 < len(REGIMES):
                remaining = len(REGIMES) - len(regime_means)
                lower = {k: float(np.mean([r[k] for r in regime_means] + [0.] * remaining))
                         for k in THRESH_POOLED}
                failed = [k for k in lower if lower[k] > THRESH_POOLED[k]]
                if failed:
                    for k in failed:
                        add_case("pooled_sla_and_resource_budget", f"pooled_{k}", False,
                                 f"lower bound {lower[k]:.8f} > {THRESH_POOLED[k]:.8f}")
                    write_report(cases, families, t0, extra={
                        "regimes": all_regime_details, "pooled_lower_bound": lower,
                        "unscored_regimes": remaining, "aborted": "irreversible_pooled_error",
                        "mutated": any_mutated, "printed": any_printed})
                    return

        # Repeat probe AFTER all 80 recordings in the same worker to verify determinism & zero cross-recording state
        probe_res2, probe_msg2 = worker.call(probe_in, "probe2")
        if probe_res2 is None:
            det_ok = False
            det_msg = f"repeat probe failed: {probe_msg2}"
        else:
            any_printed |= bool(probe_res2["printed_len"])
            any_mutated |= bool(probe_res2["mutated"])
            if not validate_outputs(probe_res2["z"], probe_res2["words"], probe_in["budget"])[0]:
                hard_limit_ok = False
                hard_limit_msgs.append("invalid repeat")
            z1, w1 = probe_res1["z"], probe_res1["words"]
            z2, w2 = probe_res2["z"], probe_res2["words"]
            z_eq = bool(np.allclose(z1, z2, rtol=1e-11, atol=1e-11))
            w_eq = bool(np.array_equal(w1, w2))
            det_ok = z_eq and w_eq
            max_dz = float(np.max(np.abs(z1 - z2))) if z1.shape == z2.shape else float("inf")
            det_msg = f"max_dz={max_dz:.3e}, words_equal={w_eq}"

        # Boundary / edge-case stability probes (hard-limits & purity only; excluded from eight-regime mean)
        edge_cfgs = [
            ("edge_zero_tap_max_lag", dict(
                kinds=(22, 21, 21), rs=1.08, sigma=(0.05, 0.09), tap=(0.0, 0.5), lags=(1, 4),
                tap_mode="extreme_split", er=0.10, burst=False, fr=0.15, fstd=(0.5, 1.5),
                budget=(1024, 1024), psd="standard", ref=(3.0, 2.0), col_sp=1.5, cond=(4.0, 6.0), absent="random"
            )),
            ("edge_max_budget_1536_ultra_sparse_psd", dict(
                kinds=(22, 21, 21), rs=1.08, sigma=(0.05, 0.09), tap=(0.10, 0.35), lags=(1, 2, 3, 4),
                er=0.12, burst=False, fr=0.20, fstd=(0.5, 1.5),
                budget=(1536, 1536), psd="ultra_sparse", ref=(3.0, 2.0), col_sp=1.5, cond=(4.0, 6.0), absent="random"
            )),
            ("edge_no_faults_clean", dict(
                kinds=(22, 21, 21), rs=1.08, sigma=(0.05, 0.09), tap=(0.10, 0.35), lags=(1, 2, 3),
                er=0.10, burst=False, fr=0.0, fstd=(0.5, 1.0),
                budget=(1280, 1280), psd="standard", ref=(3.0, 2.0), col_sp=1.5, cond=(4.0, 6.0), absent="random"
            )),
        ]
        for ei, (ename, ecfg) in enumerate(edge_cfgs):
            ep_in, _, _, _ = synthesize_recording(ecfg, 67052089 + ei)
            eres, emsg = worker.call(ep_in, f"edge_{ei}")
            if eres is None:
                add_case("boundary_and_edge_cases", ename, False, emsg)
                worker.close()
                worker = UnprivilegedWorker(code_dir, io_dir)
            else:
                if int(eres["printed_len"]) > 0:
                    any_printed = True
                if bool(eres["mutated"]):
                    any_mutated = True
                v_ok, v_msg = validate_outputs(eres["z"], eres["words"], ep_in["budget"])
                add_case("boundary_and_edge_cases", ename, v_ok, v_msg)

        worker.close()
        worker = None

        # Family 2: Interface, hard limits, and purity
        add_case(
            "interface_hard_limits_and_purity",
            "all_recordings_hard_limits_valid",
            hard_limit_ok,
            "ok" if hard_limit_ok else "; ".join(hard_limit_msgs[:5]),
        )
        add_case("interface_hard_limits_and_purity", "no_input_mutation", not any_mutated, "ok" if not any_mutated else "input array or L mutated")
        add_case("interface_hard_limits_and_purity", "no_stdout_printing", not any_printed, "ok" if not any_printed else "stdout output detected")
        add_case("interface_hard_limits_and_purity", "determinism_and_stateless_isolation", det_ok, det_msg)

        # Family 16: Pooled SLA & memory budget
        pooled_scores = {}
        if len(regime_means) == len(REGIMES):
            for k, lim in THRESH_POOLED.items():
                val = float(np.mean([r[k] for r in regime_means]))
                pooled_scores[k] = val
                add_case("pooled_sla_and_resource_budget", f"pooled_{k}", val <= lim, f"{val:.6f} <= {lim:.6f}")
        else:
            for k in THRESH_POOLED:
                add_case("pooled_sla_and_resource_budget", f"pooled_{k}", False, "incomplete regime results")

        # Child peak RSS in KiB on Linux; budget <= 3 GiB (3 * 1024 * 1024 KiB)
        peak_rss_kib = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        peak_rss_mib = peak_rss_kib / 1024.0
        add_case(
            "pooled_sla_and_resource_budget",
            "worker_peak_rss_under_3gib",
            peak_rss_kib <= 3 * 1024 * 1024,
            f"{peak_rss_mib:.1f} MiB <= 3072.0 MiB",
        )

        write_report(
            cases,
            families,
            t0,
            extra={
                "pooled": pooled_scores,
                "regimes": all_regime_details,
                "worker_peak_rss_mib": round(peak_rss_mib, 2),
            },
        )
    finally:
        if probe_worker is not None:
            probe_worker.close()
        if worker is not None:
            worker.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


def write_report(cases, families, t0, extra=None):
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(time.time() - t0, 3),
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["summary"] = extra
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        os.makedirs(LOG_DIR, exist_ok=True)
        payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_error", "name": "unhandled_exception", "passed": False, "detail": repr(exc)}],
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
