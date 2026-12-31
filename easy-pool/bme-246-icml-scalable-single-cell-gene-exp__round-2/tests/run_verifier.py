"""Independent adversarial blind verifier for single-cell split-panel reconstruction.

Evaluates 8 distinct verification families:
  F1: File integrity, nnets.py prefix preservation, execution hooks, immutability, anti-bypass
  F2: Determinism, statelessness, joint gene-column permutation invariance, lineage exchangeability
  F3: Boundary, edge-case, max-scale (N=12288, L=128), and stability probes
  F4: Regime 1 - Sparse index (192 fields)
  F5: Regime 2 - Clock bursts (192 fields)
  F6: Regime 3 - Spectral shift (192 fields)
  F7: Regime 4 - Fragmented tissue (192 fields)
  F8: Pooled regime ceilings + memory (<= 2048 MiB), CPU threads, and CUDA hygiene
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
TESTS_DIR = Path("/tests")

sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(TESTS_DIR))

import panel
import generator

# Keep verifier & candidate compute threads capped at 2.
torch.set_num_threads(2)

# Pristine SHA-256 digests of supplied immutable workspace files.
IMMUTABLE_FILES = {
    "CONTRACT.md": "af49beecefc7f3d9e03f3c8d0a9a1bba366ea2b44bb3c09f79aed43020af43c2",
    "LICENSE.md": "aaf473b176a223eeccd843bad7d5453501d826f6f939d44f8957b8f6f2e5cc81",
    "counts.py": "b843ff3633dc1f301cc82042ba669555875171a67779b7bacc1c4ea1fb72665f",
    "layers.py": "e0edb64187046e02964824745916972ea8a6ce4fa475ea7295c4d18c818afe96",
    "panel.py": "13a77dfd27485adbdab8bbac07abcbd03f564c8f63d99da3f9570a889d1bb80f",
    "smoke.py": "5865ebb2c5fa7c62d78cff55f72c50ffb2dab55c86c6db5cf553ff710be2fee6",
}

NNETS_PREFIX_LEN = 1825
NNETS_PREFIX_SHA256 = "cb648ca2289a7fe2dffe82f7ff196639bfc74a56269346e53a9ca752d5d675d8"
NNETS_DECL = b"    def reconstruct(self, head, latent, genes, assay):"

# Exact ceilings from CONTRACT.md.
REGIME_ORDER = [
    "sparse_index",
    "clock_bursts",
    "spectral_shift",
    "fragmented_tissue",
]

METRIC_NAMES = ["lineage", "active", "resting", "ambient", "discordant", "boundary"]

CEILINGS = {
    "sparse_index":      dict(lineage=0.02406, active=0.02614, resting=0.03072, ambient=0.11490, discordant=42.33, boundary=101.32),
    "clock_bursts":      dict(lineage=0.02918, active=0.03232, resting=0.03902, ambient=0.12002, discordant=53.53, boundary=125.03),
    "spectral_shift":    dict(lineage=0.02395, active=0.02782, resting=0.03107, ambient=0.11795, discordant=44.22, boundary=105.47),
    "fragmented_tissue": dict(lineage=0.04364, active=0.04405, resting=0.04984, ambient=0.11314, discordant=74.12, boundary=115.73),
    "pooled":            dict(lineage=0.02972, active=0.03213, resting=0.03756, ambient=0.11518, discordant=52.79, boundary=110.38),
}

N_FIELDS_PER_REGIME = 192
RSS_LIMIT_MIB = 2048.0


def _peak_rss_mib() -> float:
    hwm_kb = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
                    break
    except OSError:
        pass
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    kb = max(ru_kb, hwm_kb if hwm_kb is not None else 0.0)
    return kb / 1024.0


def _os_thread_count() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 1


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clone_assay(assay: dict) -> dict:
    out = {}
    for k, v in assay.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.clone()
        else:
            out[k] = copy.deepcopy(v)
    return out


def _snapshot_module(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
    snap = {}
    for name, p in mod.named_parameters():
        snap[f"p:{name}"] = p.detach().clone()
    for name, b in mod.named_buffers():
        snap[f"b:{name}"] = b.detach().clone()
    return snap


def _verify_module_unchanged(mod: torch.nn.Module, snap: dict[str, torch.Tensor]) -> list[str]:
    errs = []
    if mod.training:
        errs.append(f"{mod.__class__.__name__} left in training mode")
    for name, p in mod.named_parameters():
        if not torch.equal(p.detach(), snap[f"p:{name}"]):
            errs.append(f"parameter modified: {name}")
    for name, b in mod.named_buffers():
        if not torch.equal(b.detach(), snap[f"b:{name}"]):
            errs.append(f"buffer modified: {name}")
    return errs


def _verify_outputs_valid(res, N: int) -> tuple[torch.Tensor | None, torch.Tensor | None, list[str]]:
    errs = []
    if not isinstance(res, tuple) or len(res) != 2:
        return None, None, [f"expected 2-tuple output, got {type(res).__name__}"]
    w, f = res
    if not isinstance(w, torch.Tensor) or not isinstance(f, torch.Tensor):
        return None, None, ["outputs must be torch.Tensor"]
    if w.is_sparse or f.is_sparse:
        errs.append("outputs must be dense tensors")
    if w.device.type != "cpu" or f.device.type != "cpu":
        errs.append(f"outputs must be on CPU, got {w.device} and {f.device}")
    if w.dtype != torch.float64 or f.dtype != torch.float64:
        errs.append(f"outputs must be float64, got {w.dtype} and {f.dtype}")
    if tuple(w.shape) != (N, 15):
        errs.append(f"weights shape mismatch: expected ({N}, 15), got {tuple(w.shape)}")
    if tuple(f.shape) != (N,):
        errs.append(f"fraction shape mismatch: expected ({N},), got {tuple(f.shape)}")
    if errs:
        return None, None, errs
    if not torch.isfinite(w).all() or not torch.isfinite(f).all():
        errs.append("non-finite values in outputs")
    if (w < 0.0).any() or (w > 1.0).any():
        errs.append(f"weights outside [0, 1]: min={w.min().item():.3e}, max={w.max().item():.3e}")
    if (f < 0.0).any() or (f > 1.0).any():
        errs.append(f"fraction outside [0, 1]: min={f.min().item():.3e}, max={f.max().item():.3e}")
    row_err = (w.sum(dim=1) - 1.0).abs().max().item()
    if row_err > 1e-7:
        errs.append(f"weights row sum error {row_err:.3e} > 1e-7")
    return w, f, errs


def _instrumented_direct_call(
    dec: torch.nn.Module,
    head: torch.nn.Module,
    latent: torch.Tensor,
    genes: torch.Tensor,
    assay: dict,
    *,
    check_immutability: bool = True,
    check_coverage: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[str]]:
    """Call dec.reconstruct(head, latent, genes, assay) with pre-hooks & checks."""
    errs = []
    N = int(assay["counts"].shape[0])

    if check_immutability:
        lat_snap = latent.clone()
        genes_snap = genes.clone()
        assay_snap = _clone_assay(assay)
        dec_snap = _snapshot_module(dec)
        head_snap = _snapshot_module(head)

    tracker = {
        "dec_calls": 0,
        "cross_calls": 0,
        "head_calls": 0,
        "lat_rows": set(),
        "dec_genes": set(),
        "head_genes": set(),
        "cross_q_cols": 0,
        "cross_x_rows": 0,
    }

    expected_genes = set(int(g) for g in genes.tolist())
    lat_ref = latent.detach()

    def _dec_pre(_mod, args):
        tracker["dec_calls"] += 1
        if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            x_in, g_in = args[0].detach(), args[1].detach()
            if check_coverage and x_in.ndim == 3 and x_in.shape[1:] == lat_ref.shape[1:]:
                # Match rows against supplied latent exemplars.
                diffs = (x_in[:, None, :, :] - lat_ref[None, :, :, :]).abs().amax(dim=(2, 3))
                matched = (diffs <= 1e-12).any(dim=0)
                for idx in torch.where(matched)[0].tolist():
                    tracker["lat_rows"].add(int(idx))
            if check_coverage:
                for gv in torch.unique(g_in).tolist():
                    tracker["dec_genes"].add(int(gv))

    def _cross_pre(_mod, args):
        tracker["cross_calls"] += 1
        if len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            tracker["cross_x_rows"] += int(args[0].shape[0])
            tracker["cross_q_cols"] = max(tracker["cross_q_cols"], int(args[1].shape[1]))

    def _head_pre(_mod, args):
        tracker["head_calls"] += 1
        if len(args) >= 2 and isinstance(args[1], torch.Tensor):
            if check_coverage:
                for gv in torch.unique(args[1].detach()).tolist():
                    tracker["head_genes"].add(int(gv))

    h1 = dec.register_forward_pre_hook(_dec_pre)
    h2 = dec.decoder_cross_attention.register_forward_pre_hook(_cross_pre)
    h3 = head.register_forward_pre_hook(_head_pre)
    try:
        with torch.no_grad():
            res = dec.reconstruct(head, latent, genes, assay)
    except Exception as exc:
        return None, None, [f"exception in reconstruct: {type(exc).__name__}: {exc}"]
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    w, f, out_errs = _verify_outputs_valid(res, N)
    errs.extend(out_errs)

    if tracker["dec_calls"] < 1:
        errs.append("Decoder forward pre-hook did not fire")
    if tracker["cross_calls"] < 1:
        errs.append("CrossAttentionBlock forward pre-hook did not fire")
    if tracker["head_calls"] < 1:
        errs.append("NegativeBinomialTransformerLayer forward pre-hook did not fire")
    if check_coverage:
        if len(tracker["lat_rows"]) < 15:
            errs.append(f"Decoder did not cover all 15 latent exemplars (covered {len(tracker['lat_rows'])})")
        if not expected_genes.issubset(tracker["dec_genes"]):
            errs.append(f"Decoder did not cover all 96 gene queries (covered {len(expected_genes & tracker['dec_genes'])})")
        if not expected_genes.issubset(tracker["head_genes"]):
            errs.append(f"Count head did not cover all 96 gene queries (covered {len(expected_genes & tracker['head_genes'])})")
        if tracker["cross_x_rows"] < 15:
            errs.append(f"Cross-attention processed fewer than 15 latent rows ({tracker['cross_x_rows']})")

    if check_immutability:
        if not torch.equal(latent, lat_snap):
            errs.append("latent tensor was mutated")
        if not torch.equal(genes, genes_snap):
            errs.append("genes tensor was mutated")
        for k, v in assay_snap.items():
            if k not in assay:
                errs.append(f"assay key removed: {k}")
            elif isinstance(v, torch.Tensor):
                if not isinstance(assay[k], torch.Tensor) or not torch.equal(assay[k], v):
                    errs.append(f"assay[{k!r}] was mutated")
            else:
                if assay[k] != v:
                    errs.append(f"assay[{k!r}] was mutated")
        errs.extend(_verify_module_unchanged(dec, dec_snap))
        errs.extend(_verify_module_unchanged(head, head_snap))

    if torch.cuda.is_initialized():
        errs.append("CUDA was initialized")
    if torch.get_num_threads() > 2:
        errs.append(f"torch.get_num_threads()={torch.get_num_threads()} > 2")

    return w, f, errs


def _score_field(w_t: torch.Tensor, f_t: torch.Tensor, truth: dict) -> dict[str, float]:
    """Compute the 6 CONTRACT.md losses for one field."""
    W = w_t.numpy()  # [N, 15]
    f_hat = f_t.numpy()  # [N]
    l_cell = truth["l_cell"]
    r_cell = truth["r_cell"]
    k_cell = truth["k_cell"]
    f_cell = truth["f_cell"]
    P = truth["P"]  # [15, 96]
    unmeas = truth["unmeas_mask"]
    disc = truth["disc_mask"]
    bnd = truth["bnd_mask"]

    N = len(l_cell)
    W_53 = W.reshape(N, 5, 3)
    pL = W_53.sum(axis=2)  # [N, 5]
    pR = W_53.sum(axis=1)  # [N, 3]

    # A = 0.5 * sum_j (pL[j] - 1[j=l])^2
    oneL = np.zeros_like(pL)
    oneL[np.arange(N), l_cell] = 1.0
    A = 0.5 * np.sum((pL - oneL) ** 2, axis=1)

    # R = 0.5 * sum_j (pR[j] - 1[j=r])^2
    oneR = np.zeros_like(pR)
    oneR[np.arange(N), r_cell] = 1.0
    R = 0.5 * np.sum((pR - oneR) ** 2, axis=1)

    # Q = weights @ P; J over unmeasured genes U without normalizing on U.
    Q = np.clip(W @ P, 0.0, None)
    n_u = int(unmeas.sum())
    sq_diff = (np.sqrt(Q[:, unmeas]) - np.sqrt(P[k_cell][:, unmeas])) ** 2
    J = (500000.0 / float(n_u)) * np.sum(sq_diff, axis=1)

    return {
        "lineage": float(A.mean()),
        "active": float(R[r_cell > 0].mean()),
        "resting": float(R[r_cell == 0].mean()),
        "ambient": float(np.sqrt(np.mean((f_hat - f_cell) ** 2))),
        "discordant": float(J[disc].mean()),
        "boundary": float(J[bnd].mean()),
    }


def _permute_gene_columns(genes: torch.Tensor, assay: dict, perm: np.ndarray) -> tuple[torch.Tensor, dict]:
    p_t = torch.from_numpy(perm.astype(np.int64))
    genes_p = genes[p_t].clone()
    assay_p = _clone_assay(assay)
    assay_p["counts"] = assay["counts"][:, p_t].clone()
    assay_p["band"] = assay["band"][p_t].clone()
    assay_p["ambient"] = assay["ambient"][p_t].clone()
    assay_p["spike"] = assay["spike"][p_t].clone()
    return genes_p, assay_p


def run_all() -> dict:
    t0 = time.monotonic()
    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry["extra"] = extra
        cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # F1: File Integrity, Hooks, Immutability, Direct vs Run, Anti-Bypass
    # ------------------------------------------------------------------
    fam = "F1_integrity_and_hooks"
    for fname, expected_sha in IMMUTABLE_FILES.items():
        fpath = WORKSPACE / fname
        if not fpath.exists():
            record(fam, f"immutable_{fname}", False, "file missing")
        else:
            actual = _sha256_file(fpath)
            record(fam, f"immutable_{fname}", actual == expected_sha, "" if actual == expected_sha else f"sha mismatch: {actual}")

    nnets_path = WORKSPACE / "nnets.py"
    if not nnets_path.exists():
        record(fam, "nnets_prefix_preserved", False, "nnets.py missing")
    else:
        raw = nnets_path.read_bytes()
        prefix_ok = (
            len(raw) >= NNETS_PREFIX_LEN + len(NNETS_DECL)
            and hashlib.sha256(raw[:NNETS_PREFIX_LEN]).hexdigest() == NNETS_PREFIX_SHA256
            and raw[NNETS_PREFIX_LEN : NNETS_PREFIX_LEN + len(NNETS_DECL)] == NNETS_DECL
        )
        record(fam, "nnets_prefix_preserved", prefix_ok, "" if prefix_ok else "bytes before def reconstruct or signature modified")

    # Hook + immutability + direct-vs-panel.run + anti-bypass module-sensitivity probe
    probe_f = generator.generate_field(
        "sparse_index", 0, layout_override=(12, 24), seed_override=90001, panel_seed_override=91001
    )
    with torch.no_grad():
        dec0, head0, lat0 = panel.checkpoint(probe_f["panel_seed"])
    w_dir, f_dir, errs = _instrumented_direct_call(dec0, head0, lat0, probe_f["genes"], probe_f["assay"])
    record(fam, "hooks_and_immutability_direct", len(errs) == 0, "; ".join(errs))

    # Direct vs panel.run agreement (<= 1e-6)
    try:
        with torch.no_grad():
            res_run = panel.run(probe_f["panel_seed"], probe_f["genes"], _clone_assay(probe_f["assay"]))
        w_run, f_run, run_errs = _verify_outputs_valid(res_run, probe_f["truth"]["N"])
        if run_errs or w_dir is None:
            record(fam, "direct_vs_panel_run_agreement", False, "; ".join(run_errs or ["direct call failed"]))
        else:
            dw = (w_dir - w_run).abs().max().item()
            df = (f_dir - f_run).abs().max().item()
            ok = dw <= 1e-6 and df <= 1e-6
            record(fam, "direct_vs_panel_run_agreement", ok, f"dw={dw:.3e}, df={df:.3e}")
    except Exception as exc:
        record(fam, "direct_vs_panel_run_agreement", False, f"{type(exc).__name__}: {exc}")

    # Anti-bypass: swap dec & head to a different checkpoint while keeping same latent/genes/assay
    with torch.no_grad():
        dec_alt, head_alt, _ = panel.checkpoint(91999)
    w_alt, f_alt, alt_errs = _instrumented_direct_call(dec_alt, head_alt, lat0, probe_f["genes"], probe_f["assay"])
    if alt_errs or w_dir is None:
        record(fam, "anti_bypass_module_sensitivity", False, "; ".join(alt_errs or ["base call failed"]))
    else:
        diff_mod = (w_alt - w_dir).abs().max().item()
        record(fam, "anti_bypass_module_sensitivity", diff_mod >= 0.05, f"max_w_diff={diff_mod:.4f}")

    # Short-circuit if candidate is totally broken (e.g. NotImplementedError / nop)
    if w_dir is None:
        # Still record summary fail for remaining families so report structure is complete
        for rname in REGIME_ORDER:
            record(f"F_regime_{rname}", "skipped_candidate_failed_probe", False, "direct call failed on F1 probe")
        record("F8_pooled_and_resources", "skipped_candidate_failed_probe", False, "direct call failed on F1 probe")
        return _finalize(cases, families, {}, {}, t0)

    # ------------------------------------------------------------------
    # F2: Determinism, Intervening Field, Column Permutation, Lineage Exchangeability
    # ------------------------------------------------------------------
    fam = "F2_invariants_and_exchangeability"
    other_f = generator.generate_field(
        "spectral_shift", 0, layout_override=(12, 24), seed_override=90002, panel_seed_override=91002
    )
    with torch.no_grad():
        dec_o, head_o, lat_o = panel.checkpoint(other_f["panel_seed"])
    _w_o, _f_o, o_errs = _instrumented_direct_call(dec_o, head_o, lat_o, other_f["genes"], other_f["assay"], check_immutability=False)
    with torch.no_grad():
        dec0_b, head0_b, lat0_b = panel.checkpoint(probe_f["panel_seed"])
    w_rep, f_rep, rep_errs = _instrumented_direct_call(dec0_b, head0_b, lat0_b, probe_f["genes"], probe_f["assay"], check_immutability=False)
    if o_errs or rep_errs or w_rep is None:
        record(fam, "repeat_stateless_determinism", False, "; ".join(o_errs + rep_errs))
    else:
        dw = (w_dir - w_rep).abs().max().item()
        df = (f_dir - f_rep).abs().max().item()
        record(fam, "repeat_stateless_determinism", dw <= 1e-6 and df <= 1e-6, f"dw={dw:.3e}, df={df:.3e}")

    # Joint column permutation of genes, counts, band, ambient, spike
    perm_rng = np.random.default_rng(202604)
    col_perm = perm_rng.permutation(96)
    genes_p, assay_p = _permute_gene_columns(probe_f["genes"], probe_f["assay"], col_perm)
    with torch.no_grad():
        dec0_c, head0_c, lat0_c = panel.checkpoint(probe_f["panel_seed"])
    w_cp, f_cp, cp_errs = _instrumented_direct_call(dec0_c, head0_c, lat0_c, genes_p, assay_p)
    if cp_errs or w_cp is None:
        record(fam, "joint_column_permutation_invariance", False, "; ".join(cp_errs))
    else:
        dw = (w_dir - w_cp).abs().max().item()
        df = (f_dir - f_cp).abs().max().item()
        record(fam, "joint_column_permutation_invariance", dw <= 1e-6 and df <= 1e-6, f"dw={dw:.3e}, df={df:.3e}")

    # Lineage block exchangeability on [1,0,2,3,4] and [2,4,0,3,1]
    exch_f = generator.generate_field(
        "sparse_index", 1, layout_override=(16, 24), seed_override=90003, panel_seed_override=91003
    )
    with torch.no_grad():
        dec_e, head_e, lat_e = panel.checkpoint(exch_f["panel_seed"])
    w_base, f_base, base_errs = _instrumented_direct_call(dec_e, head_e, lat_e, exch_f["genes"], exch_f["assay"])
    for perm in ([1, 0, 2, 3, 4], [2, 4, 0, 3, 1]):
        pname = "".join(str(x) for x in perm)
        row_order = [3 * l + r for l in perm for r in range(3)]
        lat_p = lat_e[row_order].clone()
        w_p, f_p, p_errs = _instrumented_direct_call(dec_e, head_e, lat_p, exch_f["genes"], exch_f["assay"])
        if base_errs or p_errs or w_base is None or w_p is None:
            record(fam, f"lineage_exchangeability_{pname}", False, "; ".join(base_errs + p_errs))
        else:
            w_exp = w_base[:, row_order]
            err_w = (w_p - w_exp).abs().max().item()
            err_f = (f_p - f_base).abs().max().item()
            raw_chg = (w_p - w_base).abs().max().item()
            ok = err_w <= 1e-3 and err_f <= 1e-3 and raw_chg >= 0.15
            record(
                fam,
                f"lineage_exchangeability_{pname}",
                ok,
                f"err_w={err_w:.3e}, err_f={err_f:.3e}, raw_chg={raw_chg:.4f}",
            )

    # ------------------------------------------------------------------
    # F3: Boundary, Malformed-Edge, Max-Scale, and Stability Probes
    # ------------------------------------------------------------------
    fam = "F3_boundary_and_stability_probes"
    probes = []

    # 1. L = 2 (minimum track length, 1 packet per cartridge)
    probes.append(("min_length_L2_N12", generator.generate_field(
        "sparse_index", 2, layout_override=(6, 2), seed_override=90101, panel_seed_override=91101, require_nonempty=False
    )))
    probes.append(("min_length_L2_N32", generator.generate_field(
        "clock_bursts", 2, layout_override=(16, 2), seed_override=90102, panel_seed_override=91102, require_nonempty=False
    )))

    # 2. 1 missing column & 64 missing columns
    probes.append(("missing_1_col", generator.generate_field(
        "sparse_index", 3, layout_override=(12, 16), n_unmeas_override=1, seed_override=90103, panel_seed_override=91103, require_nonempty=False
    )))
    probes.append(("missing_64_cols", generator.generate_field(
        "sparse_index", 4, layout_override=(12, 16), n_unmeas_override=64, seed_override=90104, panel_seed_override=91104, require_nonempty=False
    )))

    # 3. Zero spikes (partial and all-zero)
    f_zsp1 = generator.generate_field("spectral_shift", 5, layout_override=(12, 16), seed_override=90105, panel_seed_override=91105, require_nonempty=False)
    f_zsp1["assay"]["spike"][:48] = 0
    probes.append(("zero_spikes_partial", f_zsp1))

    f_zsp2 = generator.generate_field("spectral_shift", 6, layout_override=(12, 16), seed_override=90106, panel_seed_override=91106, require_nonempty=False)
    f_zsp2["assay"]["spike"].zero_()
    probes.append(("zero_spikes_all", f_zsp2))

    # 4. Zero ambient entries (half zeros, still summing to 1)
    f_zamb = generator.generate_field("sparse_index", 7, layout_override=(12, 16), seed_override=90107, panel_seed_override=91107, require_nonempty=False)
    amb_z = f_zamb["assay"]["ambient"].clone()
    amb_z[::2] = 0.0
    amb_z /= amb_z.sum()
    f_zamb["assay"]["ambient"] = amb_z
    probes.append(("zero_ambient_entries", f_zamb))

    # 5. All-zero measured cells (including one full 4-cell packet)
    f_zcell = generator.generate_field("fragmented_tissue", 8, layout_override=(12, 16), seed_override=90108, panel_seed_override=91108, require_nonempty=False)
    cnt = f_zcell["assay"]["counts"]
    meas_idx = torch.where(cnt[0] >= 0)[0]
    pkt_ids = f_zcell["assay"]["pairs"][0, 0:2, :].reshape(-1)
    cnt[pkt_ids[:, None], meas_idx[None, :]] = 0
    cnt[0, meas_idx] = 0
    cnt[-1, meas_idx] = 0
    probes.append(("all_zero_measured_cells", f_zcell))

    # 6. All-zero tags + single depth setting + ambient equal to P[0]
    f_ztag = generator.generate_field("sparse_index", 9, layout_override=(12, 16), seed_override=90109, panel_seed_override=91109, require_nonempty=False)
    f_ztag["assay"]["tags"].zero_()
    f_ztag["assay"]["depth"].fill_(120.0)
    f_ztag["assay"]["ambient"] = torch.from_numpy(f_ztag["truth"]["P"][0].copy())
    probes.append(("all_zero_tags_single_depth", f_ztag))

    # 7. Max field size N=12288 at L=128 (B=96, C=48)
    probes.append(("max_size_N12288_L128", generator.generate_field(
        "sparse_index", 10, layout_override=(96, 128), seed_override=90110, panel_seed_override=91110, require_nonempty=False
    )))

    for pname, pf in probes:
        with torch.no_grad():
            dec_p, head_p, lat_p = panel.checkpoint(pf["panel_seed"])
        is_max = pname.startswith("max_size")
        _wp, _fp, perrs = _instrumented_direct_call(
            dec_p, head_p, lat_p, pf["genes"], pf["assay"],
            check_immutability=not is_max,
            check_coverage=True,
        )
        rss = _peak_rss_mib()
        if rss > RSS_LIMIT_MIB:
            perrs.append(f"peak RSS {rss:.1f} MiB > {RSS_LIMIT_MIB} MiB")
        record(fam, pname, len(perrs) == 0, "; ".join(perrs) if perrs else f"rss={rss:.1f}MiB")

    # Free probes before scored regimes
    del probes

    # ------------------------------------------------------------------
    # F4..F7: Four Private Scored Regimes (192 fields each = 768 fields)
    # ------------------------------------------------------------------
    regime_means: dict[str, dict[str, float]] = {}
    headroom_report: dict[str, dict[str, float]] = {}

    for r_idx, rname in enumerate(REGIME_ORDER):
        fam = f"F{4 + r_idx}_regime_{rname}"
        field_scores = {m: [] for m in METRIC_NAMES}
        hook_failures = []

        for fld in range(N_FIELDS_PER_REGIME):
            item = generator.generate_field(rname, fld)
            with torch.no_grad():
                dec_f, head_f, lat_f = panel.checkpoint(item["panel_seed"])
            # Full hook + immutability check on first 4 fields and every 32nd field; lightweight hook check on all fields!
            strict_check = (fld < 4) or (fld % 32 == 0)
            w_f, frac_f, ferrs = _instrumented_direct_call(
                dec_f, head_f, lat_f, item["genes"], item["assay"],
                check_immutability=strict_check,
                check_coverage=strict_check,
            )
            if ferrs or w_f is None or frac_f is None:
                hook_failures.append(f"field {fld}: {'; '.join(ferrs)}")
                if len(hook_failures) >= 5:
                    break
                continue
            sc = _score_field(w_f, frac_f, item["truth"])
            for m in METRIC_NAMES:
                field_scores[m].append(sc[m])

        record(
            fam,
            "all_fields_valid_and_hooked",
            len(hook_failures) == 0 and len(field_scores["lineage"]) == N_FIELDS_PER_REGIME,
            "; ".join(hook_failures[:3]) if hook_failures else f"evaluated {N_FIELDS_PER_REGIME} fields",
        )

        if len(field_scores["lineage"]) == N_FIELDS_PER_REGIME:
            rmean = {m: float(np.mean(field_scores[m])) for m in METRIC_NAMES}
            regime_means[rname] = rmean
            headroom_report[rname] = {}
            for m in METRIC_NAMES:
                val = rmean[m]
                ceil = CEILINGS[rname][m]
                hr = (1.0 - val / ceil) * 100.0
                headroom_report[rname][m] = round(hr, 2)
                record(
                    fam,
                    f"ceiling_{m}",
                    val <= ceil,
                    f"{val:.6f} <= {ceil:.6f} (headroom {hr:+.2f}%)",
                    {"value": val, "ceiling": ceil, "headroom_pct": round(hr, 2)},
                )
        else:
            for m in METRIC_NAMES:
                record(fam, f"ceiling_{m}", False, "regime incomplete due to runtime/hook failures")

    # ------------------------------------------------------------------
    # F8: Pooled Ceilings & Resource / Hygiene Checks
    # ------------------------------------------------------------------
    fam = "F8_pooled_and_resources"
    if len(regime_means) == len(REGIME_ORDER):
        pooled = {m: float(np.mean([regime_means[r][m] for r in REGIME_ORDER])) for m in METRIC_NAMES}
        regime_means["pooled"] = pooled
        headroom_report["pooled"] = {}
        for m in METRIC_NAMES:
            val = pooled[m]
            ceil = CEILINGS["pooled"][m]
            hr = (1.0 - val / ceil) * 100.0
            headroom_report["pooled"][m] = round(hr, 2)
            record(
                fam,
                f"pooled_ceiling_{m}",
                val <= ceil,
                f"{val:.6f} <= {ceil:.6f} (headroom {hr:+.2f}%)",
                {"value": val, "ceiling": ceil, "headroom_pct": round(hr, 2)},
            )
    else:
        for m in METRIC_NAMES:
            record(fam, f"pooled_ceiling_{m}", False, "pooled incomplete")

    peak_rss = _peak_rss_mib()
    record(fam, "peak_rss_limit", peak_rss <= RSS_LIMIT_MIB, f"{peak_rss:.1f} MiB <= {RSS_LIMIT_MIB:.1f} MiB")

    cuda_ok = not torch.cuda.is_initialized()
    record(fam, "cuda_not_initialized", cuda_ok, f"cuda_initialized={not cuda_ok}")

    nthr = torch.get_num_threads()
    os_thr = _os_thread_count()
    record(fam, "cpu_thread_hygiene", nthr <= 2 and os_thr <= 8, f"torch_threads={nthr}, os_threads={os_thr}")

    return _finalize(cases, families, regime_means, headroom_report, t0)


def _finalize(cases, families, regime_means, headroom_report, t0) -> dict:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    elapsed = time.monotonic() - t0
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    report = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 2),
        "n_fields_per_regime": N_FIELDS_PER_REGIME,
        "peak_rss_mib": round(_peak_rss_mib(), 2),
        "families": families,
        "metrics": regime_means,
        "headroom_pct": headroom_report,
        "cases": cases,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return report


def main() -> int:
    try:
        report = run_all()
        c = report["counts"]
        print(
            f"[verifier] pass={c['pass']}/{c['total']} fail={c['fail']} "
            f"reward={report['reward']:.1f} elapsed={report['elapsed_sec']}s "
            f"peak_rss={report['peak_rss_mib']}MiB"
        )
        for rname in REGIME_ORDER + ["pooled"]:
            if rname in report["metrics"]:
                m = report["metrics"][rname]
                h = report["headroom_pct"][rname]
                print(
                    f"  {rname:18s}: "
                    + " ".join(f"{k[:3]}={m[k]:.4f}({h[k]:+.1f}%)" for k in METRIC_NAMES)
                )
        return 0
    except Exception as exc:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_crash", "name": "unhandled_exception", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
            "traceback": tb,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(tb, file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
