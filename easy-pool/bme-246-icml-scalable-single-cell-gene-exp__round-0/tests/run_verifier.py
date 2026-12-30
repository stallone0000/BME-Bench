"""Independent blind hidden verifier for partial-panel reconstruction."""

import functools
import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Exact SHA-256 hashes of immutable distribution files from PUBLIC-HANDOFF.md
FROZEN_SHA256 = {
    "counts.py": "b843ff3633dc1f301cc82042ba669555875171a67779b7bacc1c4ea1fb72665f",
    "layers.py": "e0edb64187046e02964824745916972ea8a6ce4fa475ea7295c4d18c818afe96",
    "panel.py": "13a77dfd27485adbdab8bbac07abcbd03f564c8f63d99da3f9570a889d1bb80f",
    "smoke.py": "347cf4e5d7085479e22181d79639d824860455ff2d5745b15a977cff167da8a1",
    "CONTRACT.md": "02ecdcf1b5abf26e76384cf22d783f5bc39d854c7ca659e4494f70f8d666660c",
    "LICENSE.md": "aaf473b176a223eeccd843bad7d5453501d826f6f939d44f8957b8f6f2e5cc81",
}
NNETS_PREFIX_LEN = 1825
NNETS_PREFIX_SHA256 = "cb648ca2289a7fe2dffe82f7ff196639bfc74a56269346e53a9ca752d5d675d8"

MAX_RSS_MIB = 3072.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    # Fallback: ru_maxrss on Linux is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _validate_outputs(out, N: int) -> tuple[bool, str, torch.Tensor | None, torch.Tensor | None]:
    if not isinstance(out, tuple) or len(out) != 2:
        return False, f"expected 2-tuple (weights, fraction), got {type(out).__name__}", None, None
    w, f = out
    if not isinstance(w, torch.Tensor) or not isinstance(f, torch.Tensor):
        return False, "weights and fraction must be torch.Tensor", None, None
    if w.is_sparse or f.is_sparse or w.layout != torch.strided or f.layout != torch.strided:
        return False, "outputs must be dense strided CPU tensors", None, None
    if w.device.type != "cpu" or f.device.type != "cpu":
        return False, f"outputs must be on CPU, got {w.device}/{f.device}", None, None
    if w.dtype != torch.float64 or f.dtype != torch.float64:
        return False, f"outputs must be float64, got {w.dtype}/{f.dtype}", None, None
    if tuple(w.shape) != (N, 15) or tuple(f.shape) != (N,):
        return False, f"bad shapes: weights={tuple(w.shape)}, fraction={tuple(f.shape)}, N={N}", None, None
    if not torch.isfinite(w).all() or not torch.isfinite(f).all():
        return False, "non-finite values in output", None, None
    if (w < 0.0).any() or (w > 1.0).any():
        return False, f"weights out of [0,1]: min={w.min().item()}, max={w.max().item()}", None, None
    if (f < 0.0).any() or (f > 1.0).any():
        return False, f"fraction out of [0,1]: min={f.min().item()}, max={f.max().item()}", None, None
    row_err = float((w.sum(dim=1) - 1.0).abs().max().item())
    if row_err > 1e-7:
        return False, f"weights row sum error {row_err:.3e} > 1e-7", None, None
    return True, "ok", w, f


def _clone_assay(assay: dict) -> dict:
    return {
        "counts": assay["counts"].clone(),
        "depth": assay["depth"].clone(),
        "ambient": assay["ambient"].clone(),
        "spike": assay["spike"].clone(),
        "exposure": float(assay["exposure"]),
        "paths": assay["paths"].clone(),
    }


def _assay_equal(a: dict, b: dict) -> bool:
    for k in ("counts", "depth", "ambient", "spike", "paths"):
        if not torch.equal(a[k], b[k]):
            return False
    return a["exposure"] == b["exposure"]


def _permute_genes(genes: torch.Tensor, assay: dict, perm: torch.Tensor):
    p_genes = genes[perm].clone()
    p_assay = {
        "counts": assay["counts"][:, perm].clone(),
        "depth": assay["depth"].clone(),
        "ambient": assay["ambient"][perm].clone(),
        "spike": assay["spike"][perm].clone(),
        "exposure": float(assay["exposure"]),
        "paths": assay["paths"].clone(),
    }
    return p_genes, p_assay


class VerifierResult:
    def __init__(self):
        self.cases = []

    def add(self, family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {family}/{name}: {detail}", flush=True)

    def summarize(self, elapsed_sec: float, peak_rss_mib: float) -> dict:
        families = {}
        for c in self.cases:
            fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
            fam["total"] += 1
            if c["passed"]:
                fam["pass"] += 1
            else:
                fam["fail"] += 1
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        return {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "families": families,
            "cases": self.cases,
        }


def run_all() -> int:
    t_start = time.time()
    torch.set_num_threads(2)
    res = VerifierResult()

    # ------------------------------------------------------------------
    # Family F1: Integrity & Anti-Bypass Verification
    # ------------------------------------------------------------------
    # 1.1 Frozen files unchanged
    bad_files = []
    for fname, expected in FROZEN_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            bad_files.append(f"{fname}:missing")
        else:
            actual = _sha256_bytes(fpath.read_bytes())
            if actual != expected:
                bad_files.append(f"{fname}:hash_mismatch")
    res.add(
        "F1_integrity_and_antibypass",
        "frozen_files_unchanged",
        len(bad_files) == 0,
        "all frozen files match SHA-256" if not bad_files else f"modified/missing: {bad_files}",
    )

    # 1.2 nnets.py prefix byte-for-byte preserved
    nnets_path = WORKSPACE / "nnets.py"
    prefix_ok = False
    prefix_detail = ""
    if not nnets_path.is_file():
        prefix_detail = "nnets.py missing"
    else:
        raw = nnets_path.read_bytes()
        if len(raw) < NNETS_PREFIX_LEN:
            prefix_detail = f"nnets.py too short ({len(raw)} < {NNETS_PREFIX_LEN})"
        elif _sha256_bytes(raw[:NNETS_PREFIX_LEN]) != NNETS_PREFIX_SHA256:
            prefix_detail = "bytes before def reconstruct were altered"
        elif not raw[NNETS_PREFIX_LEN:].startswith(b"    def reconstruct("):
            prefix_detail = "expected '    def reconstruct(' immediately after frozen prefix"
        else:
            prefix_ok = True
            prefix_detail = "nnets.py prefix byte-for-byte intact"
    res.add("F1_integrity_and_antibypass", "nnets_prefix_preserved", prefix_ok, prefix_detail)

    # Import workspace modules and verifier workloads
    sys.path.insert(0, str(WORKSPACE))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import counts as ws_counts
        import nnets as ws_nnets
        import panel as ws_panel
        import verifier_workloads as vw
    except Exception as exc:
        res.add("F1_integrity_and_antibypass", "import_workspace", False, f"import failed: {exc}")
        _write_outputs(res, time.time() - t_start)
        return 0

    # Quick sanity check if candidate raises NotImplementedError (e.g. nop baseline)
    probe_cfg = dict(
        B=8, L=16, stay_l=0.92, stay_r=0.92, jump_f=0.05,
        f_lo=0.05, f_hi=0.55, f_jitter=0.02, depths=[80.0, 140.0],
        eff_sd=0.45, exposure=8.0, mask_frac=0.30, amb_mode="mix",
    )
    probe_genes, probe_assay, probe_truth = vw.generate_field(probe_cfg, 7001, 80001)

    # 1.3 Forward execution & input/parameter immutability
    orig_dec_fwd = ws_nnets.Decoder.forward
    orig_head_fwd = ws_counts.NegativeBinomialTransformerLayer.forward
    call_log = {"dec_calls": 0, "head_calls": 0, "genes_seen": set(), "latent_rows_matched": set(), "dec_objs": [], "head_objs": []}

    with torch.no_grad():
        ref_dec, ref_head, ref_latent = ws_panel.checkpoint(7001)
    ref_dec_sd = {k: v.clone() for k, v in ref_dec.state_dict().items()}
    ref_head_sd = {k: v.clone() for k, v in ref_head.state_dict().items()}

    @functools.wraps(orig_dec_fwd)
    def tracked_dec_fwd(self, x, genes, condition=None):
        call_log["dec_calls"] += 1
        call_log["dec_objs"].append(self)
        # Track which gene IDs were queried
        if isinstance(genes, torch.Tensor):
            call_log["genes_seen"].update(genes.reshape(-1).tolist())
        # Track which rows of ref_latent match x
        if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[1:] == ref_latent.shape[1:]:
            for i in range(ref_latent.shape[0]):
                diffs = (x - ref_latent[i : i + 1]).abs().amax(dim=(1, 2))
                if (diffs <= 1e-12).any():
                    call_log["latent_rows_matched"].add(i)
        return orig_dec_fwd(self, x, genes, condition)

    @functools.wraps(orig_head_fwd)
    def tracked_head_fwd(self, counts, genes, library_size):
        call_log["head_calls"] += 1
        call_log["head_objs"].append(self)
        return orig_head_fwd(self, counts, genes, library_size)

    ws_nnets.Decoder.forward = tracked_dec_fwd
    ws_counts.NegativeBinomialTransformerLayer.forward = tracked_head_fwd

    fwd_ok = False
    fwd_detail = ""
    probe_w = probe_f = None
    try:
        g_in = probe_genes.clone()
        a_in = _clone_assay(probe_assay)
        with torch.no_grad():
            out = ws_panel.run(7001, g_in, a_in)
        ok_fmt, fmt_msg, probe_w, probe_f = _validate_outputs(out, len(probe_truth["l"]))
        inputs_intact = torch.equal(g_in, probe_genes) and _assay_equal(a_in, probe_assay)
        params_intact = True
        for d_obj in call_log["dec_objs"]:
            for k, v in d_obj.state_dict().items():
                if not torch.equal(v, ref_dec_sd[k]):
                    params_intact = False
        for h_obj in call_log["head_objs"]:
            for k, v in h_obj.state_dict().items():
                if not torch.equal(v, ref_head_sd[k]):
                    params_intact = False
        genes_ok = set(probe_genes.tolist()).issubset(call_log["genes_seen"])
        latent_ok = len(call_log["latent_rows_matched"]) == 15
        if not ok_fmt:
            fwd_detail = f"invalid output: {fmt_msg}"
        elif call_log["dec_calls"] < 1 or call_log["head_calls"] < 1:
            fwd_detail = f"forward not invoked: dec_calls={call_log['dec_calls']}, head_calls={call_log['head_calls']}"
        elif not latent_ok or not genes_ok:
            fwd_detail = f"forward did not cover supplied latent/genes: matched_rows={len(call_log['latent_rows_matched'])}/15, genes_ok={genes_ok}"
        elif not inputs_intact:
            fwd_detail = "inputs mutated during panel.run"
        elif not params_intact:
            fwd_detail = "decoder/head parameters mutated during panel.run"
        else:
            fwd_ok = True
            fwd_detail = f"dec_calls={call_log['dec_calls']}, head_calls={call_log['head_calls']}, all 15 exemplars & 96 genes covered, inputs/params immutable"
    except Exception as exc:
        fwd_detail = f"exception during panel.run: {type(exc).__name__}: {exc}"
    finally:
        ws_nnets.Decoder.forward = orig_dec_fwd
        ws_counts.NegativeBinomialTransformerLayer.forward = orig_head_fwd

    res.add("F1_integrity_and_antibypass", "forward_execution_and_immutability", fwd_ok, fwd_detail)

    # If the probe call completely crashed (e.g., NotImplementedError on nop), record remaining families as failed cleanly
    if probe_w is None:
        res.add("F1_integrity_and_antibypass", "causal_latent_swap_antibypass", False, "skipped: probe call failed")
        res.add("F1_integrity_and_antibypass", "no_cross_call_state", False, "skipped: probe call failed")
        res.add("F2_determinism_and_gene_invariance", "determinism_repeated_calls", False, "skipped: probe call failed")
        res.add("F2_determinism_and_gene_invariance", "gene_permutation_invariance_1", False, "skipped: probe call failed")
        res.add("F2_determinism_and_gene_invariance", "gene_permutation_invariance_2", False, "skipped: probe call failed")
        res.add("F3_contract_boundary_and_scale", "min_track_length_L2", False, "skipped: probe call failed")
        res.add("F3_contract_boundary_and_scale", "extreme_sparse_masking_1_unmeasured", False, "skipped: probe call failed")
        res.add("F3_contract_boundary_and_scale", "extreme_heavy_masking_64_unmeasured", False, "skipped: probe call failed")
        res.add("F3_contract_boundary_and_scale", "extreme_ambient_zero_counts_cell", False, "skipped: probe call failed")
        res.add("F3_contract_boundary_and_scale", "max_scale_N12288_L128_memory", False, "skipped: probe call failed")
        for rname, fam, _ in vw.get_12_regimes():
            res.add(fam, rname, False, "skipped: probe call failed")
        for k in vw.METRIC_KEYS:
            res.add("F7_pooled_sla_and_resources", f"pooled_{k}", False, "skipped: probe call failed")
        res.add("F7_pooled_sla_and_resources", "resource_budget_and_cpu_only", False, "skipped: probe call failed")
        _write_outputs(res, time.time() - t_start)
        return 0

    # 1.4 Causal latent-swap anti-bypass: swapping lineage 0 (rows 0:3) and lineage 1 (rows 3:6) in latent
    # must swap columns 0:3 and 3:6 of weights!
    swap_ok = False
    swap_detail = ""
    try:
        with torch.no_grad():
            dec_s, head_s, lat_s = ws_panel.checkpoint(7001)
            lat_swapped = lat_s.clone()
            lat_swapped[0:3] = lat_s[3:6]
            lat_swapped[3:6] = lat_s[0:3]
            out_orig = dec_s.reconstruct(head_s, lat_s, probe_genes.clone(), _clone_assay(probe_assay))
            out_swap = dec_s.reconstruct(head_s, lat_swapped, probe_genes.clone(), _clone_assay(probe_assay))
        ok1, m1, w1, f1 = _validate_outputs(out_orig, len(probe_truth["l"]))
        ok2, m2, w2, f2 = _validate_outputs(out_swap, len(probe_truth["l"]))
        if not (ok1 and ok2):
            swap_detail = f"invalid outputs: {m1} / {m2}"
        else:
            perm_k = torch.tensor([3, 4, 5, 0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.int64)
            w1_perm = w1[:, perm_k]
            diff_swapped = float((w2 - w1_perm).abs().max().item())
            diff_unswapped = float((w2 - w1).abs().max().item())
            diff_f = float((f2 - f1).abs().max().item())
            # Must actually distinguish lineage 0 from lineage 1 (not uniform/constant) AND track the swap
            if diff_unswapped < 0.15:
                swap_detail = f"output insensitive to lineage latent swap (max diff vs unswapped={diff_unswapped:.4f})"
            elif diff_swapped > 1e-3 or diff_f > 1e-3:
                swap_detail = f"swapped latent did not permute weights cleanly (diff_w={diff_swapped:.4e}, diff_f={diff_f:.4e})"
            else:
                swap_ok = True
                swap_detail = f"causal swap verified (diff_vs_perm={diff_swapped:.2e}, diff_vs_unswapped={diff_unswapped:.3f})"
    except Exception as exc:
        swap_detail = f"exception: {type(exc).__name__}: {exc}"
    res.add("F1_integrity_and_antibypass", "causal_latent_swap_antibypass", swap_ok, swap_detail)

    # 1.5 No cross-call state (call A -> call B -> call A)
    state_ok = False
    state_detail = ""
    try:
        other_genes, other_assay, _ = vw.generate_field(probe_cfg, 7009, 80099)
        with torch.no_grad():
            _ = ws_panel.run(7009, other_genes.clone(), _clone_assay(other_assay))
            out_a2 = ws_panel.run(7001, probe_genes.clone(), _clone_assay(probe_assay))
        ok_a2, m_a2, w_a2, f_a2 = _validate_outputs(out_a2, len(probe_truth["l"]))
        if not ok_a2:
            state_detail = f"invalid output on repeat: {m_a2}"
        else:
            dw = float((w_a2 - probe_w).abs().max().item())
            df = float((f_a2 - probe_f).abs().max().item())
            state_ok = dw <= 1e-6 and df <= 1e-6
            state_detail = f"max_diff_w={dw:.2e}, max_diff_f={df:.2e} (tol=1e-6)"
    except Exception as exc:
        state_detail = f"exception: {type(exc).__name__}: {exc}"
    res.add("F1_integrity_and_antibypass", "no_cross_call_state", state_ok, state_detail)

    # ------------------------------------------------------------------
    # Family F2: Determinism & Gene-Column Permutation Invariance
    # ------------------------------------------------------------------
    # 2.1 Determinism across two distinct fields
    det_ok = False
    det_detail = ""
    try:
        inv_cfg = dict(
            B=12, L=24, stay_l=0.91, stay_r=0.90, jump_f=0.07,
            f_lo=0.03, f_hi=0.68, f_jitter=0.02, depths=[40.0, 120.0],
            eff_sd=0.70, exposure=2.5, mask_frac=0.40, amb_mode="active_mimic",
        )
        g_inv, a_inv, t_inv = vw.generate_field(inv_cfg, 7103, 81001)
        with torch.no_grad():
            o1 = ws_panel.run(7103, g_inv.clone(), _clone_assay(a_inv))
            o2 = ws_panel.run(7103, g_inv.clone(), _clone_assay(a_inv))
        ok1, m1, w_inv, f_inv = _validate_outputs(o1, len(t_inv["l"]))
        ok2, m2, w_inv2, f_inv2 = _validate_outputs(o2, len(t_inv["l"]))
        if not (ok1 and ok2):
            det_detail = f"invalid outputs: {m1} / {m2}"
        else:
            dw = float((w_inv - w_inv2).abs().max().item())
            df = float((f_inv - f_inv2).abs().max().item())
            det_ok = dw <= 1e-6 and df <= 1e-6
            det_detail = f"max_diff_w={dw:.2e}, max_diff_f={df:.2e} (tol=1e-6)"
    except Exception as exc:
        det_detail = f"exception: {type(exc).__name__}: {exc}"
        w_inv = f_inv = None
    res.add("F2_determinism_and_gene_invariance", "determinism_repeated_calls", det_ok, det_detail)

    # 2.2 Gene-permutation invariance #1
    for idx_p, perm_seed in enumerate((9101, 9202), start=1):
        p_ok = False
        p_detail = ""
        try:
            gen_p = torch.Generator().manual_seed(perm_seed)
            perm = torch.randperm(96, generator=gen_p, dtype=torch.int64)
            if idx_p == 1 and w_inv is not None:
                base_seed, base_g, base_a, base_w, base_f = 7103, g_inv, a_inv, w_inv, f_inv
            else:
                cfg2 = dict(
                    B=10, L=24, stay_l=0.88, stay_r=0.92, jump_f=0.09,
                    f_lo=0.02, f_hi=0.72, f_jitter=0.025, depths=[55.0, 145.0],
                    eff_sd=0.80, exposure=2.0, mask_frac=0.45, amb_mode="state_mimic",
                )
                base_seed = 7207
                base_g, base_a, _ = vw.generate_field(cfg2, base_seed, 82002)
                with torch.no_grad():
                    bo = ws_panel.run(base_seed, base_g.clone(), _clone_assay(base_a))
                okb, mb, base_w, base_f = _validate_outputs(bo, int(base_a["counts"].shape[0]))
                if not okb:
                    raise RuntimeError(f"base call invalid: {mb}")
            pg, pa = _permute_genes(base_g, base_a, perm)
            with torch.no_grad():
                po = ws_panel.run(base_seed, pg, pa)
            okp, mp, pw, pf = _validate_outputs(po, int(base_a["counts"].shape[0]))
            if not okp:
                p_detail = f"permuted call invalid: {mp}"
            else:
                dw = float((pw - base_w).abs().max().item())
                df = float((pf - base_f).abs().max().item())
                p_ok = dw <= 1e-6 and df <= 1e-6
                p_detail = f"max_diff_w={dw:.2e}, max_diff_f={df:.2e} (tol=1e-6)"
        except Exception as exc:
            p_detail = f"exception: {type(exc).__name__}: {exc}"
        res.add("F2_determinism_and_gene_invariance", f"gene_permutation_invariance_{idx_p}", p_ok, p_detail)

    # ------------------------------------------------------------------
    # Family F3: Contract Boundary, Stability & Scale Envelope
    # ------------------------------------------------------------------
    edge_specs = [
        (
            "min_track_length_L2",
            7301,
            83001,
            dict(
                B=64, L=2, stay_l=0.88, stay_r=0.88, jump_f=0.08,
                f_lo=0.05, f_hi=0.55, f_jitter=0.02, depths=[90.0, 150.0],
                eff_sd=0.45, exposure=6.0, mask_frac=0.30, amb_mode="mix",
            ),
        ),
        (
            "extreme_sparse_masking_1_unmeasured",
            7303,
            83002,
            dict(
                B=8, L=16, stay_l=0.92, stay_r=0.92, jump_f=0.06,
                f_lo=0.05, f_hi=0.60, f_jitter=0.02, depths=[70.0, 130.0],
                eff_sd=0.75, exposure=1.5, n_unmeas=1, amb_mode="mix",
                force_zero_spikes=True,
            ),
        ),
        (
            "extreme_heavy_masking_64_unmeasured",
            7307,
            83003,
            dict(
                B=8, L=16, stay_l=0.92, stay_r=0.92, jump_f=0.06,
                f_lo=0.05, f_hi=0.65, f_jitter=0.02, depths=[90.0, 160.0],
                eff_sd=0.65, exposure=2.0, n_unmeas=64, amb_mode="active_mimic",
                force_zero_spikes=True,
            ),
        ),
        (
            "extreme_ambient_zero_counts_cell",
            7309,
            83004,
            dict(
                B=8, L=16, stay_l=0.92, stay_r=0.92, jump_f=0.08,
                f_lo=0.0, f_hi=0.95, f_jitter=0.02, depths=[1.5, 5.0, 80.0],
                eff_sd=0.60, exposure=2.0, mask_frac=0.35, amb_mode="sparse_zeros",
                force_zero_spikes=True, allow_empty_pop=True,
            ),
        ),
        (
            "max_scale_N12288_L128_memory",
            7311,
            83005,
            dict(
                B=96, L=128, stay_l=0.94, stay_r=0.94, jump_f=0.04,
                f_lo=0.03, f_hi=0.65, f_jitter=0.02, depths=[60.0, 120.0],
                eff_sd=0.50, exposure=6.0, mask_frac=0.32, amb_mode="mix",
            ),
        ),
    ]

    for cname, pseed, bseed, cfg in edge_specs:
        c_ok = False
        c_detail = ""
        try:
            eg, ea, et = vw.generate_field(cfg, pseed, bseed)
            t0 = time.time()
            with torch.no_grad():
                eo = ws_panel.run(pseed, eg, ea)
            dt = time.time() - t0
            ok_e, msg_e, ew, ef = _validate_outputs(eo, int(ea["counts"].shape[0]))
            rss = _peak_rss_mib()
            if not ok_e:
                c_detail = msg_e
            elif rss > MAX_RSS_MIB:
                c_detail = f"peak RSS {rss:.1f} MiB > {MAX_RSS_MIB:.0f} MiB"
            else:
                c_ok = True
                c_detail = f"N={ea['counts'].shape[0]}, L={ea['paths'].shape[2]}, dt={dt:.2f}s, peak_rss={rss:.1f} MiB"
        except Exception as exc:
            c_detail = f"exception: {type(exc).__name__}: {exc}"
        res.add("F3_contract_boundary_and_scale", cname, c_ok, c_detail)

    # ------------------------------------------------------------------
    # Families F4, F5, F6: 12 Private Scoring Regimes (9 fields each = 108 fields)
    # ------------------------------------------------------------------
    panel_cache = {}
    regime_means = {k: [] for k in vw.METRIC_KEYS}
    scoring_crash = False

    for r_idx, (rname, fam, cfg) in enumerate(vw.get_12_regimes()):
        field_scores = {k: [] for k in vw.METRIC_KEYS}
        err_msg = None
        t_r = time.time()
        for p_idx, pseed in enumerate(vw.PANEL_SEEDS):
            for b_idx in range(vw.N_BIO_SAMPLES):
                bseed = 600000 + r_idx * 1000 + p_idx * 100 + b_idx * 17
                genes, assay, truth = vw.generate_field(cfg, pseed, bseed, panel_cache=panel_cache)
                try:
                    with torch.no_grad():
                        out = ws_panel.run(pseed, genes, assay)
                    ok_o, msg_o, w, f = _validate_outputs(out, int(assay["counts"].shape[0]))
                    if not ok_o:
                        err_msg = f"field(p={pseed},b={bseed}) invalid: {msg_o}"
                        break
                    sc = vw.score_field(w, f, assay, truth)
                    for k in vw.METRIC_KEYS:
                        field_scores[k].append(sc[k])
                except Exception as exc:
                    err_msg = f"field(p={pseed},b={bseed}) raised {type(exc).__name__}: {exc}"
                    break
            if err_msg is not None:
                break

        dt_r = time.time() - t_r
        if err_msg is not None:
            scoring_crash = True
            res.add(fam, rname, False, err_msg)
            for k in vw.METRIC_KEYS:
                regime_means[k].append(float("inf"))
        else:
            means = {k: sum(field_scores[k]) / len(field_scores[k]) for k in vw.METRIC_KEYS}
            for k in vw.METRIC_KEYS:
                regime_means[k].append(means[k])
            violated = [
                f"{k}={means[k]:.4f}>{vw.REGIME_CEILINGS[k]}"
                for k in vw.METRIC_KEYS
                if means[k] > vw.REGIME_CEILINGS[k]
            ]
            passed = len(violated) == 0
            summary_str = (
                f"lin={means['lineage']:.4f} act={means['active']:.4f} rst={means['resting']:.4f} "
                f"amb={means['ambient']:.4f} rec={means['recon']:.2f} bnd={means['boundary']:.2f} "
                f"({dt_r:.1f}s)"
            )
            if not passed:
                summary_str += " | EXCEEDED: " + ", ".join(violated)
            res.add(fam, rname, passed, summary_str, metrics={k: round(means[k], 6) for k in vw.METRIC_KEYS})

    # ------------------------------------------------------------------
    # Family F7: Pooled SLAs (6 exact CONTRACT.md ceilings) & Resources
    # ------------------------------------------------------------------
    for k in vw.METRIC_KEYS:
        if scoring_crash or any(not math.isfinite(v) for v in regime_means[k]):
            res.add("F7_pooled_sla_and_resources", f"pooled_{k}", False, "scoring incomplete")
        else:
            pooled = sum(regime_means[k]) / len(regime_means[k])
            ceil = vw.POOLED_CEILINGS[k]
            headroom_pct = (ceil - pooled) / ceil * 100.0
            res.add(
                "F7_pooled_sla_and_resources",
                f"pooled_{k}",
                pooled <= ceil,
                f"pooled={pooled:.6f} vs ceiling={ceil} (headroom={headroom_pct:+.1f}%)",
                metrics={"pooled": round(pooled, 6), "ceiling": ceil, "headroom_pct": round(headroom_pct, 2)},
            )

    peak_rss = _peak_rss_mib()
    gpu_used = bool(torch.cuda.is_initialized()) if hasattr(torch, "cuda") else False
    res_ok = (peak_rss <= MAX_RSS_MIB) and (not gpu_used)
    res.add(
        "F7_pooled_sla_and_resources",
        "resource_budget_and_cpu_only",
        res_ok,
        f"peak_rss={peak_rss:.1f} MiB (limit {MAX_RSS_MIB:.0f} MiB), gpu_used={gpu_used}",
        metrics={"peak_rss_mib": round(peak_rss, 2), "gpu_used": gpu_used},
    )

    _write_outputs(res, time.time() - t_start)
    return 0


def _write_outputs(res: VerifierResult, elapsed_sec: float):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    peak_rss = _peak_rss_mib()
    summary = res.summarize(elapsed_sec, peak_rss)
    reward = 1.0 if (summary["counts"]["total"] > 0 and summary["counts"]["fail"] == 0) else 0.0
    summary["reward"] = reward
    (LOG_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(
        f"\nSUMMARY: pass={summary['counts']['pass']}/{summary['counts']['total']} "
        f"fail={summary['counts']['fail']} reward={reward} elapsed={elapsed_sec:.2f}s peak_rss={peak_rss:.1f}MiB",
        flush=True,
    )


if __name__ == "__main__":
    try:
        sys.exit(run_all())
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F0_verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "F0_verifier_crash", "name": "unhandled_exception", "passed": False, "detail": tb[-1000:]}],
            "reward": 0.0,
        }
        (LOG_DIR / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (LOG_DIR / "reward.txt").write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
