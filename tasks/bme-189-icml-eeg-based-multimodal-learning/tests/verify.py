"""Blind independent hidden verifier for Two-Track Physiological Replay."""
import ast
import hashlib
import json
import os
import pathlib
import sys
import time
import traceback

import numpy as np
import torch

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

# Ensure /tests is importable without polluting /workspace
TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from regimes import (
    STARTER_FILE_SHA256,
    CANONICAL_STRIPPED_AST_SHA256,
    CEILINGS,
    get_12_regime_specs,
    sample_regime,
    sample_edge_case_regime,
)
from exact_oracle_math import (
    lorentz_inner,
    ref_frechet_midpoint,
    ref_similarity,
    frechet_grad_norm,
    exact_edge_posterior,
    score_regime_tracks,
)


def get_peak_rss_mib():
    """Read Linux VmHWM (peak resident set size) in MiB."""
    try:
        for line in pathlib.Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    except Exception:
        pass
    return 0.0


def hash_case_and_bank(case, bank):
    h = hashlib.sha256()
    for k in sorted(case.keys()):
        arr = np.ascontiguousarray(case[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    for i, arr in enumerate(bank):
        a = np.ascontiguousarray(arr)
        h.update(f"bank_{i}".encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def check_stripped_ast(rel_path, target_methods, expected_sha):
    fpath = WORKSPACE / rel_path
    if not fpath.exists():
        return False, f"Missing file: {rel_path}"
    try:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return False, f"Syntax error in {rel_path}: {exc}"
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (node.name, item.name) in target_methods:
                    item.body = [ast.Pass()]
                    found.add((node.name, item.name))
    if found != target_methods:
        return False, f"Missing required methods in {rel_path}: {sorted(target_methods - found)}"
    actual_sha = hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        return False, f"Disallowed AST modification outside editable method bodies in {rel_path}"
    return True, "ok"


class VerifierRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def add(self, family, name, passed, detail="", metrics=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def build_report(self, summary):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "summary": summary,
            "cases": self.cases,
        }


def validate_bank_arrays(bank, ref_bank, curvature):
    if not isinstance(bank, tuple) or len(bank) != 3:
        return False, "Bank must be a 3-tuple of NumPy arrays", {}
    expected_shapes = [(729, 2, 2, 3, 3), (729, 9), (729, 5)]
    max_errs = []
    for idx, (arr, ref, shp) in enumerate(zip(bank, ref_bank, expected_shapes)):
        if not isinstance(arr, np.ndarray):
            return False, f"Bank[{idx}] is not ndarray", {}
        if arr.dtype != np.float64 or arr.shape != shp:
            return False, f"Bank[{idx}] bad dtype/shape: {arr.dtype} {arr.shape}", {}
        if not np.all(np.isfinite(arr)):
            return False, f"Bank[{idx}] contains non-finite values", {}
        max_errs.append(float(np.max(np.abs(arr - ref))))

    A, Z, R = bank
    a_min = float(np.min(A))
    row_sum_err = float(np.max(np.abs(A.sum(axis=-1) - 1.0)))
    diag_idx = np.arange(3)
    diag_max = float(np.max(np.abs(A[:, :, :, diag_idx, diag_idx])))
    z_time_min = float(np.min(Z[:, 0]))
    k_fus = 1.0 / float(np.mean(curvature))
    z_quad_res = float(np.max(np.abs(Z[:, 0] ** 2 - np.sum(Z[:, 1:] ** 2, axis=-1) - k_fus)))

    metrics = {
        "max_err_A": max_errs[0],
        "max_err_Z": max_errs[1],
        "max_err_R": max_errs[2],
        "A_min": a_min,
        "A_row_sum_err": row_sum_err,
        "A_diag_max": diag_max,
        "Z_time_min": z_time_min,
        "Z_manifold_res": z_quad_res,
    }
    ok = (
        max(max_errs) <= 2e-6
        and a_min >= 0.0
        and row_sum_err <= 1e-9
        and diag_max <= 1e-9
        and z_time_min > 0.0
        and z_quad_res < 1e-7
    )
    detail = "ok" if ok else f"Bank tolerance violation: {metrics}"
    return ok, detail, metrics


def validate_tracks_output(tracks, B, T):
    if not isinstance(tracks, np.ndarray):
        return False, f"Expected numpy.ndarray, got {type(tracks).__name__}"
    if tracks.dtype != np.int64:
        return False, f"Expected dtype int64, got {tracks.dtype}"
    if tracks.shape != (B, T + 1, 2):
        return False, f"Expected shape {(B, T + 1, 2)}, got {tracks.shape}"
    if int(np.min(tracks)) < 0 or int(np.max(tracks)) > 26:
        return False, f"Codes out of [0, 26]: min={np.min(tracks)}, max={np.max(tracks)}"
    return True, "ok"


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)

    rec = VerifierRecorder()
    summary = {}

    # ------------------------------------------------------------------
    # Family 0: Static Starter Integrity, AST Contract & Anti-Bypass
    # ------------------------------------------------------------------
    f0 = "F0_contract_ast_and_anti_bypass"
    for rel_path, expected_sha in STARTER_FILE_SHA256.items():
        fpath = WORKSPACE / rel_path
        if not fpath.exists():
            rec.add(f0, f"starter_intact_{rel_path}", False, "file missing")
        else:
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            rec.add(
                f0,
                f"starter_intact_{rel_path}",
                actual_sha == expected_sha,
                "ok" if actual_sha == expected_sha else "file modified",
            )

    ast_all_ok = True
    for rel_path, (targets, expected_sha) in CANONICAL_STRIPPED_AST_SHA256.items():
        ok, detail = check_stripped_ast(rel_path, targets, expected_sha)
        ast_all_ok = ast_all_ok and ok
        rec.add(f0, f"ast_contract_{rel_path}", ok, detail)

    # Import candidate modules
    try:
        from lib.lorentz.manifold import CustomLorentz
        from nets.HMultimodalNet import CurvatureAwareCrossAttention, HMultimodalNet
        rec.add(f0, "import_upstream_model", True, "ok")
    except Exception as exc:
        rec.add(f0, "import_upstream_model", False, f"Import failed: {exc}")
        _finalize(rec, summary, t_start)
        return

    # Capture candidate methods before generating clean reference calibration banks
    cand_mid_point = CustomLorentz.mid_point
    cand_similarity = CurvatureAwareCrossAttention.similarity

    # Sample all 12 hidden regimes and precompute exact reference banks cleanly
    specs = get_12_regime_specs()
    regime_data = []

    def _patched_mid(self, x, w=None, eps=1e-8):
        return ref_frechet_midpoint(x, self.k, w=w)

    def _patched_sim(self, inner_products):
        return ref_similarity(inner_products, self.manifold.k)

    CustomLorentz.mid_point = _patched_mid
    CurvatureAwareCrossAttention.similarity = _patched_sim
    try:
        for cfg in specs:
            case, C_true = sample_regime(cfg)
            ref_model = HMultimodalNet(case["curvature"])
            ref_bank = tuple(x.detach().cpu().numpy().copy() for x in ref_model(case["waves"]))
            regime_data.append((cfg, case, C_true, ref_bank))
    finally:
        CustomLorentz.mid_point = cand_mid_point
        CurvatureAwareCrossAttention.similarity = cand_similarity

    # Anti-bypass runtime instrumentation: verify HMultimodalNet.forward genuinely routes
    # through CurvatureAwareCrossAttention.similarity and CustomLorentz.mid_point
    call_counts = {"mid_point": 0, "similarity": 0}

    def _counted_mid(self, x, w=None, eps=1e-8):
        call_counts["mid_point"] += 1
        return cand_mid_point(self, x, w=w, eps=eps)

    def _counted_sim(self, inner_products):
        call_counts["similarity"] += 1
        return cand_similarity(self, inner_products)

    CustomLorentz.mid_point = _counted_mid
    CurvatureAwareCrossAttention.similarity = _counted_sim
    try:
        probe_cfg, probe_case, _, _ = regime_data[0]
        probe_model = HMultimodalNet(probe_case["curvature"])
        _ = probe_model(probe_case["waves"])
        # 2 layers * 2 heads = 4 similarity calls; mid_point: 2 layers*(2 heads*3 queries + 3 mod) + 1 final = 19 calls
        anti_ok = (call_counts["similarity"] >= 4) and (call_counts["mid_point"] >= 19)
        rec.add(
            f0,
            "anti_bypass_upstream_execution",
            anti_ok,
            f"similarity_calls={call_counts['similarity']}, mid_point_calls={call_counts['mid_point']}",
            metrics=dict(call_counts),
        )
    except Exception as exc:
        rec.add(f0, "anti_bypass_upstream_execution", False, f"Forward crashed: {exc}")
    finally:
        CustomLorentz.mid_point = cand_mid_point
        CurvatureAwareCrossAttention.similarity = cand_similarity

    # ------------------------------------------------------------------
    # Family 1: Hyperbolic Geometry Invariants & 12-Regime Bank Validation
    # ------------------------------------------------------------------
    f1 = "F1_hyperbolic_geometry_invariants"

    # 1a. Direct adversarial unit tests of CurvatureAwareCrossAttention.similarity
    try:
        sim_errs = []
        sim_ok = True
        for k_val in [0.15, 0.5, 1.0, 4.0]:
            man = CustomLorentz(k_val)
            attn = CurvatureAwareCrossAttention(man, 8, 8, num_heads=2).double().eval()
            # Test coincident, roundoff beyond endpoint, small/medium/large distances
            ip = torch.tensor(
                [
                    [-k_val, -k_val + 1e-12, -k_val + 1e-7],
                    [-k_val * 1.00001, -k_val * 2.5, -k_val * 25.0],
                ],
                dtype=torch.float64,
            )
            got = attn.similarity(ip)
            exp = ref_similarity(ip, k_val)
            if got.shape != ip.shape or got.dtype != ip.dtype or not torch.isfinite(got).all():
                sim_ok = False
                break
            # Coincident and roundoff entries must be exactly 0.0 (within 1e-12)
            if got[0].abs().max().item() > 1e-12:
                sim_ok = False
            err = (got - exp).abs().max().item()
            sim_errs.append(err)
            if err > 1e-9:
                sim_ok = False
        rec.add(
            f1,
            "similarity_geodesic_and_roundoff",
            sim_ok,
            f"max_err={max(sim_errs) if sim_errs else 'n/a'}",
            metrics={"max_err": max(sim_errs) if sim_errs else None},
        )
    except Exception as exc:
        rec.add(f1, "similarity_geodesic_and_roundoff", False, f"Exception: {exc}")

    # 1b. Direct adversarial unit tests of CustomLorentz.mid_point
    try:
        gen = torch.Generator().manual_seed(2026)
        mp_max_err = 0.0
        mp_max_grad = 0.0
        mp_max_res = 0.0
        mp_scale_err = 0.0
        mp_eps_err = 0.0
        mp_ok = True
        mp_fail_reason = ""

        for k_val in [0.2, 1.0, 3.5]:
            man = CustomLorentz(k_val)
            for P in [2, 3]:
                # Large hyperbolic spread where Lorentz centroid diverges strongly (>0.1) from Frechet mean
                space = torch.randn((32, P, 8), generator=gen, dtype=torch.float64) * 3.0
                x = man.add_time(space)
                # Case 0: coincident points
                x[0] = x[0, 0:1].expand(P, -1)

                # Unweighted (w=None) -> shape (N, D)
                p_eq = man.mid_point(x)
                p_eq_ref = ref_frechet_midpoint(x, k_val, None)
                if p_eq.shape != (32, 9) or p_eq.dtype != torch.float64 or not torch.isfinite(p_eq).all():
                    mp_ok = False
                    mp_fail_reason = f"Bad unweighted shape/dtype/finite: {p_eq.shape} {p_eq.dtype}"
                    break
                mp_max_err = max(mp_max_err, (p_eq - p_eq_ref).abs().max().item())
                mp_max_grad = max(mp_max_grad, frechet_grad_norm(p_eq, x, k_val, None))
                mp_max_res = max(mp_max_res, (-lorentz_inner(p_eq, p_eq, False) - k_val).abs().max().item())
                if (p_eq[:, 0] <= 0).any():
                    mp_ok = False
                    mp_fail_reason = "Non-positive time coordinate (unweighted)"
                    break

                # Weighted (w=(N, 1, P)) including boundary zero weights & scale invariance
                w = torch.rand((32, 1, P), generator=gen, dtype=torch.float64) + 0.05
                w[1, 0, :] = 0.0
                w[1, 0, -1] = 1.0  # pure vertex
                if P == 3:
                    w[2, 0, 0] = 0.0  # zero weight on one of 3 points

                p_w = man.mid_point(x, w)
                p_w_ref = ref_frechet_midpoint(x, k_val, w)
                if p_w.shape != (32, 1, 9) or p_w.dtype != torch.float64 or not torch.isfinite(p_w).all():
                    mp_ok = False
                    mp_fail_reason = f"Bad weighted shape/dtype/finite: {p_w.shape} {p_w.dtype}"
                    break
                mp_max_err = max(mp_max_err, (p_w - p_w_ref).abs().max().item())
                mp_max_grad = max(mp_max_grad, frechet_grad_norm(p_w, x, k_val, w))
                mp_max_res = max(mp_max_res, (-lorentz_inner(p_w, p_w, False) - k_val).abs().max().item())
                if (p_w[:, :, 0] <= 0).any():
                    mp_ok = False
                    mp_fail_reason = "Non-positive time coordinate (weighted)"
                    break

                # Weight scale invariance (tiny 1e-6 and large 1e5 scales)
                p_w_tiny = man.mid_point(x, w * 1e-6)
                p_w_big = man.mid_point(x, w * 1e5)
                mp_scale_err = max(
                    mp_scale_err,
                    (p_w_tiny - p_w_ref).abs().max().item(),
                    (p_w_big - p_w_ref).abs().max().item(),
                )
                # eps invariance
                p_w_eps = man.mid_point(x, w, eps=1e-4)
                mp_eps_err = max(mp_eps_err, (p_w_eps - p_w_ref).abs().max().item())
            if not mp_ok:
                break

        if mp_ok and not (
            mp_max_err < 1e-6
            and mp_max_grad < 1e-6
            and mp_max_res < 1e-8
            and mp_scale_err < 1e-6
            and mp_eps_err < 1e-6
        ):
            mp_ok = False
            mp_fail_reason = (
                f"Tolerance exceeded: err={mp_max_err:.2e}, grad={mp_max_grad:.2e}, "
                f"res={mp_max_res:.2e}, scale_err={mp_scale_err:.2e}, eps_err={mp_eps_err:.2e}"
            )
        rec.add(
            f1,
            "mid_point_frechet_invariants",
            mp_ok,
            "ok" if mp_ok else mp_fail_reason,
            metrics={
                "max_err": mp_max_err,
                "max_grad": mp_max_grad,
                "max_res": mp_max_res,
                "scale_err": mp_scale_err,
                "eps_err": mp_eps_err,
            },
        )
    except Exception as exc:
        rec.add(f1, "mid_point_frechet_invariants", False, f"Exception: {exc}")

    # 1c. Validate candidate calibration bank across all 12 regimes
    cand_banks = []
    for cfg, case, _, ref_bank in regime_data:
        try:
            model = HMultimodalNet(case["curvature"])
            cbank = tuple(x.detach().cpu().numpy().copy() for x in model(case["waves"]))
            ok, detail, bmetrics = validate_bank_arrays(cbank, ref_bank, case["curvature"])
            rec.add(f1, f"bank_validation_{cfg['name']}", ok, detail, metrics=bmetrics)
            cand_banks.append(cbank if ok else ref_bank)
        except Exception as exc:
            rec.add(f1, f"bank_validation_{cfg['name']}", False, f"Forward failed: {exc}")
            cand_banks.append(ref_bank)

    # ------------------------------------------------------------------
    # Family 2: Behavioral Invariance, Edge Cases & Anti-Leakage
    # ------------------------------------------------------------------
    f2 = "F2_behavioral_invariance_and_edge_cases"
    edge_case, edge_C = sample_edge_case_regime()
    try:
        m_edge1 = HMultimodalNet(edge_case["curvature"])
        edge_bank = tuple(x.detach().cpu().numpy().copy() for x in m_edge1(edge_case["waves"]))
        h_before = hash_case_and_bank(edge_case, edge_bank)
        out_edge1 = m_edge1.recover(edge_case, edge_bank)
        h_after = hash_case_and_bank(edge_case, edge_bank)

        ro_ok = (h_before == h_after)
        rec.add(f2, "read_only_arguments", ro_ok, "ok" if ro_ok else "Input case or bank was mutated!")

        shape_ok, shape_msg = validate_tracks_output(out_edge1, edge_case["mask"].shape[0], edge_case["mask"].shape[1])
        rec.add(f2, "edge_case_blackout_and_extreme_delays", shape_ok, shape_msg)

        # Determinism check: second fresh model call on identical input
        m_edge2 = HMultimodalNet(edge_case["curvature"])
        edge_bank2 = tuple(x.detach().cpu().numpy().copy() for x in m_edge2(edge_case["waves"]))
        out_edge2 = m_edge2.recover(edge_case, edge_bank2)
        det_ok = shape_ok and isinstance(out_edge2, np.ndarray) and np.array_equal(out_edge1, out_edge2)
        rec.add(f2, "deterministic_repeatability", det_ok, "ok" if det_ok else "Non-deterministic output")

        # Permutation equivariance (anti cross-record leakage / state carry)
        perm = np.array([5, 0, 7, 2, 6, 1, 4, 3], dtype=np.int64)
        perm_case = dict(edge_case)
        perm_case["y"] = edge_case["y"][perm].copy()
        perm_case["gain"] = edge_case["gain"][perm].copy()
        perm_case["mask"] = edge_case["mask"][perm].copy()
        m_perm = HMultimodalNet(perm_case["curvature"])
        out_perm = m_perm.recover(perm_case, edge_bank)
        p_ok, p_msg = validate_tracks_output(out_perm, 8, 6)
        if p_ok and shape_ok:
            # Each permuted record must match original record (allowing full-track swap)
            # OR achieve identical 6-metric score (within 1e-10) if exact tie-breaking differed
            exact_match = True
            for i_new, i_old in enumerate(perm):
                o_ref = out_edge1[i_old]
                o_got = out_perm[i_new]
                if not (np.array_equal(o_ref, o_got) or np.array_equal(o_ref, o_got[:, ::-1])):
                    exact_match = False
                    break
            if not exact_match:
                q_edge = exact_edge_posterior(edge_case)
                sc_orig = score_regime_tracks(out_edge1, edge_C, edge_case, edge_bank, q_edge)
                inv_perm = np.argsort(perm)
                sc_perm = score_regime_tracks(out_perm[inv_perm], edge_C, edge_case, edge_bank, q_edge)
                max_diff = max(abs(sc_orig[k] - sc_perm[k]) for k in sc_orig)
                perm_ok = max_diff < 1e-10
                perm_msg = f"tie-swap max_score_diff={max_diff:.2e}" if perm_ok else f"Cross-record leakage: max_score_diff={max_diff:.2e}"
            else:
                perm_ok = True
                perm_msg = "exact permutation equivariance"
            rec.add(f2, "batch_permutation_independence", perm_ok, perm_msg)
        else:
            rec.add(f2, "batch_permutation_independence", False, p_msg)
    except Exception as exc:
        rec.add(f2, "edge_case_and_invariance_suite", False, f"Exception: {exc}\n{traceback.format_exc(limit=3)}")

    # ------------------------------------------------------------------
    # Families 3..8: 12 Hidden Biomedical Regimes (6 Adversarial Families)
    # ------------------------------------------------------------------
    regime_scores = []
    t_cand_recover = 0.0
    t_verifier_fb = 0.0

    for (cfg, case, C_true, _), cbank in zip(regime_data, cand_banks):
        fam = cfg["family"]
        name = cfg["name"]
        B, T = case["mask"].shape
        try:
            h_pre = hash_case_and_bank(case, cbank)
            model = HMultimodalNet(case["curvature"])
            t0 = time.perf_counter()
            tracks = model.recover(case, cbank)
            t_rec = time.perf_counter() - t0
            t_cand_recover += t_rec
            h_post = hash_case_and_bank(case, cbank)

            ok_sh, msg_sh = validate_tracks_output(tracks, B, T)
            if not ok_sh:
                rec.add(fam, f"regime_{name}", False, msg_sh)
                continue
            if h_pre != h_post:
                rec.add(fam, f"regime_{name}", False, "Arguments mutated during recover()")
                continue

            t1 = time.perf_counter()
            q = exact_edge_posterior(case)
            t_verifier_fb += time.perf_counter() - t1

            sc = score_regime_tracks(tracks, C_true, case, cbank, q)
            sc["recover_sec"] = round(t_rec, 3)
            regime_scores.append((name, sc))

            violations = []
            for metric, (_, reg_ceil) in CEILINGS.items():
                if sc[metric] > reg_ceil:
                    violations.append(f"{metric}={sc[metric]:.5f}>{reg_ceil:.5f}")
            passed = len(violations) == 0
            detail = "ok" if passed else "; ".join(violations)
            rec.add(fam, f"regime_{name}", passed, detail, metrics=sc)
        except Exception as exc:
            rec.add(fam, f"regime_{name}", False, f"Exception: {exc}")

    # ------------------------------------------------------------------
    # Family 9: Pooled 6-Ceiling SLA & Resource Budget
    # ------------------------------------------------------------------
    f9 = "F9_pooled_sla_and_resource_budget"
    pooled = {}
    max_reg = {}
    if len(regime_scores) == len(specs):
        for metric, (pool_ceil, reg_ceil) in CEILINGS.items():
            p_val = float(np.mean([sc[metric] for _, sc in regime_scores]))
            m_val = float(np.max([sc[metric] for _, sc in regime_scores]))
            pooled[metric] = p_val
            max_reg[metric] = m_val
            hr_p = 100.0 * (pool_ceil - p_val) / pool_ceil
            hr_r = 100.0 * (reg_ceil - m_val) / reg_ceil
            rec.add(
                f9,
                f"pooled_{metric}",
                p_val <= pool_ceil,
                f"pooled={p_val:.5f} <= {pool_ceil:.5f} (headroom={hr_p:.1f}%)",
                metrics={
                    "pooled": p_val,
                    "pooled_ceiling": pool_ceil,
                    "pooled_headroom_pct": round(hr_p, 2),
                    "max_regime": m_val,
                    "regime_ceiling": reg_ceil,
                    "max_regime_headroom_pct": round(hr_r, 2),
                },
            )
    else:
        for metric in CEILINGS:
            rec.add(f9, f"pooled_{metric}", False, f"Only {len(regime_scores)}/{len(specs)} regimes completed")

    peak_mib = get_peak_rss_mib()
    mem_ok = peak_mib <= 3072.0
    rec.add(
        f9,
        "memory_budget_under_3gib",
        mem_ok,
        f"peak_rss={peak_mib:.1f} MiB <= 3072.0 MiB",
        metrics={"peak_rss_mib": round(peak_mib, 2), "limit_mib": 3072.0},
    )

    summary = {
        "total_verify_sec": round(time.perf_counter() - t_start, 2),
        "candidate_recover_sec": round(t_cand_recover, 2),
        "verifier_exact_fb_sec": round(t_verifier_fb, 2),
        "peak_rss_mib": round(peak_mib, 2),
        "pooled_scores": pooled,
        "max_regime_scores": max_reg,
    }
    _finalize(rec, summary, t_start)


def _finalize(rec, summary, t_start):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if "total_verify_sec" not in summary:
        summary["total_verify_sec"] = round(time.perf_counter() - t_start, 2)
    report = rec.build_report(summary)
    reward = 1.0 if (report["counts"]["total"] > 0 and report["counts"]["fail"] == 0) else 0.0
    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(json.dumps({"counts": report["counts"], "reward": reward, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
