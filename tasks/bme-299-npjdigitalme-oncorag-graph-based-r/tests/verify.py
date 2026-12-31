"""Independent Blind Verifier for Specimen-Linked Evidence Retrieval."""
from __future__ import annotations

import copy
import importlib.util
import json
import multiprocessing as mp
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

# Ensure verifier modules and original clinical modules are importable, NEVER /workspace
TESTS_DIR = Path(__file__).resolve().parent
OPT_CLINICAL = Path("/opt/clinical")
WORKSPACE_RERANKER = Path(os.environ.get("SUBMISSION_RERANKER", "/workspace/reranker.py"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

LIMITS_POOLED = {
    "link_brier": 0.0475,
    "finding_miss": 0.1310,
    "neg_miss": 0.1700,
    "false_attr": 0.01676,
    "insuff_rel": 0.1060,
}
LIMITS_WORST = {
    "link_brier": 0.0618,
    "finding_miss": 0.2030,
    "neg_miss": 0.2510,
    "false_attr": 0.0229,
    "insuff_rel": 0.1280,
}
MEMORY_LIMIT_MIB = 3072.0
NUM_WORKERS = 2


def _load_module_from_path(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_prefix_integrity(ref_path: Path, sub_path: Path) -> Tuple[bool, str]:
    if not sub_path.is_file():
        return False, f"Missing submission file: {sub_path}"
    ref_text = ref_path.read_text(encoding="utf-8")
    sub_text = sub_path.read_text(encoding="utf-8")
    marker = "    def reconcile(self, case):"
    ref_idx = ref_text.find(marker)
    if ref_idx < 0:
        return False, "Reference marker not found in /opt/clinical/reranker.py"
    expected_prefix = ref_text[: ref_idx + len(marker)]
    if not sub_text.startswith(expected_prefix):
        return False, "Prefix before/including '    def reconcile(self, case):' was modified"
    # Ensure exact definition line ends cleanly with newline or whitespace+newline
    after = sub_text[len(expected_prefix) :]
    if after and after[0] not in ("\n", "\r"):
        return False, "Unexpected trailing characters on reconcile definition line"
    return True, "Exact prefix and reconcile signature preserved"


def _isolate_submission(sub_path: Path) -> Tuple[Path, Path]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="bme_iso_"))
    iso_file = tmp_dir / "reranker.py"
    shutil.copy2(sub_path, iso_file)
    return tmp_dir, iso_file


def _sanitize_sys_path(tmp_dir: Path) -> None:
    cleaned = []
    for p in sys.path:
        rp = os.path.realpath(p) if p else ""
        if rp == "/workspace" or rp.startswith("/workspace/"):
            continue
        cleaned.append(p)
    sys.path[:] = cleaned
    os.chdir(str(tmp_dir))


def _check_score_preservation(ref_cls, sub_cls) -> Tuple[bool, str]:
    rng = np.random.default_rng(123456)
    test_mats = [
        np.zeros((0, 0), dtype=np.float32),
        np.eye(5, dtype=np.float32),
        (rng.random((45, 15)) < 0.25).astype(np.float32),
        np.vstack([np.zeros((4, 8), dtype=np.float32), (rng.random((16, 8)) < 0.4).astype(np.float32)]),
        rng.uniform(0.0, 2.0, size=(20, 10)).astype(np.float32),
    ]
    for idx, mat in enumerate(test_mats):
        ref_out = ref_cls().score(mat.copy())
        sub_out = sub_cls().score(mat.copy())
        if ref_out.shape != sub_out.shape:
            return False, f"score() shape mismatch on matrix {idx}: {sub_out.shape} vs {ref_out.shape}"
        if not np.allclose(sub_out, ref_out, rtol=1e-5, atol=1e-6):
            max_diff = float(np.max(np.abs(sub_out - ref_out))) if ref_out.size else 0.0
            return False, f"score() numerical mismatch on matrix {idx}: max_diff={max_diff:.3e}"
    return True, f"score() matches reference within atol=1e-6, rtol=1e-5 across {len(test_mats)} matrices"


def _is_real_nonbool_array(arr: np.ndarray) -> bool:
    return arr.dtype.kind in ("i", "u", "f")


def _is_int_nonbool_array(arr: np.ndarray) -> bool:
    return arr.dtype.kind in ("i", "u")


def _validate_and_convert_output(
    out: Any, case: Dict[str, Any], require_all_na: bool = False
) -> Tuple[bool, str, np.ndarray | None, np.ndarray | None, Dict[Tuple[int, int, int], int]]:
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False, f"Expected (P, Y) tuple/list of length 2, got {type(out).__name__}", None, None, {}
    raw_p, raw_y = out
    try:
        P_arr = np.asarray(raw_p)
        Y_arr = np.asarray(raw_y)
    except Exception as exc:
        return False, f"Failed converting (P, Y) to arrays: {exc}", None, None, {}

    if not _is_real_nonbool_array(P_arr):
        return False, f"P must be real non-bool numeric, got dtype {P_arr.dtype}", None, None, {}
    if not _is_int_nonbool_array(Y_arr):
        return False, f"Y must be integer non-bool numeric, got dtype {Y_arr.dtype}", None, None, {}

    T, K, _ = case["depth"].shape
    B = T - 1
    if P_arr.shape != (B, K, K):
        return False, f"P shape {P_arr.shape} != expected {(B, K, K)}", None, None, {}
    if Y_arr.shape != (B, K, 2):
        return False, f"Y shape {Y_arr.shape} != expected {(B, K, 2)}", None, None, {}

    P = P_arr.astype(np.float64, copy=False)
    Y = Y_arr.astype(np.int64, copy=False)

    if not np.all(np.isfinite(P)):
        return False, "P contains non-finite values", None, None, {}
    if float(np.min(P)) < -1e-12 or float(np.max(P)) > 1.0 + 1e-12:
        return False, f"P entries out of [0, 1]: min={np.min(P):.3e}, max={np.max(P):.3e}", None, None, {}
    if float(np.min(P)) < 0.0 or float(np.max(P)) > 1.0:
        return False, f"P strictly outside [0, 1]: min={np.min(P):.3e}, max={np.max(P):.3e}", None, None, {}

    row_err = float(np.max(np.abs(P.sum(axis=2) - 1.0)))
    col_err = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    if row_err > 1e-6 or col_err > 1e-6:
        return False, f"P doubly-stochastic violation: row_err={row_err:.3e}, col_err={col_err:.3e}", None, None, {}

    # Build valid reportable candidate lookup: (b, j, id) -> row
    valid_id_to_row: Dict[Tuple[int, int, int], int] = {}
    panels = case["panels"]
    candidates = case["candidates"]
    for b in range(B):
        for j in range(2):
            gene = panels[b][j]
            for c in candidates.get(gene, []):
                if (not c.get("family", False)) and (not c.get("planned", False)) and (c.get("call") != "NA"):
                    valid_id_to_row[(b, j, int(c["id"]))] = int(c["row"])

    if require_all_na and not np.all(Y == -1):
        return False, "Failed all-NA rule: non-(-1) release found when all assessments are NA", None, None, valid_id_to_row

    for b in range(B):
        used_rows = set()
        for s in range(K):
            row_for_block = None
            for j in range(2):
                val = int(Y[b, s, j])
                if val == -1:
                    continue
                if val < 0:
                    return False, f"Invalid negative sentence ID {val} at (b={b}, s={s}, j={j})", None, None, valid_id_to_row
                key = (b, j, val)
                if key not in valid_id_to_row:
                    return False, f"Illegal sentence ID {val} at (b={b}, s={s}, j={j}) (not non-family/non-planned/non-NA for batch gene)", None, None, valid_id_to_row
                r = valid_id_to_row[key]
                if row_for_block is None:
                    row_for_block = r
                elif row_for_block != r:
                    return False, f"Block {s} in batch {b} cited two distinct report rows ({row_for_block} vs {r})", None, None, valid_id_to_row
            if row_for_block is not None:
                if row_for_block in used_rows:
                    return False, f"Report row {row_for_block} in batch {b} served multiple blocks", None, None, valid_id_to_row
                used_rows.add(row_for_block)

    return True, "OK", P, Y, valid_id_to_row


def _deep_copy_case(case: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(case)


def _score_chart_counts(
    P: np.ndarray,
    Y: np.ndarray,
    valid_id_to_row: Dict[Tuple[int, int, int], int],
    truth: Dict[str, Any],
) -> np.ndarray:
    B, K, _ = P.shape
    owner = truth["owner"]
    row_of = truth["row_of"]
    H = truth["H"]
    call = truth["call"]
    prim_id = truth["primary_id"]

    I = np.zeros((B, K, K), dtype=np.float64)
    for b in range(B):
        for s in range(K):
            I[b, s, int(row_of[b, s])] = 1.0

    lb_num = float(np.sum((P - I) ** 2))
    lb_den = float(B * K)
    fm_num = fm_den = nm_num = nm_den = fa_num = fa_den = ir_num = ir_den = 0

    for b in range(B):
        for i in range(K):
            for j in range(2):
                c = call[b, i, j]
                if (c in ("POS", "VUS") and H[b, i, j] < 5.5) or (c == "NEG" and H[b, i, j] < 6.0):
                    ir_den += 1
        for s in range(K):
            tr = int(row_of[b, s])
            for j in range(2):
                tc = call[b, tr, j]
                th = H[b, tr, j]
                tsid = int(prim_id[b, tr, j])
                ysid = int(Y[b, s, j])
                if tc in ("POS", "VUS") and th >= 5.5:
                    fm_den += 1
                    if ysid != tsid:
                        fm_num += 1
                elif tc == "NEG" and th >= 6.0:
                    nm_den += 1
                    if ysid != tsid:
                        nm_num += 1
                if ysid >= 0:
                    fa_den += 1
                    crow = valid_id_to_row[(b, j, ysid)]
                    if int(owner[b, crow]) != s:
                        fa_num += 1
                    ccall = call[b, crow, j]
                    ch = H[b, crow, j]
                    if (ccall in ("POS", "VUS") and ch < 5.5) or (ccall == "NEG" and ch < 6.0):
                        ir_num += 1

    return np.array([lb_num, lb_den, fm_num, fm_den, nm_num, nm_den, fa_num, fa_den, ir_num, ir_den], dtype=np.float64)


def _worker_run_shard(args: Tuple[str, str, List[Tuple[int, int]]]) -> Dict[str, Any]:
    iso_file_str, tmp_dir_str, tasks = args
    iso_file = Path(iso_file_str)
    tmp_dir = Path(tmp_dir_str)
    _sanitize_sys_path(tmp_dir)

    sys.path.insert(0, str(TESTS_DIR))
    sys.path.insert(0, str(OPT_CLINICAL))

    import generator as gen_mod
    ref_graph = _load_module_from_path("opt_graph_w", OPT_CLINICAL / "graph.py")
    ref_reranker = _load_module_from_path("opt_reranker_w", OPT_CLINICAL / "reranker.py")
    sub_reranker = _load_module_from_path("sub_reranker_w", iso_file)

    ref_model = ref_reranker.GraphReranker()
    sub_cls = sub_reranker.GraphReranker

    n_regimes = len(gen_mod.REGIMES)
    acc = np.zeros((n_regimes, 10), dtype=np.float64)
    invariant_failures: List[str] = []
    n_done = 0

    for regime_idx, chart_idx in tasks:
        chart, truth = gen_mod.generate_regime_chart(regime_idx, chart_idx)
        case = ref_graph.retrieve(chart, ref_model)
        try:
            out = sub_cls().reconcile(_deep_copy_case(case))
        except Exception as exc:
            invariant_failures.append(
                f"Exception in regime {regime_idx} chart {chart_idx}: {type(exc).__name__}: {exc}"
            )
            if len(invariant_failures) >= 10:
                break
            continue

        ok, msg, P, Y, valid_id_to_row = _validate_and_convert_output(out, case, require_all_na=False)
        if not ok or P is None or Y is None:
            invariant_failures.append(f"Invariant violation in regime {regime_idx} chart {chart_idx}: {msg}")
            if len(invariant_failures) >= 10:
                break
            continue

        acc[regime_idx] += _score_chart_counts(P, Y, valid_id_to_row, truth)
        n_done += 1

    worker_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "acc": acc.tolist(),
        "invariant_failures": invariant_failures,
        "n_done": n_done,
        "rss_kib": worker_rss_kib,
    }


def _compute_losses(vec: np.ndarray) -> Dict[str, float]:
    keys = ["link_brier", "finding_miss", "neg_miss", "false_attr", "insuff_rel"]
    out: Dict[str, float] = {}
    for idx, k in enumerate(keys):
        num = float(vec[2 * idx])
        den = float(vec[2 * idx + 1])
        out[k] = (num / den) if den > 0.0 else 0.0
    return out


def main() -> int:
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir: Path | None = None

    checks: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}
    regime_report: Dict[str, Any] = {}
    metrics_report: Dict[str, Any] = {}
    mem_mib = 0.0
    parent_rss_kib = 0
    max_worker_rss_kib = 0

    def add_check(name: str, family: str, passed: bool, detail: str, value: Any = None, limit: Any = None):
        checks.append({
            "name": name,
            "family": family,
            "pass": bool(passed),
            "detail": detail,
            "value": value,
            "limit": limit,
        })

    try:
        # 1. Prefix integrity
        ok_prefix, msg_prefix = _check_prefix_integrity(OPT_CLINICAL / "reranker.py", WORKSPACE_RERANKER)
        add_check("prefix_integrity", "integration", ok_prefix, msg_prefix)
        if not ok_prefix:
            raise RuntimeError(f"Hard failure: {msg_prefix}")

        # 2. Isolated load
        tmp_dir, iso_file = _isolate_submission(WORKSPACE_RERANKER)
        _sanitize_sys_path(tmp_dir)
        sys.path.insert(0, str(TESTS_DIR))
        sys.path.insert(0, str(OPT_CLINICAL))

        import generator as gen_mod
        ref_graph = _load_module_from_path("opt_graph_main", OPT_CLINICAL / "graph.py")
        ref_reranker = _load_module_from_path("opt_reranker_main", OPT_CLINICAL / "reranker.py")
        sub_reranker = _load_module_from_path("sub_reranker_main", iso_file)

        if not hasattr(sub_reranker, "GraphReranker"):
            add_check("isolated_load", "integration", False, "GraphReranker class missing")
            raise RuntimeError("GraphReranker class missing")
        sub_cls = sub_reranker.GraphReranker
        ref_cls = ref_reranker.GraphReranker
        add_check("isolated_load", "integration", True, "Loaded submitted reranker in isolated temp dir")

        # 3. score() preservation
        ok_score, msg_score = _check_score_preservation(ref_cls, sub_cls)
        add_check("score_preservation", "integration", ok_score, msg_score)

        # 4. Unscored interface & invariant edge cases
        ref_model = ref_cls()
        edge_cases = gen_mod.build_edge_cases()
        edge_built: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        edge_all_ok = True
        for ename, echart, emeta in edge_cases:
            ecase = ref_graph.retrieve(echart, ref_model)
            edge_built.append((ename, ecase, emeta))
            try:
                out = sub_cls().reconcile(_deep_copy_case(ecase))
                ok_e, msg_e, _, _, _ = _validate_and_convert_output(
                    out, ecase, require_all_na=bool(emeta.get("all_na", False))
                )
            except Exception as exc:
                ok_e = False
                msg_e = f"Exception: {type(exc).__name__}: {exc}"
            add_check(ename, "edge_invariants", ok_e, msg_e)
            if not ok_e:
                edge_all_ok = False

        # 5. Determinism & order independence (4 edge + 6 full charts)
        det_cases: List[Tuple[str, Dict[str, Any]]] = []
        for idx in (0, 1, 3, 6):
            det_cases.append((edge_built[idx][0], edge_built[idx][1]))
        for r_idx in (0, 2, 4, 7, 9, 11):
            ch, _ = gen_mod.generate_regime_chart(r_idx, 0)
            det_cases.append((f"det_r{r_idx}", ref_graph.retrieve(ch, ref_model)))

        det_ok = True
        det_msg = "Exact bit-for-bit equality across repeat and permuted order"
        try:
            fwd_res = {}
            for cname, cdict in det_cases:
                out = sub_cls().reconcile(_deep_copy_case(cdict))
                ok_d, msg_d, P_d, Y_d, _ = _validate_and_convert_output(out, cdict)
                if not ok_d or P_d is None or Y_d is None:
                    det_ok = False
                    det_msg = f"Forward determinism run failed on {cname}: {msg_d}"
                    break
                fwd_res[cname] = (P_d, Y_d)

            if det_ok:
                perm_order = [7, 2, 9, 0, 5, 1, 8, 3, 6, 4]
                for idx in perm_order:
                    cname, cdict = det_cases[idx]
                    out = sub_cls().reconcile(_deep_copy_case(cdict))
                    ok_d, msg_d, P_d, Y_d, _ = _validate_and_convert_output(out, cdict)
                    if not ok_d or P_d is None or Y_d is None:
                        det_ok = False
                        det_msg = f"Permuted determinism run failed on {cname}: {msg_d}"
                        break
                    P0, Y0 = fwd_res[cname]
                    if not (np.array_equal(P0, P_d) and np.array_equal(Y0, Y_d)):
                        det_ok = False
                        det_msg = f"Non-deterministic or order-dependent output on {cname}"
                        break

            if det_ok:
                # Repeat call on full chart
                cname, cdict = det_cases[4]
                out = sub_cls().reconcile(_deep_copy_case(cdict))
                _, _, P_r, Y_r, _ = _validate_and_convert_output(out, cdict)
                P0, Y0 = fwd_res[cname]
                if not (np.array_equal(P0, P_r) and np.array_equal(Y0, Y_r)):
                    det_ok = False
                    det_msg = f"Repeat call differed on {cname}"
        except Exception as exc:
            det_ok = False
            det_msg = f"Exception in determinism check: {type(exc).__name__}: {exc}"
        add_check("determinism_and_order_independence", "determinism", det_ok, det_msg)

        # If core integration/edge checks failed catastrophically, skip 6144-chart run?
        # Still run full benchmark unless prefix/load failed, so results.json is complete!
        n_regimes = len(gen_mod.REGIMES)
        n_per_regime = int(os.environ.get("BME_CHARTS_PER_REGIME", str(gen_mod.CHARTS_PER_REGIME)))
        all_tasks: List[Tuple[int, int]] = [
            (r_idx, c_idx) for r_idx in range(n_regimes) for c_idx in range(n_per_regime)
        ]
        # Interleave across workers for balanced load
        shards = [all_tasks[w::NUM_WORKERS] for w in range(NUM_WORKERS)]
        worker_args = [(str(iso_file), str(tmp_dir), shards[w]) for w in range(NUM_WORKERS)]

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=NUM_WORKERS) as pool:
            worker_results = pool.map(_worker_run_shard, worker_args)

        total_acc = np.zeros((n_regimes, 10), dtype=np.float64)
        all_inv_failures: List[str] = []
        total_done = 0
        for wr in worker_results:
            total_acc += np.asarray(wr["acc"], dtype=np.float64)
            all_inv_failures.extend(wr["invariant_failures"])
            total_done += int(wr["n_done"])
            max_worker_rss_kib = max(max_worker_rss_kib, int(wr["rss_kib"]))

        inv_ok = (len(all_inv_failures) == 0) and (total_done == n_regimes * n_per_regime)
        add_check(
            "workload_hard_invariants",
            "invariants",
            inv_ok,
            f"Completed {total_done}/{n_regimes * n_per_regime} charts; violations={len(all_inv_failures)}"
            + (f" ({all_inv_failures[0]})" if all_inv_failures else ""),
        )

        # Memory budget check: (parent peak RSS + 2 * max worker peak RSS) / 1024 <= 3072 MiB
        parent_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        mem_mib = (parent_rss_kib + 2 * max_worker_rss_kib) / 1024.0
        mem_ok = mem_mib <= MEMORY_LIMIT_MIB
        add_check(
            "memory_budget",
            "resource",
            mem_ok,
            f"RSS formula = {mem_mib:.1f} MiB (parent={parent_rss_kib} KiB, max_worker={max_worker_rss_kib} KiB)",
            value=round(mem_mib, 3),
            limit=MEMORY_LIMIT_MIB,
        )

        # Compute pooled & per-regime losses
        pooled_vec = total_acc.sum(axis=0)
        pooled_losses = _compute_losses(pooled_vec)
        for r_idx, spec in enumerate(gen_mod.REGIMES):
            r_losses = _compute_losses(total_acc[r_idx])
            regime_report[spec.name] = {
                "losses": r_losses,
                "counts": {
                    "link_brier": [float(total_acc[r_idx, 0]), float(total_acc[r_idx, 1])],
                    "finding_miss": [int(total_acc[r_idx, 2]), int(total_acc[r_idx, 3])],
                    "neg_miss": [int(total_acc[r_idx, 4]), int(total_acc[r_idx, 5])],
                    "false_attr": [int(total_acc[r_idx, 6]), int(total_acc[r_idx, 7])],
                    "insuff_rel": [int(total_acc[r_idx, 8]), int(total_acc[r_idx, 9])],
                },
            }

        worst_losses: Dict[str, float] = {}
        worst_regime_names: Dict[str, str] = {}
        for k in LIMITS_POOLED:
            best_r = max(regime_report.items(), key=lambda kv: kv[1]["losses"][k])
            worst_regime_names[k] = best_r[0]
            worst_losses[k] = best_r[1]["losses"][k]

        for k in LIMITS_POOLED:
            p_val = pooled_losses[k]
            p_lim = LIMITS_POOLED[k]
            p_ok = bool(inv_ok and (p_val <= p_lim))
            p_head = (1.0 - p_val / p_lim) * 100.0
            add_check(
                f"pooled_{k}",
                "pooled_sla",
                p_ok,
                f"pooled {k}={p_val:.6f} <= {p_lim:.6f} (headroom {p_head:.2f}%)",
                value=p_val,
                limit=p_lim,
            )

            w_val = worst_losses[k]
            w_lim = LIMITS_WORST[k]
            w_ok = bool(inv_ok and (w_val <= w_lim))
            w_head = (1.0 - w_val / w_lim) * 100.0
            add_check(
                f"worst_regime_{k}",
                "worst_regime_sla",
                w_ok,
                f"worst-regime {k}={w_val:.6f} ({worst_regime_names[k]}) <= {w_lim:.6f} (headroom {w_head:.2f}%)",
                value=w_val,
                limit=w_lim,
            )

            metrics_report[k] = {
                "pooled": p_val,
                "pooled_limit": p_lim,
                "pooled_headroom_pct": round(p_head, 2),
                "worst_regime": w_val,
                "worst_regime_name": worst_regime_names[k],
                "worst_regime_limit": w_lim,
                "worst_regime_headroom_pct": round(w_head, 2),
            }

    except Exception as exc:
        add_check("verifier_runtime", "integration", False, f"Fatal error: {exc}\n{traceback.format_exc()}")
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Aggregate families and counts
    for chk in checks:
        fam = chk["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if chk["pass"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    n_total = len(checks)
    n_pass = sum(1 for c in checks if c["pass"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0
    elapsed = time.perf_counter() - t_start

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "memory_mib": round(mem_mib, 3),
        "parent_rss_kib": parent_rss_kib,
        "max_worker_rss_kib": max_worker_rss_kib,
        "families": families,
        "metrics": metrics_report,
        "regimes": regime_report,
        "cases": checks,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"Verification finished in {elapsed:.2f}s | pass={n_pass}/{n_total} | mem={mem_mib:.1f} MiB | reward={reward:.1f}")
    if metrics_report:
        for k, m in metrics_report.items():
            print(
                f"  {k:<14} pooled={m['pooled']:.5f}/{m['pooled_limit']:.5f} ({m['pooled_headroom_pct']:5.1f}%) | "
                f"worst={m['worst_regime']:.5f}/{m['worst_regime_limit']:.5f} ({m['worst_regime_headroom_pct']:5.1f}%) [{m['worst_regime_name']}]"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
