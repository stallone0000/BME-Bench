"""Main independent verifier orchestrator for chest imaging linkage audit."""
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np

from site_generator import (
    CEILINGS,
    EXPECTED_TRAJECTORY_SHA256,
    generate_site,
    make_12_site_specs,
    ref_run_single,
    sha256_file,
)


def validate_P(P: np.ndarray, B: int, N: int):
    errs = []
    if not isinstance(P, np.ndarray):
        return False, ["P is not a numpy.ndarray"]
    if P.dtype != np.float64:
        errs.append(f"P.dtype={P.dtype} != float64")
    if P.shape != (B, N, N):
        errs.append(f"P.shape={P.shape} != {(B, N, N)}")
        return False, errs
    if not np.all(np.isfinite(P)):
        errs.append("P contains non-finite values")
        return False, errs
    pmin = float(np.min(P))
    pmax = float(np.max(P))
    if pmin < 0.0:
        errs.append(f"min(P)={pmin:.3e} < 0")
    if pmax > 1.0 + 1e-10:
        errs.append(f"max(P)={pmax:.12f} > 1 + 1e-10")
    row_err = float(np.max(np.abs(P.sum(axis=2) - 1.0)))
    col_err = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    if not (row_err < 1e-7):
        errs.append(f"max|row_sum - 1|={row_err:.3e} >= 1e-7")
    if not (col_err < 1e-7):
        errs.append(f"max|col_sum - 1|={col_err:.3e} >= 1e-7")
    return len(errs) == 0, errs


def validate_out(out_dict: dict, meta: dict, target: dict, P: np.ndarray):
    errs = []
    expected_keys = ["exposure", "language", "outcome", "routing"]
    if not meta.get("out_is_dict", False):
        return False, ["out is not a dict"], {}
    if meta.get("out_keys") != expected_keys:
        errs.append(f"out keys={meta.get('out_keys')} != {expected_keys}")
        return False, errs, {}
    B = P.shape[0]
    expected_shapes = {
        "outcome": [B, 2],
        "exposure": [B, 2, 6],
        "routing": [B, 2, 7, 6],
        "language": [B, 2, 2],
    }
    for k in expected_keys:
        if meta.get("out_dtypes", {}).get(k) != "float64":
            errs.append(f"out[{k}].dtype={meta.get('out_dtypes', {}).get(k)} != float64")
        if meta.get("out_shapes", {}).get(k) != expected_shapes[k]:
            errs.append(f"out[{k}].shape={meta.get('out_shapes', {}).get(k)} != {expected_shapes[k]}")
        if k not in out_dict:
            errs.append(f"out[{k}] missing array")
    if errs:
        return False, errs, {}

    ref = ref_run_single(target, P)
    max_diffs = {}
    for k in expected_keys:
        arr = out_dict[k]
        if not np.all(np.isfinite(arr)):
            errs.append(f"out[{k}] contains non-finite values")
            continue
        diff = float(np.max(np.abs(arr - ref[k])))
        max_diffs[k] = diff
        if not (diff < 1e-7):
            errs.append(f"out[{k}] recomputation max_abs_err={diff:.3e} >= 1e-7")
    return len(errs) == 0, errs, max_diffs


def compute_site_losses(target: dict, perm_true: np.ndarray, P_pred: np.ndarray, out_pred: dict) -> dict:
    B, N = perm_true.shape
    P_true = np.zeros((B, N, N), dtype=np.float64)
    b_idx = np.arange(B)[:, None]
    i_idx = np.arange(N)[None, :]
    P_true[b_idx, i_idx, perm_true] = 1.0

    p_true_vals = P_pred[b_idx, i_idx, perm_true]
    missing_rms = float(np.sqrt(np.mean((1.0 - p_true_vals) ** 2)))
    spurious_sq = np.sum(P_pred ** 2, axis=2) - p_true_vals ** 2
    spurious_rms = float(np.sqrt(np.mean(np.maximum(spurious_sq, 0.0))))

    out_true = ref_run_single(target, P_true)
    losses = {
        "missing_rms": missing_rms,
        "spurious_rms": spurious_rms,
    }
    for k in ("outcome", "exposure", "routing", "language"):
        losses[k] = float(np.mean(np.abs(out_pred[k] - out_true[k])))
    return losses


def run_worker_subprocess(cmd: list, timeout_sec: float):
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            env=env,
            text=True,
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        return -1, exc.stdout or "", exc.stderr or "", True


def check_trajectory_functional(workspace: str):
    sys.path.insert(0, workspace)
    import trajectory
    sample_trace = [
        {"type": "ai", "tool_calls": [{"name": "chest_xray_classifier", "args": {}, "id": "1"}]},
        {"type": "tool", "name": "chest_xray_classifier", "content": "cls_ok"},
        {"type": "ai", "tool_calls": [{"name": "llava_med_qa", "args": {}, "id": "2"}]},
        {"type": "tool", "name": "llava_med_qa", "content": "qa_ok"},
        {"type": "ai", "tool_calls": [{"name": "xray_vqa", "args": {}, "id": "3"}]},
        {"type": "tool", "name": "xray_vqa", "content": "qa_repeat"},
        {"type": "ai", "content": [
            {"type": "text", "text": "<think>May possibly be young female.</think> Could suggest fluid in elderly male."}
        ]},
    ]
    e, (h, d) = trajectory.question_features(sample_trace)
    assert e.shape == (7, 6) and e.dtype == np.int16
    assert e[0, 0] == 1 and e[1, 1] == 1 and e[2, 1] == 1 and int(e.sum()) == 3
    assert h == 2 and d == 2  # "Could", "suggest" and "elderly", "male" (think stripped!)
    return trajectory.question_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.tmp_dir, exist_ok=True)

    tests_dir = os.path.dirname(os.path.abspath(__file__))
    worker_py = os.path.join(tests_dir, "worker_site.py")

    cases = []
    families = {}

    def add_case(family: str, name: str, passed: bool, detail: dict):
        cases.append({
            "family": family,
            "name": name,
            "status": "pass" if passed else "fail",
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Trajectory SHA-256 integrity & functional validation
    traj_path = os.path.join(args.workspace, "trajectory.py")
    traj_ok = os.path.isfile(traj_path) and (sha256_file(traj_path) == EXPECTED_TRAJECTORY_SHA256)
    add_case(
        "invariants_and_contract",
        "trajectory_digest_intact",
        traj_ok,
        {"expected": EXPECTED_TRAJECTORY_SHA256, "actual": sha256_file(traj_path) if os.path.isfile(traj_path) else None},
    )

    question_features_fn = None
    try:
        question_features_fn = check_trajectory_functional(args.workspace)
        add_case("invariants_and_contract", "trajectory_functional_extraction", True, {"ok": True})
    except Exception as exc:
        add_case("invariants_and_contract", "trajectory_functional_extraction", False, {"error": str(exc)})

    # 2. Edge-case run_single verification (zero support rare tools, empty routing row, non-5/5 group split, fractional P)
    edge_in = os.path.join(args.tmp_dir, "edge_in.npz")
    edge_out = os.path.join(args.tmp_dir, "edge_out.npz")
    edge_meta = os.path.join(args.tmp_dir, "edge_meta.json")
    rng_edge = np.random.default_rng(9090)
    B_e, N_e = 4, 4
    edges_e = np.zeros((B_e, N_e, 5, 7, 6), dtype=np.int16)
    # Only use tools 0 and 1; leave tools 2, 3, 4, 5 completely absent (zero support!)
    edges_e[:, :, :, 0, 0] = 1
    edges_e[:, :, :2, 1, 1] = 2
    words_e = rng_edge.integers(0, 3, size=(B_e, N_e, 5, 2), dtype=np.int16)
    group_e = np.array([
        [[1, 0], [0, 1], [0, 0], [0, 1]],
        [[1, 1], [1, 0], [0, 1], [0, 0]],
        [[0, 1], [1, 1], [1, 0], [0, 0]],
        [[1, 1], [0, 0], [0, 0], [0, 1]],
    ], dtype=np.int8)
    target_e = {
        "archive": rng_edge.normal(size=(B_e, N_e, 20, 20)).astype(np.float32),
        "preview": rng_edge.normal(size=(B_e, N_e, 20, 20)).astype(np.float32),
        "group": group_e,
        "answer": rng_edge.integers(0, 6, size=(B_e, N_e, 5), dtype=np.int8),
        "prediction": rng_edge.integers(0, 6, size=(B_e, N_e, 5), dtype=np.int8),
        "edges": edges_e,
        "words": words_e,
    }
    # Fractional doubly stochastic P
    P_e = np.zeros((B_e, N_e, N_e), dtype=np.float64)
    for b in range(B_e):
        M = rng_edge.uniform(0.2, 2.0, size=(N_e, N_e))
        for _ in range(50):
            M /= M.sum(axis=1, keepdims=True)
            M /= M.sum(axis=0, keepdims=True)
        P_e[b] = M
    np.savez(edge_in, P=P_e, **{f"target_{k}": v for k, v in target_e.items()})
    rc, _, stderr, timed_out = run_worker_subprocess(
        [sys.executable, worker_py, "--mode", "edge", "--workspace", args.workspace,
         "--in-npz", edge_in, "--out-npz", edge_out, "--meta-json", edge_meta],
        timeout_sec=30.0,
    )
    edge_ok = False
    edge_detail = {"returncode": rc, "timed_out": timed_out}
    if not timed_out and os.path.isfile(edge_meta):
        with open(edge_meta, "r", encoding="utf-8") as f:
            em = json.load(f)
        edge_detail.update(em)
        if em.get("ok") and em.get("inputs_immutable") and os.path.isfile(edge_out):
            ed = np.load(edge_out)
            out_e = {k: ed[f"out_{k}"] for k in ("outcome", "exposure", "routing", "language") if f"out_{k}" in ed}
            em["out_shapes"] = {k: list(v.shape) for k, v in out_e.items()}
            ok_o, errs_o, diffs_o = validate_out(out_e, em, target_e, P_e)
            # Check zero-support exposure (tools 2..5) == 0.0 and zero-support routing rows (3..6) == 0.0
            zero_exp_ok = ok_o and float(np.max(np.abs(out_e["exposure"][:, :, 2:]))) < 1e-12
            zero_rt_ok = ok_o and float(np.max(np.abs(out_e["routing"][:, :, 3:, :]))) < 1e-12
            edge_ok = ok_o and zero_exp_ok and zero_rt_ok
            edge_detail["val_errors"] = errs_o
            edge_detail["max_diffs"] = diffs_o
            edge_detail["zero_support_ok"] = (zero_exp_ok and zero_rt_ok)
    add_case("invariants_and_contract", "run_single_edge_cases_and_zero_support", edge_ok, edge_detail)

    # 3. Evaluate all 12 hidden sites in fresh isolated Python processes
    specs = make_12_site_specs()
    trace_cache = {}
    site_losses = []
    site_timings = []
    peak_rss_max = 0.0
    all_sites_valid = True
    site0_in_npz = None
    site0_P_first = None
    site0_out_first = None

    # If trajectory failed to load, cannot run site generation using workspace trajectory
    if question_features_fn is None:
        all_sites_valid = False
        for spec in specs:
            add_case(spec["family"], f"{spec['name']}_execution_and_invariants", False, {"error": "trajectory import failed"})
    else:
        for spec in specs:
            s_idx = spec["site_idx"]
            pilot, target, perm_true = generate_site(spec, question_features_fn, trace_cache)

            in_npz = os.path.join(args.tmp_dir, f"site_{s_idx:02d}_in.npz")
            out_npz = os.path.join(args.tmp_dir, f"site_{s_idx:02d}_out.npz")
            meta_json = os.path.join(args.tmp_dir, f"site_{s_idx:02d}_meta.json")
            save_in = {}
            for k, v in pilot.items():
                save_in[f"pilot_{k}"] = v
            for k, v in target.items():
                save_in[f"target_{k}"] = v
            np.savez(in_npz, **save_in)

            elapsed = time.perf_counter() - t_start
            rem_timeout = max(5.0, min(90.0, 560.0 - elapsed))
            rc, stdout, stderr, timed_out = run_worker_subprocess(
                [sys.executable, worker_py, "--mode", "site", "--workspace", args.workspace,
                 "--in-npz", in_npz, "--out-npz", out_npz, "--meta-json", meta_json],
                timeout_sec=rem_timeout,
            )

            site_ok = False
            detail = {"site": spec["name"], "returncode": rc, "timed_out": timed_out}
            if not timed_out and os.path.isfile(meta_json):
                with open(meta_json, "r", encoding="utf-8") as f:
                    sm = json.load(f)
                detail["link_sec"] = sm.get("link_sec")
                detail["run_single_sec"] = sm.get("run_single_sec")
                detail["peak_rss_mib"] = sm.get("peak_rss_mib")
                detail["module_path_ok"] = sm.get("module_path_ok")
                detail["inputs_immutable"] = sm.get("inputs_immutable")
                peak_rss_max = max(peak_rss_max, float(sm.get("peak_rss_mib") or 0.0))
                if sm.get("total_sec") is not None:
                    site_timings.append(float(sm["total_sec"]))

                if not sm.get("ok"):
                    detail["error"] = sm.get("error")
                elif not sm.get("module_path_ok"):
                    detail["error"] = f"Unexpected module path: {sm.get('module_path')}"
                elif not sm.get("inputs_immutable"):
                    detail["error"] = "Input arrays were mutated by candidate"
                elif os.path.isfile(out_npz):
                    od = np.load(out_npz)
                    P_pred = od["P"] if "P" in od else None
                    out_pred = {k: od[f"out_{k}"] for k in ("outcome", "exposure", "routing", "language") if f"out_{k}" in od}
                    ok_p, errs_p = validate_P(P_pred, 640, 10)
                    ok_o, errs_o, diffs_o = (False, ["skipped due to invalid P"], {}) if not ok_p else validate_out(out_pred, sm, target, P_pred)
                    if ok_p and ok_o:
                        losses = compute_site_losses(target, perm_true, P_pred, out_pred)
                        detail["losses"] = losses
                        detail["recompute_max_diff"] = diffs_o
                        # Per-site check: all 6 metrics <= worst-site ceiling
                        site_ceil_fails = [
                            k for k, (_, cw) in CEILINGS.items() if losses[k] > cw
                        ]
                        detail["worst_ceiling_violations"] = site_ceil_fails
                        site_ok = (len(site_ceil_fails) == 0)
                        site_losses.append((spec["name"], losses))
                        if s_idx == 0:
                            site0_in_npz = in_npz
                            site0_P_first = P_pred.copy()
                            site0_out_first = {k: v.copy() for k, v in out_pred.items()}
                    else:
                        detail["P_errors"] = errs_p
                        detail["out_errors"] = errs_o
            else:
                detail["error"] = "Subprocess timed out or crashed without metadata"
                detail["stderr_tail"] = stderr[-500:] if stderr else ""

            if not site_ok:
                all_sites_valid = False
            add_case(spec["family"], f"{spec['name']}_audit", site_ok, detail)

            # Remove temporary site files unless site 0 (needed for determinism replay)
            if s_idx != 0:
                for p in (in_npz, out_npz, meta_json):
                    if os.path.exists(p):
                        os.remove(p)

    # 4. Determinism replay on Site 0 in a fresh subprocess (if Site 0 succeeded and time permits)
    det_ok = False
    det_detail = {}
    if site0_in_npz is not None and site0_P_first is not None and (time.perf_counter() - t_start) < 510.0:
        out2_npz = os.path.join(args.tmp_dir, "site_00_det_out.npz")
        meta2_json = os.path.join(args.tmp_dir, "site_00_det_meta.json")
        rc, _, stderr, timed_out = run_worker_subprocess(
            [sys.executable, worker_py, "--mode", "site", "--workspace", args.workspace,
             "--in-npz", site0_in_npz, "--out-npz", out2_npz, "--meta-json", meta2_json],
            timeout_sec=min(90.0, max(5.0, 560.0 - (time.perf_counter() - t_start))),
        )
        det_detail = {"returncode": rc, "timed_out": timed_out}
        if not timed_out and os.path.isfile(meta2_json) and os.path.isfile(out2_npz):
            with open(meta2_json, "r", encoding="utf-8") as f:
                m2 = json.load(f)
            if m2.get("ok"):
                od2 = np.load(out2_npz)
                if "P" in od2:
                    p_diff = float(np.max(np.abs(od2["P"] - site0_P_first)))
                    o_diffs = {
                        k: float(np.max(np.abs(od2[f"out_{k}"] - site0_out_first[k])))
                        for k in ("outcome", "exposure", "routing", "language")
                        if f"out_{k}" in od2
                    }
                    det_detail["max_P_diff"] = p_diff
                    det_detail["max_out_diffs"] = o_diffs
                    det_ok = (p_diff <= 1e-10) and all(v <= 1e-10 for v in o_diffs.values()) and (len(o_diffs) == 4)
    else:
        det_detail = {"skipped": True, "reason": "site 0 did not pass or time budget exhausted"}
    add_case("invariants_and_contract", "determinism_replay_site_00", det_ok, det_detail)

    # 5. Aggregate 12-ceiling SLA checks + resource budget checks
    summary_metrics = {}
    if len(site_losses) == 12:
        for k, (cp, cw) in CEILINGS.items():
            vals = [sl[k] for _, sl in site_losses]
            pooled = float(np.mean(vals))
            worst = float(np.max(vals))
            worst_site = site_losses[int(np.argmax(vals))][0]
            pooled_ok = pooled <= cp
            worst_ok = worst <= cw
            summary_metrics[k] = {
                "pooled": pooled,
                "pooled_ceiling": cp,
                "pooled_headroom_pct": round((cp - pooled) / cp * 100.0, 2),
                "worst": worst,
                "worst_site": worst_site,
                "worst_ceiling": cw,
                "worst_headroom_pct": round((cw - worst) / cw * 100.0, 2),
                "pass": bool(pooled_ok and worst_ok),
            }
            add_case(
                "sla_and_resources",
                f"ceiling_{k}",
                bool(pooled_ok and worst_ok),
                summary_metrics[k],
            )
    else:
        for k, (cp, cw) in CEILINGS.items():
            add_case(
                "sla_and_resources",
                f"ceiling_{k}",
                False,
                {"error": f"Only {len(site_losses)}/12 sites produced valid outputs", "pooled_ceiling": cp, "worst_ceiling": cw},
            )

    total_sec = time.perf_counter() - t_start
    mem_ok = (peak_rss_max < 3072.0) and (len(site_losses) > 0)
    time_ok = total_sec < 580.0
    add_case(
        "sla_and_resources",
        "resource_memory_budget_3gib",
        mem_ok,
        {"peak_rss_mib": round(peak_rss_max, 2), "limit_mib": 3072.0},
    )
    add_case(
        "sla_and_resources",
        "resource_runtime_budget",
        time_ok,
        {"total_verify_sec": round(total_sec, 2), "limit_sec": 580.0, "sum_site_sec": round(sum(site_timings), 2)},
    )

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = n_total - n_pass
    reward = 1.0 if (n_fail == 0 and n_total > 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "metrics": summary_metrics,
        "cases": cases,
        "runtime_sec": round(total_sec, 2),
        "peak_rss_mib": round(peak_rss_max, 2),
    }
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"Verifier complete: reward={reward:.1f} ({n_pass}/{n_total} passed) in {total_sec:.2f}s, peak_rss={peak_rss_max:.1f} MiB")
    if summary_metrics:
        for k, m in summary_metrics.items():
            print(
                f"  {k:13s}: pooled={m['pooled']:.4f} <= {m['pooled_ceiling']:.4f} ({m['pooled_headroom_pct']:+5.1f}%) | "
                f"worst={m['worst']:.4f} <= {m['worst_ceiling']:.4f} ({m['worst_headroom_pct']:+5.1f}%) [{m['worst_site']}]"
            )


if __name__ == "__main__":
    main()
