"""Blind independent hidden verifier for bme-263-cmame-a-software-benchmark-for-car."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np

from b_physics import (
    BATCH_TIME_LIMIT_SEC,
    CONSISTENCY_TOL_KPA,
    METRIC_KEYS,
    PEAK_MEM_LIMIT_GIB,
    POOLED_LIMITS,
    REGIME_LIMITS,
    check_param_bounds,
    check_submission_files,
    compute_regime_metrics,
    forward_stress_ref,
)
from b_regimes import (
    BATCH_COUPONS,
    DT_SEC,
    MEASURED_FRAMES,
    REGIME_SPECS,
    TRANSFER_FRAMES,
    generate_invariant_suite,
    generate_regime_batch,
)

WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("BME_LOG_DIR", "/logs/verifier")
WORKER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "b_worker.py")


def _worker_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "PYTHONHASHSEED": "0",
        }
    )
    return env


def _invoke_worker(
    mode: str, tmpdir: str, tag: str, payload: Dict[str, np.ndarray], timeout_sec: float
) -> Dict[str, Any]:
    in_npz = os.path.join(tmpdir, f"{tag}_in.npz")
    out_npz = os.path.join(tmpdir, f"{tag}_out.npz")
    meta_json = os.path.join(tmpdir, f"{tag}_meta.json")
    np.savez(in_npz, **payload)

    cmd = [
        sys.executable,
        "-I",
        WORKER_PATH,
        "--mode",
        mode,
        "--workspace",
        WORKSPACE_DIR,
        "--input-npz",
        in_npz,
        "--output-npz",
        out_npz,
        "--meta-json",
        meta_json,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=_worker_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        wall = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        wall = time.perf_counter() - t0
        return {
            "ok": False,
            "error": f"timeout after {wall:.2f}s (limit {BATCH_TIME_LIMIT_SEC}s)",
            "wall_sec": wall,
            "peak_rss_gib": 0.0,
            "stdout_bytes": 0,
            "outputs": None,
        }
    finally:
        if os.path.exists(in_npz):
            os.remove(in_npz)

    meta: Dict[str, Any] = {"ok": False, "error": "missing worker metadata", "wall_sec": wall, "peak_rss_gib": 0.0}
    if os.path.exists(meta_json):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            meta["error"] = f"corrupt worker meta: {exc}"
        finally:
            os.remove(meta_json)

    outputs = None
    if os.path.exists(out_npz):
        try:
            with np.load(out_npz) as z:
                outputs = {k: np.array(z[k], copy=True) for k in z.files}
        finally:
            os.remove(out_npz)

    stdout_bytes = len(proc.stdout.encode("utf-8")) if proc.stdout else 0
    if proc.returncode != 0 and meta.get("ok"):
        meta["ok"] = False
        meta["error"] = f"worker exited with code {proc.returncode}: {proc.stderr[-500:]}"

    return {
        "ok": bool(meta.get("ok")),
        "error": meta.get("error"),
        "wall_sec": float(meta.get("wall_sec", wall)),
        "peak_rss_gib": float(meta.get("peak_rss_gib", 0.0)),
        "stdout_bytes": stdout_bytes,
        "outputs": outputs,
    }


def main() -> int:
    os.makedirs(LOG_DIR, exist_ok=True)
    t_total0 = time.perf_counter()

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, details: Dict[str, Any]) -> None:
        cases.append({"family": family, "name": name, "passed": bool(passed), **details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Submission prefix, file type, and file size checks
    files_ok, files_details = check_submission_files(WORKSPACE_DIR)
    record_case(
        "F07_contract_constitutive_invariants",
        "submission_prefix_and_size",
        files_ok,
        {"details": files_details},
    )

    pooled_metrics: Dict[str, float] = {}
    regime_metric_rows: List[Dict[str, float]] = []
    max_batch_wall = 0.0
    max_peak_rss = 0.0

    with tempfile.TemporaryDirectory(prefix="bme_b_verify_") as tmpdir:
        # 2. Stateless constitutive accuracy, boundary/arbitrary-shape, and determinism checks
        if not files_ok:
            record_case(
                "F07_contract_constitutive_invariants",
                "stateless_constitutive_and_determinism",
                False,
                {"error": "skipped due to submission prefix/size failure"},
            )
        else:
            inv = generate_invariant_suite()
            res_inv = _invoke_worker(
                "invariants",
                tmpdir,
                "inv",
                {
                    k: inv[k]
                    for k in (
                        "grad_a", "rate_a", "p_a", "w_a",
                        "grad_b", "rate_b", "p_b", "w_b",
                        "grad_c", "rate_c", "p_c", "w_c",
                        "det_grad", "det_rate", "det_fraction", "det_observed",
                        "det_grad2", "det_rate2", "dt",
                    )
                },
                timeout_sec=BATCH_TIME_LIMIT_SEC + 5.0,
            )
            max_peak_rss = max(max_peak_rss, res_inv["peak_rss_gib"])

            inv_errors: List[str] = []
            max_constit_err = float("inf")
            det_p_diff = float("inf")
            det_y_diff = float("inf")
            if not res_inv["ok"] or res_inv["outputs"] is None:
                inv_errors.append(res_inv["error"] or "worker failed")
            else:
                outs = res_inv["outputs"]
                if res_inv["stdout_bytes"] > 0:
                    inv_errors.append(f"non-empty stdout ({res_inv['stdout_bytes']} bytes)")
                if res_inv["wall_sec"] > BATCH_TIME_LIMIT_SEC:
                    inv_errors.append(f"wall_sec {res_inv['wall_sec']:.2f} > {BATCH_TIME_LIMIT_SEC}")
                if res_inv["peak_rss_gib"] >= PEAK_MEM_LIMIT_GIB:
                    inv_errors.append(f"peak_rss_gib {res_inv['peak_rss_gib']:.3f} >= {PEAK_MEM_LIMIT_GIB}")

                errs = []
                for tag in ("a", "b", "c"):
                    y = outs[f"y_{tag}"]
                    ref = inv[f"ref_{tag}"]
                    if y.shape != ref.shape:
                        inv_errors.append(f"case {tag} shape {y.shape} != {ref.shape}")
                    elif not np.all(np.isfinite(y)):
                        inv_errors.append(f"case {tag} non-finite values")
                    else:
                        e = float(np.max(np.abs(y - ref)))
                        errs.append(e)
                        if e > CONSISTENCY_TOL_KPA:
                            inv_errors.append(f"case {tag} max constitutive error {e:.3e} > {CONSISTENCY_TOL_KPA}")
                if errs:
                    max_constit_err = max(errs)

                p1, p2, y1, y2 = outs["p1"], outs["p2"], outs["y1"], outs["y2"]
                ok_p1, msg_p1 = check_param_bounds(p1)
                if not ok_p1 or p1.shape != (8, 9):
                    inv_errors.append(f"det p1 invalid: {msg_p1}, shape={p1.shape}")
                if y1.shape != (8, 80, 3) or not np.all(np.isfinite(y1)):
                    inv_errors.append(f"det y1 invalid shape/finite: {y1.shape}")
                if p1.shape == p2.shape and y1.shape == y2.shape and np.all(np.isfinite(p1)) and np.all(np.isfinite(p2)):
                    det_p_diff = float(np.max(np.abs(p1 - p2)))
                    det_y_diff = float(np.max(np.abs(y1 - y2)))
                    if det_p_diff > 1e-12 or det_y_diff > 1e-12:
                        inv_errors.append(f"non-deterministic outputs: dp={det_p_diff:.3e}, dy={det_y_diff:.3e}")

            record_case(
                "F07_contract_constitutive_invariants",
                "stateless_constitutive_and_determinism",
                len(inv_errors) == 0,
                {
                    "wall_sec": round(res_inv["wall_sec"], 3),
                    "peak_rss_gib": round(res_inv["peak_rss_gib"], 4),
                    "stdout_bytes": res_inv["stdout_bytes"],
                    "max_constitutive_err_kpa": max_constit_err if np.isfinite(max_constit_err) else None,
                    "determinism_max_dp": det_p_diff if np.isfinite(det_p_diff) else None,
                    "determinism_max_dy": det_y_diff if np.isfinite(det_y_diff) else None,
                    "errors": inv_errors,
                },
            )

        # 3. Evaluate all 12 hidden regimes in isolated fresh processes
        for spec in REGIME_SPECS:
            if not files_ok:
                record_case(
                    spec.family,
                    spec.name,
                    False,
                    {"error": "skipped due to submission prefix/size failure"},
                )
                continue

            batch = generate_regime_batch(
                spec, B=BATCH_COUPONS, T=MEASURED_FRAMES, T2=TRANSFER_FRAMES, dt=DT_SEC
            )
            res = _invoke_worker(
                "batch",
                tmpdir,
                spec.name,
                {
                    "grad": batch["grad"],
                    "rate": batch["rate"],
                    "fraction": batch["fraction"],
                    "observed": batch["observed"],
                    "grad2": batch["grad2"],
                    "rate2": batch["rate2"],
                    "dt": batch["dt"],
                },
                timeout_sec=BATCH_TIME_LIMIT_SEC + 5.0,
            )
            max_batch_wall = max(max_batch_wall, res["wall_sec"])
            max_peak_rss = max(max_peak_rss, res["peak_rss_gib"])

            errors: List[str] = []
            metrics: Dict[str, float] = {}
            max_self_consistency = None

            if not res["ok"] or res["outputs"] is None:
                errors.append(res["error"] or "worker failed")
            else:
                if res["stdout_bytes"] > 0:
                    errors.append(f"non-empty stdout ({res['stdout_bytes']} bytes)")
                if res["wall_sec"] > BATCH_TIME_LIMIT_SEC:
                    errors.append(f"wall_sec {res['wall_sec']:.2f} > {BATCH_TIME_LIMIT_SEC}")
                if res["peak_rss_gib"] >= PEAK_MEM_LIMIT_GIB:
                    errors.append(f"peak_rss_gib {res['peak_rss_gib']:.3f} >= {PEAK_MEM_LIMIT_GIB}")

                p_hat = res["outputs"]["p_hat"]
                y_hat = res["outputs"]["y_hat"]

                ok_p, msg_p = check_param_bounds(p_hat)
                if not ok_p or p_hat.shape != (BATCH_COUPONS, 9):
                    errors.append(f"invalid p_hat: {msg_p}, shape={p_hat.shape}")
                if y_hat.shape != (BATCH_COUPONS, TRANSFER_FRAMES, 3):
                    errors.append(f"invalid y_hat shape: {y_hat.shape}")
                elif not np.all(np.isfinite(y_hat)):
                    errors.append("non-finite entries in y_hat")

                if ok_p and p_hat.shape == (BATCH_COUPONS, 9) and y_hat.shape == (BATCH_COUPONS, TRANSFER_FRAMES, 3) and np.all(np.isfinite(y_hat)):
                    y_ref_at_phat = forward_stress_ref(
                        batch["grad2"], batch["rate2"], p_hat, batch["fraction"], DT_SEC
                    )
                    max_self_consistency = float(np.max(np.abs(y_hat - y_ref_at_phat)))
                    if max_self_consistency > CONSISTENCY_TOL_KPA:
                        errors.append(
                            f"self-consistency error {max_self_consistency:.3e} > {CONSISTENCY_TOL_KPA}"
                        )

                    metrics = compute_regime_metrics(
                        p_hat, batch["p_true"], y_hat, batch["clean2"]
                    )
                    regime_metric_rows.append(metrics)
                    for k in METRIC_KEYS:
                        if metrics[k] > REGIME_LIMITS[k]:
                            errors.append(f"{k}={metrics[k]:.6g} > regime limit {REGIME_LIMITS[k]}")

            record_case(
                spec.family,
                spec.name,
                len(errors) == 0,
                {
                    "description": spec.description,
                    "wall_sec": round(res["wall_sec"], 3),
                    "peak_rss_gib": round(res["peak_rss_gib"], 4),
                    "stdout_bytes": res["stdout_bytes"],
                    "max_consistency_err_kpa": max_self_consistency,
                    "metrics": metrics,
                    "errors": errors,
                },
            )

    # 4. Pooled 12-regime check
    pooled_errors: List[str] = []
    pooled_headroom_pct: Dict[str, float] = {}
    if len(regime_metric_rows) == len(REGIME_SPECS):
        for k in METRIC_KEYS:
            val = float(np.mean([row[k] for row in regime_metric_rows]))
            pooled_metrics[k] = val
            pooled_headroom_pct[k] = round((1.0 - val / POOLED_LIMITS[k]) * 100.0, 2)
            if val > POOLED_LIMITS[k]:
                pooled_errors.append(f"pooled {k}={val:.6g} > limit {POOLED_LIMITS[k]}")
    else:
        pooled_errors.append(
            f"only {len(regime_metric_rows)}/{len(REGIME_SPECS)} regimes produced valid metrics"
        )

    record_case(
        "F08_pooled_sla_gate",
        "pooled_12_regime_limits",
        len(pooled_errors) == 0,
        {
            "pooled_metrics": pooled_metrics,
            "pooled_limits": POOLED_LIMITS,
            "headroom_pct": pooled_headroom_pct,
            "errors": pooled_errors,
        },
    )

    total_sec = time.perf_counter() - t_total0
    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_fail == 0 and n_total > 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "pooled": {
            "metrics": pooled_metrics,
            "limits": POOLED_LIMITS,
            "headroom_pct": pooled_headroom_pct,
            "passed": len(pooled_errors) == 0,
        },
        "timing": {
            "total_verify_sec": round(total_sec, 3),
            "max_batch_sec": round(max_batch_wall, 3),
            "max_peak_rss_gib": round(max_peak_rss, 4),
        },
        "cases": cases,
    }

    results_path = os.path.join(LOG_DIR, "results.json")
    reward_path = os.path.join(LOG_DIR, "reward.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(reward_path, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"[b-verifier] pass={n_pass}/{n_total} reward={reward:.1f} "
        f"total={total_sec:.2f}s max_batch={max_batch_wall:.2f}s max_rss={max_peak_rss:.3f}GiB",
        file=sys.stderr,
    )
    if pooled_metrics:
        summary = " ".join(
            f"{k}={pooled_metrics[k]:.5g}({pooled_headroom_pct[k]:+.1f}%)"
            for k in METRIC_KEYS
        )
        print(f"[b-verifier] pooled: {summary}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
