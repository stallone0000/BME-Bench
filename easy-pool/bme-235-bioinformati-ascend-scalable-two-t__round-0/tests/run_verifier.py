#!/usr/bin/env python3
"""Independent hidden verifier orchestrator for matched molecular panels."""

import hashlib
import json
import os
import resource
import subprocess
import sys
import time

EXPECTED_ENGINE_SHA256 = "0e1066c42952790213c968c93b7a5687294afbb2ca2d1bae05da04e63346586c"
MAX_RSS_MIB = 3072.0  # 3 GiB memory budget from CONTRACT.md
WORKER_TIMEOUT_SEC = 480.0

POOLED_CEILINGS = {
    "missed_ancestry": 0.172,
    "false_ancestry": 0.231,
    "direct_coef_error": 0.518,
    "total_response_error": 0.512,
    "indirect_f1_loss": 0.343,
}

REGIME_CEILINGS = {
    "missed_ancestry": 0.256,
    "false_ancestry": 0.291,
    "direct_coef_error": 0.640,
    "total_response_error": 0.628,
    "indirect_f1_loss": 0.439,
}

REGIME_IDS = [
    "R01_canonical_cascade",
    "R02_heteroscedastic_no_z",
    "R03_shared_z_pleiotropy",
    "R04_collinear_upstream_z",
    "R05_cancelling_diamonds",
    "R06_deep_sparse_chains",
    "R07_dense_hubs_indeg3",
    "R08_high_dim_upstream",
    "R09_large_network_d14",
    "R10_unbalanced_cohorts",
    "R11_weak_z_mixed_edges",
    "R12_compact_offset_het",
]

METRIC_ORDER = [
    "missed_ancestry",
    "false_ancestry",
    "direct_coef_error",
    "total_response_error",
    "indirect_f1_loss",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_outputs(results: dict, reward: float) -> None:
    os.makedirs("/logs/verifier", exist_ok=True)
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=False)
        f.write("\n")
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def add_case(cases: list, families: dict, family: str, name: str, passed: bool, detail: dict) -> None:
    cases.append({"family": family, "name": name, "passed": bool(passed), **detail})
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def finalize_and_exit(cases: list, families: dict, meta: dict) -> None:
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "meta": meta,
    }
    write_outputs(results, reward)
    print(f"[verifier] total={total} pass={n_pass} fail={n_fail} reward={reward:.1f}")
    sys.exit(0)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: run_verifier.py <tmpdir>", file=sys.stderr)
        sys.exit(1)
    tmpdir = sys.argv[1]
    t_start = time.monotonic()

    cases = []
    families = {}
    meta = {
        "worker_sec": None,
        "worker_peak_rss_mib": None,
        "gen_sec": None,
        "grade_sec": None,
        "total_sec": None,
    }

    # 1. Static integrity checks
    eng_path = "/workspace/engine.R"
    ord_path = "/workspace/order.R"
    eff_path = "/workspace/effects.R"

    files_exist = all(os.path.isfile(p) for p in (eng_path, ord_path, eff_path))
    add_case(
        cases, families, "integrity_and_resources", "required_files_exist",
        files_exist,
        {"files": {p: os.path.isfile(p) for p in (eng_path, ord_path, eff_path)}},
    )

    eng_sha_before = sha256_file(eng_path) if os.path.isfile(eng_path) else ""
    eng_ok_before = (eng_sha_before == EXPECTED_ENGINE_SHA256)
    add_case(
        cases, families, "integrity_and_resources", "engine_byte_identical_before",
        eng_ok_before,
        {"expected": EXPECTED_ENGINE_SHA256, "actual": eng_sha_before},
    )

    if not (files_exist and eng_ok_before):
        meta["total_sec"] = round(time.monotonic() - t_start, 3)
        finalize_and_exit(cases, families, meta)

    # 2. Generate inputs-only RDS (truth is NEVER written to disk)
    inputs_rds = os.path.join(tmpdir, "inputs.rds")
    outputs_rds = os.path.join(tmpdir, "outputs.rds")
    grade_json = os.path.join(tmpdir, "grade_detail.json")

    t_gen = time.monotonic()
    gen_proc = subprocess.run(
        ["Rscript", "--vanilla", "/tests/make_inputs.R", inputs_rds],
        capture_output=True,
        text=True,
        timeout=120,
    )
    meta["gen_sec"] = round(time.monotonic() - t_gen, 3)
    if gen_proc.returncode != 0 or not os.path.isfile(inputs_rds):
        add_case(
            cases, families, "integrity_and_resources", "suite_generation",
            False,
            {"returncode": gen_proc.returncode, "stderr": gen_proc.stderr[-1000:]},
        )
        meta["total_sec"] = round(time.monotonic() - t_start, 3)
        finalize_and_exit(cases, families, meta)

    # 3. Run isolated fresh worker from /workspace
    # Track exact peak RSS of worker via a tiny Python child so gen_proc RSS doesn't pollute it
    rss_file = os.path.join(tmpdir, "worker_rss.json")
    worker_wrapper = (
        "import json, resource, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.run(['Rscript', '--vanilla', '/tests/worker.R', sys.argv[1], sys.argv[2]], "
        "cwd='/workspace', capture_output=True, text=True)\n"
        "dt = time.monotonic() - t0\n"
        "rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
        "with open(sys.argv[3], 'w') as f:\n"
        "  json.dump({'rc': p.returncode, 'dt': dt, 'rss_mib': rss_kb / 1024.0, "
        "'stdout': p.stdout[-1000:], 'stderr': p.stderr[-1000:]}, f)\n"
    )

    worker_timed_out = False
    worker_info = {"rc": -1, "dt": WORKER_TIMEOUT_SEC, "rss_mib": 0.0, "stdout": "", "stderr": ""}
    try:
        subprocess.run(
            [sys.executable, "-c", worker_wrapper, inputs_rds, outputs_rds, rss_file],
            timeout=WORKER_TIMEOUT_SEC,
            check=False,
        )
        if os.path.isfile(rss_file):
            with open(rss_file, "r", encoding="utf-8") as f:
                worker_info = json.load(f)
    except subprocess.TimeoutExpired:
        worker_timed_out = True
        worker_info["stderr"] = f"worker timed out after {WORKER_TIMEOUT_SEC}s"

    meta["worker_sec"] = round(float(worker_info.get("dt", 0.0)), 3)
    meta["worker_peak_rss_mib"] = round(float(worker_info.get("rss_mib", 0.0)), 2)

    worker_ok = (
        (not worker_timed_out)
        and (worker_info.get("rc") == 0)
        and os.path.isfile(outputs_rds)
    )
    add_case(
        cases, families, "integrity_and_resources", "worker_execution",
        worker_ok,
        {
            "returncode": worker_info.get("rc"),
            "timed_out": worker_timed_out,
            "worker_sec": meta["worker_sec"],
            "stderr": worker_info.get("stderr", "")[-500:],
        },
    )

    rss_ok = meta["worker_peak_rss_mib"] <= MAX_RSS_MIB
    add_case(
        cases, families, "integrity_and_resources", "memory_budget_under_3gib",
        rss_ok,
        {"peak_rss_mib": meta["worker_peak_rss_mib"], "limit_mib": MAX_RSS_MIB},
    )

    eng_sha_after = sha256_file(eng_path) if os.path.isfile(eng_path) else ""
    eng_ok_after = (eng_sha_after == EXPECTED_ENGINE_SHA256)
    add_case(
        cases, families, "integrity_and_resources", "engine_byte_identical_after",
        eng_ok_after,
        {"expected": EXPECTED_ENGINE_SHA256, "actual": eng_sha_after},
    )

    if not worker_ok:
        meta["total_sec"] = round(time.monotonic() - t_start, 3)
        finalize_and_exit(cases, families, meta)

    # 4. Run independent trusted grader
    t_grade = time.monotonic()
    grade_proc = subprocess.run(
        ["Rscript", "--vanilla", "/tests/grade_suite.R", inputs_rds, outputs_rds, grade_json],
        capture_output=True,
        text=True,
        timeout=180,
    )
    meta["grade_sec"] = round(time.monotonic() - t_grade, 3)
    if grade_proc.returncode != 0 or not os.path.isfile(grade_json):
        add_case(
            cases, families, "integrity_and_resources", "independent_grading",
            False,
            {"returncode": grade_proc.returncode, "stderr": grade_proc.stderr[-1000:]},
        )
        meta["total_sec"] = round(time.monotonic() - t_start, 3)
        finalize_and_exit(cases, families, meta)

    with open(grade_json, "r", encoding="utf-8") as f:
        gd = json.load(f)

    # 5. Record boundary & graded invariant checks
    bnd = gd["boundary"]
    add_case(
        cases, families, "boundary_invariants", "all_12_boundary_systems_valid",
        (bnd["total"] == 12 and bnd["pass"] == 12),
        {"total": bnd["total"], "pass": bnd["pass"], "fails": bnd["fails"]},
    )

    ginv = gd["graded_invariants"]
    add_case(
        cases, families, "graded_invariants", "all_1728_graded_systems_valid",
        (ginv["total"] == 1728 and ginv["pass"] == 1728),
        {"total": ginv["total"], "pass": ginv["pass"], "fails": ginv["fails"]},
    )

    # 6. Record pooled SLA checks (exact inclusive <= without rounding)
    pooled_losses = gd["pooled"]["losses"]
    pooled_headroom = {}
    for m in METRIC_ORDER:
        val = float(pooled_losses[m])
        ceil = POOLED_CEILINGS[m]
        ok = (val <= ceil) and (ginv["pass"] == 1728)
        hr = round(100.0 * (1.0 - val / ceil), 2)
        pooled_headroom[m] = hr
        add_case(
            cases, families, "pooled_sla", f"pooled_{m}",
            ok,
            {"value": val, "ceiling": ceil, "headroom_pct": hr},
        )
    meta["pooled_losses"] = pooled_losses
    meta["pooled_headroom_pct"] = pooled_headroom

    # 7. Record all 12 per-regime SLA checks (12 x 5 = 60 checks)
    worst_regime_metrics = {m: -1.0 for m in METRIC_ORDER}
    for rid in REGIME_IDS:
        rinfo = gd["regimes"][rid]
        rlosses = rinfo["losses"]
        r_valid = (rinfo["n"] == 144)
        for m in METRIC_ORDER:
            val = float(rlosses[m])
            ceil = REGIME_CEILINGS[m]
            ok = r_valid and (val <= ceil)
            hr = round(100.0 * (1.0 - val / ceil), 2)
            if val > worst_regime_metrics[m]:
                worst_regime_metrics[m] = val
            add_case(
                cases, families, rid, f"{rid}_{m}",
                ok,
                {"value": val, "ceiling": ceil, "headroom_pct": hr, "n": rinfo["n"]},
            )

    meta["worst_regime_losses"] = worst_regime_metrics
    meta["worst_regime_headroom_pct"] = {
        m: round(100.0 * (1.0 - worst_regime_metrics[m] / REGIME_CEILINGS[m]), 2)
        for m in METRIC_ORDER
    }
    meta["total_sec"] = round(time.monotonic() - t_start, 3)

    # Concise summary log
    print("[verifier] Pooled losses:", {k: round(v, 4) for k, v in pooled_losses.items()})
    print("[verifier] Pooled headroom %:", pooled_headroom)
    print("[verifier] Worst-regime headroom %:", meta["worst_regime_headroom_pct"])
    print(f"[verifier] Timing: gen={meta['gen_sec']}s worker={meta['worker_sec']}s "
          f"grade={meta['grade_sec']}s total={meta['total_sec']}s peak_rss={meta['worker_peak_rss_mib']} MiB")

    finalize_and_exit(cases, families, meta)


if __name__ == "__main__":
    main()
