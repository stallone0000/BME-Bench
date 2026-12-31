"""Main verifier orchestrator: prefix verification, isolated worker launch, and grading."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SUBMISSION_PATH = Path("/workspace/relaxation_parameters.py")
LOG_DIR = Path("/logs/verifier")

EXPECTED_PREFIX_LEN = 14664
EXPECTED_PREFIX_SHA256 = "c25979422f42843c150b8c0128dab5aed182980ed2797c37984a8ad645b23413"
EXPECTED_MARKER = b"# Append your implementation below this line.\n"

WORKER_TIMEOUT_SEC = 540.0
MAX_RSS_MIB = 3072.0


def write_results(cases: list[dict], families: dict, meta: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = len(cases) - n_pass
    all_passed = len(cases) > 0 and n_fail == 0 and all(f["passed"] for f in families.values())
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "meta": meta,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n", encoding="utf-8")

    # Concise summary to stdout
    print(f"[verifier] reward={'1.0' if all_passed else '0.0'} pass={n_pass}/{len(cases)} fail={n_fail}")
    for fname, fdata in families.items():
        status = "PASS" if fdata["passed"] else "FAIL"
        print(f"  [{status}] {fname}: {fdata.get('summary', '')}")


def main() -> int:
    t0 = time.monotonic()
    cases: list[dict] = []
    families: dict[str, dict] = {}
    meta: dict = {"worker_timeout_sec": WORKER_TIMEOUT_SEC, "max_rss_mib": MAX_RSS_MIB}

    # --- Family 1: prefix & submission integrity ---
    if not SUBMISSION_PATH.is_file():
        cases.append({"family": "integrity_and_antibypass", "name": "submission_exists", "passed": False, "detail": "missing /workspace/relaxation_parameters.py"})
        families["integrity_and_antibypass"] = {"passed": False, "summary": "submission file missing"}
        write_results(cases, families, meta)
        return 0

    raw = SUBMISSION_PATH.read_bytes()
    prefix_bytes = raw[:EXPECTED_PREFIX_LEN]
    prefix_sha = hashlib.sha256(prefix_bytes).hexdigest()
    prefix_ok = (
        len(raw) >= EXPECTED_PREFIX_LEN
        and prefix_sha == EXPECTED_PREFIX_SHA256
        and prefix_bytes.endswith(EXPECTED_MARKER)
    )
    cases.append({
        "family": "integrity_and_antibypass",
        "name": "prefix_preserved",
        "passed": prefix_ok,
        "detail": "exact original prefix preserved" if prefix_ok else f"prefix mismatch (len={len(raw)}, sha256={prefix_sha})",
    })

    appended_bytes = raw[EXPECTED_PREFIX_LEN:] if prefix_ok else b""
    appended_nonempty = len(appended_bytes.strip()) > 0
    cases.append({
        "family": "integrity_and_antibypass",
        "name": "appended_source_nonempty",
        "passed": appended_nonempty,
        "detail": f"appended_bytes={len(appended_bytes)}",
    })

    if not (prefix_ok and appended_nonempty):
        families["integrity_and_antibypass"] = {"passed": False, "summary": "prefix mismatch or empty appended source"}
        write_results(cases, families, meta)
        return 0

    # --- Launch isolated Python worker in empty temporary directory ---
    with tempfile.TemporaryDirectory(prefix="bme_verify_work_") as tmpdir:
        tmp_path = Path(tmpdir)
        prefix_file = tmp_path / "prefix_src.py"
        appended_file = tmp_path / "appended_src.py"
        out_json = tmp_path / "worker_report.json"
        work_cwd = tmp_path / "sandbox_cwd"
        work_cwd.mkdir()

        prefix_file.write_bytes(prefix_bytes)
        appended_file.write_bytes(appended_bytes)

        worker_env = {
            "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
            "HOME": str(work_cwd),
            "TMPDIR": str(work_cwd),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }

        worker_t0 = time.monotonic()
        timed_out = False
        rc = -1
        stderr_tail = ""
        try:
            proc = subprocess.run(
                [sys.executable, str(TESTS_DIR / "worker_runner.py"), str(prefix_file), str(appended_file), str(out_json)],
                cwd=str(work_cwd),
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=WORKER_TIMEOUT_SEC,
            )
            rc = proc.returncode
            stderr_tail = (proc.stderr or "")[-1000:]
        except subprocess.TimeoutExpired:
            timed_out = True
            stderr_tail = f"worker exceeded {WORKER_TIMEOUT_SEC}s timeout"
        worker_elapsed = time.monotonic() - worker_t0

        meta["worker_elapsed_sec"] = round(worker_elapsed, 3)
        meta["worker_returncode"] = rc
        meta["worker_timed_out"] = timed_out
        if stderr_tail:
            meta["worker_stderr_tail"] = stderr_tail

        if timed_out or not out_json.is_file():
            cases.append({
                "family": "interface_invariants_and_edge_cases",
                "name": "worker_completed_within_budget",
                "passed": False,
                "detail": stderr_tail or f"worker exited with rc={rc} without report",
            })
            families["integrity_and_antibypass"] = {"passed": False, "summary": "worker failed before completion"}
            families["interface_invariants_and_edge_cases"] = {"passed": False, "summary": stderr_tail or f"rc={rc}"}
            write_results(cases, families, meta)
            return 0

        report = json.loads(out_json.read_text(encoding="utf-8"))

    # --- Assemble Family 1: integrity_and_antibypass ---
    integ = report.get("integrity", {})
    for key in ("isolated_module_load", "spectral_bank_invoked", "spectral_sensitivity_antibypass"):
        item = integ.get(key, {"passed": False, "detail": "missing check"})
        cases.append({
            "family": "integrity_and_antibypass",
            "name": key,
            "passed": bool(item["passed"]),
            "detail": str(item.get("detail", "")),
        })
    integ_cases = [c for c in cases if c["family"] == "integrity_and_antibypass"]
    families["integrity_and_antibypass"] = {
        "passed": all(c["passed"] for c in integ_cases),
        "summary": f"{sum(c['passed'] for c in integ_cases)}/{len(integ_cases)} passed",
    }

    # --- Assemble Family 2: interface_invariants_and_edge_cases ---
    edges = report.get("edge_cases", {})
    for key in ("variable_grid_N6", "missing_path_and_measured_zero", "high_offset_pure_background", "determinism_and_scan_independence"):
        item = edges.get(key, {"passed": False, "detail": "missing check"})
        cases.append({
            "family": "interface_invariants_and_edge_cases",
            "name": key,
            "passed": bool(item["passed"]),
            "detail": str(item.get("detail", "")),
        })

    stats = report.get("stats", {})
    rss_mib = float(stats.get("peak_rss_mib", 0.0))
    elapsed_s = float(meta["worker_elapsed_sec"])
    rss_ok = rss_mib <= MAX_RSS_MIB
    time_ok = elapsed_s <= WORKER_TIMEOUT_SEC
    meta["peak_rss_mib"] = rss_mib
    meta["completed_graded_scans"] = stats.get("completed_graded_scans", 0)
    meta["invalid_graded_scans"] = stats.get("invalid_graded_scans", 0)
    cases.append({
        "family": "interface_invariants_and_edge_cases",
        "name": "memory_budget_under_3gib",
        "passed": rss_ok,
        "detail": f"peak_rss_mib={rss_mib:.2f} (limit {MAX_RSS_MIB:.0f})",
    })
    cases.append({
        "family": "interface_invariants_and_edge_cases",
        "name": "runtime_budget_under_540s",
        "passed": time_ok,
        "detail": f"elapsed_sec={elapsed_s:.2f} (limit {WORKER_TIMEOUT_SEC:.0f})",
    })
    edge_cases_list = [c for c in cases if c["family"] == "interface_invariants_and_edge_cases"]
    families["interface_invariants_and_edge_cases"] = {
        "passed": all(c["passed"] for c in edge_cases_list),
        "summary": f"{sum(c['passed'] for c in edge_cases_list)}/{len(edge_cases_list)} passed; rss={rss_mib:.1f}MiB; t={elapsed_s:.1f}s",
    }

    # --- Assemble Families 3..14: 12 Acquisition Regimes ---
    regimes_rep = report.get("regimes", {})
    for rname, rdata in regimes_rep.items():
        axes = rdata.get("axes", {})
        if axes:
            for ax_name, ax_data in axes.items():
                cases.append({
                    "family": rname,
                    "name": f"{rname}__{ax_name}",
                    "passed": bool(ax_data["passed"]),
                    "detail": f"rmse={ax_data['rmse']:.6f} limit={ax_data['limit']:.6f} ratio={ax_data['ratio']:.3f}",
                })
            summary_str = " ".join(f"{k}={v['rmse']:.4f}/{v['limit']}" for k, v in axes.items())
        else:
            err_msg = "; ".join(rdata.get("errors", ["incomplete regime"]))
            cases.append({
                "family": rname,
                "name": f"{rname}__completed",
                "passed": False,
                "detail": err_msg,
            })
            summary_str = err_msg
        families[rname] = {
            "passed": bool(rdata.get("passed", False)),
            "completed_scans": rdata.get("completed_scans", 0),
            "axes": axes,
            "summary": summary_str,
        }

    # --- Assemble Family 15: Pooled 384-Scan SLA ---
    pooled = report.get("pooled", {})
    p_axes = pooled.get("axes", {})
    if p_axes:
        for ax_name, ax_data in p_axes.items():
            cases.append({
                "family": "pooled_384_sla",
                "name": f"pooled__{ax_name}",
                "passed": bool(ax_data["passed"]),
                "detail": f"rmse={ax_data['rmse']:.6f} limit={ax_data['limit']:.6f} ratio={ax_data['ratio']:.3f}",
            })
        p_summary = " ".join(f"{k}={v['rmse']:.4f}/{v['limit']}" for k, v in p_axes.items())
    else:
        p_summary = str(pooled.get("detail", "incomplete pooled evaluation"))
        cases.append({
            "family": "pooled_384_sla",
            "name": "pooled__completed",
            "passed": False,
            "detail": p_summary,
        })
    families["pooled_384_sla"] = {
        "passed": bool(pooled.get("passed", False)),
        "completed_scans": pooled.get("completed_scans", 0),
        "axes": p_axes,
        "summary": p_summary,
    }

    meta["total_verifier_sec"] = round(time.monotonic() - t0, 3)
    write_results(cases, families, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
