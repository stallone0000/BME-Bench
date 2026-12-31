"""Main hidden verifier driver for bme-297-miccai-pulmonary-embolism-risk-str.

Executes static integrity checks, spawns eval_worker.py in a fresh isolated
Python subprocess, scores all mandatory checks (integrity, anti-patch,
contract invariants, memory budget, 4 hidden regimes x 6 axes, and pooled x 6
axes), and writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path("/tests")
WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
import generator as gen
import ref_checks


def _write_outputs(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


def main() -> int:
    t0 = time.perf_counter()
    cases_per_regime = gen.CASES_PER_REGIME
    worker_timeout = 540.0

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", **extra):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Static integrity & non-stub checks
    integrity_checks = ref_checks.check_workspace_integrity(WORKSPACE)
    for chk in integrity_checks:
        record_case("integrity", chk["name"], chk["passed"], chk["detail"])

    static_ok = all(c["passed"] for c in integrity_checks)

    # 2. Fresh isolated worker execution
    worker_report = None
    if static_ok:
        with tempfile.TemporaryDirectory(prefix="bme_verify_") as tmpdir:
            out_json = Path(tmpdir) / "worker_out.json"
            env = os.environ.copy()
            env.setdefault("OPENBLAS_NUM_THREADS", "2")
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("MKL_NUM_THREADS", "2")
            env.setdefault("TORCH_NUM_THREADS", "2")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            try:
                proc = subprocess.run(
                    [sys.executable, "-u", str(TESTS_DIR / "eval_worker.py"), str(out_json), str(cases_per_regime)],
                    cwd=str(WORKSPACE),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=worker_timeout,
                )
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout or "")[-800:]
                    record_case("runtime", "worker_execution", False,
                                f"worker exited with code {proc.returncode}: {err_tail}")
                elif not out_json.is_file():
                    record_case("runtime", "worker_execution", False, "worker produced no report")
                else:
                    worker_report = json.loads(out_json.read_text())
                    if not worker_report.get("import_ok"):
                        record_case("runtime", "worker_execution", False,
                                    worker_report.get("error", "import failed"))
                    else:
                        record_case("runtime", "worker_execution", True,
                                    f"completed in {worker_report.get('elapsed_sec', 0)}s")
            except subprocess.TimeoutExpired:
                record_case("runtime", "worker_execution", False,
                            f"worker timed out after {worker_timeout}s")
            except Exception as exc:
                record_case("runtime", "worker_execution", False,
                            f"unexpected runner error: {type(exc).__name__}: {exc}")
    else:
        record_case("runtime", "worker_execution", False, "skipped due to static integrity failure")

    # 3. Grade worker report
    if worker_report is not None and worker_report.get("import_ok"):
        ap_pre = worker_report.get("anti_patch_pre", {})
        ap_post = worker_report.get("anti_patch_post", {})
        record_case("integrity", "anti_monkey_patch_pre", bool(ap_pre.get("passed")), ap_pre.get("detail", ""))
        record_case("integrity", "anti_monkey_patch_post", bool(ap_post.get("passed")), ap_post.get("detail", ""))

        for inv in worker_report.get("invariants", []):
            record_case("contract_invariants", inv["name"], bool(inv["passed"]), inv.get("detail", ""))

        mem = worker_report.get("memory", {})
        record_case(
            "resource_budget",
            "peak_rss_under_3gib",
            bool(mem.get("passed", False)),
            f"peak_rss={mem.get('peak_rss_mib', -1)} MiB (limit 3072 MiB)",
            peak_rss_mib=mem.get("peak_rss_mib"),
        )

        # 4 hidden regimes (each regime is its own weighted family!)
        regimes_data = worker_report.get("regimes", {})
        for r in gen.REGIME_SPECS:
            rkey = str(r)
            rdata = regimes_data.get(rkey)
            spec = gen.REGIME_SPECS[r]
            fam_name = f"regime_{r:02d}_{spec.name}"
            if not rdata or not rdata.get("valid") or rdata.get("cases_evaluated", 0) != cases_per_regime:
                err = rdata.get("error", "missing regime output") if rdata else "missing regime output"
                for ax in gen.AXES:
                    record_case(fam_name, f"G{r:02d}_{ax}", False, f"invalid regime run: {err}")
                continue
            metrics = rdata["metrics"]
            limits = gen.LIMITS[r]
            for ax in gen.AXES:
                val = float(metrics[ax])
                lim = float(limits[ax])
                ok = val <= lim
                headroom_pct = round((1.0 - val / lim) * 100.0, 2) if lim > 0 else 0.0
                record_case(
                    fam_name,
                    f"G{r:02d}_{ax}",
                    ok,
                    f"{val:.6g} {'<=' if ok else '>'} {lim:.6g} (headroom {headroom_pct:+.1f}%)",
                    value=val,
                    limit=lim,
                    headroom_pct=headroom_pct,
                )

        # Pooled across all 4 regimes
        pooled_data = worker_report.get("pooled", {})
        p_metrics = pooled_data.get("metrics")
        if p_metrics:
            for ax in gen.AXES:
                val = float(p_metrics[ax])
                lim = float(gen.POOLED_LIMITS[ax])
                ok = val <= lim
                headroom_pct = round((1.0 - val / lim) * 100.0, 2) if lim > 0 else 0.0
                record_case(
                    "pooled",
                    f"pooled_{ax}",
                    ok,
                    f"{val:.6g} {'<=' if ok else '>'} {lim:.6g} (headroom {headroom_pct:+.1f}%)",
                    value=val,
                    limit=lim,
                    headroom_pct=headroom_pct,
                )
        else:
            for ax in gen.AXES:
                record_case("pooled", f"pooled_{ax}", False, "pooled metrics unavailable")

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0 and worker_report is not None and worker_report.get("pooled")) else 0.0

    results = {
        "task_id": "bme-297-miccai-pulmonary-embolism-risk-str",
        "reward": reward,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "cases_per_regime": cases_per_regime,
        "total_trees_evaluated": sum(rr["cases_evaluated"] for rr in
                                     (worker_report or {}).get("regimes", {}).values()),
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    _write_outputs(results, reward)

    print(f"[verifier] reward={reward:.1f} pass={n_pass}/{total} fail={n_fail} elapsed={results['elapsed_sec']}s")
    if n_fail > 0:
        failed_preview = [f"{c['family']}:{c['name']} ({c['detail']})" for c in cases if not c["passed"]][:12]
        print("[verifier] sample failures:")
        for line in failed_preview:
            print("  -", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
