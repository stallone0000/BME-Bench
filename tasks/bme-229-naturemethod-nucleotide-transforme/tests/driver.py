"""Top-level verification driver enforcing static integrity, isolation, timeout, and scoring."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

TESTS_DIR = Path(__file__).resolve().parent
PRISTINE_DIR = TESTS_DIR / "pristine"
WORKSPACE_DIR = Path(os.environ.get("BME229_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("BME229_LOG_DIR", "/logs/verifier"))

DRIVER_TIME_LIMIT_SEC = 580.0
WORKER_TIME_LIMIT_SEC = 560.0
BEGIN_MARKER = "        # BEGIN COMPILER\n"
END_MARKER = "        # END COMPILER\n"

POOLED_LIMITS = {
    "state": 0.158,
    "response": 0.101,
    "occupancy": 0.045,
    "readout": 0.109,
    "cache": 0.131,
    "drift": 0.156,
}

WORST_LIMITS = {
    "state": 0.174,
    "response": 0.110,
    "occupancy": 0.049,
    "readout": 0.121,
    "cache": 0.141,
    "drift": 0.174,
}

REGIME_NAMES = [
    "regime_1_steady_turnover",
    "regime_2_n_fragmented_boundaries",
    "regime_3_bank_rotating_skew",
    "regime_4_disjoint_churn_drift",
    "regime_5_hotspot_flip_reentry",
    "regime_6_gc_skew_high_compression",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _workspace_snapshot(ws: Path) -> Dict[str, Tuple[int, str]]:
    snap: Dict[str, Tuple[int, str]] = {}
    if not ws.exists():
        return snap
    for p in sorted(ws.rglob("*")):
        rel = str(p.relative_to(ws))
        if p.is_file():
            data = p.read_bytes()
            snap[rel] = (len(data), _sha256_bytes(data))
        elif p.is_dir():
            snap[rel + "/"] = (-1, "dir")
    return snap


def _check_static_integrity(ws: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    for mod_name in ("model.py", "tokenizers.py"):
        pristine_bytes = (PRISTINE_DIR / mod_name).read_bytes()
        cand_path = ws / mod_name
        if not cand_path.is_file():
            cases.append({"name": f"pristine_{mod_name}", "passed": False, "detail": f"Missing {mod_name}"})
        else:
            cand_bytes = cand_path.read_bytes()
            ok = cand_bytes == pristine_bytes
            cases.append(
                {
                    "name": f"pristine_{mod_name}",
                    "passed": ok,
                    "detail": "Exact match" if ok else f"{mod_name} bytes modified",
                }
            )

    pristine_layers = (PRISTINE_DIR / "layers.py").read_text(encoding="utf-8")
    p_b = pristine_layers.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    p_e = pristine_layers.index(END_MARKER)
    expected_prefix = pristine_layers[:p_b]
    expected_suffix = pristine_layers[p_e:]

    cand_layers_path = ws / "layers.py"
    if not cand_layers_path.is_file():
        cases.append({"name": "layers_marker_integrity", "passed": False, "detail": "Missing layers.py"})
        cases.append({"name": "layers_syntax_and_static", "passed": False, "detail": "Missing layers.py"})
        return cases

    try:
        cand_layers = cand_layers_path.read_text(encoding="utf-8")
    except Exception as exc:
        cases.append({"name": "layers_marker_integrity", "passed": False, "detail": f"Decode error: {exc}"})
        cases.append({"name": "layers_syntax_and_static", "passed": False, "detail": "Unreadable layers.py"})
        return cases

    b_count = cand_layers.count(BEGIN_MARKER)
    e_count = cand_layers.count(END_MARKER)
    if b_count != 1 or e_count != 1:
        cases.append(
            {
                "name": "layers_marker_integrity",
                "passed": False,
                "detail": f"Marker counts must be (1, 1), got ({b_count}, {e_count})",
            }
        )
    else:
        c_b = cand_layers.index(BEGIN_MARKER) + len(BEGIN_MARKER)
        c_e = cand_layers.index(END_MARKER)
        ok = (c_b <= c_e) and (cand_layers[:c_b] == expected_prefix) and (cand_layers[c_e:] == expected_suffix)
        cases.append(
            {
                "name": "layers_marker_integrity",
                "passed": ok,
                "detail": "Exact prefix/suffix match around compiler markers"
                if ok
                else "Bytes outside # BEGIN COMPILER .. # END COMPILER were modified",
            }
        )

    # Syntax & @staticmethod check via AST
    try:
        tree = ast.parse(cand_layers, filename="layers.py")
        is_static = False
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "MultiHeadAttention":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "plan":
                        decs = [
                            d.id for d in item.decorator_list if isinstance(d, ast.Name)
                        ]
                        is_static = "staticmethod" in decs
        cases.append(
            {
                "name": "layers_syntax_and_static",
                "passed": is_static,
                "detail": "Valid syntax and @staticmethod plan"
                if is_static
                else "MultiHeadAttention.plan missing or not @staticmethod",
            }
        )
    except SyntaxError as exc:
        cases.append(
            {
                "name": "layers_syntax_and_static",
                "passed": False,
                "detail": f"SyntaxError: {exc}",
            }
        )

    return cases


def main() -> int:
    t0 = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    families: Dict[str, Dict[str, Any]] = {}
    cases: List[Dict[str, Any]] = []

    def add_family(name: str, fam_cases: List[Dict[str, Any]], extra: Dict[str, Any] | None = None) -> None:
        p = sum(1 for c in fam_cases if c["passed"])
        f = len(fam_cases) - p
        entry: Dict[str, Any] = {"total": len(fam_cases), "pass": p, "fail": f, "passed": f == 0}
        if extra:
            entry.update(extra)
        families[name] = entry
        for c in fam_cases:
            rec = {"family": name, **c}
            cases.append(rec)

    static_cases = _check_static_integrity(WORKSPACE_DIR)
    add_family("static_integrity", static_cases)
    static_ok = all(c["passed"] for c in static_cases)

    ws_before = _workspace_snapshot(WORKSPACE_DIR)
    worker_report: Dict[str, Any] | None = None
    worker_timed_out = False
    worker_rc = -1

    tmpdir = Path(tempfile.mkdtemp(prefix="bme229_verify_"))
    try:
        if static_ok:
            compiler_dir = tmpdir / "compiler"
            replay_dir = tmpdir / "replay"
            child_cwd = tmpdir / "child_cwd"
            compiler_dir.mkdir()
            replay_dir.mkdir()
            child_cwd.mkdir()

            for mod_name in ("layers.py", "model.py", "tokenizers.py"):
                shutil.copy2(WORKSPACE_DIR / mod_name, compiler_dir / mod_name)
                shutil.copy2(PRISTINE_DIR / mod_name, replay_dir / mod_name)

            out_json = tmpdir / "worker_report.json"
            worker_env = dict(os.environ)
            worker_env["PYTHONPATH"] = f"{replay_dir}:{TESTS_DIR}"
            worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
            worker_env["OPENBLAS_NUM_THREADS"] = "2"
            worker_env["OMP_NUM_THREADS"] = "2"
            worker_env["MKL_NUM_THREADS"] = "2"
            worker_env["TORCH_NUM_THREADS"] = "1"

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(TESTS_DIR / "replay_core.py"),
                        str(compiler_dir),
                        str(child_cwd),
                        str(TESTS_DIR / "compiler_worker.py"),
                        str(out_json),
                    ],
                    cwd=str(tmpdir),
                    env=worker_env,
                    timeout=WORKER_TIME_LIMIT_SEC + 10.0,
                    capture_output=True,
                    text=True,
                )
                worker_rc = proc.returncode
            except subprocess.TimeoutExpired:
                worker_timed_out = True

            if out_json.is_file():
                worker_report = json.loads(out_json.read_text(encoding="utf-8"))

        ws_after = _workspace_snapshot(WORKSPACE_DIR)
        ws_unchanged = ws_before == ws_after
        driver_sec = time.monotonic() - t0

        # Family: runtime_isolation_and_resources
        if worker_report is None:
            iso_cases = [
                {"name": "workspace_unmodified", "passed": ws_unchanged, "detail": "Workspace unchanged" if ws_unchanged else "Workspace modified"},
                {"name": "worker_completed", "passed": False, "detail": "Skipped (static check failed)" if not static_ok else ("Worker timed out" if worker_timed_out else f"Worker exited rc={worker_rc} without report")},
                {"name": "no_runtime_violations", "passed": False, "detail": "No worker report"},
                {"name": "child_exit_within_10s", "passed": False, "detail": "No worker report"},
                {"name": "rss_under_3gib", "passed": False, "detail": "No worker report"},
                {"name": "time_budgets", "passed": False, "detail": f"driver_sec={driver_sec:.2f}"},
            ]
            add_family("runtime_isolation_and_resources", iso_cases)
            add_family("smoke_and_repeatability", [{"name": "smoke_and_repeats", "passed": False, "detail": "No worker report"}])
            add_family("address_and_lock_commitments", [{"name": "commitments_96_calls", "passed": False, "detail": "No worker report"}])
            add_family("per_epoch_conservation", [{"name": "conservation_96_calls", "passed": False, "detail": "No worker report"}])
            for r_name in REGIME_NAMES:
                add_family(r_name, [{"name": f"{r_name}_worst_limits", "passed": False, "detail": "No worker report"}])
            add_family("fidelity_pooled_limits", [{"name": "pooled_limits", "passed": False, "detail": "No worker report"}])
        else:
            timings = worker_report.get("timings", {})
            rss = worker_report.get("rss", {})
            viols = worker_report.get("runtime_violations", [])
            fatal = worker_report.get("fatal_error")
            n_scored = len(worker_report.get("call_records", []))

            iso_cases = [
                {"name": "workspace_unmodified", "passed": ws_unchanged, "detail": "Workspace unchanged" if ws_unchanged else "Workspace modified during verification"},
                {"name": "all_96_calls_completed", "passed": (fatal is None and n_scored == 96), "detail": f"completed={n_scored}/96" + (f", fatal={fatal}" if fatal else "")},
                {"name": "no_runtime_violations", "passed": len(viols) == 0, "detail": "0 violations" if not viols else f"{len(viols)} violations: {viols[0]}"},
                {"name": "child_exit_within_10s", "passed": bool(timings.get("child_exited_cleanly", False)) and float(timings.get("child_exit_sec", 99.0)) <= 10.0, "detail": f"exit_sec={timings.get('child_exit_sec')}, rc={timings.get('child_returncode')}"},
                {"name": "rss_under_3gib", "passed": bool(rss.get("within_limit", False)), "detail": f"sum_kib={rss.get('sum_maxrss_kib')} (worker={rss.get('worker_maxrss_kib')}, child={rss.get('child_maxrss_kib')}) < 3145728"},
                {"name": "time_budgets", "passed": (not worker_timed_out) and float(timings.get("worker_sec", 999.0)) <= WORKER_TIME_LIMIT_SEC and driver_sec <= DRIVER_TIME_LIMIT_SEC, "detail": f"worker_sec={timings.get('worker_sec')}, driver_sec={driver_sec:.2f}"},
            ]
            add_family("runtime_isolation_and_resources", iso_cases, extra={"timings": timings, "rss": rss})

            # Family: smoke_and_repeatability
            smoke = worker_report.get("smoke", {})
            repeats = worker_report.get("repeats", [])
            sr_cases = [
                {"name": "smoke_panel", "passed": bool(smoke.get("passed", False)), "detail": smoke.get("error", "OK")},
            ]
            for idx in range(3):
                if idx < len(repeats):
                    rp = repeats[idx]
                    sr_cases.append(
                        {
                            "name": f"interleaved_repeat_{idx + 1}",
                            "passed": bool(rp.get("passed", False)),
                            "detail": rp.get(
                                "error",
                                f"{rp.get('orig_label')}: ids_identical={rp.get('ids_identical')}, max_bias_diff={rp.get('max_abs_bias_diff', -1):.3e}",
                            ),
                        }
                    )
                else:
                    sr_cases.append({"name": f"interleaved_repeat_{idx + 1}", "passed": False, "detail": "Repeat did not execute"})
            add_family("smoke_and_repeatability", sr_cases)

            # Family: address_and_lock_commitments
            cf = worker_report.get("commitment_failures", [])
            add_family(
                "address_and_lock_commitments",
                [
                    {
                        "name": "all_96_address_bank_lock_commitments",
                        "passed": (n_scored == 96 and len(cf) == 0),
                        "detail": "All 96 calls valid" if (n_scored == 96 and len(cf) == 0) else f"scored={n_scored}/96, failures={len(cf)}" + (f", first={cf[0]}" if cf else ""),
                    }
                ],
            )

            # Family: per_epoch_conservation
            cons_f = worker_report.get("conservation_failures", [])
            max_cons = max((r["cons_max"] for r in worker_report.get("call_records", [])), default=float("inf"))
            add_family(
                "per_epoch_conservation",
                [
                    {
                        "name": "all_96_conservation_1e-6",
                        "passed": (n_scored == 96 and len(cons_f) == 0),
                        "detail": f"max_conservation_err={max_cons:.3e} <= 1e-6"
                        if (n_scored == 96 and len(cons_f) == 0)
                        else f"scored={n_scored}/96, failures={len(cons_f)}, max_err={max_cons:.3e}",
                    }
                ],
                extra={"max_conservation_err": max_cons},
            )

            # 6 Regime families (each checks all 6 axes against Worst limit)
            reg_metrics = worker_report.get("regime_metrics", {})
            for r_name in REGIME_NAMES:
                rm = reg_metrics.get(r_name)
                r_cases = []
                for ax, w_lim in WORST_LIMITS.items():
                    if rm is None or ax not in rm:
                        r_cases.append({"name": f"{r_name}_{ax}", "passed": False, "detail": "Regime incomplete"})
                    else:
                        val = float(rm[ax])
                        ok = val <= w_lim
                        r_cases.append(
                            {
                                "name": f"{r_name}_{ax}",
                                "passed": ok,
                                "detail": f"{val:.6f} <= {w_lim:.6f}" if ok else f"{val:.6f} > {w_lim:.6f}",
                            }
                        )
                add_family(r_name, r_cases, extra={"metrics": rm or {}})

            # Family: fidelity_pooled_limits
            pooled = worker_report.get("pooled_metrics", {})
            worst = worker_report.get("worst_metrics", {})
            p_cases = []
            for ax, p_lim in POOLED_LIMITS.items():
                if ax not in pooled:
                    p_cases.append({"name": f"pooled_{ax}", "passed": False, "detail": "Incomplete"})
                else:
                    val = float(pooled[ax])
                    ok = val <= p_lim
                    p_cases.append(
                        {
                            "name": f"pooled_{ax}",
                            "passed": ok,
                            "detail": f"{val:.6f} <= {p_lim:.6f}" if ok else f"{val:.6f} > {p_lim:.6f}",
                        }
                    )
            add_family("fidelity_pooled_limits", p_cases, extra={"pooled": pooled, "worst": worst})

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    reward = 1.0 if (total_n > 0 and fail_n == 0) else 0.0

    results = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "reward": reward,
        "driver_sec": round(time.monotonic() - t0, 4),
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
