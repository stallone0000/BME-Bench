"""Verification driver for rolling DNA attention cache.

Enforces byte-for-byte submission integrity, isolated execution via replay_worker.py,
workspace immutability, and produces /logs/verifier/results.json and reward.txt.
"""
from __future__ import annotations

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

WORKSPACE = Path("/workspace")
TESTS_DIR = Path("/tests")
PRISTINE_DIR = TESTS_DIR / "pristine"
LOGS_DIR = Path("/logs/verifier")

BEGIN_MARKER = "        # BEGIN COMPILER"
END_MARKER = "        # END COMPILER"

POOLED_LIMITS = {
    "State": 0.158,
    "Response": 0.101,
    "Occupancy": 0.045,
    "Readout": 0.109,
    "Cache": 0.131,
    "Drift": 0.156,
}

WORST_LIMITS = {
    "State": 0.174,
    "Response": 0.11,
    "Occupancy": 0.049,
    "Readout": 0.121,
    "Cache": 0.141,
    "Drift": 0.174,
}

WORKER_TIMEOUT_SEC = 560.0


def _snapshot_tree(root: Path) -> Dict[str, Tuple[int, str]]:
    snap: Dict[str, Tuple[int, str]] = {}
    if not root.exists():
        return snap
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root))
        if p.is_file():
            data = p.read_bytes()
            snap[rel] = (len(data), hashlib.sha256(data).hexdigest())
        elif p.is_dir():
            snap[rel + "/"] = (0, "DIR")
    return snap


def _check_submission_integrity() -> Tuple[bool, List[str]]:
    errors: List[str] = []
    for fname in ("layers.py", "model.py", "tokenizers.py"):
        if not (WORKSPACE / fname).is_file():
            errors.append(f"Missing /workspace/{fname}")
    if errors:
        return False, errors

    # Byte-for-byte check for model.py and tokenizers.py
    for fname in ("model.py", "tokenizers.py"):
        if (WORKSPACE / fname).read_bytes() != (PRISTINE_DIR / fname).read_bytes():
            errors.append(f"/workspace/{fname} was modified (must be byte-identical to pristine)")

    # Byte-for-byte check outside marker lines in layers.py
    pristine_layers = (PRISTINE_DIR / "layers.py").read_bytes()
    cand_layers = (WORKSPACE / "layers.py").read_bytes()

    b_tok = (BEGIN_MARKER + "\n").encode("utf-8")
    e_tok = END_MARKER.encode("utf-8")

    if pristine_layers.count(b_tok) != 1 or pristine_layers.count(e_tok) != 1:
        errors.append("Internal error: pristine layers.py markers invalid")
        return False, errors

    p_b = pristine_layers.index(b_tok) + len(b_tok)
    p_e = pristine_layers.index(e_tok)
    p_prefix = pristine_layers[:p_b]
    p_suffix = pristine_layers[p_e:]

    if cand_layers.count(b_tok) != 1:
        errors.append("layers.py must contain exactly one '# BEGIN COMPILER' marker line with original indentation")
    if cand_layers.count(e_tok) != 1:
        errors.append("layers.py must contain exactly one '# END COMPILER' marker line with original indentation")
    if not errors:
        c_b = cand_layers.index(b_tok) + len(b_tok)
        c_e = cand_layers.index(e_tok)
        if c_b > c_e:
            errors.append("layers.py markers appear out of order")
        else:
            if cand_layers[:c_b] != p_prefix:
                errors.append("layers.py bytes before '# BEGIN COMPILER' were modified")
            if cand_layers[c_e:] != p_suffix:
                errors.append("layers.py bytes from '# END COMPILER' onward were modified")

    return len(errors) == 0, errors


def main() -> int:
    t0 = time.perf_counter()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    ws_before = _snapshot_tree(WORKSPACE)
    integ_ok, integ_errs = _check_submission_integrity()

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def add_case(family: str, name: str, passed: bool, detail: Any = None) -> None:
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    add_case(
        "integrity_and_immutability",
        "submission_bytes_and_markers",
        integ_ok,
        integ_errs if integ_errs else "OK",
    )

    worker_report: Dict[str, Any] = {}
    worker_timed_out = False
    worker_rc = None

    tmpdir = Path(tempfile.mkdtemp(prefix="bme229_verify_"))
    try:
        if integ_ok:
            pristine_iso = tmpdir / "pristine"
            cand_iso = tmpdir / "cand"
            child_cwd = tmpdir / "child_cwd"
            pristine_iso.mkdir()
            cand_iso.mkdir()
            child_cwd.mkdir()

            for fname in ("layers.py", "model.py", "tokenizers.py"):
                shutil.copy2(PRISTINE_DIR / fname, pristine_iso / fname)
                shutil.copy2(WORKSPACE / fname, cand_iso / fname)

            out_json = tmpdir / "worker_report.json"
            worker_env = os.environ.copy()
            worker_env["OPENBLAS_NUM_THREADS"] = "1"
            worker_env["OMP_NUM_THREADS"] = "1"
            worker_env["MKL_NUM_THREADS"] = "1"
            worker_env["TORCH_NUM_THREADS"] = "1"
            worker_env["PYTHONDONTWRITEBYTECODE"] = "1"

            cmd = [
                sys.executable,
                "-u",
                str(TESTS_DIR / "replay_worker.py"),
                "--pristine-dir",
                str(pristine_iso),
                "--cand-dir",
                str(cand_iso),
                "--child-cwd",
                str(child_cwd),
                "--out-json",
                str(out_json),
            ]
            try:
                res = subprocess.run(cmd, env=worker_env, timeout=WORKER_TIMEOUT_SEC, capture_output=True, text=True)
                worker_rc = res.returncode
            except subprocess.TimeoutExpired:
                worker_timed_out = True
                worker_rc = -124

            if out_json.is_file():
                worker_report = json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    ws_after = _snapshot_tree(WORKSPACE)
    ws_unchanged = ws_before == ws_after
    add_case(
        "integrity_and_immutability",
        "workspace_unmodified",
        ws_unchanged,
        "OK" if ws_unchanged else "Workspace files changed during verification",
    )

    startup_ok = bool(worker_report.get("startup", {}).get("ok", False))
    add_case(
        "integrity_and_immutability",
        "isolated_compiler_startup",
        startup_ok and (not worker_timed_out),
        worker_report.get("startup", {}).get("error") or ("TIMEOUT" if worker_timed_out else "OK"),
    )

    # Family 2: Smoke & interface
    smoke_info = worker_report.get("smoke", {})
    add_case(
        "smoke_and_interface",
        "smoke_panel_contract_and_replay",
        bool(smoke_info.get("ok", False)),
        smoke_info.get("error") or "OK",
    )

    # Family 3: Address commitments
    addr = worker_report.get("address", {})
    addr_total = int(addr.get("total", 0))
    addr_pass = int(addr.get("passed", 0))
    addr_ok = (addr_total == 96) and (addr_pass == 96)
    add_case(
        "address_commitments",
        "all_96_calls_banks_masks_admissions_retired_and_locks",
        addr_ok,
        {
            "passed": addr_pass,
            "total": addr_total,
            "sample_failures": addr.get("failures", [])[:10],
        },
    )

    # Family 4: Per-epoch conservation
    cons = worker_report.get("conservation", {})
    cons_total = int(cons.get("total", 0))
    cons_pass = int(cons.get("passed", 0))
    cons_ok = (cons_total == 96) and (cons_pass == 96)
    add_case(
        "per_epoch_conservation",
        "all_96_calls_exact_conservation_1e-6",
        cons_ok,
        {
            "passed": cons_pass,
            "total": cons_total,
            "max_intact": cons.get("max_intact"),
            "max_masked": cons.get("max_masked"),
            "max_occupancy": cons.get("max_occupancy"),
            "sample_failures": cons.get("failures", [])[:10],
        },
    )

    # Family 5: Pooled fidelity (6 axes)
    pooled = worker_report.get("pooled", {})
    for ax, lim in POOLED_LIMITS.items():
        val = pooled.get(ax)
        ok = (val is not None) and (val <= lim)
        headroom_pct = ((lim - val) / lim * 100.0) if val is not None else None
        add_case(
            "regime_fidelity_pooled",
            f"pooled_{ax.lower()}",
            ok,
            {"value": val, "limit": lim, "headroom_pct": headroom_pct},
        )

    # Family 6: Worst-regime fidelity (6 axes + per-regime visibility)
    worst = worker_report.get("worst", {})
    regimes_data = worker_report.get("regimes", {})
    for ax, lim in WORST_LIMITS.items():
        val = worst.get(ax)
        ok = (val is not None) and (val <= lim)
        headroom_pct = ((lim - val) / lim * 100.0) if val is not None else None
        per_reg = {
            rn: (regimes_data.get(rn, {}).get("means", {}) or {}).get(ax)
            for rn in regimes_data
        }
        add_case(
            "regime_fidelity_worst",
            f"worst_{ax.lower()}",
            ok,
            {"value": val, "limit": lim, "headroom_pct": headroom_pct, "by_regime": per_reg},
        )

    # Family 7: Repeatability & statelessness
    rep = worker_report.get("repeatability", {})
    probes = rep.get("probes", [])
    add_case(
        "repeatability_and_statelessness",
        "interleaved_identical_calls_with_history",
        bool(rep.get("ok", False)),
        {"probes": probes},
    )

    # Family 8: Resource & lifecycle
    res_info = worker_report.get("resource", {})
    add_case(
        "resource_and_lifecycle",
        "combined_peak_rss_below_3gib",
        bool(res_info.get("rss_ok", False)),
        {
            "worker_max_rss_kib": res_info.get("worker_max_rss_kib"),
            "child_max_rss_kib": res_info.get("child_max_rss_kib"),
            "sum_max_rss_kib": res_info.get("sum_max_rss_kib"),
            "limit_kib": res_info.get("rss_limit_kib"),
        },
    )
    add_case(
        "resource_and_lifecycle",
        "compiler_clean_exit_within_10s",
        bool(res_info.get("child_exit_ok", False)) and (not worker_timed_out) and (worker_rc == 0),
        {
            "child_exit_code": res_info.get("child_exit_code"),
            "child_exit_sec": res_info.get("child_exit_sec"),
            "worker_rc": worker_rc,
            "worker_timed_out": worker_timed_out,
            "worker_elapsed_sec": worker_report.get("elapsed_sec"),
        },
    )

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    all_passed = (fail_n == 0) and (total_n > 0)
    reward = 1.0 if all_passed else 0.0

    results_obj = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "reward": reward,
        "elapsed_sec": time.perf_counter() - t0,
        "families": families,
        "cases": cases,
        "summary": {
            "diagnostics": worker_report.get("diagnostics", []),
            "pooled": pooled,
            "worst": worst,
            "regimes": regimes_data,
            "conservation_max": {
                "intact": cons.get("max_intact"),
                "masked": cons.get("max_masked"),
                "occupancy": cons.get("max_occupancy"),
            },
            "resource": res_info,
        },
    }

    (LOGS_DIR / "results.json").write_text(json.dumps(results_obj, indent=2), encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")

    print(f"Verifier complete: pass={pass_n}/{total_n} reward={reward} elapsed={results_obj['elapsed_sec']:.2f}s")
    for fn, fv in families.items():
        print(f"  [{('PASS' if fv['passed'] else 'FAIL')}] {fn}: {fv['pass']}/{fv['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
