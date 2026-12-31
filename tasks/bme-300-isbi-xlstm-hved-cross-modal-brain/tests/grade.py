"""Independent Role B blind verifier orchestrator for bme-300.

Performs static integrity/AST checks, isolated subprocess anti-bypass & interface
verification, forward/reverse/fresh-process bitwise determinism checks, full
596-exam evaluation across all 15 acquisition regimes, and emits structured
/logs/verifier/results.json and /logs/verifier/reward.txt.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Frozen SHA-256 digests from agent-visible environment files
FROZEN_FULL_SHA256 = {
    "engine.py": "8f34cb46ad877d55c866db1db74a0ef786947b67e5691378df939f56d0b437d9",
    "memory.py": "9cb71c16ad3bac00b98bb3c14eece889a7af2c2a1d5a04b5b2c7c17a7b77bb4d",
}
FROZEN_PREFIX_SHA256 = {
    "fusion.py": (619, "38cf36f7fc189f7889c15b5acbd45344e6bea9afeccb8eb5a8f1536ebff78d1a"),
    "branches.py": (2614, "f6fba9ee5f7b1a0beb0418f2fed20ea57c1993cde7c75233675dde4fef241d37"),
}

# Starter AST dumps for method bodies (ignoring leading docstring)
STARTER_BODIES = {
    "fusion.py": "return scan - atlas, noise[:, None, None, None].expand_as(scan)",
    "branches.py": "return local, context",
}

EXPECTED_SIGNATURES = {
    "fusion.py": ("GaussianBank", "calibrate", ["scan", "atlas", "present", "signature", "noise", "psf"]),
    "branches.py": ("PairedGate", "decode", ["delta", "sd", "present", "signature", "psf", "local", "context"]),
}

# Exact CONTRACT.md ceilings (inclusive <=)
POOLED_CEILINGS = {
    "wt_loss": 0.01935,
    "tc_loss": 0.08835,
    "et_loss": 0.1144,
    "comp_rmse": 0.0281,
    "grad_rmse": 0.0184,
}
REGIME_MAX_CEILINGS = {
    "wt_loss": 0.0827,
    "tc_loss": 0.27,
    "et_loss": 0.411,
    "comp_rmse": 0.057,
    "grad_rmse": 0.0301,
}

MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAIN_WORKER_TIMEOUT_SEC = 540.0
TOTAL_SUITE_LIMIT_SEC = 560.0

MULTI_REGIMES = [
    "t1c_t1",
    "t1c_flair",
    "t1c_t2",
    "t1_flair",
    "t1_t2",
    "flair_t2",
    "t1c_t1_flair",
    "t1c_t1_t2",
    "t1c_flair_t2",
    "t1_flair_t2",
    "all4",
]
ALL_REGIMES = ["t1c", "t1", "flair", "t2"] + MULTI_REGIMES


def _strip_leading_docstring(stmts: List[ast.stmt]) -> List[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return stmts[1:]
    return stmts


def _ast_dump_stmts(stmts: List[ast.stmt]) -> str:
    return json.dumps([ast.dump(s, include_attributes=False) for s in stmts])


def check_static_integrity(workspace: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    # 1. Byte-identical frozen files: engine.py and memory.py
    for fname, expected_sha in FROZEN_FULL_SHA256.items():
        fpath = workspace / fname
        if not fpath.is_file():
            cases.append({
                "id": f"frozen_{fname}",
                "family": "integrity_and_antibypass",
                "passed": False,
                "detail": f"{fname} missing",
            })
            continue
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        ok = actual_sha == expected_sha
        cases.append({
            "id": f"frozen_{fname}",
            "family": "integrity_and_antibypass",
            "passed": ok,
            "detail": "byte-identical" if ok else f"sha256 mismatch: {actual_sha}",
        })

    # 2. Extension files: exact prefix through # Extension, AST outside body unchanged, body changed
    for fname, (pref_len, expected_pref_sha) in FROZEN_PREFIX_SHA256.items():
        fpath = workspace / fname
        if not fpath.is_file():
            cases.append({
                "id": f"extension_{fname}",
                "family": "integrity_and_antibypass",
                "passed": False,
                "detail": f"{fname} missing",
            })
            continue
        raw = fpath.read_bytes()
        prefix_ok = (
            len(raw) >= pref_len
            and hashlib.sha256(raw[:pref_len]).hexdigest() == expected_pref_sha
        )
        cls_name, meth_name, expected_args = EXPECTED_SIGNATURES[fname]
        ast_outside_ok = False
        body_changed_ok = False
        detail_parts: List[str] = []

        if not prefix_ok:
            detail_parts.append("prefix through '# Extension' modified")

        try:
            tree = ast.parse(raw.decode("utf-8"), filename=fname)
            # Check module top-level structure: exact 3 frozen imports + target class only
            cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
            imp_nodes = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
            if len(cls_nodes) != 1 or len(imp_nodes) != 3 or len(tree.body) != 4:
                detail_parts.append("unexpected top-level AST nodes outside extension method")
            else:
                cls_node = cls_nodes[0]
                meth_nodes = [
                    n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == meth_name
                ]
                # Ensure no extra methods/attributes were added to the class after # Extension
                expected_methods = {"forward", "calibrate"} if fname == "fusion.py" else {"__init__", "forward", "decode"}
                actual_class_items = [
                    n.name if isinstance(n, ast.FunctionDef) else type(n).__name__
                    for n in cls_node.body
                ]
                if len(meth_nodes) != 1 or set(actual_class_items) != expected_methods or len(actual_class_items) != len(expected_methods):
                    detail_parts.append(f"unexpected class body items: {actual_class_items}")
                else:
                    fn = meth_nodes[0]
                    # Check decorator @staticmethod and exact argument names
                    dec_ok = (
                        len(fn.decorator_list) == 1
                        and isinstance(fn.decorator_list[0], ast.Name)
                        and fn.decorator_list[0].id == "staticmethod"
                    )
                    args = fn.args
                    arg_names = [a.arg for a in args.args]
                    sig_ok = (
                        dec_ok
                        and arg_names == expected_args
                        and not args.posonlyargs
                        and not args.kwonlyargs
                        and args.vararg is None
                        and args.kwarg is None
                        and not args.defaults
                    )
                    if not sig_ok:
                        detail_parts.append(f"decorator/signature altered: dec_ok={dec_ok}, args={arg_names}")
                    else:
                        ast_outside_ok = True

                    # Check body changed relative to starter ignoring leading docstring
                    cand_body = _strip_leading_docstring(fn.body)
                    starter_tree = ast.parse(f"def f():\n    {STARTER_BODIES[fname]}\n")
                    starter_body = starter_tree.body[0].body
                    body_changed_ok = (
                        len(cand_body) > 0
                        and _ast_dump_stmts(cand_body) != _ast_dump_stmts(starter_body)
                    )
                    if not body_changed_ok:
                        detail_parts.append(f"{meth_name} body unchanged from starter")
        except Exception as exc:
            detail_parts.append(f"AST parse error: {exc}")

        cases.append({
            "id": f"prefix_and_ast_{fname}",
            "family": "integrity_and_antibypass",
            "passed": bool(prefix_ok and ast_outside_ok),
            "detail": "ok" if (prefix_ok and ast_outside_ok) else "; ".join(detail_parts),
        })
        cases.append({
            "id": f"body_changed_{fname}",
            "family": "integrity_and_antibypass",
            "passed": bool(body_changed_ok),
            "detail": "body modified" if body_changed_ok else f"{meth_name} unchanged from starter",
        })

    return cases


def _run_worker(
    verifier_dir: Path,
    workspace: Path,
    mode: str,
    timeout_sec: float,
    tmp_dir: Path,
) -> Tuple[bool, Dict[str, Any]]:
    out_file = tmp_dir / f"worker_{mode}.json"
    env = os.environ.copy()
    env.update(
        {
            "OMP_WAIT_POLICY": "PASSIVE",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    cmd = [
        sys.executable,
        str(verifier_dir / "worker.py"),
        "--mode",
        mode,
        "--workspace",
        str(workspace),
        "--out",
        str(out_file),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return False, {"ok": False, "error": f"worker mode={mode} timed out after {timeout_sec:.1f}s"}
    except Exception as exc:
        return False, {"ok": False, "error": f"worker spawn failed: {exc}"}

    if out_file.is_file():
        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except Exception as exc:
            data = {"ok": False, "error": f"malformed worker output: {exc}"}
    else:
        data = {
            "ok": False,
            "error": f"worker exited rc={proc.returncode} without output; stderr={proc.stderr[-500:]}",
        }
    data["wall_sec"] = elapsed
    data["returncode"] = proc.returncode
    return bool(data.get("ok") and proc.returncode == 0), data


def main() -> int:
    suite_t0 = time.perf_counter()
    verifier_dir = Path(__file__).resolve().parent
    workspace = Path(os.environ.get("BME_WORKSPACE", "/workspace")).resolve()
    log_dir = Path(os.environ.get("BME_LOG_DIR", "/logs/verifier"))
    log_dir.mkdir(parents=True, exist_ok=True)

    cases: List[Dict[str, Any]] = []
    extra_metrics: Dict[str, Any] = {}

    # Family 1: Static integrity checks
    cases.extend(check_static_integrity(workspace))
    static_ok = all(c["passed"] for c in cases)

    with tempfile.TemporaryDirectory(prefix="bme300_grade_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # Operator & anti-bypass & 12^3 interface check
        op_ok, op_data = _run_worker(verifier_dir, workspace, "operators", 90.0, tmp_dir)
        cases.append({
            "id": "operator_calls_and_antibypass",
            "family": "integrity_and_antibypass",
            "passed": bool(op_ok and op_data.get("operators_ok")),
            "detail": (
                f"counts={op_data.get('operator_counts')}, monkeypatch_ok={op_data.get('monkeypatch_ok')}"
                if op_ok
                else str(op_data.get("error", "worker failed"))
            ),
        })
        iface_list = op_data.get("interface_results", []) if op_ok else []
        iface_all_ok = bool(op_ok and len(iface_list) == 3 and all(r.get("ok") for r in iface_list))
        cases.append({
            "id": "interface_12x12x12",
            "family": "interface_determinism_and_resources",
            "passed": iface_all_ok,
            "detail": json.dumps(iface_list) if op_ok else str(op_data.get("error", "worker failed")),
        })

        # Forward and reverse determinism probes in fresh processes
        fwd_ok, fwd_data = _run_worker(verifier_dir, workspace, "det_fwd", 90.0, tmp_dir)
        rev_ok, rev_data = _run_worker(verifier_dir, workspace, "det_rev", 90.0, tmp_dir)
        rev_match = bool(
            fwd_ok
            and rev_ok
            and fwd_data.get("hashes")
            and fwd_data.get("hashes") == rev_data.get("hashes")
        )
        cases.append({
            "id": "determinism_forward_vs_reverse",
            "family": "interface_determinism_and_resources",
            "passed": rev_match,
            "detail": "bitwise identical" if rev_match else "mismatch or worker error in forward/reverse order",
        })

        # Main 596-exam worker (bounded by min(540s, remaining suite budget))
        elapsed_so_far = time.perf_counter() - suite_t0
        main_timeout = max(10.0, min(MAIN_WORKER_TIMEOUT_SEC, TOTAL_SUITE_LIMIT_SEC - elapsed_so_far))
        main_ok, main_data = _run_worker(verifier_dir, workspace, "main", main_timeout, tmp_dir)

        fresh_match = bool(
            fwd_ok
            and main_ok
            and fwd_data.get("hashes")
            and fwd_data.get("hashes") == main_data.get("probe_hashes")
        )
        cases.append({
            "id": "determinism_fresh_process",
            "family": "interface_determinism_and_resources",
            "passed": fresh_match,
            "detail": "bitwise identical across fresh processes" if fresh_match else "mismatch across processes",
        })

        max_rss_kib = max(
            int(op_data.get("max_rss_kib", 0)),
            int(fwd_data.get("max_rss_kib", 0)),
            int(rev_data.get("max_rss_kib", 0)),
            int(main_data.get("max_rss_kib", 0)),
        )
        rss_ok = max_rss_kib > 0 and max_rss_kib <= MAX_RSS_KIB
        cases.append({
            "id": "memory_budget_3gib",
            "family": "interface_determinism_and_resources",
            "passed": rss_ok,
            "detail": f"peak_rss={max_rss_kib / 1024.0:.1f} MiB (limit 3072.0 MiB)",
        })

        total_elapsed = time.perf_counter() - suite_t0
        main_elapsed = float(main_data.get("elapsed_sec", main_data.get("wall_sec", total_elapsed)))
        time_ok = bool(main_ok and main_elapsed <= MAIN_WORKER_TIMEOUT_SEC and total_elapsed <= TOTAL_SUITE_LIMIT_SEC)
        cases.append({
            "id": "runtime_budget",
            "family": "interface_determinism_and_resources",
            "passed": time_ok,
            "detail": f"main={main_elapsed:.2f}s (<=540s), total={total_elapsed:.2f}s (<=560s)",
        })

        stdout_clean = (
            int(op_data.get("stdout_leaks", 0)) == 0
            and int(main_data.get("stdout_leaks", 0)) == 0
            and op_ok
            and main_ok
        )
        cases.append({
            "id": "stdout_transport_clean",
            "family": "interface_determinism_and_resources",
            "passed": stdout_clean,
            "detail": f"stdout_leaks={int(op_data.get('stdout_leaks', 0)) + int(main_data.get('stdout_leaks', 0))}",
        })

        # Evaluate per-regime families and pooled SLAs
        regimes_data = main_data.get("regimes", {}) if main_ok else {}

        def _regime_family(rname: str) -> str:
            if rname == "t1c":
                return "single_contrast_t1c_stress"
            if rname == "t1":
                return "single_contrast_t1_stress"
            if rname == "flair":
                return "single_contrast_flair_stress"
            if rname == "t2":
                return "single_contrast_t2_stress"
            return "multi_contrast_subsets_stress"

        for rname in ALL_REGIMES:
            fam = _regime_family(rname)
            rec = regimes_data.get(rname)
            if not main_ok or rec is None:
                cases.append({
                    "id": f"regime_{rname}_invariants",
                    "family": fam,
                    "passed": False,
                    "detail": str(main_data.get("error", "main suite failed")),
                })
                cases.append({
                    "id": f"regime_{rname}_ceilings",
                    "family": fam,
                    "passed": False,
                    "detail": "main suite failed",
                })
                continue

            inv_ok = rec["hard_failures"] == 0 and rec["evaluated"] == rec["count"]
            cases.append({
                "id": f"regime_{rname}_invariants",
                "family": fam,
                "passed": inv_ok,
                "detail": (
                    f"{rec['evaluated']}/{rec['count']} ok, max_bg_fp={rec['max_bg_fp_wt']:.5f}"
                    if inv_ok
                    else f"hard_failures={rec['hard_failures']}/{rec['count']}: {rec['hard_fail_examples']}"
                ),
            })

            failed_metrics = []
            for mkey, ceil in REGIME_MAX_CEILINGS.items():
                val = float(rec[mkey])
                if not np.isfinite(val) or val > ceil:
                    failed_metrics.append(f"{mkey}={val:.6f}>{ceil}")
            cases.append({
                "id": f"regime_{rname}_ceilings",
                "family": fam,
                "passed": len(failed_metrics) == 0,
                "detail": (
                    f"wt={rec['wt_loss']:.5f}, tc={rec['tc_loss']:.5f}, et={rec['et_loss']:.5f}, "
                    f"comp={rec['comp_rmse']:.5f}, grad={rec['grad_rmse']:.5f}"
                    if not failed_metrics
                    else "; ".join(failed_metrics)
                ),
            })

        # Pooled SLAs across all 15 regimes (unweighted mean of 15 regime means)
        pooled: Dict[str, float] = {}
        worst_regime: Dict[str, Dict[str, Any]] = {}
        for mkey, ceil in POOLED_CEILINGS.items():
            if main_ok and all(r in regimes_data for r in ALL_REGIMES):
                vals = {r: float(regimes_data[r][mkey]) for r in ALL_REGIMES}
                p_val = float(np.mean(list(vals.values())))
                w_reg = max(vals, key=lambda k: vals[k])
                w_val = vals[w_reg]
                pooled[mkey] = p_val
                worst_regime[mkey] = {"regime": w_reg, "value": w_val, "ceiling": REGIME_MAX_CEILINGS[mkey]}
                passed = bool(np.isfinite(p_val) and p_val <= ceil)
                headroom_pct = ((ceil - p_val) / ceil) * 100.0 if np.isfinite(p_val) else -999.0
                detail = f"pooled={p_val:.6f} <= {ceil} (headroom {headroom_pct:+.1f}%, worst={w_reg}:{w_val:.6f})"
            else:
                pooled[mkey] = float("inf")
                passed = False
                detail = "main suite failed"
            cases.append({
                "id": f"pooled_{mkey}",
                "family": "pooled_quantitative_slas",
                "passed": passed,
                "detail": detail,
            })

        extra_metrics = {
            "static_ok": static_ok,
            "total_exams": int(main_data.get("total_exams", 0)),
            "total_hard_failures": int(main_data.get("total_hard_failures", -1)),
            "main_elapsed_sec": main_elapsed,
            "total_elapsed_sec": total_elapsed,
            "peak_rss_mib": round(max_rss_kib / 1024.0, 2),
            "pooled": pooled,
            "pooled_ceilings": POOLED_CEILINGS,
            "worst_regime": worst_regime,
            "regimes": regimes_data,
        }

    # Aggregate family summaries and counts
    families: Dict[str, Dict[str, Any]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "metrics": extra_metrics,
        "cases": cases,
    }

    (log_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"Verification complete: reward={reward:.1f} ({n_pass}/{n_total} passed, {n_fail} failed), "
        f"elapsed={extra_metrics['total_elapsed_sec']:.1f}s, peak_rss={extra_metrics['peak_rss_mib']} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
