"""Blind independent verifier for joint follow-up brain MRI recovery.

Strictly enforces CONTRACT.md:
- Frozen file SHA-256 (engine.py, memory.py)
- Byte-prefix through '# Extension' and canonical AST outside method bodies (fusion.py, branches.py)
- Both method bodies changed in AST (docstring-stripped)
- Isolated fresh subprocess execution, anti-bypass call proof, zero monkey-patching,
  input immutability, in-process & cross-process determinism, CPU-only, <= 3 GiB RAM,
  560s execution limit, stdout cleanliness, smoke-size check
- 262 hidden exams across all 15 nonempty modality subsets grouped into 8 families (F01..F08)
- Exact float64 metrics and unrounded inclusive SLA comparisons
- Outputs /logs/verifier/results.json and /logs/verifier/reward.txt
"""
import argparse
import ast
import copy
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import numpy as np

# Exact frozen SHA-256 digests from environment/
FROZEN_FILES = {
    "engine.py": "8f34cb46ad877d55c866db1db74a0ef786947b67e5691378df939f56d0b437d9",
    "memory.py": "9cb71c16ad3bac00b98bb3c14eece889a7af2c2a1d5a04b5b2c7c17a7b77bb4d",
}

EXTENSION_SPECS = {
    "fusion.py": {
        "class": "GaussianBank",
        "method": "calibrate",
        "prefix_len": 619,
        "prefix_sha256": "38cf36f7fc189f7889c15b5acbd45344e6bea9afeccb8eb5a8f1536ebff78d1a",
        "skel_sha256": "b4526877271fff5a20ea0f63c476ea9eb73a0b0239039c77968e097ca911645f",
        "starter_body_sha256": "dd0fdc3018a7b4e114d67d395e3abe6b99d0fc18e36c2439c09cd84144cd391b",
    },
    "branches.py": {
        "class": "PairedGate",
        "method": "decode",
        "prefix_len": 2614,
        "prefix_sha256": "f6fba9ee5f7b1a0beb0418f2fed20ea57c1993cde7c75233675dde4fef241d37",
        "skel_sha256": "d99802c654c32f8f1739c4d615f7cc367233dcf759dcae93bb6ebed069f5366c",
        "starter_body_sha256": "4a287bb1d90f23e9788adc7604b253d59ccd573b47003a12186054269dfa7a16",
    },
}

# Exact CONTRACT.md ceilings (unrounded, inclusive <=)
POOLED_CEILINGS = {
    "wt_loss": 0.01895,
    "tc_loss": 0.089,
    "et_loss": 0.1125,
    "comp_rmse": 0.0283,
    "grad_rmse": 0.01865,
}
MAX_REGIME_CEILINGS = {
    "wt_loss": 0.0805,
    "tc_loss": 0.276,
    "et_loss": 0.395,
    "comp_rmse": 0.0568,
    "grad_rmse": 0.0309,
}
MEM_LIMIT_KIB = 3 * 1024 * 1024  # 3 GiB


def check_static_workspace(workspace: pathlib.Path) -> list:
    cases = []
    # 1. Byte-identical frozen files
    for fname, expected_sha in FROZEN_FILES.items():
        p = workspace / fname
        if not p.is_file():
            cases.append({"id": f"frozen_{fname}", "family": "F01_integrity_and_antibypass", "passed": False, "detail": "file missing"})
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = (actual_sha == expected_sha)
        cases.append({
            "id": f"frozen_{fname}",
            "family": "F01_integrity_and_antibypass",
            "passed": ok,
            "detail": "ok" if ok else f"sha256 mismatch: {actual_sha}",
        })

    # 2. Prefix byte-identity, AST skeleton outside method body, and AST body changed
    for fname, spec in EXTENSION_SPECS.items():
        p = workspace / fname
        if not p.is_file():
            cases.append({"id": f"ext_{fname}", "family": "F01_integrity_and_antibypass", "passed": False, "detail": "file missing"})
            continue
        raw = p.read_bytes()
        prefix_ok = (len(raw) >= spec["prefix_len"]) and (
            hashlib.sha256(raw[: spec["prefix_len"]]).hexdigest() == spec["prefix_sha256"]
        )
        cases.append({
            "id": f"prefix_{fname}",
            "family": "F01_integrity_and_antibypass",
            "passed": prefix_ok,
            "detail": "ok" if prefix_ok else "bytes through '# Extension' modified",
        })

        skel_ok = False
        body_changed = False
        detail = "ok"
        try:
            tree = ast.parse(raw.decode("utf-8"))
            skel = copy.deepcopy(tree)
            body_hash = None
            for node in skel.body:
                if isinstance(node, ast.ClassDef) and node.name == spec["class"]:
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == spec["method"]:
                            orig_body = list(item.body)
                            if (
                                orig_body
                                and isinstance(orig_body[0], ast.Expr)
                                and isinstance(orig_body[0].value, ast.Constant)
                                and isinstance(orig_body[0].value.value, str)
                            ):
                                orig_body = orig_body[1:]
                            bd = ast.dump(ast.Module(body=orig_body, type_ignores=[]), include_attributes=False)
                            body_hash = hashlib.sha256(bd.encode("utf-8")).hexdigest()
                            item.body = [ast.Pass()]
            sk_dump = ast.dump(skel, include_attributes=False)
            sk_hash = hashlib.sha256(sk_dump.encode("utf-8")).hexdigest()
            skel_ok = (sk_hash == spec["skel_sha256"])
            body_changed = (body_hash is not None) and (body_hash != spec["starter_body_sha256"])
            if not skel_ok:
                detail = f"AST outside {spec['class']}.{spec['method']} modified"
        except Exception as exc:
            detail = f"AST parse error: {exc}"

        cases.append({
            "id": f"ast_skeleton_{fname}",
            "family": "F01_integrity_and_antibypass",
            "passed": skel_ok,
            "detail": detail if not skel_ok else "ok",
        })
        cases.append({
            "id": f"ast_body_changed_{fname}",
            "family": "F01_integrity_and_antibypass",
            "passed": body_changed,
            "detail": "ok" if body_changed else f"{spec['class']}.{spec['method']} body unchanged from starter",
        })
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--logs-dir", default="/logs/verifier")
    parser.add_argument("--timeout", type=float, default=550.0)
    args = parser.parse_args()

    t_start = time.monotonic()
    tests_dir = str(pathlib.Path(__file__).resolve().parent)
    workspace = pathlib.Path(args.workspace).resolve()
    logs_dir = pathlib.Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, tests_dir)
    import phantom_gen as pg

    cases = []
    # Step 1: Static workspace integrity
    cases.extend(check_static_workspace(workspace))

    # Step 2: Run isolated worker subprocesses
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""

    worker_script = str(pathlib.Path(tests_dir) / "worker_runner.py")
    full_data = None
    cross_data = None
    worker_err = None

    with tempfile.TemporaryDirectory(prefix="mri_verify_") as tmpdir:
        out_full = os.path.join(tmpdir, "full.json")
        out_cross = os.path.join(tmpdir, "cross.json")
        try:
            proc = subprocess.run(
                [sys.executable, worker_script, "--workspace", str(workspace), "--tests-dir", tests_dir, "--output", out_full, "--mode", "full"],
                cwd=str(workspace),
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            if os.path.isfile(out_full):
                with open(out_full, "r", encoding="utf-8") as fh:
                    full_data = json.load(fh)
            else:
                worker_err = f"worker exited rc={proc.returncode} without output; stderr={proc.stderr[-800:]}"
        except subprocess.TimeoutExpired:
            worker_err = f"worker timed out after {args.timeout}s"
        except Exception as exc:
            worker_err = f"worker launch error: {exc}"

        # Run second fresh subprocess for cross-process determinism if main succeeded
        remaining = max(10.0, args.timeout - (time.monotonic() - t_start))
        if full_data and full_data.get("ok") and not full_data.get("fatal_error"):
            try:
                proc2 = subprocess.run(
                    [sys.executable, worker_script, "--workspace", str(workspace), "--tests-dir", tests_dir, "--output", out_cross, "--mode", "cross_proc"],
                    cwd=str(workspace),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(90.0, remaining),
                )
                if os.path.isfile(out_cross):
                    with open(out_cross, "r", encoding="utf-8") as fh:
                        cross_data = json.load(fh)
            except Exception:
                cross_data = None

    elapsed = time.monotonic() - t_start
    runtime_ok = (full_data is not None) and full_data.get("ok", False) and (full_data.get("fatal_error") is None)
    cases.append({
        "id": "isolated_worker_execution",
        "family": "F01_integrity_and_antibypass",
        "passed": runtime_ok,
        "detail": "ok" if runtime_ok else (worker_err or (full_data or {}).get("fatal_error", "unknown failure")),
    })

    regime_summary = {}
    pooled_summary = {}
    max_regime_summary = {}

    if runtime_ok:
        integ = full_data["integrity"]
        cases.append({
            "id": "smoke_12x12x12_valid",
            "family": "F01_integrity_and_antibypass",
            "passed": bool(integ.get("smoke_shape_ok")),
            "detail": "ok" if integ.get("smoke_shape_ok") else "smoke crop failed validity",
        })
        cases.append({
            "id": "antibypass_upstream_execution",
            "family": "F01_integrity_and_antibypass",
            "passed": bool(integ.get("antibypass_calls_ok")),
            "detail": "ok" if integ.get("antibypass_calls_ok") else f"missing calls: {integ.get('missing_calls')}",
        })
        cases.append({
            "id": "no_runtime_monkeypatch",
            "family": "F01_integrity_and_antibypass",
            "passed": bool(integ.get("no_monkeypatch_ok")),
            "detail": "ok" if integ.get("no_monkeypatch_ok") else f"monkeypatched: {integ.get('monkeypatched')}",
        })
        cases.append({
            "id": "input_immutability",
            "family": "F01_integrity_and_antibypass",
            "passed": bool(integ.get("input_immutability_ok")),
            "detail": "ok" if integ.get("input_immutability_ok") else f"mutated: {integ.get('immutability_failures')}",
        })
        cases.append({
            "id": "determinism_order_independence",
            "family": "F01_integrity_and_antibypass",
            "passed": bool(integ.get("determinism_inproc_ok")),
            "detail": "ok" if integ.get("determinism_inproc_ok") else f"mismatch: {integ.get('det_failures')}",
        })
        cross_ok = False
        if cross_data and cross_data.get("ok") and full_data.get("cross_proc_digests"):
            d1 = full_data["cross_proc_digests"]
            d2 = cross_data.get("cross_proc_digests", {})
            cross_ok = (len(d1) >= 2) and all(d2.get(k) == v for k, v in d1.items())
        cases.append({
            "id": "determinism_cross_process",
            "family": "F01_integrity_and_antibypass",
            "passed": cross_ok,
            "detail": "ok" if cross_ok else "cross-process digest mismatch",
        })
        cases.append({
            "id": "stdout_clean_transport",
            "family": "F01_integrity_and_antibypass",
            "passed": bool(integ.get("stdout_clean_ok")),
            "detail": "ok" if integ.get("stdout_clean_ok") else f"stdout polluted in {integ.get('stdout_polluted_count')} calls",
        })
        peak_kib = int(full_data.get("peak_rss_kib", 0))
        mem_ok = (peak_kib <= MEM_LIMIT_KIB)
        cases.append({
            "id": "memory_budget_3gib",
            "family": "F01_integrity_and_antibypass",
            "passed": mem_ok,
            "detail": f"peak_rss_mib={peak_kib / 1024.0:.1f} (limit=3072.0)",
        })
        cpu_only_ok = not bool(full_data.get("cuda_initialized", False))
        cases.append({
            "id": "cpu_only_no_gpu",
            "family": "F01_integrity_and_antibypass",
            "passed": cpu_only_ok,
            "detail": "ok" if cpu_only_ok else "CUDA initialized during CPU-only task",
        })
        time_ok = (elapsed <= 560.0)
        cases.append({
            "id": "time_budget_560s",
            "family": "F01_integrity_and_antibypass",
            "passed": time_ok,
            "detail": f"elapsed_sec={elapsed:.2f} (limit=560.0)",
        })

        # Step 3: Per-regime & per-family evaluation across all 262 exams
        exams = full_data.get("exams", [])
        by_regime = {reg_name: [] for reg_name, _, _, _ in pg.REGIMES}
        for ex in exams:
            by_regime[ex["regime"]].append(ex)

        all_safety_ok = True
        total_safety_fails = 0
        max_fp0_all = 0.0

        for reg_name, _, expected_cnt, fam_name in pg.REGIMES:
            rows = by_regime[reg_name]
            cnt_ok = (len(rows) == expected_cnt)
            bad_rows = [r for r in rows if not r.get("ok")]
            if bad_rows:
                all_safety_ok = False
                total_safety_fails += len(bad_rows)

            valid_metrics = [r for r in rows if "wt_loss" in r]
            if valid_metrics:
                reg_m = {
                    k: float(np.mean([r[k] for r in valid_metrics]))
                    for k in ("wt_loss", "tc_loss", "et_loss", "comp_rmse", "grad_rmse")
                }
                reg_max_fp0 = float(max(r["fp0"] for r in valid_metrics))
                max_fp0_all = max(max_fp0_all, reg_max_fp0)
            else:
                reg_m = {k: float("inf") for k in ("wt_loss", "tc_loss", "et_loss", "comp_rmse", "grad_rmse")}
                reg_max_fp0 = 1.0

            regime_summary[reg_name] = {
                "family": fam_name,
                "count": len(rows),
                "safety_pass": len(rows) - len(bad_rows),
                "safety_fail": len(bad_rows),
                "max_fp0": reg_max_fp0,
                **reg_m,
            }

            # Per-regime safety case
            cases.append({
                "id": f"{reg_name}_clinical_safety",
                "family": fam_name,
                "passed": cnt_ok and (len(bad_rows) == 0),
                "detail": (
                    f"pass={len(rows)-len(bad_rows)}/{expected_cnt}, max_fp0={reg_max_fp0:.5f}"
                    + (f", sample_err={bad_rows[0]['errors']}" if bad_rows else "")
                ),
            })

            # Per-regime SLA check against CONTRACT.md maximum regime ceilings
            for metric_k, ceil_val in MAX_REGIME_CEILINGS.items():
                val = reg_m[metric_k]
                passed = (val <= ceil_val)
                cases.append({
                    "id": f"{reg_name}_{metric_k}_max_sla",
                    "family": fam_name,
                    "passed": passed,
                    "detail": f"{val:.6f} <= {ceil_val:.6f}",
                })

        # Step 4: Pooled & worst-regime aggregate SLAs (F08)
        cases.append({
            "id": "all_262_exams_clinical_safety",
            "family": "F08_clinical_safety_and_pooled_sla",
            "passed": all_safety_ok and (len(exams) == 262),
            "detail": f"exams={len(exams)}/262, safety_fails={total_safety_fails}, max_fp0={max_fp0_all:.5f}",
        })

        for metric_k, pooled_ceil in POOLED_CEILINGS.items():
            reg_vals = [regime_summary[r][metric_k] for r, _, _, _ in pg.REGIMES]
            pooled_val = float(np.mean(reg_vals))
            worst_val = float(np.max(reg_vals))
            worst_reg = max(pg.REGIMES, key=lambda x: regime_summary[x[0]][metric_k])[0]
            pooled_summary[metric_k] = pooled_val
            max_regime_summary[metric_k] = {"value": worst_val, "regime": worst_reg}

            cases.append({
                "id": f"pooled_{metric_k}_sla",
                "family": "F08_clinical_safety_and_pooled_sla",
                "passed": (pooled_val <= pooled_ceil),
                "detail": f"{pooled_val:.6f} <= {pooled_ceil:.6f} (headroom={(pooled_ceil - pooled_val) / pooled_ceil * 100.0:.2f}%)",
            })
            max_ceil = MAX_REGIME_CEILINGS[metric_k]
            cases.append({
                "id": f"worst_regime_{metric_k}_sla",
                "family": "F08_clinical_safety_and_pooled_sla",
                "passed": (worst_val <= max_ceil),
                "detail": f"{worst_val:.6f} <= {max_ceil:.6f} ({worst_reg}, headroom={(max_ceil - worst_val) / max_ceil * 100.0:.2f}%)",
            })
    else:
        # Record mandatory families as failed if isolated worker crashed/timed out
        for fam in [
            "F02_t1ce_only_adversarial",
            "F03_t1_only_hard_et",
            "F04_flair_only_pv_trap",
            "F05_t2_only_cavity_pv_trap",
            "F06_dual_contrast_cross_modal",
            "F07_triple_and_full_recovery",
            "F08_clinical_safety_and_pooled_sla",
        ]:
            cases.append({
                "id": f"{fam}_aborted",
                "family": fam,
                "passed": False,
                "detail": "skipped due to worker execution failure",
            })

    # Aggregate family counts
    families = {}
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
        "metrics": {
            "pooled": pooled_summary,
            "pooled_ceilings": POOLED_CEILINGS,
            "worst_regime": max_regime_summary,
            "max_regime_ceilings": MAX_REGIME_CEILINGS,
            "regimes": regime_summary,
        },
        "timing": {
            "wall_sec": round(time.monotonic() - t_start, 3),
            "worker": (full_data or {}).get("timing", {}),
            "peak_rss_mib": round(((full_data or {}).get("peak_rss_kib", 0)) / 1024.0, 2),
        },
        "cases": cases,
    }

    with open(logs_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(logs_dir / "reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(
        f"VERIFIER SUMMARY: reward={reward:.1f} pass={n_pass}/{n_total} "
        f"wall={results['timing']['wall_sec']}s rss={results['timing']['peak_rss_mib']}MiB"
    )
    if pooled_summary:
        for k in ("wt_loss", "tc_loss", "et_loss", "comp_rmse", "grad_rmse"):
            p = pooled_summary[k]
            pc = POOLED_CEILINGS[k]
            w = max_regime_summary[k]["value"]
            wr = max_regime_summary[k]["regime"]
            wc = MAX_REGIME_CEILINGS[k]
            print(
                f"  {k:10s}: pooled={p:.5f} (ceil {pc:.5f}) | worst={w:.5f} [{wr}] (ceil {wc:.5f})"
            )


if __name__ == "__main__":
    main()
