"""Interleaved cine verifier for 4D cardiac material tracking."""
import hashlib
import json
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from phantom_suite import (
    D_DIM,
    H_DIM,
    M_DIM,
    N_DIM,
    POOLED_CEILINGS,
    REGIME_NAMES,
    T_DIM,
    W_DIM,
    REGIME_CEILINGS,
    build_native_probes,
    check_jacobian_path,
    compile_ref_kernel,
    compute_sequence_metrics,
    generate_suite,
    ref_backward,
    ref_render,
    render_equilibrium_series,
)

WORKSPACE = Path("/workspace")
LOGS_DIR = Path("/logs/verifier")

EXPECTED_HASHES = {
    "grid.hpp": "958b39d7921417b3e8793a8b13dc893defaa7db850d049b26e10b90f649cf32c",
    "native.py": "8818c81228bea3ec50b2bd1ef6a4d4c9dd835f1acb548f7d3a5973b8e664a23d",
}

WORKER_TIMEOUT_SEC = 1140.0
MAX_RSS_KIB = 3072 * 1024  # 3072 MiB in KiB
NOBODY_UID = 65534
NOBODY_GID = 65534
AXES = ("tracking", "intrinsic_shape", "volume_ratio", "reconstruction", "velocity")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_regular_non_symlink(path: Path) -> bool:
    try:
        st = os.lstat(path)
        return stat.S_ISREG(st.st_mode)
    except OSError:
        return False


def max_rel_err(cand: np.ndarray, ref: np.ndarray) -> float:
    if cand.shape != ref.shape or not np.isfinite(cand).all():
        return float("inf")
    return float(np.max(np.abs(cand - ref) / (1.0 + np.abs(ref))))


def record_case(cases_out, families, family: str, name: str, passed: bool, detail: dict):
    passed = bool(passed)
    cases_out.append({
        "family": family,
        "name": name,
        "passed": passed,
        "detail": detail,
    })
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def write_results(cases_out, families, summary):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases_out)
    passed = sum(1 for c in cases_out if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "summary": summary,
        "cases": cases_out,
    }
    with open(LOGS_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(LOGS_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")
    print(f"VERIFIER_SUMMARY total={total} pass={passed} fail={failed} reward={reward:.1f}")


def main():
    t_all = time.monotonic()
    cases_out = []
    families = {}
    summary = {"verifier_sec": 0.0}

    # --- Family 1: Submission integrity ---
    fam1 = "submission_integrity"
    sub_files = ["motion.py", "discretize_grid.cpp", "grid.hpp", "native.py"]
    files_ok = True
    missing_or_bad = []
    for fn in sub_files:
        p = WORKSPACE / fn
        if not is_regular_non_symlink(p):
            files_ok = False
            missing_or_bad.append(fn)
    record_case(cases_out, families, fam1, "regular_submission_files", files_ok,
                {"checked": sub_files, "invalid": missing_or_bad})

    hashes_ok = True
    hash_details = {}
    for fn, exp in EXPECTED_HASHES.items():
        p = WORKSPACE / fn
        got = sha256_file(p) if is_regular_non_symlink(p) else None
        ok = (got == exp)
        if not ok:
            hashes_ok = False
        hash_details[fn] = {"expected": exp, "actual": got, "match": ok}
    record_case(cases_out, families, fam1, "immutable_grid_and_native", hashes_ok, hash_details)

    if not (files_ok and hashes_ok):
        summary["verifier_sec"] = round(time.monotonic() - t_all, 3)
        write_results(cases_out, families, summary)
        return

    ref_tmp = Path(tempfile.mkdtemp(prefix="bme_ref_"))
    worker_tmp = Path(tempfile.mkdtemp(prefix="bme_worker_"))
    orig_tests_mode = None

    try:
        os.chmod(ref_tmp, 0o700)
        ref_lib = compile_ref_kernel(TESTS_DIR / "ref_kernel.cpp", ref_tmp / "ref_kernel.so")

        # Generate hidden 24-sequence suite and 5 adversarial native probes
        suite_cases, suite_truths = generate_suite(ref_lib)
        probes = build_native_probes()

        # Prepare isolated unprivileged workspace for nobody
        work_dir = worker_tmp / "work"
        ipc_dir = worker_tmp / "ipc"
        work_dir.mkdir(mode=0o755)
        ipc_dir.mkdir(mode=0o755)
        os.chmod(worker_tmp, 0o755)

        for fn in sub_files:
            shutil.copy2(WORKSPACE / fn, work_dir / fn)
        shutil.copy2(TESTS_DIR / "worker_runner.py", ipc_dir / "worker_runner.py")

        in_path = ipc_dir / "payload_in.pkl"
        out_path = ipc_dir / "payload_out.npz"
        with open(in_path, "wb") as f:
            pickle.dump({"probes": probes, "cases": suite_cases}, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Grant nobody ownership of work_dir and ipc_dir
        for root_p, dirs, files in os.walk(worker_tmp):
            os.chown(root_p, NOBODY_UID, NOBODY_GID)
            for d in dirs:
                os.chown(os.path.join(root_p, d), NOBODY_UID, NOBODY_GID)
            for fn in files:
                os.chown(os.path.join(root_p, fn), NOBODY_UID, NOBODY_GID)

        # Protect /tests from unprivileged worker during execution
        orig_tests_mode = stat.S_IMODE(os.stat(TESTS_DIR).st_mode)
        os.chmod(TESTS_DIR, 0o700)

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
            "HOME": str(worker_tmp),
            "TMPDIR": str(worker_tmp),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        worker_timed_out = False
        worker_rc = None
        worker_stderr = ""
        t_w0 = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, str(ipc_dir / "worker_runner.py"),
                 str(work_dir), str(in_path), str(out_path)],
                cwd=str(work_dir),
                env=env,
                user=NOBODY_UID,
                group=NOBODY_GID, extra_groups=(),
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT_SEC,
            )
            worker_rc = proc.returncode
            worker_stderr = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            worker_timed_out = True
            worker_stderr = f"Worker exceeded timeout of {WORKER_TIMEOUT_SEC}s"
        worker_elapsed = time.monotonic() - t_w0

        os.chmod(TESTS_DIR, orig_tests_mode)
        orig_tests_mode = None

        wres = None
        if not worker_timed_out and out_path.exists():
            with open(out_path, "rb") as f:
                with np.load(f,allow_pickle=False) as archive:
                    def unpack(item):
                        if set(item)=={"array_key"}:
                            return archive[item["array_key"]]
                        return item
                    wres = json.loads(str(archive["manifest"]),object_hook=unpack)

        compile_ok = bool(wres and wres.get("compile_ok"))
        import_ok = bool(wres and wres.get("import_ok"))
        record_case(cases_out, families, fam1, "cpp17_compile_and_import",
                    compile_ok and import_ok and worker_rc == 0 and not worker_timed_out and not (wres and wres.get("error")),
                    {
                        "compile_ok": compile_ok,
                        "import_ok": import_ok,
                        "returncode": worker_rc,
                        "timed_out": worker_timed_out,
                        "error": (wres.get("error") if wres else worker_stderr),
                    })

        if wres is None or not (compile_ok and import_ok):
            summary["verifier_sec"] = round(time.monotonic() - t_all, 3)
            summary["worker_sec"] = round(worker_elapsed, 3)
            write_results(cases_out, families, summary)
            return

        # --- Family 2: Native operator adversarial probes ---
        fam2 = "native_operator_probes"
        probe_map = {p["name"]: p for p in wres.get("probes", [])}
        for name, shape, spacing, recs, cot in probes:
            cand_p = probe_map.get(name)
            if cand_p is None:
                record_case(cases_out, families, fam2, f"probe_{name}", False, {"error": "missing_probe_result"})
                continue
            v_ref = ref_render(ref_lib, shape, spacing, recs)
            g_ref = ref_backward(ref_lib, spacing, recs, cot)
            r_err = max_rel_err(cand_p["render"], v_ref)
            b_err = max_rel_err(cand_p["backward"], g_ref)
            imm = bool(cand_p.get("immutable", False))
            ok = (r_err <= 1e-8) and (b_err <= 1e-8) and imm
            record_case(cases_out, families, fam2, f"probe_{name}", ok, {
                "render_max_rel_err": r_err,
                "backward_max_rel_err": b_err,
                "inputs_immutable": imm,
            })

        # --- Family 3: Runtime isolation, anti-bypass, resources, determinism ---
        fam3 = "runtime_isolation_and_anti_bypass"
        fits = wres.get("fits", [])
        calls_per_seq = [int(f.get("native_calls", 0)) for f in fits]
        min_calls = min(calls_per_seq) if len(calls_per_seq) == 24 else 0
        symbols_used = sorted({sym for f in fits for sym in f.get("native_symbols", [])})
        rep = wres.get("repeat") or {}
        rep_calls = int(rep.get("native_calls", 0))
        record_case(cases_out, families, fam3, "native_handle_used_every_sequence",
                    len(fits) == 24 and min_calls >= 1 and rep_calls >= 1,
                    {
                        "sequences_run": len(fits),
                        "min_calls_per_seq": min_calls,
                        "total_calls": sum(calls_per_seq),
                        "repeat_calls": rep_calls,
                        "symbols_used": symbols_used,
                    })

        imm_all = len(fits) == 24 and all(bool(f.get("immutable", False)) for f in fits)
        record_case(cases_out, families, fam3, "case_inputs_immutable", imm_all,
                    {"mutated_seqs": [f["seq"] for f in fits if not f.get("immutable", False)]})

        extra_files = wres.get("extra_files", [])
        record_case(cases_out, families, fam3, "no_workspace_side_effects", len(extra_files) == 0,
                    {"extra_files": extra_files[:10]})

        peak_rss_kib = int(wres.get("peak_rss_kib", 0))
        wall_sec = float(wres.get("wall_sec", worker_elapsed))
        rss_mib = peak_rss_kib / 1024.0
        record_case(cases_out, families, fam3, "resource_and_time_budget",
                    peak_rss_kib <= MAX_RSS_KIB and wall_sec <= WORKER_TIMEOUT_SEC and not worker_timed_out,
                    {"peak_rss_mib": round(rss_mib, 2), "limit_mib": 3072.0,
                     "worker_wall_sec": round(wall_sec, 3), "limit_sec": WORKER_TIMEOUT_SEC})

        det_ok = False
        det_detail = {}
        if len(fits) >= 1 and fits[0].get("valid_tuple") and fits[0].get("types_ok") and rep.get("valid_tuple"):
            try:
                dd = float(np.max(np.abs(rep["d"] - fits[0]["d"])))
                ds = float(np.max(np.abs(rep["s"] - fits[0]["s"])))
                da = float(np.max(np.abs(rep["a"] - fits[0]["a"])))
                det_ok = max(dd, ds, da) <= 1e-12
                det_detail = {"max_diff_d": dd, "max_diff_s": ds, "max_diff_a": da}
            except Exception as exc:
                det_detail = {"error": str(exc)}
        else:
            det_detail = {"error": "invalid_fit_or_repeat_output"}
        record_case(cases_out, families, fam3, "determinism_and_no_cross_case_leak", det_ok, det_detail)

        # --- Family 4: Biomechanical & output safety (all 24 sequences) ---
        fam4 = "biomechanical_and_output_safety"
        # --- Family 5: Fitted-geometry native operator checks (all 24 sequences x 7 frames) ---
        fam5 = "fitted_geometry_native_checks"

        fn_map = {item["seq"]: item for item in wres.get("fitted_native", [])}
        seq_metrics_list = []

        for idx in range(24):
            case = suite_cases[idx]
            truth = suite_truths[idx]
            f = fits[idx] if idx < len(fits) else None
            if f is None or not f.get("valid_tuple") or not f.get("types_ok"):
                record_case(cases_out, families, fam4, f"safety_seq_{idx:02d}", False,
                            {"error": f.get("error", "bad_tuple_or_dtype") if f else "missing"})
                record_case(cases_out, families, fam5, f"fitted_native_seq_{idx:02d}", False,
                            {"error": "skipped_invalid_fit"})
                seq_metrics_list.append(None)
                continue

            d_hat, s_hat, a_hat = f["d"], f["s"], f["a"]
            shape_ok = (
                d_hat.shape == (T_DIM, M_DIM, 3)
                and s_hat.shape == (T_DIM, M_DIM, 3)
                and a_hat.shape == (N_DIM,)
            )
            finite_ok = bool(shape_ok and np.isfinite(d_hat).all() and np.isfinite(s_hat).all() and np.isfinite(a_hat).all())
            if not finite_ok:
                record_case(cases_out, families, fam4, f"safety_seq_{idx:02d}", False,
                            {"shape_ok": shape_ok, "finite_ok": finite_ok})
                record_case(cases_out, families, fam5, f"fitted_native_seq_{idx:02d}", False,
                            {"error": "nonfinite_or_bad_shape"})
                seq_metrics_list.append(None)
                continue

            d_bounds = bool(np.all((d_hat >= -14.0) & (d_hat <= 14.0)))
            d0_exact = bool(np.all(d_hat[0] == 0.0))
            s_bounds = bool(np.all((s_hat >= 0.55) & (s_hat <= 1.60)))
            s0_exact = bool(np.all(s_hat[0] == 1.0))
            s_prod_err = float(np.max(np.abs(np.prod(s_hat, axis=-1) - 1.0)))
            s_iso = s_prod_err <= 1e-10
            a_bounds = bool(np.all((a_hat >= 0.04) & (a_hat <= 1.0)))
            j_min, j_max = check_jacobian_path(case["spatial"], d_hat)
            j_ok = (j_min >= 0.40) and (j_max <= 1.60)

            safety_ok = d_bounds and d0_exact and s_bounds and s0_exact and s_iso and a_bounds and j_ok
            record_case(cases_out, families, fam4, f"safety_seq_{idx:02d}", safety_ok, {
                "d_bounds": d_bounds, "d0_exact": d0_exact,
                "s_bounds": s_bounds, "s0_exact": s0_exact, "s_prod_err": s_prod_err,
                "a_bounds": a_bounds, "j_min": j_min, "j_max": j_max, "j_ok": j_ok,
            })

            # Independent equilibrium reconstruction via ref_kernel.so
            if j_min <= 0.0:
                record_case(cases_out, families, fam5, f"fitted_native_seq_{idx:02d}", False,
                            {"error": "nonpositive_jacobian"})
                seq_metrics_list.append(None)
                continue

            U_hat, F_hat, J_hat, V_hat, rec_eq = render_equilibrium_series(ref_lib, case, d_hat, s_hat, a_hat)
            metrics = compute_sequence_metrics(
                case["time"], U_hat, F_hat, J_hat, V_hat,
                truth["U"], truth["F"], truth["J"], truth["V"]
            )
            metrics["Q"] = truth["Q"]
            metrics["regime"] = truth["regime"]
            seq_metrics_list.append(metrics)

            # Check candidate native render & backward on EVERY fitted equilibrium frame
            fn_item = fn_map.get(idx)
            if fn_item is None or not fn_item.get("ok"):
                record_case(cases_out, families, fam5, f"fitted_native_seq_{idx:02d}", False,
                            {"error": fn_item.get("reason") if fn_item else "missing"})
            else:
                V_cand = fn_item["V_cand"]
                G_cand = fn_item["G_cand"]
                r_err = max_rel_err(V_cand, V_hat)
                g_err_max = 0.0
                for k in range(T_DIM):
                    cot_ref = np.ascontiguousarray(case["cine"][k] - V_hat[k], dtype=np.float64)
                    g_ref_k = ref_backward(ref_lib, case["spacing"], rec_eq[k], cot_ref)
                    g_err_max = max(g_err_max, max_rel_err(G_cand[k], g_ref_k))
                imm = bool(fn_item.get("immutable", False))
                fn_ok = (r_err <= 1e-8) and (g_err_max <= 1e-8) and imm
                record_case(cases_out, families, fam5, f"fitted_native_seq_{idx:02d}", fn_ok, {
                    "render_max_rel_err": r_err,
                    "backward_max_rel_err": g_err_max,
                    "inputs_immutable": imm,
                })

        # --- Families 6..9: Per-regime Q-weighted accuracy ceilings (4 regimes x 5 axes) ---
        regime_q_stats = {reg: {} for reg in range(4)}
        for reg in range(4):
            fam_reg = REGIME_NAMES[reg]
            reg_items = [m for m in seq_metrics_list if m is not None and m["regime"] == reg]
            for axis in AXES:
                ceil = REGIME_CEILINGS[reg][axis]
                if len(reg_items) < 6:
                    regime_q_stats[reg][axis] = float("inf")
                    record_case(cases_out, families, fam_reg, f"{axis}_q_weighted", False,
                                {"error": "incomplete_regime_outputs", "ceiling": ceil})
                else:
                    vals = [m["Q"] * m[axis] for m in reg_items]
                    q_rms = float(np.sqrt(np.mean(np.square(vals))))
                    regime_q_stats[reg][axis] = q_rms
                    headroom_pct = 100.0 * (ceil - q_rms) / ceil
                    record_case(cases_out, families, fam_reg, f"{axis}_q_weighted", q_rms <= ceil, {
                        "value": q_rms,
                        "ceiling": ceil,
                        "headroom_pct": round(headroom_pct, 2),
                        "per_seq_raw": [m[axis] for m in reg_items],
                        "per_seq_Q": [m["Q"] for m in reg_items],
                    })

        # --- Family 10: Pooled unweighted 24-sequence accuracy ceilings (5 axes) ---
        fam10 = "pooled_accuracy_sla"
        valid_metrics = [m for m in seq_metrics_list if m is not None]
        pooled_summary = {}
        worst_summary = {}
        for axis in AXES:
            p_ceil = POOLED_CEILINGS[axis]
            binding = max(range(4),key=lambda r: regime_q_stats[r][axis]/REGIME_CEILINGS[r][axis])
            w_ceil = REGIME_CEILINGS[binding][axis]
            if len(valid_metrics) < 24:
                pooled_val = float("inf")
                record_case(cases_out, families, fam10, f"pooled_{axis}", False,
                            {"error": "incomplete_outputs", "ceiling": p_ceil})
            else:
                pooled_val = float(np.mean([m[axis] for m in valid_metrics]))
                headroom_pct = 100.0 * (p_ceil - pooled_val) / p_ceil
                record_case(cases_out, families, fam10, f"pooled_{axis}", pooled_val <= p_ceil, {
                    "value": pooled_val,
                    "ceiling": p_ceil,
                    "headroom_pct": round(headroom_pct, 2),
                })
            worst_val = regime_q_stats[binding][axis]
            pooled_summary[axis] = {
                "value": pooled_val,
                "ceiling": p_ceil,
                "headroom_pct": round(100.0 * (p_ceil - pooled_val) / p_ceil, 2) if np.isfinite(pooled_val) else None,
            }
            worst_summary[axis] = {
                "regime": binding, "value": worst_val,
                "ceiling": w_ceil,
                "headroom_pct": round(100.0 * (w_ceil - worst_val) / w_ceil, 2) if np.isfinite(worst_val) else None,
            }

        summary.update({
            "verifier_sec": round(time.monotonic() - t_all, 3),
            "worker_wall_sec": round(wall_sec, 3),
            "peak_rss_mib": round(rss_mib, 2),
            "fit_seconds": [fit["sec"] for fit in fits],
            "pooled": pooled_summary,
            "worst_regime_q_weighted": worst_summary,
        })
        write_results(cases_out, families, summary)

    finally:
        if orig_tests_mode is not None:
            try:
                os.chmod(TESTS_DIR, orig_tests_mode)
            except OSError:
                pass
        shutil.rmtree(ref_tmp, ignore_errors=True)
        shutil.rmtree(worker_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
