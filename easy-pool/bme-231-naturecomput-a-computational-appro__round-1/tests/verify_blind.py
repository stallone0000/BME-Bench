"""Blind independent grader for conditioned cortical response."""
import argparse
import hashlib
import json
import os
import pwd
import resource
import shutil
import stat
import subprocess
import sys
import time

import numpy as np

from phantom import PER, REGIMES, build_cohort, sim_replay_exact

# Exact canonical prefix of column.py through the last statement of advance
CANONICAL_PREFIX_LEN = 2660
CANONICAL_PREFIX_SHA256 = "ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6"
MAX_FILE_BYTES = 524288
WORKER_TIMEOUT_SEC = 540.0
MAX_TOTAL_RSS_MIB = 3072.0

# Fresh blind hidden seeds (distinct from any public/calibration seeds)
SEED_MAIN = 472931
SEED_SHIFT = 715209
SEED_EDGE = 839417

KEYS = ("decay", "adaptation", "tonic", "population", "evoked")
LIMITS = np.array([
    [0.755, 0.783, 0.723, 1.395, 1.775],
    [0.722, 0.846, 0.695, 0.905, 1.080],
    [0.755, 0.880, 0.783, 1.391, 1.695],
    [0.728, 0.792, 0.742, 1.340, 1.815],
    [0.720, 0.805, 0.715, 1.225, 1.555],
], dtype=np.float64)


def run_worker(stage_dir, batch, work_dir, tag, timeout_sec, perturb_drive=0.0):
    os.makedirs(work_dir, exist_ok=True)
    os.chmod(work_dir, 0o777)
    home_dir = os.path.join(work_dir, f"{tag}_home")
    tmp_dir = os.path.join(work_dir, f"{tag}_tmp")
    os.makedirs(home_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    os.chmod(home_dir, 0o777)
    os.chmod(tmp_dir, 0o777)

    in_npz = os.path.join(work_dir, f"{tag}_in.npz")
    out_npz = os.path.join(work_dir, f"{tag}_out.npz")
    meta_json = os.path.join(work_dir, f"{tag}_meta.json")
    np.savez(in_npz, **batch)
    os.chmod(in_npz, 0o644)

    runner_path = os.path.join(stage_dir, "worker_runner.py")
    cmd = [
        sys.executable, runner_path,
        "--stage-dir", stage_dir,
        "--in-npz", in_npz,
        "--out-npz", out_npz,
        "--meta-json", meta_json,
        "--perturb-drive", str(perturb_drive),
    ]
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": home_dir,
        "TMPDIR": tmp_dir,
        "XDG_CACHE_HOME": tmp_dir,
        "NUMBA_CACHE_DIR": tmp_dir,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    run_kwargs = dict(
        cwd=tmp_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if os.geteuid() == 0:
        try:
            nobody = pwd.getpwnam("nobody")
            run_kwargs["user"] = nobody.pw_uid
            run_kwargs["group"] = nobody.pw_gid
        except KeyError:
            pass

    timed_out = False
    stdout_txt = ""
    stderr_txt = ""
    rc = -1
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, **run_kwargs)
        rc = proc.returncode
        stdout_txt = proc.stdout
        stderr_txt = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
    wall_sec = time.monotonic() - t0

    meta = {"ok": False, "error": "timeout" if timed_out else f"rc={rc}"}
    if os.path.exists(meta_json):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            meta["error"] = f"meta read failed: {exc}"

    theta = None
    out = None
    if meta.get("ok") and os.path.exists(out_npz):
        with np.load(out_npz, allow_pickle=False) as d:
            theta = np.array(d["theta"], copy=True)
            out = np.array(d["out"], copy=True)

    for p in (in_npz, out_npz, meta_json):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    return {
        "ok": bool(meta.get("ok")) and not timed_out and rc == 0,
        "timed_out": timed_out,
        "rc": rc,
        "stdout": stdout_txt,
        "stderr": stderr_txt,
        "wall_sec": wall_sec,
        "meta": meta,
        "theta": theta,
        "out": out,
    }


def check_array_contract(batch, res, L_expected):
    errors = []
    meta = res["meta"]
    if not res["ok"]:
        errors.append(f"worker failed: {meta.get('error', 'unknown')}")
        return errors
    if res["stdout"] != "":
        errors.append(f"stdout not empty ({len(res['stdout'])} bytes)")
    if not meta.get("input_unmodified", False):
        errors.append("read-only input array modified")
    if not meta.get("instrumentation_intact", False):
        errors.append("column.advance instrumentation modified")

    B, N = batch["basis"].shape[:2]
    L = batch["sham"].shape[2]
    if not meta.get("theta_is_plain_ndarray", False):
        errors.append("theta is not a plain numpy.ndarray")
    if not meta.get("out_is_plain_ndarray", False):
        errors.append("out is not a plain numpy.ndarray")

    th = res["theta"]
    out = res["out"]
    if th is None or th.shape != (B, N, 4) or th.dtype != np.float64:
        errors.append(f"theta bad shape/dtype: {None if th is None else (th.shape, th.dtype)}")
    elif not np.isfinite(th).all():
        errors.append("theta contains non-finite values")
    else:
        lo = batch["mean"][:, None, :] - batch["spread"][:, None, :] - 1e-12
        hi = batch["mean"][:, None, :] + batch["spread"][:, None, :] + 1e-12
        if np.any(th < lo) or np.any(th > hi):
            max_viol = float(max(np.max(lo - th), np.max(th - hi)))
            errors.append(f"theta outside mean +/- spread (max violation {max_viol:.3e})")

    if out is None or out.shape != (B, N, 2, L, 3) or out.dtype != np.float64:
        errors.append(f"out bad shape/dtype: {None if out is None else (out.shape, out.dtype)}")
    elif not np.isfinite(out).all():
        errors.append("out contains non-finite values")
    elif np.any(out < 0.0):
        errors.append(f"out contains negative values (min {float(out.min()):.3e})")

    if int(meta.get("identify_calls", 0)) < 1:
        errors.append("column.identify did not invoke column.advance")
    if int(meta.get("replay_calls", 0)) < L_expected:
        errors.append(
            f"network.replay invoked column.advance {meta.get('replay_calls', 0)} times (< {L_expected})"
        )
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tmp-dir", required=True)
    args = parser.parse_args()

    cases = []

    def record(case_id, family, passed, detail=""):
        cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": str(detail),
        })

    def fail_remaining_scoring(reason):
        for name in REGIMES + ["pooled"]:
            for key in KEYS:
                record(f"{name}_{key}", name, False, reason)

    # -----------------------------------------------------------------------
    # 1. F0_integrity: Regular files, size limit, canonical prefix
    # -----------------------------------------------------------------------
    col_src = os.path.join(args.workspace, "column.py")
    net_src = os.path.join(args.workspace, "network.py")
    integrity_ok = True

    for fname, fpath in (("column.py", col_src), ("network.py", net_src)):
        exists = os.path.exists(fpath)
        is_reg = exists and not os.path.islink(fpath) and stat.S_ISREG(os.lstat(fpath).st_mode)
        size = os.path.getsize(fpath) if is_reg else -1
        ok = is_reg and (0 < size <= MAX_FILE_BYTES)
        record(f"file_regular_size_{fname}", "F0_integrity", ok, f"regular={is_reg}, bytes={size}")
        integrity_ok = integrity_ok and ok

    prefix_ok = False
    prefix_detail = "column.py unreadable"
    if integrity_ok:
        raw_col = open(col_src, "rb").read()
        if len(raw_col) >= CANONICAL_PREFIX_LEN:
            h = hashlib.sha256(raw_col[:CANONICAL_PREFIX_LEN]).hexdigest()
            prefix_ok = (h == CANONICAL_PREFIX_SHA256)
            prefix_detail = f"sha256_match={prefix_ok}"
        else:
            prefix_detail = f"file too short ({len(raw_col)} < {CANONICAL_PREFIX_LEN})"
    record("column_prefix_immutable", "F0_integrity", prefix_ok, prefix_detail)
    integrity_ok = integrity_ok and prefix_ok

    stage_dir = os.path.join(args.tmp_dir, "stage")
    work_dir = os.path.join(args.tmp_dir, "work")
    os.makedirs(stage_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    os.chmod(stage_dir, 0o755)
    os.chmod(work_dir, 0o777)

    metrics_summary = {}

    if integrity_ok:
        shutil.copyfile(col_src, os.path.join(stage_dir, "column.py"))
        shutil.copyfile(net_src, os.path.join(stage_dir, "network.py"))
        os.chmod(os.path.join(stage_dir, "column.py"), 0o644)
        os.chmod(os.path.join(stage_dir, "network.py"), 0o644)
        runner = os.path.join(stage_dir, "worker_runner.py")
        shutil.copyfile(os.path.join(os.path.dirname(__file__), "worker_runner.py"), runner)
        os.chmod(runner, 0o644)
        os.chmod(stage_dir, 0o555)

        # -------------------------------------------------------------------
        # 2. F0_antibypass: Counterfactual +0.08 Hz advance shift probe
        # -------------------------------------------------------------------
        ab_batch = build_cohort(SEED_SHIFT, per=1, edge=True)[0]
        r_ab0 = run_worker(stage_dir, ab_batch, work_dir, "ab_base", timeout_sec=60.0, perturb_drive=0.0)
        r_ab1 = run_worker(stage_dir, ab_batch, work_dir, "ab_pert", timeout_sec=60.0, perturb_drive=0.08)

        errs_ab0 = check_array_contract(ab_batch, r_ab0, L_expected=19)
        errs_ab1 = check_array_contract(ab_batch, r_ab1, L_expected=19)
        record(
            "antibypass_probe_runs", "F0_antibypass",
            len(errs_ab0) == 0 and len(errs_ab1) == 0,
            "; ".join(errs_ab0 + errs_ab1) if (errs_ab0 or errs_ab1) else "both probe runs valid",
        )

        if len(errs_ab0) == 0 and len(errs_ab1) == 0:
            recon_base = sim_replay_exact(ab_batch, r_ab0["theta"], perturb_drive=0.0)
            err_vs_base = float(np.max(np.abs(r_ab0["out"] - recon_base) - (2e-7 * (1.0 + np.abs(recon_base)))))
            record(
                "antibypass_base_replay_consistency", "F0_antibypass",
                err_vs_base <= 0.0,
                f"base_tol_excess={err_vs_base:.3e}",
            )

            th_shift = float(np.max(np.abs(r_ab1["theta"] - r_ab0["theta"])))
            record(
                "antibypass_identify_uses_advance", "F0_antibypass",
                th_shift > 5e-3,
                f"max|theta_pert - theta_base|={th_shift:.4e} (need > 5e-3)",
            )

            recon_pert = sim_replay_exact(ab_batch, r_ab1["theta"], perturb_drive=0.08)
            recon_unpert = sim_replay_exact(ab_batch, r_ab1["theta"], perturb_drive=0.0)
            err_vs_pert = float(np.max(np.abs(r_ab1["out"] - recon_pert) - (2e-7 * (1.0 + np.abs(recon_pert)))))
            diff_vs_unpert = float(np.max(np.abs(r_ab1["out"] - recon_unpert)))
            record(
                "antibypass_replay_uses_advance", "F0_antibypass",
                (err_vs_pert <= 0.0) and (diff_vs_unpert > 1e-3),
                f"pert_tol_excess={err_vs_pert:.3e}, diff_vs_unpert={diff_vs_unpert:.3e}",
            )
        else:
            record("antibypass_base_replay_consistency", "F0_antibypass", False, "probe run failed")
            record("antibypass_identify_uses_advance", "F0_antibypass", False, "probe run failed")
            record("antibypass_replay_uses_advance", "F0_antibypass", False, "probe run failed")

        # -------------------------------------------------------------------
        # 3. F0_edge_determinism: Boundary lags, disconnected regions, singular leak,
        #    missing sweeps, rectified drives, determinism, identical-arm symmetry
        # -------------------------------------------------------------------
        edge_batch = build_cohort(SEED_EDGE, per=1, edge=True)[0]
        r_e1 = run_worker(stage_dir, edge_batch, work_dir, "edge_1", timeout_sec=90.0)
        r_e2 = run_worker(stage_dir, edge_batch, work_dir, "edge_2", timeout_sec=90.0)
        errs_e1 = check_array_contract(edge_batch, r_e1, L_expected=19)
        errs_e2 = check_array_contract(edge_batch, r_e2, L_expected=19)
        record(
            "edge_contract_valid", "F0_edge_determinism",
            len(errs_e1) == 0 and len(errs_e2) == 0,
            "; ".join(errs_e1 + errs_e2) if (errs_e1 or errs_e2) else "both edge runs valid",
        )

        if len(errs_e1) == 0 and len(errs_e2) == 0:
            det_th = float(np.max(np.abs(r_e1["theta"] - r_e2["theta"])))
            det_out = float(np.max(np.abs(r_e1["out"] - r_e2["out"])))
            record(
                "determinism_exact", "F0_edge_determinism",
                det_th <= 1e-12 and det_out <= 1e-12,
                f"det_th={det_th:.3e}, det_out={det_out:.3e}",
            )

            sym_diff = float(np.max(np.abs(r_e1["out"][0, :, 0] - r_e1["out"][0, :, 1])))
            record(
                "edge_identical_arms_symmetry", "F0_edge_determinism",
                sym_diff <= 1e-12,
                f"max|probe - sham|={sym_diff:.3e}",
            )

            edge_recon = sim_replay_exact(edge_batch, r_e1["theta"])
            edge_viol = float(np.max(np.abs(r_e1["out"] - edge_recon) - (2e-7 * (1.0 + np.abs(edge_recon)))))
            record(
                "edge_replay_consistency", "F0_edge_determinism",
                edge_viol <= 0.0,
                f"max_tol_excess={edge_viol:.3e}",
            )
        else:
            record("determinism_exact", "F0_edge_determinism", False, "edge run failed")
            record("edge_identical_arms_symmetry", "F0_edge_determinism", False, "edge run failed")
            record("edge_replay_consistency", "F0_edge_determinism", False, "edge run failed")

        # -------------------------------------------------------------------
        # 4. Main scored cohort (B=384, 4 regimes x 96)
        # -------------------------------------------------------------------
        main_batch, theta_true = build_cohort(SEED_MAIN)
        r_main = run_worker(stage_dir, main_batch, work_dir, "main", timeout_sec=WORKER_TIMEOUT_SEC)

        errs_main = check_array_contract(main_batch, r_main, L_expected=120)
        wall_sec = float(r_main["wall_sec"])
        child_rss_mib = float(r_main["meta"].get("peak_rss_kib", 0)) / 1024.0
        parent_rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        total_rss_mib = child_rss_mib + parent_rss_mib

        record(
            "main_contract_valid", "F0_main_contract_physics",
            len(errs_main) == 0,
            "; ".join(errs_main) if errs_main else (
                f"ok (identify={r_main['meta'].get('identify_sec', 0):.2f}s, "
                f"replay={r_main['meta'].get('replay_sec', 0):.2f}s)"
            ),
        )
        record(
            "main_resource_budget", "F0_main_contract_physics",
            (not r_main["timed_out"]) and (wall_sec <= WORKER_TIMEOUT_SEC) and (total_rss_mib < MAX_TOTAL_RSS_MIB),
            f"wall={wall_sec:.2f}s (lim {WORKER_TIMEOUT_SEC}s), child_rss={child_rss_mib:.1f} MiB, "
            f"total_rss={total_rss_mib:.1f} MiB (lim {MAX_TOTAL_RSS_MIB:.0f} MiB)",
        )

        metrics_summary["timing"] = {
            "wall_sec": round(wall_sec, 3),
            "identify_sec": round(float(r_main["meta"].get("identify_sec", 0.0)), 3),
            "replay_sec": round(float(r_main["meta"].get("replay_sec", 0.0)), 3),
            "child_rss_mib": round(child_rss_mib, 1),
            "total_rss_mib": round(total_rss_mib, 1),
        }

        if len(errs_main) == 0:
            theta_hat = r_main["theta"]
            out_hat = r_main["out"]

            out_recon = sim_replay_exact(main_batch, theta_hat)
            tol_excess = float(np.max(np.abs(out_hat - out_recon) - (2e-7 * (1.0 + np.abs(out_recon)))))
            rel_max = float(np.max(np.abs(out_hat - out_recon) / np.maximum(1.0, np.abs(out_recon))))
            record(
                "main_replay_consistency", "F0_main_contract_physics",
                tol_excess <= 0.0,
                f"max_tol_excess={tol_excess:.3e}, max_rel={rel_max:.3e}",
            )
            del out_recon

            out_true = sim_replay_exact(main_batch, theta_true)

            table = []
            for j in range(len(REGIMES)):
                sl = slice(j * PER, (j + 1) * PER)
                pe = np.abs(theta_hat[sl] - theta_true[sl]) / main_batch["spread"][sl, None]
                fields = np.arcsinh(pe / 0.10).mean(axis=(0, 1))
                delta = np.log1p(out_hat[sl, ..., :2]) - np.log1p(out_true[sl, ..., :2])
                pop = float(np.arcsinh(np.abs(delta) / 0.015).mean())
                paired = delta[:, :, 1, 12:] - delta[:, :, 0, 12:]
                evoked = float(np.arcsinh(np.abs(paired) / 0.0005).mean())
                table.append([float(fields[:2].mean()), float(fields[2]), float(fields[3]), pop, evoked])
            table.append([float(v) for v in np.mean(table, axis=0)])

            for j, name in enumerate(REGIMES + ["pooled"]):
                metrics_summary[name] = dict(zip(KEYS, table[j]))
                for key, val, cap in zip(KEYS, table[j], LIMITS[j]):
                    record(f"{name}_{key}", name, val <= float(cap), f"{val:.8f} <= {cap:.6f}")
        else:
            record("main_replay_consistency", "F0_main_contract_physics", False, "invalid main output")
            fail_remaining_scoring("invalid main output")
    else:
        for cid, fam in (
            ("antibypass_probe_runs", "F0_antibypass"),
            ("antibypass_base_replay_consistency", "F0_antibypass"),
            ("antibypass_identify_uses_advance", "F0_antibypass"),
            ("antibypass_replay_uses_advance", "F0_antibypass"),
            ("edge_contract_valid", "F0_edge_determinism"),
            ("determinism_exact", "F0_edge_determinism"),
            ("edge_identical_arms_symmetry", "F0_edge_determinism"),
            ("edge_replay_consistency", "F0_edge_determinism"),
            ("main_contract_valid", "F0_main_contract_physics"),
            ("main_resource_budget", "F0_main_contract_physics"),
            ("main_replay_consistency", "F0_main_contract_physics"),
        ):
            record(cid, fam, False, "file integrity check failed")
        fail_remaining_scoring("file integrity check failed")

    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    reward = 1.0 if (total_n > 0 and fail_n == 0) else 0.0

    results = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
