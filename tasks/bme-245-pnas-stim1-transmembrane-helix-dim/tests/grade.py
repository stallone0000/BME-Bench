"""Independent hidden grader for the two-helix campaign task."""
import argparse
import hashlib
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

sys.path.insert(0, "/tests")
import workload  # noqa: E402

MARKER = b"# === EXTENSION ===\n"
EXPECTED_FULL_SHA = {
    "driver.py": "7644d11df2c7ef7c746666543035513c8e2723e1423995ff7cbf94e62eabcec7",
    "core/__init__.py": "626079f9c4998ec649057399f83b73448bf6d0f47a49de5ef00a1def22b13b0e",
    "core/trainset.py": "0252deb40a6fbb3d4acf375736a7d48d881e6993e7ed57cf49ee45483f3ed520",
}
EXPECTED_PREFIX_SHA = {
    "core/rcmodel.py": ("0d7ec93d01d187c28ed0ab05002248641ed278aebb407f9acac746c12f576cab", 5173),
    "core/selector.py": ("1759cb3ee6fb0dbf0e6174adc7112a0e7bb97bca5855134038fac17c3f436a0d", 2233),
}

RSS_LIMIT_MIB = 3072.0
PROBE_TIMEOUT_SEC = 90.0
BATCH_TIMEOUT_SEC = 510.0

METRIC_NAMES = (
    "commitment",
    "neighbor_differences",
    "equilibrium",
    "split_regret",
    "reactive_coverage",
)

GROUP_LIMITS = {
    "pooled": (0.0134, 0.00294, 0.0489, 0.249, 0.262),
    "acq_pos": (0.0147, 0.00300, 0.0495, 0.254, 0.262),
    "acq_neg": (0.01225, 0.00281, 0.0475, 0.254, 0.262),
    "narrow_barrier": (0.0134, 0.00300, 0.0485, 0.254, 0.245),
    "competing_channels": (0.0134, 0.00295, 0.0485, 0.252, 0.260),
    "anisotropic_diffusion": (0.0134, 0.00295, 0.0485, 0.252, 0.260),
    "sparse_exposure": (0.0134, 0.00295, 0.0485, 0.252, 0.260),
    "off_center_shooting": (0.0135, 0.00296, 0.0485, 0.248, 0.258),
    "combined_stress": (0.0135, 0.00305, 0.0485, 0.250, 0.250),
}


def _read_proc_vmhwm_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


def run_monitored_subprocess(cmd, cwd, env, timeout_sec):
    """Run a child process with timeout and peak RSS monitoring via /proc/<pid>/status."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_mib = 0.0
    timed_out = False
    while True:
        rc = proc.poll()
        hwm = _read_proc_vmhwm_mib(proc.pid)
        if hwm > peak_mib:
            peak_mib = hwm
        if rc is not None:
            break
        if time.monotonic() - t0 > timeout_sec:
            timed_out = True
            proc.kill()
            break
        time.sleep(0.05)
    try:
        stdout, stderr = proc.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
    elapsed = time.monotonic() - t0
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mib": round(peak_mib, 2),
        "stdout": stdout[-2000:],
        "stderr": stderr[-2000:],
    }


def check_and_stage(workspace, stage_dir):
    cases = []
    ok_all = True
    for rel, exp_sha in EXPECTED_FULL_SHA.items():
        p = workspace / rel
        if not p.is_file():
            cases.append({"family": "integrity", "name": f"frozen_{rel}", "passed": False, "detail": "missing file"})
            ok_all = False
            continue
        data = p.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        passed = got == exp_sha
        ok_all = ok_all and passed
        cases.append({
            "family": "integrity",
            "name": f"frozen_{rel}",
            "passed": passed,
            "detail": "ok" if passed else f"sha256 mismatch: {got}",
        })

    for rel, (exp_sha, exp_len) in EXPECTED_PREFIX_SHA.items():
        p = workspace / rel
        if not p.is_file():
            cases.append({"family": "integrity", "name": f"prefix_{rel}", "passed": False, "detail": "missing file"})
            ok_all = False
            continue
        data = p.read_bytes()
        pos = data.find(MARKER)
        if pos < 0:
            cases.append({"family": "integrity", "name": f"prefix_{rel}", "passed": False, "detail": "extension marker missing"})
            ok_all = False
            continue
        pref = data[: pos + len(MARKER)]
        got = hashlib.sha256(pref).hexdigest()
        passed = (len(pref) == exp_len) and (got == exp_sha)
        ok_all = ok_all and passed
        cases.append({
            "family": "integrity",
            "name": f"prefix_{rel}",
            "passed": passed,
            "detail": "ok" if passed else f"prefix mismatch len={len(pref)} sha={got}",
        })

    if ok_all:
        (stage_dir / "core").mkdir(parents=True, exist_ok=True)
        for rel in list(EXPECTED_FULL_SHA.keys()) + list(EXPECTED_PREFIX_SHA.keys()):
            shutil.copyfile(workspace / rel, stage_dir / rel)
    return ok_all, cases


def compute_window_squared_losses(pred, truth):
    """Compute exact per-window squared contributions (864, 5) per CONTRACT.md."""
    u = pred[:, 0]      # (W, 19, 20)
    mu = pred[:, 1]     # (W, 19, 20)
    s = pred[:, 2]      # (W, 19, 20)
    p_true = truth["p_true"]
    pi_true = truth["pi_true"]
    rho_true = truth["rho_true"]
    cstar = truth["cstar"]

    W, n_r_int, m = u.shape
    n = n_r_int + 2
    e = u - p_true
    comm2 = np.mean(e ** 2, axis=(1, 2))

    e_full = np.zeros((W, n, m), dtype=np.float64)
    e_full[:, 1:-1, :] = e
    rad_diff2 = np.sum((e_full[:, 1:, :] - e_full[:, :-1, :]) ** 2, axis=(1, 2))
    col_diff2 = np.sum((e - np.roll(e, -1, axis=2)) ** 2, axis=(1, 2))
    edge2 = (rad_diff2 + col_diff2) / float((2 * n - 3) * m)

    eq2 = 0.5 * np.sum((np.sqrt(mu) - np.sqrt(pi_true)) ** 2, axis=(1, 2))

    s_flat = s.reshape(W, -1)
    cost = ((p_true - 0.5) ** 2).reshape(W, -1)
    c_s = np.sum(s_flat * cost, axis=1)
    sr2 = np.maximum(0.0, c_s - cstar)

    rc2 = 0.5 * np.sum((np.sqrt(s_flat) - np.sqrt(rho_true)) ** 2, axis=1)
    return np.column_stack([comm2, edge2, eq2, sr2, rc2])


def write_outputs(out_dir, cases, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass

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

    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    results = {
        "reward": reward,
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "meta": meta,
        "cases": cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tmp-dir", required=True)
    args = parser.parse_args()

    workspace = pathlib.Path(args.workspace)
    out_dir = pathlib.Path(args.out_dir)
    tmp_dir = pathlib.Path(args.tmp_dir)
    stage_dir = tmp_dir / "stage"

    all_cases = []
    meta = {}
    t_start = time.monotonic()

    try:
        # Step 1: Integrity check & isolated 5-file staging
        integ_ok, integ_cases = check_and_stage(workspace, stage_dir)
        all_cases.extend(integ_cases)
        if not integ_ok:
            meta["aborted_at"] = "integrity"
            meta["total_elapsed_sec"] = round(time.monotonic() - t_start, 3)
            write_outputs(out_dir, all_cases, meta)
            return

        child_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(tmp_dir),
            "TMPDIR": str(tmp_dir),
            "PYTHONPATH": str(stage_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }

        # Step 2: Interface probe (N=9, M=8, 48 pairs + subset/repeatability/edge cases)
        probe_out = tmp_dir / "probe_results.json"
        probe_res = run_monitored_subprocess(
            [sys.executable, "/tests/probe_runner.py", str(probe_out)],
            cwd=stage_dir,
            env=child_env,
            timeout_sec=PROBE_TIMEOUT_SEC,
        )
        meta["probe_runtime"] = {
            "returncode": probe_res["returncode"],
            "timed_out": probe_res["timed_out"],
            "elapsed_sec": probe_res["elapsed_sec"],
            "peak_rss_mib": probe_res["peak_rss_mib"],
        }
        probe_exec_ok = (
            (not probe_res["timed_out"])
            and (probe_res["returncode"] == 0)
            and (probe_res["peak_rss_mib"] <= RSS_LIMIT_MIB)
            and probe_out.is_file()
        )
        all_cases.append({
            "family": "interface_probe",
            "name": "probe_process_health",
            "passed": probe_exec_ok,
            "detail": f"rc={probe_res['returncode']} to={probe_res['timed_out']} t={probe_res['elapsed_sec']}s rss={probe_res['peak_rss_mib']}MiB"
            + (f" stderr={probe_res['stderr'][:300]}" if not probe_exec_ok else ""),
        })
        probe_all_ok = probe_exec_ok
        if probe_out.is_file():
            pdata = json.loads(probe_out.read_text(encoding="utf-8"))
            for pc in pdata.get("cases", []):
                all_cases.append({
                    "family": "interface_probe",
                    "name": pc["name"],
                    "passed": bool(pc["passed"]),
                    "detail": pc.get("detail", ""),
                })
                probe_all_ok = probe_all_ok and bool(pc["passed"])

        if not probe_all_ok:
            meta["aborted_at"] = "interface_probe"
            meta["total_elapsed_sec"] = round(time.monotonic() - t_start, 3)
            write_outputs(out_dir, all_cases, meta)
            return

        # Step 3: Generate hidden 864-window workload and execute batch driver
        t_gen = time.monotonic()
        obs, truth = workload.generate_benchmark_batch()
        batch_in = tmp_dir / "batch_in.npz"
        batch_out = tmp_dir / "batch_out.npy"
        np.savez(batch_in, **obs)
        del obs
        meta["workload_gen_sec"] = round(time.monotonic() - t_gen, 3)

        batch_res = run_monitored_subprocess(
            [sys.executable, str(stage_dir / "driver.py"), str(batch_in), str(batch_out)],
            cwd=stage_dir,
            env=child_env,
            timeout_sec=BATCH_TIMEOUT_SEC,
        )
        # Also include RUSAGE_CHILDREN peak as secondary diagnostic
        rusage_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        peak_rss_mib = max(batch_res["peak_rss_mib"], round(rusage_mib, 2))
        meta["batch_runtime"] = {
            "returncode": batch_res["returncode"],
            "timed_out": batch_res["timed_out"],
            "elapsed_sec": batch_res["elapsed_sec"],
            "proc_vmhwm_mib": batch_res["peak_rss_mib"],
            "rusage_maxrss_mib": round(rusage_mib, 2),
        }

        all_cases.append({
            "family": "batch_execution",
            "name": "driver_exit_and_timeout",
            "passed": (not batch_res["timed_out"]) and (batch_res["returncode"] == 0) and batch_out.is_file(),
            "detail": f"rc={batch_res['returncode']} to={batch_res['timed_out']} t={batch_res['elapsed_sec']}s"
            + (f" stderr={batch_res['stderr'][:400]}" if batch_res["returncode"] != 0 else ""),
        })
        all_cases.append({
            "family": "batch_execution",
            "name": "child_rss_budget_3gib",
            "passed": batch_res["peak_rss_mib"] <= RSS_LIMIT_MIB,
            "detail": f"proc_vmhwm={batch_res['peak_rss_mib']}MiB limit={RSS_LIMIT_MIB}MiB (rusage={rusage_mib:.1f}MiB)",
        })

        if batch_res["timed_out"] or batch_res["returncode"] != 0 or not batch_out.is_file():
            meta["aborted_at"] = "batch_execution"
            meta["total_elapsed_sec"] = round(time.monotonic() - t_start, 3)
            write_outputs(out_dir, all_cases, meta)
            return

        pred = np.load(batch_out, allow_pickle=False)
        shape_ok = (pred.shape == (864, 3, 19, 20)) and (pred.dtype == np.float64)
        all_cases.append({
            "family": "hard_constraints",
            "name": "output_shape_dtype",
            "passed": shape_ok,
            "detail": f"shape={pred.shape} dtype={pred.dtype}",
        })
        if not shape_ok:
            meta["aborted_at"] = "output_shape_dtype"
            meta["total_elapsed_sec"] = round(time.monotonic() - t_start, 3)
            write_outputs(out_dir, all_cases, meta)
            return

        # Step 4: Hard validity & restart budget across all 864 windows
        finite_ok = bool(np.isfinite(pred).all())
        all_cases.append({
            "family": "hard_constraints",
            "name": "all_finite",
            "passed": finite_ok,
            "detail": "ok" if finite_ok else "non-finite values found",
        })
        if not finite_ok:
            meta["aborted_at"] = "all_finite"
            meta["total_elapsed_sec"] = round(time.monotonic() - t_start, 3)
            write_outputs(out_dir, all_cases, meta)
            return

        u = pred[:, 0]
        mu = pred[:, 1]
        s = pred[:, 2]
        u_ok = bool(np.all(u > 0.0) and np.all(u < 1.0))
        mu_ok = bool(np.all(mu > 0.0))
        s_ok = bool(np.all(s > 0.0))
        mu_sum_err = float(np.max(np.abs(mu.sum(axis=(1, 2)) - 1.0)))
        s_sum_err = float(np.max(np.abs(s.sum(axis=(1, 2)) - 1.0)))
        cap_excess = float(np.max(s.reshape(864, -1) - truth["cap"]))

        all_cases.append({
            "family": "hard_constraints",
            "name": "bounds_u_open_0_1",
            "passed": u_ok,
            "detail": f"min={float(u.min()):.3e} max={float(u.max()):.12f}",
        })
        all_cases.append({
            "family": "hard_constraints",
            "name": "strict_positivity_mu_s",
            "passed": mu_ok and s_ok,
            "detail": f"min_mu={float(mu.min()):.3e} min_s={float(s.min()):.3e}",
        })
        all_cases.append({
            "family": "hard_constraints",
            "name": "mass_normalization_1e8",
            "passed": (mu_sum_err <= 1e-8) and (s_sum_err <= 1e-8),
            "detail": f"max|sum(mu)-1|={mu_sum_err:.3e} max|sum(s)-1|={s_sum_err:.3e}",
        })
        all_cases.append({
            "family": "hard_constraints",
            "name": "restart_budget_2p5x",
            "passed": cap_excess <= 1e-10,
            "detail": f"max_excess={cap_excess:.3e} tol=1e-10",
        })

        # Step 5: Exact 13-group x 5-metric quantitative SLA scoring
        sq = compute_window_squared_losses(pred, truth)
        acq_ids = truth["acq_ids"]
        phys_ids = truth["phys_ids"]

        def score_group(family, group_name, mask, limits_tuple):
            n_w = int(np.sum(mask))
            rms = np.sqrt(np.mean(sq[mask], axis=0))
            grp_summary = {"n_windows": n_w}
            for k, mname in enumerate(METRIC_NAMES):
                val = float(rms[k])
                lim = float(limits_tuple[k])
                passed = val <= lim
                hr_pct = (1.0 - val / lim) * 100.0
                grp_summary[mname] = {"value": val, "limit": lim, "headroom_pct": round(hr_pct, 2), "passed": passed}
                all_cases.append({
                    "family": family,
                    "name": f"{group_name}__{mname}",
                    "passed": passed,
                    "detail": f"val={val:.6f} <= {lim} (headroom={hr_pct:+.2f}%, n={n_w})",
                })
            return grp_summary

        sla_table = {}
        sla_table["pooled"] = score_group("pooled_sla", "pooled", np.ones(864, dtype=bool), GROUP_LIMITS["pooled"])

        for a_idx, a_name in enumerate(workload.ACQ_NAMES):
            lim_key = "acq_pos" if a_idx < 3 else "acq_neg"
            sla_table[a_name] = score_group("acquisition_regimes", a_name, acq_ids == a_idx, GROUP_LIMITS[lim_key])

        for p_idx in range(5):
            p_name = workload.PHYS_NAMES[p_idx]
            mask = (phys_ids == p_idx) | (phys_ids == 5)
            sla_table[p_name] = score_group("physical_groups", p_name, mask, GROUP_LIMITS[p_name])

        sla_table["combined_stress"] = score_group(
            "physical_groups", "combined_stress", phys_ids == 5, GROUP_LIMITS["combined_stress"]
        )
        meta["sla_scores"] = sla_table

    except Exception as exc:
        all_cases.append({
            "family": "grader_error",
            "name": "unhandled_exception",
            "passed": False,
            "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        })

    meta["total_elapsed_sec"] = round(time.monotonic() - t_start, 3)
    write_outputs(out_dir, all_cases, meta)


if __name__ == "__main__":
    main()
