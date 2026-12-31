"""Independent blind verifier for the two-helix cylindrical campaign benchmark."""
import hashlib
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np

from physics_gen import REGIME_SPECS, generate_window, generate_full_suite

WORKSPACE = pathlib.Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
TESTS_DIR = pathlib.Path(__file__).resolve().parent
LOGS_DIR = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
PROBE_TIMEOUT_SEC = 90.0
BATCH_TIMEOUT_SEC = 510.0

LIMITS_POOLED = {
    "commitment": 0.0134,
    "neighbor_diff": 0.00294,
    "equilibrium": 0.0489,
    "split_regret": 0.249,
    "reactive_coverage": 0.262,
}
LIMITS_FPOS = {
    "commitment": 0.0147,
    "neighbor_diff": 0.003,
    "equilibrium": 0.0495,
    "split_regret": 0.254,
    "reactive_coverage": 0.262,
}
LIMITS_FNEG = {
    "commitment": 0.01225,
    "neighbor_diff": 0.00281,
    "equilibrium": 0.0475,
    "split_regret": 0.254,
    "reactive_coverage": 0.262,
}

# In setting_id order, with the metric order defined by LIMITS_POOLED.
PHYSICAL_LIMITS = {
    "narrow_barrier": dict(zip(LIMITS_POOLED, (0.0134, 0.003, 0.0485, 0.254, 0.245), strict=True)),
    "competing_channels": dict(zip(LIMITS_POOLED, (0.0134, 0.00295, 0.0485, 0.252, 0.26), strict=True)),
    "anisotropic_diffusion": dict(zip(LIMITS_POOLED, (0.0134, 0.00295, 0.0485, 0.252, 0.26), strict=True)),
    "sparse_exposure": dict(zip(LIMITS_POOLED, (0.0134, 0.00295, 0.0485, 0.252, 0.26), strict=True)),
    "off_center_shooting": dict(zip(LIMITS_POOLED, (0.0135, 0.00296, 0.0485, 0.248, 0.258), strict=True)),
    "combined_stress": dict(zip(LIMITS_POOLED, (0.0135, 0.00305, 0.0485, 0.25, 0.25), strict=True)),
}


def run_child_monitored(cmd, cwd, env, timeout_sec):
    """Run a child process in its own session, enforcing timeout and reading exact ru_maxrss."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    status = 0
    rusage = None
    deadline = t0 + timeout_sec
    while True:
        pid, st, ru = os.wait4(proc.pid, os.WNOHANG)
        if pid == proc.pid:
            status = st
            rusage = ru
            break
        if time.monotonic() > deadline:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status, rusage = os.wait4(proc.pid, 0)
            break
        time.sleep(0.05)

    elapsed = time.monotonic() - t0
    stdout = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()

    if os.WIFEXITED(status):
        rc = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        rc = -os.WTERMSIG(status)
    else:
        rc = -1

    # On Linux ru_maxrss is in KiB
    rss_bytes = int(rusage.ru_maxrss) * 1024 if rusage is not None else 0
    return {
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "rss_bytes": rss_bytes,
        "stdout": stdout[-2000:],
        "stderr": stderr[-2000:],
    }


def check_integrity_and_stage(staged_dir):
    manifest = json.loads((TESTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    cases = []
    marker = b"# === EXTENSION ===\n"
    all_ok = True

    for rel, expected_sha in manifest["full_files"].items():
        src = WORKSPACE / rel
        if not src.is_file():
            cases.append({"name": f"frozen_file_{rel}", "family": "integrity_and_staging", "passed": False, "detail": "missing"})
            all_ok = False
            continue
        data = src.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        ok = got == expected_sha
        cases.append({
            "name": f"frozen_file_{rel}",
            "family": "integrity_and_staging",
            "passed": ok,
            "detail": "ok" if ok else f"sha256 mismatch: {got[:12]} != {expected_sha[:12]}",
        })
        if not ok:
            all_ok = False
        dst = staged_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    for rel, spec in manifest["prefix_files"].items():
        src = WORKSPACE / rel
        if not src.is_file():
            cases.append({"name": f"prefix_{rel}", "family": "integrity_and_staging", "passed": False, "detail": "missing"})
            all_ok = False
            continue
        data = src.read_bytes()
        plen = int(spec["prefix_len"])
        ok = (
            len(data) >= plen
            and data[:plen].endswith(marker)
            and hashlib.sha256(data[:plen]).hexdigest() == spec["prefix_sha256"]
        )
        cases.append({
            "name": f"prefix_{rel}",
            "family": "integrity_and_staging",
            "passed": ok,
            "detail": "ok" if ok else "prefix before extension marker modified",
        })
        if not ok:
            all_ok = False
        dst = staged_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    return all_ok, cases


def make_clean_env(staged_dir):
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": str(staged_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "HOME": str(staged_dir),
    }
    return env


def score_predictions(preds, truth):
    """Compute exact per-window squared contributions and validity/budget violations."""
    n_win = preds.shape[0]
    N_int, M = preds.shape[2], preds.shape[3]
    N = N_int + 2
    n_edges = (2 * N - 3) * M

    bad_validity = 0
    bad_budget = 0
    max_budget_excess = 0.0
    validity_examples = []

    sq_comm = np.empty(n_win, dtype=np.float64)
    sq_edge = np.empty(n_win, dtype=np.float64)
    sq_eq = np.empty(n_win, dtype=np.float64)
    sq_sr = np.empty(n_win, dtype=np.float64)
    sq_hc = np.empty(n_win, dtype=np.float64)

    p_true = truth["p_int"]
    pi_true = truth["pi"]
    rho_true = truth["rho"]
    cap_true = truth["cap"]
    cstar_true = truth["c_star"]

    for w in range(n_win):
        u = preds[w, 0]
        mu = preds[w, 1]
        s = preds[w, 2]
        valid = (
            np.isfinite(u).all()
            and np.isfinite(mu).all()
            and np.isfinite(s).all()
            and (u > 0.0).all()
            and (u < 1.0).all()
            and (mu > 0.0).all()
            and (s > 0.0).all()
            and abs(float(mu.sum()) - 1.0) <= 1e-8
            and abs(float(s.sum()) - 1.0) <= 1e-8
        )
        if not valid:
            bad_validity += 1
            if len(validity_examples) < 3:
                validity_examples.append(f"win {w}: u=[{np.nanmin(u):.3g},{np.nanmax(u):.3g}] sum_mu={np.nansum(mu):.6g} sum_s={np.nansum(s):.6g}")
            sq_comm[w] = sq_edge[w] = sq_eq[w] = sq_sr[w] = sq_hc[w] = np.nan
            continue

        s_flat = s.ravel()
        excess = float(np.max(s_flat - cap_true[w]))
        if excess > max_budget_excess:
            max_budget_excess = excess
        if excess > 1e-10:
            bad_budget += 1

        # Commitment MSE
        diff = u - p_true[w]
        sq_comm[w] = float(np.mean(diff * diff))

        # Neighbor differences on E (radial including boundaries + interior periodic lateral)
        e_full = np.zeros((N, M), dtype=np.float64)
        e_full[1:-1, :] = diff
        dr = e_full[1:, :] - e_full[:-1, :]
        dc = diff - np.roll(diff, -1, axis=1)
        sq_edge[w] = float((np.sum(dr * dr) + np.sum(dc * dc)) / n_edges)

        # Equilibrium Hellinger^2
        d_eq = np.sqrt(mu) - np.sqrt(pi_true[w])
        sq_eq[w] = 0.5 * float(np.sum(d_eq * d_eq))

        # Split regret contribution: max(0, C(s) - C*)
        d2 = (p_true[w].ravel() - 0.5) ** 2
        c_s = float(np.dot(s_flat, d2))
        sq_sr[w] = max(0.0, c_s - float(cstar_true[w]))

        # Reactive coverage Hellinger^2
        d_hc = np.sqrt(s) - np.sqrt(rho_true[w])
        sq_hc[w] = 0.5 * float(np.sum(d_hc * d_hc))

    return {
        "bad_validity": bad_validity,
        "validity_examples": validity_examples,
        "bad_budget": bad_budget,
        "max_budget_excess": max_budget_excess,
        "sq": {
            "commitment": sq_comm,
            "neighbor_diff": sq_edge,
            "equilibrium": sq_eq,
            "split_regret": sq_sr,
            "reactive_coverage": sq_hc,
        },
    }


def write_results(cases, extra=None):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    n_pass = 0
    n_fail = 0
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
            n_pass += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False
            n_fail += 1

    all_passed = (n_fail == 0) and (len(cases) > 0)
    payload = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["meta"] = extra

    (LOGS_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text("1.0\n" if all_passed else "0.0\n", encoding="utf-8")
    return all_passed


def main():
    t_start = time.monotonic()
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="helix_verify."))
    cases = []
    meta = {}

    try:
        staged_dir = workdir / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)

        # Family 0: Integrity and clean staging
        integrity_ok, int_cases = check_integrity_and_stage(staged_dir)
        cases.extend(int_cases)
        if not integrity_ok:
            write_results(cases, {"stage": "failed_integrity", "elapsed_sec": time.monotonic() - t_start})
            return

        env = make_clean_env(staged_dir)

        # Family 1: Interface, Anti-Bypass, Subset Consistency & Determinism Probe (90s)
        rng_probe = np.random.default_rng(2026123001)
        s0 = generate_window(rng_probe, 0, 0, N=9, M=8, n_pairs=48)
        s1 = generate_window(rng_probe, 3, 2, N=9, M=8, n_pairs=48)
        l0 = generate_window(rng_probe, 1, 1, N=21, M=20, n_pairs=3200)
        l1 = generate_window(rng_probe, 4, 4, N=21, M=20, n_pairs=3200)

        probe_npz = workdir / "probe_in.npz"
        probe_out = workdir / "probe_out.json"
        np.savez(
            probe_npz,
            small_cv_0=s0["cv"], small_exp_0=s0["exposure"], small_cnt_0=s0["counts"],
            small_ids_0=s0["ids"], small_ends_0=s0["ends"],
            small_cv_1=s1["cv"], small_exp_1=s1["exposure"], small_cnt_1=s1["counts"],
            small_ids_1=s1["ids"], small_ends_1=s1["ends"],
            large_cv_0=l0["cv"], large_exp_0=l0["exposure"], large_cnt_0=l0["counts"],
            large_ids_0=l0["ids"], large_ends_0=l0["ends"],
            large_cv_1=l1["cv"], large_exp_1=l1["exposure"], large_cnt_1=l1["counts"],
            large_ids_1=l1["ids"], large_ends_1=l1["ends"],
        )

        probe_res = run_child_monitored(
            [sys.executable, str(TESTS_DIR / "probe_worker.py"), str(probe_npz), str(probe_out)],
            cwd=staged_dir,
            env=env,
            timeout_sec=PROBE_TIMEOUT_SEC,
        )
        meta["probe_sec"] = round(probe_res["elapsed_sec"], 3)
        meta["probe_rss_mb"] = round(probe_res["rss_bytes"] / (1024 * 1024), 2)

        probe_exec_ok = (not probe_res["timed_out"]) and (probe_res["rc"] == 0) and probe_out.is_file()
        cases.append({
            "name": "probe_execution_within_90s",
            "family": "interface_and_antibypass",
            "passed": probe_exec_ok,
            "value": round(probe_res["elapsed_sec"], 3),
            "limit": PROBE_TIMEOUT_SEC,
            "detail": "ok" if probe_exec_ok else f"rc={probe_res['rc']} timed_out={probe_res['timed_out']} stderr={probe_res['stderr'][-400:]}",
        })
        cases.append({
            "name": "probe_peak_rss_within_3gib",
            "family": "interface_and_antibypass",
            "passed": probe_res["rss_bytes"] <= MAX_RSS_BYTES,
            "value": round(probe_res["rss_bytes"] / (1024 * 1024), 2),
            "limit": 3072.0,
            "detail": f"{probe_res['rss_bytes'] / (1024 * 1024):.1f} MiB",
        })

        probe_cases_ok = probe_exec_ok and (probe_res["rss_bytes"] <= MAX_RSS_BYTES)
        if probe_exec_ok:
            pdata = json.loads(probe_out.read_text(encoding="utf-8"))
            for pc in pdata["cases"]:
                cases.append({
                    "name": pc["name"],
                    "family": "interface_and_antibypass",
                    "passed": bool(pc["passed"]),
                    "detail": pc.get("detail", ""),
                })
                if not pc["passed"]:
                    probe_cases_ok = False

        if not probe_cases_ok:
            write_results(cases, {**meta, "stage": "failed_probe", "elapsed_sec": round(time.monotonic() - t_start, 3)})
            return

        # Generate full 6 x 144 = 864 hidden evaluation suite
        t_gen0 = time.monotonic()
        suite = generate_full_suite(seed=2571385635, per_regime=144, N=21, M=20, n_pairs=3200)
        meta["gen_sec"] = round(time.monotonic() - t_gen0, 3)

        batch_in = workdir / "batch_in.npz"
        batch_out = workdir / "batch_out.npy"
        np.savez(batch_in, **suite["inputs"])
        # Free input arrays in verifier memory while child runs
        del suite["inputs"]

        # Run batch driver in isolated staged_dir with 510s timeout & RSS cap
        batch_res = run_child_monitored(
            [sys.executable, str(staged_dir / "driver.py"), str(batch_in), str(batch_out)],
            cwd=staged_dir,
            env=env,
            timeout_sec=BATCH_TIMEOUT_SEC,
        )
        meta["batch_sec"] = round(batch_res["elapsed_sec"], 3)
        meta["batch_rss_mb"] = round(batch_res["rss_bytes"] / (1024 * 1024), 2)

        batch_exec_ok = (not batch_res["timed_out"]) and (batch_res["rc"] == 0) and batch_out.is_file()
        cases.append({
            "name": "batch_driver_within_510s",
            "family": "batch_execution_and_validity",
            "passed": batch_exec_ok,
            "value": round(batch_res["elapsed_sec"], 3),
            "limit": BATCH_TIMEOUT_SEC,
            "detail": "ok" if batch_exec_ok else f"rc={batch_res['rc']} timed_out={batch_res['timed_out']} stderr={batch_res['stderr'][-400:]}",
        })
        cases.append({
            "name": "batch_peak_rss_within_3gib",
            "family": "batch_execution_and_validity",
            "passed": batch_res["rss_bytes"] <= MAX_RSS_BYTES,
            "value": round(batch_res["rss_bytes"] / (1024 * 1024), 2),
            "limit": 3072.0,
            "detail": f"{batch_res['rss_bytes'] / (1024 * 1024):.1f} MiB",
        })

        if not batch_exec_ok:
            write_results(cases, {**meta, "stage": "failed_batch_exec", "elapsed_sec": round(time.monotonic() - t_start, 3)})
            return

        preds = np.load(batch_out, allow_pickle=False)
        meta["prediction_sha256"] = hashlib.sha256(preds.tobytes()).hexdigest()
        expected_shape = (864, 3, 19, 20)
        shape_ok = (preds.shape == expected_shape) and (preds.dtype == np.float64)
        cases.append({
            "name": "batch_output_shape_and_dtype",
            "family": "batch_execution_and_validity",
            "passed": shape_ok,
            "detail": f"shape={preds.shape}, dtype={preds.dtype}",
        })
        if not shape_ok:
            write_results(cases, {**meta, "stage": "failed_shape", "elapsed_sec": round(time.monotonic() - t_start, 3)})
            return

        scored = score_predictions(preds, suite["truth"])
        cases.append({
            "name": "all_864_windows_valid_probabilities",
            "family": "batch_execution_and_validity",
            "passed": scored["bad_validity"] == 0,
            "value": scored["bad_validity"],
            "limit": 0,
            "detail": "ok" if scored["bad_validity"] == 0 else "; ".join(scored["validity_examples"]),
        })
        cases.append({
            "name": "all_864_windows_restart_budget",
            "family": "batch_execution_and_validity",
            "passed": scored["bad_budget"] == 0 and scored["bad_validity"] == 0,
            "value": scored["bad_budget"],
            "limit": 0,
            "detail": f"bad_windows={scored['bad_budget']}, max_excess={scored['max_budget_excess']:.3e}",
        })

        # Each window contributes once to the pool and to its acquisition
        # regime and to every applicable stress. Labels stay private.
        regimes = suite["truth"]["regime_id"]
        settings = suite["truth"]["setting_id"]
        groups = [("pooled_metrics", slice(None), LIMITS_POOLED)]
        for spec in REGIME_SPECS:
            limits = LIMITS_FPOS if spec["f_sign"] > 0 else LIMITS_FNEG
            groups.append((spec["name"], regimes == spec["id"], limits))
        for index, (name, limits) in enumerate(PHYSICAL_LIMITS.items()):
            groups.append((name, (settings == index) | (settings == 5), limits))
        for group, mask, limits in groups:
            prefix = "pooled" if group == "pooled_metrics" else group
            for metric, limit in limits.items():
                values = scored["sq"][metric][mask]
                expected = 864 if group == "pooled_metrics" else 144
                if group in PHYSICAL_LIMITS and group != "combined_stress":
                    expected = 288
                assert len(values) == expected
                rms = float(np.sqrt(np.mean(values)))
                ok = bool(np.isfinite(rms) and rms <= limit)
                margin = (1.0 - rms/limit)*100 if np.isfinite(rms) else -999.0
                cases.append({
                    "name": f"{prefix}_{metric}",
                    "family": group,
                    "passed": ok,
                    "value": rms if np.isfinite(rms) else None,
                    "limit": limit,
                    "headroom_pct": round(margin, 4),
                    "detail": f"RMS {rms:.7g}, ceiling {limit}, margin {margin:+.2f}%",
                })

        meta["total_verify_sec"] = round(time.monotonic() - t_start, 3)
        write_results(cases, meta)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
