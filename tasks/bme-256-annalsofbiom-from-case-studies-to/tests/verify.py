"""Blind independent grader controller for registered aortic velocity reconstruction."""
import hashlib
import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

from metrics import (
    METRIC_KEYS,
    POOLED_LIMITS,
    WORST_REGIME_LIMITS,
    aggregate_regimes,
    check_hard_gates,
    score_scan,
)
from phantom_suite import REGIME_SPECS, generate_scan

EXPECTED_DICOMS_SHA256 = "6af3c3278669feba0d7988cdfaa840fcf639fd7c38971529dde7297bad0d699c"
EXPECTED_BACKGROUND_SHA256 = "f21fe46b8beb125e1e077d40993032db00e1bfac45efbd542583f1c04ac2c463"
STARTER_UTILS_SHA256 = "4ec3dcdb394b2c3920da0d6b2cf60d68582d60730d145d4187a9c89da47b758d"
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_exact(fp, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = fp.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fp):
    hdr = _read_exact(fp, 8)
    if hdr is None:
        return None
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fp, length)
    if payload is None:
        return None
    return pickle.loads(payload)


def _send_msg(fp, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    fp.write(struct.pack("<Q", len(data)))
    fp.write(data)
    fp.flush()


def _write_outputs(log_dir, results, reward):
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def _check_integrity(workspace_dir):
    """Verify submitted utils_registered.py is modified regular file and fixed sources are byte-identical."""
    checks = []
    ok = True

    def add(name, passed, detail):
        nonlocal ok
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        if not passed:
            ok = False

    u_path = os.path.join(workspace_dir, "utils_registered.py")
    d_path = os.path.join(workspace_dir, "Dicoms_to_vtk.py")
    b_path = os.path.join(workspace_dir, "background.py")

    if not os.path.exists(u_path) or os.path.islink(u_path) or not os.path.isfile(u_path):
        add("utils_registered_regular_file", False, "utils_registered.py missing or not a regular file")
    else:
        u_sha = _sha256_file(u_path)
        add(
            "utils_registered_modified",
            u_sha != STARTER_UTILS_SHA256,
            f"sha256={u_sha}" + (" (unchanged starter)" if u_sha == STARTER_UTILS_SHA256 else ""),
        )

    for label, fpath, expected in (
        ("Dicoms_to_vtk_unchanged", d_path, EXPECTED_DICOMS_SHA256),
        ("background_unchanged", b_path, EXPECTED_BACKGROUND_SHA256),
    ):
        if not os.path.exists(fpath) or os.path.islink(fpath) or not os.path.isfile(fpath):
            add(label, False, f"{os.path.basename(fpath)} missing or not a regular file")
        else:
            got = _sha256_file(fpath)
            add(label, got == expected, f"sha256={got} expected={expected}")

    return ok, checks


def main():
    t_start = time.monotonic()
    workspace_dir = os.environ.get("WORKSPACE_DIR", "/workspace")
    log_dir = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")
    tests_dir = os.path.dirname(os.path.abspath(__file__))

    cases = []
    families = {}

    # 1. File integrity & anti-tampering family
    integ_ok, integ_checks = _check_integrity(workspace_dir)
    for c in integ_checks:
        cases.append({"family": "integrity", **c})
    families["integrity"] = {
        "passed": integ_ok,
        "pass": sum(1 for c in integ_checks if c["passed"]),
        "total": len(integ_checks),
    }

    if not integ_ok:
        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        results = {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "reward": 0.0,
        }
        _write_outputs(log_dir, results, 0.0)
        return 0

    # 2. Launch single isolated worker in fresh temp dir with ONLY utils_registered.py + clean fixed sources
    work_dir = tempfile.mkdtemp(prefix="bme256_work_")
    proc = None
    p2c_w = c2p_r = None
    try:
        shutil.copyfile(os.path.join(workspace_dir, "utils_registered.py"), os.path.join(work_dir, "utils_registered.py"))
        shutil.copyfile(os.path.join(tests_dir, "ref_env", "Dicoms_to_vtk.py"), os.path.join(work_dir, "Dicoms_to_vtk.py"))
        shutil.copyfile(os.path.join(tests_dir, "ref_env", "background.py"), os.path.join(work_dir, "background.py"))

        p2c_r_fd, p2c_w_fd = os.pipe()
        c2p_r_fd, c2p_w_fd = os.pipe()
        os.set_inheritable(p2c_r_fd, True)
        os.set_inheritable(c2p_w_fd, True)

        worker_env = os.environ.copy()
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TORCH_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            worker_env[k] = "1"
        worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
        worker_env["PYTHONPATH"] = work_dir

        proc = subprocess.Popen(
            [sys.executable, os.path.join(tests_dir, "worker.py"), str(p2c_r_fd), str(c2p_w_fd)],
            cwd=work_dir,
            env=worker_env,
            pass_fds=(p2c_r_fd, c2p_w_fd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(p2c_r_fd)
        os.close(c2p_w_fd)
        p2c_w = os.fdopen(p2c_w_fd, "wb", buffering=0)
        c2p_r = os.fdopen(c2p_r_fd, "rb", buffering=0)

        ready = _recv_msg(c2p_r)
        if not ready or ready.get("status") != "ready":
            err_msg = ready.get("error", "worker failed to start") if ready else "worker exited during import"
            cases.append({"family": "interface", "name": "worker_import", "passed": False, "detail": err_msg})
            families["interface"] = {"passed": False, "pass": 0, "total": 1}
            total = len(cases)
            passed = sum(1 for c in cases if c["passed"])
            _write_outputs(
                log_dir,
                {
                    "counts": {"total": total, "pass": passed, "fail": total - passed},
                    "families": families,
                    "cases": cases,
                    "elapsed_sec": round(time.monotonic() - t_start, 3),
                    "reward": 0.0,
                },
                0.0,
            )
            return 0

        peak_rss_kib = 0

        def call_worker(raw, magnitude, venc, spacing, dt, radius, sigma):
            nonlocal peak_rss_kib
            _send_msg(
                p2c_w,
                {
                    "cmd": "run",
                    "raw": raw,
                    "magnitude": magnitude,
                    "venc": venc,
                    "spacing": spacing,
                    "dt": float(dt),
                    "radius": float(radius),
                    "sigma": sigma,
                },
            )
            resp = _recv_msg(c2p_r)
            if resp is None:
                return None, "worker crashed or closed pipe"
            peak_rss_kib = max(peak_rss_kib, int(resp.get("ru_maxrss_kib", 0)))
            if resp.get("status") != "ok":
                return None, resp.get("error", "unknown worker error")
            if not resp.get("is_exact_ndarray", False):
                return None, f"returned {resp.get('type_name')} instead of exact np.ndarray"
            return resp["result"], None

        # 3. Interface check on public blank-grid shape (12, 12, 5, 20)
        m_blank = np.ones((2, 12, 12, 5, 20), dtype=np.float64)
        v_blank = np.zeros(m_blank.shape + (3,), dtype=np.float64)
        sp_blank = np.array([2.0, 2.0, 3.75], dtype=np.float64)
        out_blank, err_blank = call_worker(
            v_blank,
            m_blank,
            np.array([[300.0, 300.0, 400.0], [800.0, 800.0, 2200.0]], dtype=np.float64),
            sp_blank,
            0.04,
            6.0,
            np.array([0.7, 0.7, 0.5], dtype=np.float64),
        )
        if err_blank is not None:
            blank_errs = [err_blank]
        else:
            blank_errs = check_hard_gates(out_blank, (12, 12, 5, 20, 3), sp_blank, 6.0)
        cases.append(
            {
                "family": "interface",
                "name": "blank_grid_interface_and_hard_gates",
                "passed": len(blank_errs) == 0,
                "detail": "ok" if not blank_errs else "; ".join(blank_errs),
            }
        )
        families["interface"] = {
            "passed": len(blank_errs) == 0,
            "pass": 1 if len(blank_errs) == 0 else 0,
            "total": 1,
        }

        # 4. Run all 12 hidden regimes x 8 scans = 96 scans
        regime_scores = {spec["name"]: [] for spec in REGIME_SPECS}
        all_hard_gates_ok = len(blank_errs) == 0
        probe_scan_0 = None
        probe_out_0 = None
        worker_dead = False

        for r_idx, spec in enumerate(REGIME_SPECS):
            rname = spec["name"]
            r_hard_pass = 0
            for s_idx in range(8):
                sc = generate_scan(r_idx, s_idx)
                if r_idx == 0 and s_idx == 0:
                    probe_scan_0 = sc
                if worker_dead:
                    all_hard_gates_ok = False
                    cases.append(
                        {
                            "family": rname,
                            "name": f"{rname}_scan{s_idx}",
                            "passed": False,
                            "detail": "skipped: worker terminated earlier",
                        }
                    )
                    continue

                V, err = call_worker(
                    sc["raw"],
                    sc["magnitude"],
                    sc["venc"],
                    sc["spacing"],
                    sc["dt"],
                    sc["radius"],
                    sc["sigma"],
                )
                if err is not None:
                    all_hard_gates_ok = False
                    if "crashed" in err or "closed pipe" in err:
                        worker_dead = True
                    cases.append(
                        {
                            "family": rname,
                            "name": f"{rname}_scan{s_idx}",
                            "passed": False,
                            "detail": err,
                        }
                    )
                    continue

                hg_errs = check_hard_gates(V, sc["U"].shape, sc["spacing"], sc["radius"])
                if hg_errs:
                    all_hard_gates_ok = False
                    cases.append(
                        {
                            "family": rname,
                            "name": f"{rname}_scan{s_idx}",
                            "passed": False,
                            "detail": "; ".join(hg_errs),
                        }
                    )
                    continue

                if r_idx == 0 and s_idx == 0:
                    probe_out_0 = V.astype(np.float64, copy=True)

                sc_metrics = score_scan(V, sc["U"], sc["spacing"], sc["radius"])
                regime_scores[rname].append(sc_metrics)
                r_hard_pass += 1
                cases.append(
                    {
                        "family": rname,
                        "name": f"{rname}_scan{s_idx}",
                        "passed": True,
                        "metrics": sc_metrics,
                    }
                )

            families[rname] = {
                "hard_gates_pass": r_hard_pass,
                "total_scans": 8,
            }

        # 5. Determinism & scan-independence check: re-run scan (0, 0) in same interpreter after 95 other scans
        det_ok = False
        det_detail = "skipped"
        if not worker_dead and probe_scan_0 is not None and probe_out_0 is not None:
            V_rep, err_rep = call_worker(
                probe_scan_0["raw"],
                probe_scan_0["magnitude"],
                probe_scan_0["venc"],
                probe_scan_0["spacing"],
                probe_scan_0["dt"],
                probe_scan_0["radius"],
                probe_scan_0["sigma"],
            )
            if err_rep is not None:
                det_detail = f"repeat call failed: {err_rep}"
            else:
                max_diff = float(np.max(np.abs(V_rep.astype(np.float64) - probe_out_0)))
                det_ok = max_diff <= 1e-4
                det_detail = f"max_abs_diff={max_diff:.3e}"
        cases.append(
            {
                "family": "determinism_and_resources",
                "name": "determinism_no_persistent_state",
                "passed": det_ok,
                "detail": det_detail,
            }
        )

        # Clean worker shutdown & final RSS check
        if not worker_dead:
            try:
                _send_msg(p2c_w, {"cmd": "quit"})
                bye = _recv_msg(c2p_r)
                if bye:
                    peak_rss_kib = max(peak_rss_kib, int(bye.get("ru_maxrss_kib", 0)))
            except Exception:
                pass

        mem_ok = (peak_rss_kib > 0) and (peak_rss_kib <= MAX_RSS_KIB)
        cases.append(
            {
                "family": "determinism_and_resources",
                "name": "memory_budget_3gib",
                "passed": mem_ok,
                "detail": f"peak_rss_mib={peak_rss_kib / 1024.0:.1f} / 3072.0",
            }
        )
        families["determinism_and_resources"] = {
            "passed": bool(det_ok and mem_ok),
            "pass": int(det_ok) + int(mem_ok),
            "total": 2,
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        }

        # 6. Accuracy aggregation (only if all 96 scans produced valid outputs)
        agg = None
        acc_ok = False
        if all_hard_gates_ok and all(len(v) == 8 for v in regime_scores.values()):
            agg = aggregate_regimes(regime_scores)
            acc_ok = agg["all_accuracy_passed"]

            for m in METRIC_KEYS:
                val = agg["pooled"][m]
                lim = POOLED_LIMITS[m]
                hr = agg["pooled_headroom"][m]
                cases.append(
                    {
                        "family": "pooled_accuracy",
                        "name": f"pooled_{m}",
                        "passed": bool(agg["pooled_checks"][m]),
                        "detail": f"{val:.6g} <= {lim:.6g} (headroom {hr*100:+.1f}%)",
                    }
                )
            families["pooled_accuracy"] = {
                "passed": all(agg["pooled_checks"].values()),
                "pass": sum(1 for v in agg["pooled_checks"].values() if v),
                "total": len(METRIC_KEYS),
                "pooled": agg["pooled"],
                "headroom": agg["pooled_headroom"],
            }

            for rname in agg["per_regime"]:
                pr = agg["per_regime"][rname]
                families[rname]["passed"] = bool(pr["passed"] and families[rname]["hard_gates_pass"] == 8)
                families[rname]["means"] = pr["means"]
                families[rname]["regime_stats"] = pr["regime_stats"]
                families[rname]["checks"] = pr["checks"]

            for k, lim in WORST_REGIME_LIMITS.items():
                wr = agg["worst_regime"][k]
                hr = agg["worst_regime_headroom"][k]
                cases.append(
                    {
                        "family": "worst_regime_accuracy",
                        "name": f"worst_{k}",
                        "passed": bool(agg["worst_regime_checks"][k]),
                        "detail": f"{wr['value']:.6g} <= {lim:.6g} at {wr['regime']} (headroom {hr*100:+.1f}%)",
                    }
                )
            families["worst_regime_accuracy"] = {
                "passed": all(agg["worst_regime_checks"].values()),
                "pass": sum(1 for v in agg["worst_regime_checks"].values() if v),
                "total": len(WORST_REGIME_LIMITS),
                "worst_regime": agg["worst_regime"],
                "headroom": agg["worst_regime_headroom"],
            }
        else:
            for m in METRIC_KEYS:
                cases.append(
                    {
                        "family": "pooled_accuracy",
                        "name": f"pooled_{m}",
                        "passed": False,
                        "detail": "not scored due to hard-gate failure",
                    }
                )
            families["pooled_accuracy"] = {"passed": False, "pass": 0, "total": len(METRIC_KEYS)}
            for k in WORST_REGIME_LIMITS:
                cases.append(
                    {
                        "family": "worst_regime_accuracy",
                        "name": f"worst_{k}",
                        "passed": False,
                        "detail": "not scored due to hard-gate failure",
                    }
                )
            families["worst_regime_accuracy"] = {"passed": False, "pass": 0, "total": len(WORST_REGIME_LIMITS)}

        reward = 1.0 if (integ_ok and all_hard_gates_ok and det_ok and mem_ok and acc_ok) else 0.0
        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        results = {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
            "reward": reward,
        }
        _write_outputs(log_dir, results, reward)

        # Concise summary to stdout for Harbor logs
        print(f"[verify] reward={reward:.1f} pass={passed}/{total} elapsed={results['elapsed_sec']}s rss={results['peak_rss_mib']}MiB")
        if agg is not None:
            for m in METRIC_KEYS:
                print(
                    f"  pooled {m:12s}: {agg['pooled'][m]:9.5f} / {POOLED_LIMITS[m]:8.5f} "
                    f"({agg['pooled_headroom'][m]*100:+5.1f}%) [{'PASS' if agg['pooled_checks'][m] else 'FAIL'}]"
                )
            for k in WORST_REGIME_LIMITS:
                wr = agg["worst_regime"][k]
                print(
                    f"  worst  {k:22s}: {wr['value']:8.5f} / {wr['limit']:7.5f} "
                    f"({agg['worst_regime_headroom'][k]*100:+5.1f}%) [{wr['regime']}] [{'PASS' if agg['worst_regime_checks'][k] else 'FAIL'}]"
                )
    finally:
        for fp in (p2c_w, c2p_r):
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
        if proc is not None:
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait()
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
