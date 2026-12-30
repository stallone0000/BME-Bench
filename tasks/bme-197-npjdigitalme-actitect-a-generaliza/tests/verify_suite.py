"""Independent hidden verifier suite for wrist calibration and reconstruction.

Enforces every integrity, interface, physical, determinism, resource, regime,
and pooled SLA specified in CONTRACT.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time as time_mod
from pathlib import Path

import numpy as np

# Ensure tests directory is on sys.path for regimes import
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from regimes import REGIME_SPECS, generate_case  # noqa: E402

WORKSPACE = Path("/workspace")
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))

PROTECTED_SHA256 = {
    "wrist/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "wrist/pipeline.py": "378114c83b29457cb5c8b604ab041b54f17c33248e9e452c705b42032ec1cab1",
    "wrist/filter.py": "9804dfd3b4158661d101cf1f03df6b1851fe96126c27746f901fa3a6ac13d923",
    "wrist/movements.py": "52e2655fcaa714bb2560946feb048d0883653f7abaa166e53f7d8fb19bcc5ea8",
    "wrist/local_.py": "83490de9b08dd892f867302083d4356d337e034cc15fcf36c1d7b1700fa091d4",
    "wrist/utils.py": "c5d506b6cc13353300e3547759bdb441e2088c59b0edafcbfbc80285d6137535",
}

STARTER_EDITABLE_SHA256 = {
    "wrist/calibration.py": "08d926c5491a0b5805875adef218be684bbb6fbe0a872c58cdbb1f431e997195",
    "wrist/resampling.py": "46d54f64602d24654a6143f9b945d5271c2622608c89fbe3b8d613e0be4a5d50",
}

FORBIDDEN_SHADOW_NAMES = {
    "numpy.py", "scipy.py", "pandas.py", "sitecustomize.py", "usercustomize.py", "wrist.py",
}

POOLED_LIMITS = {
    "quiet_mg": 2.48,
    "active_mg": 6.00,
    "detail_mg": 3.25,
    "energy_mg": 0.47,
    "extent_pct": 0.43,
}

REGIME_LIMITS = {
    "quiet_mg": 2.84,
    "active_mg": 7.55,
    "detail_mg": 4.32,
    "energy_mg": 0.80,
    "extent_pct": 1.42,
}

MAX_TOTAL_RSS_MIB = 3072.0
MAX_WALL_SEC = 580.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_workspace_integrity() -> tuple[bool, list[str]]:
    errors: list[str] = []
    for rel, expected in PROTECTED_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file() or p.is_symlink():
            errors.append(f"Protected file missing or symlink: {rel}")
            continue
        actual = sha256_file(p)
        if actual != expected:
            errors.append(f"Protected file modified: {rel} (got {actual[:12]}, expected {expected[:12]})")

    for rel, starter_hash in STARTER_EDITABLE_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file() or p.is_symlink():
            errors.append(f"Editable file missing or symlink: {rel}")
            continue
        actual = sha256_file(p)
        if actual == starter_hash:
            errors.append(f"Required editable file unchanged from starter: {rel}")

    for root in (WORKSPACE, WORKSPACE / "wrist"):
        if root.is_dir():
            for entry in root.iterdir():
                if entry.name in FORBIDDEN_SHADOW_NAMES:
                    errors.append(f"Forbidden shadowing file present: {entry}")

    return len(errors) == 0, errors


def check_calibration_physics(
    C: np.ndarray, A: np.ndarray, b: np.ndarray, k: np.ndarray
) -> dict:
    L = C[:, :3]
    sym_err = float(np.max(np.abs(L - L.T)))
    eigs = np.linalg.eigvalsh(L, UPLO="L")
    eig_min = float(np.min(eigs))
    eig_max = float(np.max(eigs))

    probes = np.vstack((np.eye(3), -np.eye(3)))
    max_probe_err = 0.0
    for temp_c in (23.0, 37.0):
        dT = temp_c - 30.0
        for vec in probes:
            raw = A @ vec + b + k * dT
            est = C @ np.array([raw[0], raw[1], raw[2], 1.0, dT], dtype=np.float64)
            err = float(np.linalg.norm(est - vec))
            if err > max_probe_err:
                max_probe_err = err

    ok = (
        sym_err <= 1e-8
        and eig_min >= 0.75
        and eig_max <= 1.25
        and max_probe_err <= 0.004
    )
    return {
        "ok": ok,
        "sym_err": sym_err,
        "eig_min": eig_min,
        "eig_max": eig_max,
        "max_probe_mg": max_probe_err * 1000.0,
    }


def score_recording(X: np.ndarray, Y: np.ndarray, analyse_fn, intensities_fn) -> dict:
    max_norm_y = float(np.max(np.linalg.norm(Y, axis=1)))
    prefilter_mean_g = float(np.mean(np.linalg.norm(X - Y, axis=1)))

    fx, mx, bouts_x = analyse_fn(X)
    fy, my, _ = analyse_fn(Y)

    if len(bouts_x) == 0 or not np.any(mx) or not np.any(~mx):
        raise RuntimeError("Invalid reference phantom: missing retained bouts or quiet ticks")

    D = 1000.0 * (fx - fy)
    quiet_mg = float(np.mean(np.linalg.norm(D[~mx], axis=1)))
    active_mg = float(np.mean(np.linalg.norm(D[mx], axis=1)))

    both_m = mx[1:] & mx[:-1]
    detail_mg = float(np.mean(np.linalg.norm(D[1:][both_m] - D[:-1][both_m], axis=1)))

    rx = intensities_fn(fx, bouts_x)
    ry = intensities_fn(fy, bouts_x)
    energy_mg = float(1000.0 * np.mean(np.abs(rx - ry)))

    extent_pct = float(100.0 * np.sum(mx != my) / np.sum(mx))

    phys_ok = (max_norm_y <= 4.0) and (prefilter_mean_g <= 0.010)
    return {
        "phys_ok": phys_ok,
        "max_norm_y_g": max_norm_y,
        "prefilter_mean_mg": prefilter_mean_g * 1000.0,
        "quiet_mg": quiet_mg,
        "active_mg": active_mg,
        "detail_mg": detail_mg,
        "energy_mg": energy_mg,
        "extent_pct": extent_pct,
        "n_ref_bouts": len(bouts_x),
        "ref_active_ticks": int(np.sum(mx)),
    }


def write_outputs(results: dict, passed: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
        f.write("1.0\n" if passed else "0.0\n")


def main() -> int:
    t0 = time_mod.monotonic()
    cases_log: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, details: dict) -> None:
        cases_log.append({"family": family, "name": name, "passed": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Family 1: Integrity & Anti-Bypass (before importing any workspace code)
    integ_ok, integ_errors = check_workspace_integrity()
    record_case("integrity_and_interface", "workspace_file_integrity", integ_ok, {"errors": integ_errors})
    if not integ_ok:
        total = len(cases_log)
        p_cnt = sum(1 for c in cases_log if c["passed"])
        results = {
            "counts": {"total": total, "pass": p_cnt, "fail": total - p_cnt},
            "families": families,
            "cases": cases_log,
            "summary": {"aborted": "integrity_failed", "wall_sec": round(time_mod.monotonic() - t0, 3)},
        }
        write_outputs(results, False)
        return 0

    # Safe to import authoritative unmodified analysis operators after hash verification
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    from wrist.pipeline import analyse, intensities

    # Start persistent worker process over private OS pipe
    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)
    worker_cmd = [sys.executable, "-I", str(TESTS_DIR / "worker_exec.py"), str(w_fd)]
    proc = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        pass_fds=(w_fd,),
        text=True,
        bufsize=1,
    )
    os.close(w_fd)
    ipc_in = os.fdopen(r_fd, "r", buffering=1)

    worker_max_rss_kb = 0
    recording_results: list[dict] = []
    first_case_saved: dict | None = None
    first_case_outputs: tuple[np.ndarray, np.ndarray] | None = None

    with tempfile.TemporaryDirectory(prefix="bme197_ipc_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ready_line = ipc_in.readline()
        if not ready_line:
            stderr_txt = proc.stderr.read() if proc.stderr else ""
            record_case("integrity_and_interface", "worker_import", False, {"error": "worker crashed on import", "stderr": stderr_txt[-2000:]})
        else:
            ready = json.loads(ready_line)
            expected_paths = {
                "pipeline": "/workspace/wrist/pipeline.py",
                "calibration": "/workspace/wrist/calibration.py",
                "resampling": "/workspace/wrist/resampling.py",
            }
            paths_ok = ready.get("ok", False) and ready.get("paths") == expected_paths and ready.get("import_stdout", "") == ""
            record_case("integrity_and_interface", "worker_import_and_paths", paths_ok, {
                "ready": ready,
                "expected_paths": expected_paths,
            })

            def run_worker_case(case: dict) -> tuple[bool, np.ndarray | None, np.ndarray | None, dict]:
                nonlocal worker_max_rss_kb
                in_file = tmp_path / "in.npz"
                out_file = tmp_path / "out.npz"
                if out_file.exists():
                    out_file.unlink()
                np.savez(
                    in_file,
                    epochs=case["epochs"],
                    time=case["time"],
                    xyz=case["xyz"],
                    temp=case["temp"],
                    bed=case["bed"],
                )
                assert proc.stdin is not None
                proc.stdin.write(json.dumps({"cmd": "run", "in_path": str(in_file), "out_path": str(out_file)}) + "\n")
                proc.stdin.flush()
                resp_line = ipc_in.readline()
                if not resp_line:
                    return False, None, None, {"error": "worker terminated unexpectedly"}
                resp = json.loads(resp_line)
                if not resp.get("ok"):
                    return False, None, None, resp
                worker_max_rss_kb = max(worker_max_rss_kb, int(resp.get("max_rss_kb", 0)))
                if resp.get("stdout", "") != "":
                    return False, None, None, {"error": "candidate wrote to stdout", "stdout": resp["stdout"][:400]}
                out = np.load(out_file)
                C = np.array(out["correction"], dtype=np.float64, copy=True)
                Y = np.array(out["trace"], dtype=np.float64, copy=True)
                out.close()
                if C.shape != (3, 5) or not np.all(np.isfinite(C)):
                    return False, None, None, {"error": f"invalid C shape/finiteness: {C.shape}"}
                if Y.shape != (len(case["bed"]), 3) or not np.all(np.isfinite(Y)):
                    return False, None, None, {"error": f"invalid Y shape/finiteness: {Y.shape}"}
                return True, C, Y, resp

            if paths_ok:
                # Run all 12 regimes x 2 independent recordings = 24 recordings
                for r_idx, spec in enumerate(REGIME_SPECS):
                    for rep_idx in range(2):
                        case = generate_case(r_idx, rep_idx)
                        t_case = time_mod.monotonic()
                        ok, C, Y, meta = run_worker_case(case)
                        dt_case = time_mod.monotonic() - t_case

                        if not ok or C is None or Y is None:
                            record_case("integrity_and_interface", f"exec_{case['case_id']}", False, meta)
                            record_case("calibration_physical_invariants", f"calib_{case['case_id']}", False, {"error": "execution_failed"})
                            record_case("reconstruction_physical_invariants", f"phys_{case['case_id']}", False, {"error": "execution_failed"})
                            continue

                        if first_case_saved is None:
                            first_case_saved = case
                            first_case_outputs = (C.copy(), Y.copy())

                        cal_res = check_calibration_physics(C, case["A"], case["b"], case["k"])
                        record_case("calibration_physical_invariants", f"calib_{case['case_id']}", cal_res["ok"], cal_res)

                        rec_res = score_recording(case["X"], Y, analyse, intensities)
                        rec_res["case_id"] = case["case_id"]
                        rec_res["regime"] = spec.name
                        rec_res["rep"] = rep_idx + 1
                        rec_res["elapsed_sec"] = round(dt_case, 3)
                        record_case("reconstruction_physical_invariants", f"phys_{case['case_id']}", rec_res["phys_ok"], {
                            "max_norm_y_g": rec_res["max_norm_y_g"],
                            "prefilter_mean_mg": rec_res["prefilter_mean_mg"],
                            "elapsed_sec": rec_res["elapsed_sec"],
                        })
                        recording_results.append(rec_res)

                # Family: Determinism & Statelessness (re-run case 0 after all 24 recordings in same worker)
                if first_case_saved is not None and first_case_outputs is not None:
                    ok2, C2, Y2, meta2 = run_worker_case(first_case_saved)
                    if ok2 and C2 is not None and Y2 is not None:
                        c_diff = float(np.max(np.abs(C2 - first_case_outputs[0])))
                        y_diff = float(np.max(np.abs(Y2 - first_case_outputs[1])))
                        det_ok = (c_diff <= 1e-12) and (y_diff <= 1e-12)
                        record_case("determinism_and_statelessness", "repeat_case_0_after_suite", det_ok, {
                            "max_abs_diff_C": c_diff,
                            "max_abs_diff_Y": y_diff,
                        })
                    else:
                        record_case("determinism_and_statelessness", "repeat_case_0_after_suite", False, meta2)

        # Clean worker shutdown
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
            q_line = ipc_in.readline()
            if q_line:
                q_resp = json.loads(q_line)
                worker_max_rss_kb = max(worker_max_rss_kb, int(q_resp.get("max_rss_kb", 0)))
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        ipc_in.close()

    # Aggregate 12 regime scores & pooled scores
    regime_summary: dict[str, dict] = {}
    by_regime: dict[str, list[dict]] = {}
    for rec in recording_results:
        by_regime.setdefault(rec["regime"], []).append(rec)

    all_regime_means: list[dict] = []
    for spec in REGIME_SPECS:
        recs = by_regime.get(spec.name, [])
        if len(recs) != 2:
            record_case("regime_slas", f"regime_{spec.name}", False, {"error": f"expected 2 recordings, got {len(recs)}"})
            continue
        r_mean = {
            m: float(0.5 * (recs[0][m] + recs[1][m]))
            for m in ("quiet_mg", "active_mg", "detail_mg", "energy_mg", "extent_pct")
        }
        r_pass = all(r_mean[m] <= REGIME_LIMITS[m] for m in REGIME_LIMITS)
        r_violations = {
            m: {"value": r_mean[m], "limit": REGIME_LIMITS[m]}
            for m in REGIME_LIMITS if r_mean[m] > REGIME_LIMITS[m]
        }
        regime_summary[spec.name] = {
            "means": r_mean,
            "passed": r_pass,
            "violations": r_violations,
            "recordings": recs,
        }
        all_regime_means.append(r_mean)
        record_case("regime_slas", f"regime_{spec.name}", r_pass, {
            "means": {k: round(v, 4) for k, v in r_mean.items()},
            "violations": r_violations,
        })

    pooled_summary: dict[str, float] = {}
    if len(all_regime_means) == len(REGIME_SPECS):
        for m, limit in POOLED_LIMITS.items():
            val = float(np.mean([rm[m] for rm in all_regime_means]))
            pooled_summary[m] = val
            headroom_pct = float(100.0 * (limit - val) / limit)
            record_case("pooled_slas", f"pooled_{m}", val <= limit, {
                "value": val,
                "limit": limit,
                "headroom_pct": round(headroom_pct, 2),
            })
    else:
        for m in POOLED_LIMITS:
            record_case("pooled_slas", f"pooled_{m}", False, {"error": "incomplete regimes"})

    # Resource & runtime budget check
    wall_sec = time_mod.monotonic() - t0
    verifier_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    total_rss_mib = (verifier_rss_kb + worker_max_rss_kb) / 1024.0
    res_ok = (total_rss_mib <= MAX_TOTAL_RSS_MIB) and (wall_sec <= MAX_WALL_SEC)
    record_case("resource_budget", "memory_and_runtime", res_ok, {
        "total_rss_mib": round(total_rss_mib, 2),
        "verifier_rss_mib": round(verifier_rss_kb / 1024.0, 2),
        "worker_rss_mib": round(worker_max_rss_kb / 1024.0, 2),
        "max_rss_mib": MAX_TOTAL_RSS_MIB,
        "wall_sec": round(wall_sec, 3),
        "max_wall_sec": MAX_WALL_SEC,
    })

    total = len(cases_log)
    pass_cnt = sum(1 for c in cases_log if c["passed"])
    fail_cnt = total - pass_cnt
    overall_pass = (fail_cnt == 0) and (total > 0)

    results = {
        "counts": {"total": total, "pass": pass_cnt, "fail": fail_cnt},
        "families": families,
        "pooled": pooled_summary,
        "pooled_limits": POOLED_LIMITS,
        "regime_limits": REGIME_LIMITS,
        "regimes": {k: {"means": v["means"], "passed": v["passed"], "violations": v["violations"]} for k, v in regime_summary.items()},
        "cases": cases_log,
        "summary": {
            "overall_pass": overall_pass,
            "wall_sec": round(wall_sec, 3),
            "total_rss_mib": round(total_rss_mib, 2),
            "n_recordings": len(recording_results),
        },
    }
    write_outputs(results, overall_pass)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
