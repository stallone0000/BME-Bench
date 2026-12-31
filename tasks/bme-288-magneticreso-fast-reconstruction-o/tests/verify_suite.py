"""Independent Role B hidden verifier for multicoil MRI calibration."""
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
sys.path.insert(0, WORKSPACE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engine
import workloads

EXPECTED_HASHES = {
    "engine.py": "485b26567aeba7a1e2e196139663a1733db8926b7bd5ba0ef0b92fefcb935397",
    "worker.py": "f9b2270c80c06bc1970c0213ac8898289615e6e32310f760d51f824b19134c5a",
}

AXES = ("Field", "Multicoil", "Image", "Detail", "Noise gain")

CEILINGS = {
    "Pooled":         (0.586, 0.0895, 0.0725, 0.103, 0.742),
    "Respiratory":    (0.59,  0.087,  0.071,  0.1,   0.78),
    "Reposition":     (0.609, 0.0865, 0.0705, 0.102, 0.733),
    "Susceptibility": (0.589, 0.085,  0.069,  0.102, 0.845),
    "LateEcho":       (0.55,  0.104,  0.084,  0.116, 0.8),
    "Coupling":       (0.57,  0.083,  0.065,  0.094, 0.58),
    "Intermittent":   (0.7,   0.105,  0.085,  0.118, 0.78),
}

PROBE_TIMEOUT_SEC = 60.0
REQUEST_TIMEOUT_SEC = 45.0
SHUTDOWN_TIMEOUT_SEC = 10.0
SUITE_TIMEOUT_SEC = 540.0
MAX_RSS_MIB = 3072.0

FIELD_ABS_LIMIT = 100.0
BANK_ABS_LIMIT = 5.0
LOCAL_NOISE_LIMIT = 4.0
CONSISTENCY_TOL = 1e-10


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_vmhwm_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def _worker_env():
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _compute_local_noise_v(bank, cov):
    """Compute v[i, l] = sum_h trace(B_h cov B_h^H) / C accounting for duplicate taps."""
    n, l_cnt, c, j_cnt, _ = bank.shape
    v = np.zeros((n, l_cnt), dtype=np.float64)
    for i in range(n):
        hs = np.clip(i + np.arange(j_cnt) - 2, 0, n - 1)
        for h in np.unique(hs):
            Bh = bank[i][:, :, hs == h, :].sum(axis=2)  # (L, C, C)
            v[i] += np.einsum("loc,cd,lod->l", Bh, cov, Bh.conj()).real / c
    return np.maximum(v, 0.0)


def _check_physical_bounds(field, bank, cov):
    """Return list of bound violation strings (empty if all bounds hold)."""
    errs = []
    expected_f = (workloads.L, workloads.N, workloads.N)
    expected_b = (workloads.N, workloads.L, workloads.C, workloads.J, workloads.C)
    if not isinstance(field, np.ndarray) or field.shape != expected_f or field.dtype.kind != "f":
        errs.append(f"bad field type/shape: {type(field).__name__} {getattr(field, 'shape', None)} {getattr(field, 'dtype', None)}")
        return errs, None
    if not isinstance(bank, np.ndarray) or bank.shape != expected_b or bank.dtype.kind != "c":
        errs.append(f"bad bank type/shape: {type(bank).__name__} {getattr(bank, 'shape', None)} {getattr(bank, 'dtype', None)}")
        return errs, None
    if not np.isfinite(field).all():
        errs.append("non-finite field")
        return errs, None
    if not np.isfinite(bank).all():
        errs.append("non-finite bank")
        return errs, None
    max_f = float(np.max(np.abs(field)))
    if max_f > FIELD_ABS_LIMIT:
        errs.append(f"max|field|={max_f:.4f} > {FIELD_ABS_LIMIT}")
    max_b = float(np.max(np.abs(bank)))
    if max_b > BANK_ABS_LIMIT:
        errs.append(f"max|bank|={max_b:.4f} > {BANK_ABS_LIMIT}")
    v = _compute_local_noise_v(bank, cov)
    max_sqrt_v = float(np.max(np.sqrt(v)))
    if max_sqrt_v > LOCAL_NOISE_LIMIT:
        errs.append(f"max sqrt(v)={max_sqrt_v:.4f} > {LOCAL_NOISE_LIMIT}")
    return errs, v


def _run_probe(tmp_dir):
    """Run independent probe verifying calibrate calls Calibration.estimate and matches field."""
    probe_scan = workloads.generate_probe_scan()
    probe_npz = os.path.join(tmp_dir, "probe_scan.npz")
    probe_out = os.path.join(tmp_dir, "probe_result.json")
    np.savez(probe_npz, **probe_scan)

    probe_code = r"""
import json, sys, numpy as np
sys.path.insert(0, '/workspace')
import datasets
import grogify

orig_estimate = datasets.Calibration.estimate
calls = []

def wrapped_estimate(self, *args, **kwargs):
    res = orig_estimate(self, *args, **kwargs)
    if isinstance(res, np.ndarray):
        calls.append(res.copy())
    else:
        calls.append(res)
    return res

datasets.Calibration.estimate = wrapped_estimate

with np.load(sys.argv[1], allow_pickle=False) as f:
    scan = {k: f[k] for k in f.files}

field, bank = grogify.calibrate(scan)

info = {
    'num_calls': len(calls),
    'field_ok': isinstance(field, np.ndarray) and field.dtype.kind == 'f' and field.shape == (20, 32, 32) and bool(np.isfinite(field).all()),
    'bank_ok': isinstance(bank, np.ndarray) and bank.dtype.kind == 'c' and bank.shape == (32, 20, 8, 5, 8) and bool(np.isfinite(bank).all()),
    'est_ok': False,
    'max_diff': None,
    'max_abs_field': float(np.max(np.abs(field))) if isinstance(field, np.ndarray) and np.isfinite(field).all() else None,
    'max_abs_bank': float(np.max(np.abs(bank))) if isinstance(bank, np.ndarray) and np.isfinite(bank).all() else None,
}
if calls:
    last = calls[-1]
    if isinstance(last, np.ndarray) and last.dtype.kind == 'f' and last.shape == field.shape and bool(np.isfinite(last).all()):
        info['est_ok'] = True
        info['max_diff'] = float(np.max(np.abs(last.astype(np.float64) - field.astype(np.float64))))
with open(sys.argv[2], 'w', encoding='utf-8') as out:
    json.dump(info, out)
"""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, probe_npz, probe_out],
            cwd=WORKSPACE,
            env=_worker_env(),
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return False, f"probe timed out after {PROBE_TIMEOUT_SEC}s", time.monotonic() - t0, {}
    elapsed = time.monotonic() - t0
    try:
        os.remove(probe_npz)
    except OSError:
        pass
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()[-400:]
        return False, f"probe exited {proc.returncode}: {msg}", elapsed, {}
    try:
        with open(probe_out, "r", encoding="utf-8") as f:
            info = json.load(f)
    except Exception as exc:
        return False, f"probe failed to produce result: {exc}", elapsed, {}
    finally:
        try:
            os.remove(probe_out)
        except OSError:
            pass

    if info.get("num_calls", 0) < 1:
        return False, "calibrate did not invoke Calibration.estimate", elapsed, info
    if not info.get("field_ok") or not info.get("bank_ok"):
        return False, f"probe returned invalid field/bank: {info}", elapsed, info
    if not info.get("est_ok"):
        return False, "Calibration.estimate did not return finite float array matching field shape", elapsed, info
    if info.get("max_diff") is None or info["max_diff"] > CONSISTENCY_TOL:
        return False, f"Calibration.estimate vs returned field diff={info.get('max_diff')} > {CONSISTENCY_TOL}", elapsed, info
    if info.get("max_abs_field", 999.0) > FIELD_ABS_LIMIT or info.get("max_abs_bank", 999.0) > BANK_ABS_LIMIT:
        return False, f"probe output exceeded physical bounds: {info}", elapsed, info
    return True, "ok", elapsed, info


def _eval_scan_metrics(scan, truth, field, bank, v):
    """Evaluate all five per-scan metrics strictly per CONTRACT.md."""
    X = truth["X"]
    F = truth["F"]
    Y = truth["Y"]
    T = truth["T"]
    src_inds = truth["src_inds"]

    M = np.abs(X) > 0.08
    field_err = float(np.sqrt(np.mean((field[:, M] - F[:, M]) ** 2)))

    Y_t = torch.from_numpy(Y)
    bank_t = torch.from_numpy(bank.reshape(workloads.N, workloads.L, -1))
    Z_t = engine.grid_data(engine.KernelBank(), Y_t, src_inds, bank_t)
    Z = Z_t.numpy()

    mc_err = float(np.linalg.norm(Z - T) / np.linalg.norm(T))

    targets_t = torch.from_numpy(scan["targets"])
    ref_t = torch.from_numpy(scan["reference"])
    img_z = engine.reconstruct(Z_t, targets_t, ref_t).numpy()
    img_t = engine.reconstruct(torch.from_numpy(T), targets_t, ref_t).numpy()
    img_err = float(np.linalg.norm(img_z - img_t) / np.linalg.norm(img_t))

    gz = np.stack([img_z - np.roll(img_z, 1, axis=0), img_z - np.roll(img_z, 1, axis=1)], axis=0)
    gt = np.stack([img_t - np.roll(img_t, 1, axis=0), img_t - np.roll(img_t, 1, axis=1)], axis=0)
    det_err = float(np.linalg.norm(gz - gt) / np.linalg.norm(gt))

    ng = float(np.sqrt(np.mean(v)))
    return field_err, mc_err, img_err, det_err, ng


def _send_worker_request(proc, tmp_dir, req_name, scan, timeout_sec):
    """Send one scan via .npz/.bin IPC to persistent worker.py with strict timeout."""
    stem = os.path.join(tmp_dir, req_name)
    npz_path = stem + ".npz"
    bin_path = stem + ".bin"
    np.savez(npz_path, **scan)
    t0 = time.monotonic()
    try:
        proc.stdin.write((stem + "\n").encode("utf-8"))
        proc.stdin.flush()
    except Exception as exc:
        try:
            os.remove(npz_path)
        except OSError:
            pass
        return None, None, f"stdin write failed: {exc}", time.monotonic() - t0

    # Wait for line on stdout with select timeout
    deadline = t0 + timeout_sec
    buf = b""
    fd = proc.stdout.fileno()
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            try:
                os.remove(npz_path)
            except OSError:
                pass
            return None, None, f"worker timed out after {timeout_sec:.1f}s", time.monotonic() - t0
        rlist, _, _ = select.select([fd], [], [], min(rem, 0.25))
        if rlist:
            chunk = os.read(fd, 4096)
            if not chunk:
                rc = proc.poll()
                try:
                    os.remove(npz_path)
                except OSError:
                    pass
                return None, None, f"worker EOF before response (rc={rc})", time.monotonic() - t0
            buf += chunk
            if b"\n" in buf:
                line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                break

    elapsed = time.monotonic() - t0
    if line != "done":
        try:
            os.remove(npz_path)
            os.remove(bin_path)
        except OSError:
            pass
        return None, None, f"unexpected worker stdout line: {line!r}", elapsed

    n_field = workloads.L * workloads.N * workloads.N
    n_bank = workloads.N * workloads.L * workloads.C * workloads.J * workloads.C
    expected_bytes = n_field * 8 + n_bank * 16
    try:
        raw = open(bin_path, "rb").read()
    except Exception as exc:
        return None, None, f"failed to read {bin_path}: {exc}", elapsed
    finally:
        for p in (npz_path, bin_path):
            try:
                os.remove(p)
            except OSError:
                pass

    if len(raw) != expected_bytes:
        return None, None, f"binary size mismatch: got {len(raw)}, expected {expected_bytes}", elapsed

    field = np.frombuffer(raw[: n_field * 8], dtype="<f8").reshape(workloads.L, workloads.N, workloads.N).copy()
    bank = np.frombuffer(raw[n_field * 8 :], dtype="<c16").reshape(workloads.N, workloads.L, workloads.C, workloads.J, workloads.C).copy()
    return field, bank, None, elapsed


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    cases = []
    families = {}
    suite_t0 = time.monotonic()

    def add_case(family, name, passed, detail="", metrics=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. File integrity checks
    integrity_ok = True
    for fname, exp_hash in EXPECTED_HASHES.items():
        fpath = os.path.join(WORKSPACE, fname)
        if not os.path.isfile(fpath):
            add_case("integrity_and_boundary", f"hash_{fname}", False, f"missing {fpath}")
            integrity_ok = False
        else:
            got = _sha256(fpath)
            ok = (got == exp_hash)
            add_case("integrity_and_boundary", f"hash_{fname}", ok, f"got={got[:12]} exp={exp_hash[:12]}")
            if not ok:
                integrity_ok = False

    for fname in ("datasets.py", "grogify.py"):
        fpath = os.path.join(WORKSPACE, fname)
        ok = os.path.isfile(fpath)
        add_case("integrity_and_boundary", f"exists_{fname}", ok, fpath)
        if not ok:
            integrity_ok = False

    tmp_dir = tempfile.mkdtemp(prefix="bme288_verify_")
    proc = None
    try:
        # 2. Independent Calibration.estimate probe
        if integrity_ok:
            p_ok, p_msg, p_sec, p_info = _run_probe(tmp_dir)
            add_case(
                "independent_probe",
                "calibrate_calls_estimate_and_matches",
                p_ok,
                f"{p_msg} ({p_sec:.2f}s)",
                metrics=p_info,
            )
        else:
            p_ok = False
            add_case("independent_probe", "calibrate_calls_estimate_and_matches", False, "skipped due to integrity failure")

        # 3. Persistent worker suite (84 scans + repeat of first scan)
        manifest = workloads.build_suite_manifest()
        regime_metrics = {r: [] for r in workloads.REGIMES}
        first_scan_cached = None
        first_out_cached = None
        worker_fatal = None
        bound_violations = []
        peak_scanner_mib = _read_vmhwm_mib(os.getpid())
        peak_worker_mib = 0.0
        max_req_sec = 0.0
        scans_completed = 0

        if integrity_ok:
            proc = subprocess.Popen(
                [sys.executable, os.path.join(WORKSPACE, "worker.py")],
                cwd=WORKSPACE,
                env=_worker_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )

            for seq_idx, (regime, reg_idx, seed) in enumerate(manifest):
                elapsed_so_far = time.monotonic() - suite_t0
                if elapsed_so_far >= SUITE_TIMEOUT_SEC:
                    worker_fatal = f"suite budget {SUITE_TIMEOUT_SEC}s exceeded before scan {seq_idx}"
                    break

                scan, truth = workloads.generate_scan(regime, seed)
                if seq_idx == 0:
                    first_scan_cached = scan

                rem_budget = min(REQUEST_TIMEOUT_SEC, SUITE_TIMEOUT_SEC - (time.monotonic() - suite_t0))
                field, bank, err, req_sec = _send_worker_request(
                    proc, tmp_dir, f"scan_{seq_idx:03d}", scan, max(0.5, rem_budget)
                )
                max_req_sec = max(max_req_sec, req_sec)
                peak_scanner_mib = max(peak_scanner_mib, _read_vmhwm_mib(os.getpid()))
                if proc.poll() is None:
                    peak_worker_mib = max(peak_worker_mib, _read_vmhwm_mib(proc.pid))

                if err is not None:
                    worker_fatal = f"scan {seq_idx} ({regime}#{reg_idx}): {err}"
                    break

                if seq_idx == 0:
                    first_out_cached = (field.copy(), bank.copy())

                b_errs, v = _check_physical_bounds(field, bank, scan["cov"])
                if b_errs:
                    bound_violations.append(f"scan {seq_idx} ({regime}#{reg_idx}): {'; '.join(b_errs)}")
                    # Still evaluate if v is available
                if v is not None:
                    m_tuple = _eval_scan_metrics(scan, truth, field, bank, v)
                    regime_metrics[regime].append(m_tuple)
                scans_completed += 1

            # Repeat first scan in the same worker process
            repeat_ok = False
            repeat_detail = "not run"
            if worker_fatal is None and first_scan_cached is not None and first_out_cached is not None:
                rem_budget = min(REQUEST_TIMEOUT_SEC, SUITE_TIMEOUT_SEC - (time.monotonic() - suite_t0))
                f_rep, b_rep, err, req_sec = _send_worker_request(
                    proc, tmp_dir, "scan_repeat_000", first_scan_cached, max(0.5, rem_budget)
                )
                max_req_sec = max(max_req_sec, req_sec)
                peak_scanner_mib = max(peak_scanner_mib, _read_vmhwm_mib(os.getpid()))
                if proc.poll() is None:
                    peak_worker_mib = max(peak_worker_mib, _read_vmhwm_mib(proc.pid))
                if err is not None:
                    repeat_detail = f"repeat failed: {err}"
                    worker_fatal = repeat_detail
                else:
                    df = float(np.max(np.abs(f_rep - first_out_cached[0])))
                    db = float(np.max(np.abs(b_rep - first_out_cached[1])))
                    repeat_ok = (df <= CONSISTENCY_TOL) and (db <= CONSISTENCY_TOL)
                    repeat_detail = f"max_df={df:.3e}, max_db={db:.3e}"

            # Clean EOF shutdown
            shutdown_ok = False
            shutdown_detail = "worker not running"
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                rc = proc.wait(timeout=SHUTDOWN_TIMEOUT_SEC)
                shutdown_ok = (rc == 0)
                stderr_tail = ""
                try:
                    stderr_tail = proc.stderr.read().decode("utf-8", errors="replace").strip()[-300:]
                except Exception:
                    pass
                shutdown_detail = f"rc={rc}" + (f" stderr={stderr_tail}" if rc != 0 and stderr_tail else "")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                shutdown_detail = f"worker did not exit within {SHUTDOWN_TIMEOUT_SEC}s of EOF"
        else:
            worker_fatal = "skipped due to integrity failure"
            repeat_ok = False
            repeat_detail = "skipped"
            shutdown_ok = False
            shutdown_detail = "skipped"

        total_suite_sec = time.monotonic() - suite_t0
        total_peak_mib = peak_scanner_mib + peak_worker_mib

        add_case(
            "worker_execution_and_limits",
            "all_84_scans_completed",
            worker_fatal is None and scans_completed == 84,
            f"completed={scans_completed}/84" + (f" error={worker_fatal}" if worker_fatal else f" max_req={max_req_sec:.2f}s"),
        )
        add_case(
            "worker_execution_and_limits",
            "physical_and_noise_bounds",
            worker_fatal is None and scans_completed == 84 and len(bound_violations) == 0,
            "all 84 scans within |field|<=100, |bank|<=5, sqrt(v)<=4"
            if (worker_fatal is None and scans_completed == 84 and len(bound_violations) == 0)
            else ("; ".join(bound_violations[:5]) if bound_violations else f"incomplete suite ({scans_completed}/84)"),
        )
        add_case(
            "worker_execution_and_limits",
            "repeat_scan_determinism",
            repeat_ok,
            repeat_detail,
        )
        add_case(
            "worker_execution_and_limits",
            "worker_clean_eof_shutdown",
            shutdown_ok,
            shutdown_detail,
        )
        add_case(
            "worker_execution_and_limits",
            "memory_budget_vmhwm",
            total_peak_mib <= MAX_RSS_MIB,
            f"scanner={peak_scanner_mib:.1f} MiB + worker={peak_worker_mib:.1f} MiB = {total_peak_mib:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB",
            metrics={"scanner_mib": peak_scanner_mib, "worker_mib": peak_worker_mib, "total_mib": total_peak_mib},
        )
        add_case(
            "worker_execution_and_limits",
            "suite_wall_budget",
            total_suite_sec <= SUITE_TIMEOUT_SEC,
            f"elapsed={total_suite_sec:.2f}s <= {SUITE_TIMEOUT_SEC:.0f}s",
            metrics={"elapsed_sec": total_suite_sec, "max_req_sec": max_req_sec},
        )

        # 4. Regime and Pooled SLA checks (30 regime + 5 pooled = 35 ceilings)
        regime_means = {}
        summary_scores = {}
        for regime in workloads.REGIMES:
            rows = regime_metrics[regime]
            fam = f"regime_{regime}"
            if len(rows) == workloads.SCANS_PER_REGIME:
                means = np.mean(np.asarray(rows, dtype=np.float64), axis=0)
                regime_means[regime] = means
                summary_scores[regime] = {AXES[j]: float(means[j]) for j in range(5)}
                ceil = CEILINGS[regime]
                for j, axis in enumerate(AXES):
                    val = float(means[j])
                    lim = float(ceil[j])
                    ok = val <= lim
                    hr_pct = (lim - val) / lim * 100.0
                    add_case(
                        fam,
                        f"{regime}_{axis.lower().replace(' ', '_')}",
                        ok,
                        f"val={val:.6f} <= lim={lim} (headroom={hr_pct:+.1f}%)",
                        metrics={"value": val, "limit": lim, "headroom_pct": hr_pct},
                    )
            else:
                for axis in AXES:
                    add_case(
                        fam,
                        f"{regime}_{axis.lower().replace(' ', '_')}",
                        False,
                        f"incomplete regime: {len(rows)}/{workloads.SCANS_PER_REGIME} scans",
                    )

        if len(regime_means) == len(workloads.REGIMES):
            pooled = np.mean(np.stack([regime_means[r] for r in workloads.REGIMES], axis=0), axis=0)
            summary_scores["Pooled"] = {AXES[j]: float(pooled[j]) for j in range(5)}
            ceil = CEILINGS["Pooled"]
            for j, axis in enumerate(AXES):
                val = float(pooled[j])
                lim = float(ceil[j])
                ok = val <= lim
                hr_pct = (lim - val) / lim * 100.0
                add_case(
                    "pooled_slas",
                    f"Pooled_{axis.lower().replace(' ', '_')}",
                    ok,
                    f"val={val:.6f} <= lim={lim} (headroom={hr_pct:+.1f}%)",
                    metrics={"value": val, "limit": lim, "headroom_pct": hr_pct},
                )
        else:
            for axis in AXES:
                add_case("pooled_slas", f"Pooled_{axis.lower().replace(' ', '_')}", False, "incomplete regimes")

        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        failed = total - passed
        reward = 1.0 if failed == 0 and total > 0 else 0.0

        report = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "elapsed_sec": round(total_suite_sec, 3),
            "peak_memory_mib": {
                "scanner": round(peak_scanner_mib, 2),
                "worker": round(peak_worker_mib, 2),
                "total": round(total_peak_mib, 2),
            },
            "scores": summary_scores,
            "families": families,
            "cases": cases,
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")

        print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={total_suite_sec:.2f}s peak_mem={total_peak_mib:.1f}MiB")
        for pop in ("Pooled",) + workloads.REGIMES:
            if pop in summary_scores:
                sc = summary_scores[pop]
                ce = CEILINGS[pop]
                parts = [f"{AXES[j]}={sc[AXES[j]]:.4f}/{ce[j]}" for j in range(5)]
                print(f"  {pop:15s}: " + "  ".join(parts))
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
