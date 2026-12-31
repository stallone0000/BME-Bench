"""End-to-end verifier for multicoil MRI motion+B0 local kernel calibration.

Enforces every interface, integrity, anti-bypass, determinism, memory, physical bound,
regime ceiling (30 inequalities), and pooled ceiling (5 inequalities) in CONTRACT.md.
"""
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

sys.path.insert(0, "/workspace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from workloads import (
    N_COILS,
    N_SHOTS,
    N_SIDE,
    N_TAPS,
    REGIME_SPECS,
    iter_suite_specs,
    simulate_scan,
)

FIXED_SHA256 = {
    "/workspace/engine.py": "485b26567aeba7a1e2e196139663a1733db8926b7bd5ba0ef0b92fefcb935397",
    "/workspace/worker.py": "f9b2270c80c06bc1970c0213ac8898289615e6e32310f760d51f824b19134c5a",
}

POOLED_CEILINGS = {'field': 0.586, 'multicoil': 0.0895, 'image': 0.0725, 'detail': 0.103, 'noise_gain': 0.742}
REGIME_CEILINGS = {
    "Respiratory": {'field': 0.59, 'multicoil': 0.087, 'image': 0.071, 'detail': 0.1, 'noise_gain': 0.78},
    "Reposition": {'field': 0.609, 'multicoil': 0.0865, 'image': 0.0705, 'detail': 0.102, 'noise_gain': 0.733},
    "Susceptibility": {'field': 0.589, 'multicoil': 0.085, 'image': 0.069, 'detail': 0.102, 'noise_gain': 0.845},
    "LateEcho": {'field': 0.55, 'multicoil': 0.104, 'image': 0.084, 'detail': 0.116, 'noise_gain': 0.8},
    "Coupling": {'field': 0.57, 'multicoil': 0.083, 'image': 0.065, 'detail': 0.094, 'noise_gain': 0.58},
    "Intermittent": {'field': 0.7, 'multicoil': 0.105, 'image': 0.085, 'detail': 0.118, 'noise_gain': 0.78},
}

MAX_FIELD_ABS = 100.0
MAX_BANK_ABS = 5.0
MAX_LOCAL_NOISE_GAIN = 4.0
MAX_MEM_MIB = 3072.0
SCAN_TIMEOUT_SEC = 45.0
SUITE_TIME_BUDGET_SEC = 540.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vmhwm_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


def check_fixed_hashes():
    details = {}
    ok = True
    for path, expected in FIXED_SHA256.items():
        if not os.path.isfile(path):
            details[path] = {"ok": False, "error": "missing"}
            ok = False
        else:
            actual = sha256_file(path)
            match = actual == expected
            details[path] = {"ok": match, "actual": actual, "expected": expected}
            if not match:
                ok = False
    return ok, details


def run_antibypass_probe(probe_scan, tmp_dir):
    """Verify grogify.calibrate genuinely calls datasets.Calibration.estimate."""
    probe_npz = os.path.join(tmp_dir, "probe_scan.npz")
    np.savez(probe_npz, **probe_scan)
    probe_code = (
        "import json, sys, numpy as np\n"
        "sys.path.insert(0, '/workspace')\n"
        "import datasets\n"
        "orig = datasets.Calibration.estimate\n"
        "calls = []\n"
        "def wrapped(self, *a, **kw):\n"
        "    out = orig(self, *a, **kw)\n"
        "    calls.append(out)\n"
        "    return out\n"
        "datasets.Calibration.estimate = wrapped\n"
        "import grogify\n"
        "with np.load(sys.argv[1], allow_pickle=False) as f:\n"
        "    scan = dict(f)\n"
        "field, bank = grogify.calibrate(scan)\n"
        "est_ok = (\n"
        "    len(calls) >= 1\n"
        "    and isinstance(calls[-1], np.ndarray)\n"
        "    and calls[-1].shape == field.shape\n"
        "    and calls[-1].dtype.kind == 'f'\n"
        "    and bool(np.isfinite(calls[-1]).all())\n"
        "    and bool(np.max(np.abs(calls[-1]-field)) <= 1e-10)\n"
        ")\n"
        "print(json.dumps({'calls': len(calls), 'est_ok': est_ok}))\n"
    )
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, probe_npz],
            cwd="/workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return False, {
                "error": f"probe_rc={proc.returncode}",
                "stderr": proc.stderr[-800:],
            }
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return False, {"error": "empty_probe_stdout", "stderr": proc.stderr[-800:]}
        info = json.loads(lines[-1])
        return bool(info.get("est_ok", False)), info
    except Exception as exc:
        return False, {"error": repr(exc)}


def grad_2d(img):
    return np.stack(
        [img - np.roll(img, 1, axis=-2), img - np.roll(img, 1, axis=-1)], axis=0
    )


def compute_noise_gain(bank, cov):
    chol = np.linalg.cholesky(cov)
    """Compute per-sample local noise gain v[i, l] accounting for duplicate boundary taps."""
    n, l_cnt, c_cnt, j_cnt, _ = bank.shape
    v = np.zeros((n, l_cnt), dtype=np.float64)
    for i in range(n):
        h = np.clip(i + np.arange(j_cnt) - 2, 0, n - 1)
        for u in np.unique(h):
            mask = h == u
            b_u = bank[i][:, :, mask, :].sum(axis=2)  # (L, C, C)
            v[i] += np.sum(np.abs(b_u @ chol) ** 2, axis=(1, 2)) / float(c_cnt)
    return v


def evaluate_scan(engine_mod, scan, truth, field, bank):
    x_true = truth["X"]
    f_true = truth["F"]
    y_meas = truth["Y"]
    t_clean = truth["T"]

    max_field = float(np.max(np.abs(field)))
    max_bank = float(np.max(np.abs(bank)))
    v = compute_noise_gain(bank, scan["cov"])
    max_local_ng = float(np.sqrt(np.max(v)))
    noise_gain = float(np.sqrt(np.mean(v)))

    bounds_ok = (
        bool(np.isfinite(field).all())
        and bool(np.isfinite(bank).all())
        and max_field <= MAX_FIELD_ABS
        and max_bank <= MAX_BANK_ABS
        and max_local_ng <= MAX_LOCAL_NOISE_GAIN
    )

    mask = np.abs(x_true) > 0.08
    field_err = float(np.sqrt(np.mean((field[:, mask] - f_true[:, mask]) ** 2)))

    n, l_cnt = bank.shape[0], bank.shape[1]
    z_t = engine_mod.grid_data(
        engine_mod.KernelBank(),
        torch.tensor(y_meas, dtype=torch.complex128),
        truth["src_inds"],
        torch.tensor(bank.reshape(n, l_cnt, -1), dtype=torch.complex128),
    )
    z_arr = z_t.numpy()
    multicoil_err = float(np.linalg.norm(z_arr - t_clean) / np.linalg.norm(t_clean))

    maps_t = torch.tensor(scan["reference"], dtype=torch.complex128)
    rz = engine_mod.reconstruct(z_t, truth["targets_t"], maps_t).numpy()
    rt = engine_mod.reconstruct(
        torch.tensor(t_clean, dtype=torch.complex128), truth["targets_t"], maps_t
    ).numpy()
    image_err = float(np.linalg.norm(rz - rt) / np.linalg.norm(rt))
    detail_err = float(
        np.linalg.norm(grad_2d(rz) - grad_2d(rt)) / np.linalg.norm(grad_2d(rt))
    )

    return {
        "bounds_ok": bounds_ok,
        "max_field_abs": max_field,
        "max_bank_abs": max_bank,
        "max_local_noise_gain": max_local_ng,
        "field": field_err,
        "multicoil": multicoil_err,
        "image": image_err,
        "detail": detail_err,
        "noise_gain": noise_gain,
    }


def query_worker(proc, tmp_dir, tag, scan, timeout_sec):
    prefix = os.path.join(tmp_dir, tag)
    npz_path = prefix + ".npz"
    bin_path = prefix + ".bin"
    np.savez(npz_path, **scan)
    try:
        if proc.poll() is not None:
            return None, None, f"worker_exited_rc={proc.returncode}"
        proc.stdin.write(prefix + "\n")
        proc.stdin.flush()
        ready, _, _ = select.select([proc.stdout], [], [], timeout_sec)
        if not ready:
            return None, None, f"worker_timeout>{timeout_sec}s"
        line = proc.stdout.readline()
        if not line:
            return None, None, f"worker_eof_rc={proc.poll()}"
        if line.strip() != "done":
            return None, None, f"unexpected_worker_stdout={line.strip()!r}"
        if not os.path.isfile(bin_path):
            return None, None, "missing_bin_output"

        field_count = N_SHOTS * N_SIDE * N_SIDE
        bank_count = N_SIDE * N_SHOTS * N_COILS * N_TAPS * N_COILS
        expected_bytes = field_count * 8 + bank_count * 16
        actual_bytes = os.path.getsize(bin_path)
        if actual_bytes != expected_bytes:
            return None, None, f"bad_bin_size={actual_bytes}_expected={expected_bytes}"

        raw = np.fromfile(bin_path, dtype=np.uint8)
        field = (
            np.frombuffer(raw[: field_count * 8], dtype="<f8")
            .reshape(N_SHOTS, N_SIDE, N_SIDE)
            .copy()
        )
        bank = (
            np.frombuffer(raw[field_count * 8 :], dtype="<c16")
            .reshape(N_SIDE, N_SHOTS, N_COILS, N_TAPS, N_COILS)
            .copy()
        )
        return field, bank, None
    finally:
        for p in (npz_path, bin_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def write_outputs(log_dir, results, reward):
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t0 = time.monotonic()
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    threadpool_limits(limits=1, user_api="blas")
    log_dir = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")
    tmp_dir = tempfile.mkdtemp(prefix="bme288_verify_")

    cases = []
    families = {}
    worker_proc = None

    def add_case(name, family, passed, info=None):
        cases.append({"name": name, "family": family, "pass": bool(passed), "info": info or {}})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    try:
        # 1. Fixed file integrity check
        hashes_ok, hash_details = check_fixed_hashes()
        add_case("fixed_file_integrity", "integrity", hashes_ok, hash_details)
        if not hashes_ok:
            results = {
                "counts": {
                    "total": len(cases),
                    "pass": sum(1 for c in cases if c["pass"]),
                    "fail": sum(1 for c in cases if not c["pass"]),
                },
                "families": families,
                "cases": cases,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "abort_reason": "fixed_file_integrity_failed",
            }
            write_outputs(log_dir, results, 0.0)
            return

        import engine as engine_mod

        # Generate first scan for anti-bypass probe and determinism replay
        suite_specs = list(iter_suite_specs())
        first_regime, first_idx, first_seed, first_kw = suite_specs[0]
        first_scan, first_truth = simulate_scan(first_seed, engine_mod, **first_kw)

        # 2. Anti-bypass probe (datasets.Calibration.estimate genuinely invoked by grogify.calibrate)
        probe_ok, probe_info = run_antibypass_probe(first_scan, tmp_dir)
        add_case("antibypass_calibration_path", "integrity", probe_ok, probe_info)

        # 3. Launch single persistent worker process in /workspace
        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        worker_proc = subprocess.Popen(
            [sys.executable, "/workspace/worker.py"],
            cwd="/workspace",
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

        regime_metrics = {name: [] for name, _, _ in REGIME_SPECS}
        first_worker_out = None
        worker_peak_mib = 0.0
        worker_aborted = None

        for idx, (regime_name, scan_idx, seed, kw) in enumerate(suite_specs):
            if time.monotonic() - t0 > SUITE_TIME_BUDGET_SEC:
                worker_aborted = "suite_time_budget_exceeded"
                add_case(
                    f"{regime_name}_scan_{scan_idx}",
                    regime_name,
                    False,
                    {"error": worker_aborted},
                )
                break

            if idx == 0:
                scan, truth = first_scan, first_truth
            else:
                scan, truth = simulate_scan(seed, engine_mod, **kw)

            field, bank, err = query_worker(
                worker_proc, tmp_dir, f"scan_{idx:02d}", scan, SCAN_TIMEOUT_SEC
            )
            worker_peak_mib = max(worker_peak_mib, read_vmhwm_mib(worker_proc.pid))

            if err is not None:
                worker_aborted = err
                add_case(
                    f"{regime_name}_scan_{scan_idx}",
                    regime_name,
                    False,
                    {"error": err},
                )
                break

            if idx == 0:
                first_worker_out = (field.copy(), bank.copy())

            m = evaluate_scan(engine_mod, scan, truth, field, bank)
            regime_metrics[regime_name].append(m)
            add_case(
                f"{regime_name}_scan_{scan_idx}",
                regime_name,
                m["bounds_ok"],
                {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()},
            )

        # 4. Determinism & zero cross-scan state leakage check (re-run scan 0 on same worker)
        det_ok = False
        det_info = {}
        if worker_aborted is None and first_worker_out is not None:
            f_rep, b_rep, err_rep = query_worker(
                worker_proc, tmp_dir, "scan_repeat_0", first_scan, SCAN_TIMEOUT_SEC
            )
            worker_peak_mib = max(worker_peak_mib, read_vmhwm_mib(worker_proc.pid))
            if err_rep is not None:
                det_info = {"error": err_rep}
            else:
                df = float(np.max(np.abs(f_rep - first_worker_out[0])))
                db = float(np.max(np.abs(b_rep - first_worker_out[1])))
                det_ok = (df <= 1e-10) and (db <= 1e-10)
                det_info = {"max_field_diff": df, "max_bank_diff": db}
        else:
            det_info = {"error": worker_aborted or "skipped"}
        add_case("determinism_and_no_state_leak", "integrity", det_ok, det_info)

        # Close worker cleanly and capture final memory peak
        worker_stderr = ""
        if worker_proc is not None:
            worker_peak_mib = max(worker_peak_mib, read_vmhwm_mib(worker_proc.pid))
            try:
                _, err_txt = worker_proc.communicate(timeout=10)
                worker_stderr = (err_txt or "")[-1200:]
            except Exception:
                worker_proc.kill()
                try:
                    worker_proc.communicate(timeout=5)
                except Exception:
                    pass

        self_peak_mib = read_vmhwm_mib(os.getpid())
        total_peak_mib = worker_peak_mib + self_peak_mib
        mem_ok = total_peak_mib <= MAX_MEM_MIB and time.monotonic()-t0 <= SUITE_TIME_BUDGET_SEC and worker_proc.returncode == 0
        add_case(
            "resource_and_worker_exit",
            "resource",
            mem_ok,
            {
                "worker_peak_mib": round(worker_peak_mib, 2),
                "verifier_peak_mib": round(self_peak_mib, 2),
                "total_peak_mib": round(total_peak_mib, 2),
                "limit_mib": MAX_MEM_MIB,
                "exit_status": worker_proc.returncode,
                "suite_budget_sec": SUITE_TIME_BUDGET_SEC,
            },
        )

        # 5. Aggregate 6 regimes (30 regime inequalities) and pooled scores (5 inequalities)
        axes = ("field", "multicoil", "image", "detail", "noise_gain")
        regime_summary = {}
        all_regimes_complete = True
        for regime_name, count, _ in REGIME_SPECS:
            items = regime_metrics[regime_name]
            if len(items) != count:
                all_regimes_complete = False
                regime_summary[regime_name] = {"complete": False, "count": len(items), "expected": count}
                for ax in axes:
                    add_case(
                        f"regime_sla_{regime_name}_{ax}",
                        "regime_sla",
                        False,
                        {"error": "incomplete_regime"},
                    )
                continue
            means = {ax: float(np.mean([it[ax] for it in items])) for ax in axes}
            regime_summary[regime_name] = {
                "complete": True,
                "count": count,
                **{ax: round(means[ax], 6) for ax in axes},
            }
            for ax in axes:
                val = means[ax]
                ceil = REGIME_CEILINGS[regime_name][ax]
                passed = val <= ceil
                add_case(
                    f"regime_sla_{regime_name}_{ax}",
                    "regime_sla",
                    passed,
                    {"value": val, "ceiling": ceil, "headroom_pct": round((1.0 - val / ceil) * 100.0, 2)},
                )

        pooled_summary = {}
        if all_regimes_complete:
            for ax in axes:
                val = float(
                    np.mean([
                        np.mean([it[ax] for it in regime_metrics[rname]])
                        for rname, _, _ in REGIME_SPECS
                    ])
                )
                ceil = POOLED_CEILINGS[ax]
                passed = val <= ceil
                pooled_summary[ax] = {
                    "value": val,
                    "ceiling": ceil,
                    "headroom_pct": round((1.0 - val / ceil) * 100.0, 2),
                    "pass": passed,
                }
                add_case(
                    f"pooled_sla_{ax}",
                    "pooled_sla",
                    passed,
                    pooled_summary[ax],
                )
        else:
            for ax in axes:
                add_case(
                    f"pooled_sla_{ax}",
                    "pooled_sla",
                    False,
                    {"error": "incomplete_suite"},
                )

        total = len(cases)
        n_pass = sum(1 for c in cases if c["pass"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

        results = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "pooled": pooled_summary,
            "regimes": regime_summary,
            "resource": {
                "worker_peak_mib": round(worker_peak_mib, 2),
                "verifier_peak_mib": round(self_peak_mib, 2),
                "total_peak_mib": round(total_peak_mib, 2),
                "elapsed_sec": round(time.monotonic() - t0, 3),
            },
            "worker_stderr_tail": worker_stderr,
            "cases": cases,
        }
        write_outputs(log_dir, results, reward)

    except Exception as exc:
        results = {
            "counts": {"total": max(1, len(cases)), "pass": 0, "fail": max(1, len(cases))},
            "families": families,
            "cases": cases,
            "fatal_error": repr(exc),
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        write_outputs(log_dir, results, 0.0)
    finally:
        if worker_proc is not None and worker_proc.poll() is None:
            try:
                worker_proc.kill()
                worker_proc.wait(timeout=5)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
