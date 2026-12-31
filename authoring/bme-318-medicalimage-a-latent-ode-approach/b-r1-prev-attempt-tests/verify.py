"""Independent blind verifier orchestrator for bme-318-medicalimage-a-latent-ode-approach."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import pwd
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure /workspace frozen modules and /tests are importable for dataset/scoring
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(os.environ.get("BME_WORKSPACE_DIR", "/workspace"))
RESULTS_DIR = Path(os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier"))

EXPECTED_GRAPH_SHA256 = "7cdbc71720c4e6b545514f46744c0c92fffee13e237644d58a9efed07d9807e6"
EXPECTED_MEASURES_SHA256 = "cf2bc037d73d6852991d1e6aa8f2e07594a1d9934556517847a64b6b5f372684"
EXPECTED_MODULES_PREFIX_LEN = 9367
EXPECTED_MODULES_PREFIX_SHA256 = "76ef2047181b1ce6bd07b65f4d61f671de4f59468bee0c5c02dd4d2456fddcc3"
MODULES_MARKER = b"# --- posterior extension ---"

SUBPROCESS_TIMEOUT_SEC = 900.0
MAX_RSS_MIB = 3072.0
REPEAT_TOL = 1e-9

DRIVER_SOURCE = r'''
import os
import pickle
import resource
import sys
import traceback
import numpy as np


def _validate_output(out):
    if not isinstance(out, tuple) or len(out) != 2:
        raise TypeError(f"Expected 2-tuple, got {type(out).__name__}")
    z, clocks = out
    for name, arr, shape in (("Z", z, (2, 8, 3)), ("clocks", clocks, (6, 2))):
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
        if not np.issubdtype(arr.dtype, np.floating):
            raise TypeError(f"{name} must be real floating dtype, got {arr.dtype}")
        if arr.shape != shape:
            raise ValueError(f"{name} shape must be {shape}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")
    return np.array(z, dtype=np.float64, copy=True), np.array(clocks, dtype=np.float64, copy=True)


def _peak_rss_mib():
    # Linux: ru_maxrss is in KiB; also check /proc/self/status VmHWM for accuracy
    rss_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    val = float(line.split()[1])
                    rss_kib = max(rss_kib, val)
                    break
    except OSError:
        pass
    return rss_kib / 1024.0


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    src_dir = os.path.dirname(os.path.abspath(__file__))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import modules

    encoder = modules.PosteriorEncoder()
    # Stream sequentially from a single open file handle to keep RAM overhead minimal
    results = []
    with open(in_path, "rb") as fh:
        n_cases = pickle.load(fh)
        for _ in range(n_cases):
            case = pickle.load(fh)
            out = encoder(case)
            z64, c64 = _validate_output(out)
            results.append((z64, c64))

    payload = {
        "results": results,
        "peak_rss_mib": _peak_rss_mib(),
    }
    with open(out_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        err_path = sys.argv[3]
        with open(err_path, "w", encoding="utf-8") as fh:
            fh.write(traceback.format_exc())
        sys.exit(1)
'''


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _snapshot_workspace(ws: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for entry in sorted(ws.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            snap[entry.name] = f"SYMLINK:{os.readlink(entry)}"
        elif entry.is_file():
            snap[entry.name] = _sha256_file(entry)
        elif entry.is_dir():
            snap[entry.name] = "DIR"
    return snap


def _check_submission_integrity(ws: Path) -> tuple[bool, list[str], list[Path]]:
    errors: list[str] = []
    py_files: list[Path] = []

    if not ws.is_dir():
        return False, [f"Workspace directory missing: {ws}"], []

    for req in ("graph.py", "measures.py", "modules.py"):
        p = ws / req
        if not p.exists():
            errors.append(f"Missing required file: {req}")
        elif p.is_symlink() or not p.is_file():
            errors.append(f"Required file must be a regular non-symlink file: {req}")

    if (ws / "_run.py").exists() or (ws / "_run.py").is_symlink():
        errors.append("Reserved filename _run.py must not exist in workspace")

    if not errors:
        g_hash = _sha256_file(ws / "graph.py")
        if g_hash != EXPECTED_GRAPH_SHA256:
            errors.append(f"graph.py modified (sha256={g_hash})")

        m_hash = _sha256_file(ws / "measures.py")
        if m_hash != EXPECTED_MEASURES_SHA256:
            errors.append(f"measures.py modified (sha256={m_hash})")

        mod_bytes = (ws / "modules.py").read_bytes()
        if len(mod_bytes) < EXPECTED_MODULES_PREFIX_LEN:
            errors.append("modules.py shorter than frozen prefix")
        else:
            prefix = mod_bytes[:EXPECTED_MODULES_PREFIX_LEN]
            p_hash = _sha256_bytes(prefix)
            if p_hash != EXPECTED_MODULES_PREFIX_SHA256:
                errors.append(f"modules.py frozen prefix modified (sha256={p_hash})")
            elif not prefix.endswith(MODULES_MARKER):
                errors.append("modules.py missing exact '# --- posterior extension ---' marker")
            elif len(mod_bytes) > EXPECTED_MODULES_PREFIX_LEN and mod_bytes[EXPECTED_MODULES_PREFIX_LEN:EXPECTED_MODULES_PREFIX_LEN + 1] not in (b"\n", b"\r"):
                errors.append("modules.py marker line was altered")

    for entry in sorted(ws.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".py") and not entry.is_symlink() and entry.is_file():
            py_files.append(entry)

    return len(errors) == 0, errors, py_files


def _write_outputs(results: dict[str, Any], reward: float) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(RESULTS_DIR / "reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main() -> int:
    t0 = time.monotonic()
    cases_report: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record_case(family: str, name: str, passed: bool, detail: Any = None) -> None:
        cases_report.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Submission integrity check
    ws_before = _snapshot_workspace(WORKSPACE_DIR)
    ok_int, int_errors, py_files = _check_submission_integrity(WORKSPACE_DIR)
    record_case("integrity", "workspace_integrity", ok_int, {"errors": int_errors})
    if not ok_int:
        results = {
            "counts": {
                "total": len(cases_report),
                "pass": sum(1 for c in cases_report if c["passed"]),
                "fail": sum(1 for c in cases_report if not c["passed"]),
            },
            "families": families,
            "cases": cases_report,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, 0.0)
        return 0

    # Import frozen modules cleanly from a clean isolated copy of ONLY the frozen files
    # so candidate code never runs inside the verifier process!
    tmp_root = Path(tempfile.mkdtemp(prefix="bme318_verify_"))
    try:
        os.chmod(tmp_root, 0o755)
        ref_dir = tmp_root / "ref_mod"
        ref_dir.mkdir(mode=0o755)
        shutil.copy2(WORKSPACE_DIR / "graph.py", ref_dir / "graph.py")
        shutil.copy2(WORKSPACE_DIR / "measures.py", ref_dir / "measures.py")
        # Write ONLY the frozen prefix of modules.py to ref_dir so verifier never executes candidate code
        mod_prefix = (WORKSPACE_DIR / "modules.py").read_bytes()[:EXPECTED_MODULES_PREFIX_LEN] + b"\n"
        (ref_dir / "modules.py").write_bytes(mod_prefix)

        sys.path.insert(0, str(TESTS_DIR))
        sys.path.insert(0, str(ref_dir))
        import dataset
        import modules as ref_modules
        import scoring

        # 2. Generate hidden benchmark deterministically
        t_gen0 = time.monotonic()
        bench = dataset.generate_benchmark(seed=20260318)
        gen_sec = time.monotonic() - t_gen0

        scored = bench["scored"]
        boundary = bench["boundary"]
        repeat_indices = bench["repeat_indices"]

        # Build call sequence: 960 scored + 5 boundary + 6 out-of-order repeats = 971
        call_cases: list[dict[str, Any]] = []
        for item in scored:
            call_cases.append(item["case"])
        for item in boundary:
            call_cases.append(item["case"])
        for ridx in repeat_indices:
            call_cases.append(scored[ridx]["case"])

        # 3. Prepare isolated read-only source directory for candidate subprocess
        src_dir = tmp_root / "isolated_src"
        src_dir.mkdir(mode=0o755)
        for p in py_files:
            dst = src_dir / p.name
            shutil.copy2(p, dst)
            os.chmod(dst, 0o444)
        driver_path = src_dir / "_run.py"
        driver_path.write_text(DRIVER_SOURCE, encoding="utf-8")
        os.chmod(driver_path, 0o444)
        os.chmod(src_dir, 0o555)

        io_dir = tmp_root / "io"
        io_dir.mkdir(mode=0o777)
        os.chmod(io_dir, 0o777)
        in_path = io_dir / "cases.pkl"
        out_path = io_dir / "outputs.pkl"
        err_path = io_dir / "error.txt"

        with open(in_path, "wb") as fh:
            pickle.dump(len(call_cases), fh, protocol=pickle.HIGHEST_PROTOCOL)
            for c in call_cases:
                pickle.dump(c, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.chmod(in_path, 0o444)

        # Snapshot isolated_src before execution
        src_before = {p.name: _sha256_file(p) for p in sorted(src_dir.iterdir(), key=lambda x: x.name)}

        # 4. Run candidate subprocess as unprivileged 'nobody' with read-only source
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": str(src_dir),
            "HOME": str(io_dir),
        })

        preexec = None
        if os.geteuid() == 0:
            pw = pwd.getpwnam("nobody")
            def _drop_privs() -> None:
                os.setgid(pw.pw_gid)
                os.setuid(pw.pw_uid)
            preexec = _drop_privs

        t_sub0 = time.monotonic()
        timed_out = False
        proc_rc = -1
        proc_stdout = ""
        proc_stderr = ""
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(driver_path), str(in_path), str(out_path), str(err_path)],
                cwd=str(src_dir),
                env=env,
                preexec_fn=preexec,
                capture_output=True,
                text=True,
                timeout=SUBPROCESS_TIMEOUT_SEC,
            )
            proc_rc = proc.returncode
            proc_stdout = proc.stdout
            proc_stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            proc_stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            proc_stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        sub_sec = time.monotonic() - t_sub0

        # Check source and workspace unchanged on exit
        src_after = {p.name: _sha256_file(p) for p in sorted(src_dir.iterdir(), key=lambda x: x.name) if p.is_file()}
        ws_after = _snapshot_workspace(WORKSPACE_DIR)
        unchanged_ok = (src_after == src_before) and (ws_after == ws_before)
        record_case("integrity", "files_unchanged_on_exit", unchanged_ok, {
            "isolated_src_unchanged": src_after == src_before,
            "workspace_unchanged": ws_after == ws_before,
        })

        err_trace = err_path.read_text(encoding="utf-8")[:2000] if err_path.exists() else ""
        exec_ok = (not timed_out) and (proc_rc == 0) and out_path.exists()
        record_case("execution", "candidate_subprocess", exec_ok, {
            "returncode": proc_rc,
            "timed_out": timed_out,
            "elapsed_sec": round(sub_sec, 3),
            "error_tail": err_trace[-600:] if err_trace else proc_stderr[-600:],
        })

        stdout_clean = (proc_stdout == "")
        record_case("execution", "stdout_clean", stdout_clean, {
            "stdout_len": len(proc_stdout),
            "stdout_preview": proc_stdout[:200],
        })

        if not exec_ok:
            results = {
                "counts": {
                    "total": len(cases_report),
                    "pass": sum(1 for c in cases_report if c["passed"]),
                    "fail": sum(1 for c in cases_report if not c["passed"]),
                },
                "families": families,
                "cases": cases_report,
                "gen_sec": round(gen_sec, 3),
                "sub_sec": round(sub_sec, 3),
                "elapsed_sec": round(time.monotonic() - t0, 3),
            }
            _write_outputs(results, 0.0)
            return 0

        with open(out_path, "rb") as fh:
            payload = pickle.load(fh)
        preds = payload["results"]
        peak_rss_mib = float(payload["peak_rss_mib"])

        rss_ok = peak_rss_mib <= MAX_RSS_MIB
        record_case("resource", "peak_rss_budget", rss_ok, {
            "peak_rss_mib": round(peak_rss_mib, 2),
            "limit_mib": MAX_RSS_MIB,
        })

        count_ok = len(preds) == len(call_cases)
        record_case("execution", "output_count_match", count_ok, {
            "returned": len(preds),
            "expected": len(call_cases),
        })
        if not count_ok:
            results = {
                "counts": {
                    "total": len(cases_report),
                    "pass": sum(1 for c in cases_report if c["passed"]),
                    "fail": sum(1 for c in cases_report if not c["passed"]),
                },
                "families": families,
                "cases": cases_report,
                "elapsed_sec": round(time.monotonic() - t0, 3),
            }
            _write_outputs(results, 0.0)
            return 0

        # 5. Evaluate scored cohort (960 subjects)
        faces = ref_modules.topology()
        faces_t = torch.from_numpy(faces.astype(np.int64))

        n_scored = len(scored)
        n_boundary = len(boundary)
        scored_preds = preds[:n_scored]
        boundary_preds = preds[n_scored : n_scored + n_boundary]
        repeat_preds = preds[n_scored + n_boundary :]

        per_regime_metrics: dict[str, list[dict[str, float]]] = {}
        all_metrics: list[dict[str, float]] = []
        scored_hard_failures: list[dict[str, Any]] = []

        for idx, (item, (z_hat, clk_hat)) in enumerate(zip(scored, scored_preds)):
            c = item["case"]
            ok_h, h_errs, _ = scoring.check_hard_limits(
                c["ed"], c["fields"], c["bank"], z_hat, clk_hat, faces
            )
            if not ok_h:
                scored_hard_failures.append({"index": idx, "regime": item["regime"], "errors": h_errs})
            m = scoring.compute_subject_metrics(
                c["ed"], c["fields"], c["bank"],
                z_hat, clk_hat, item["z_true"], item["clocks_true"],
                faces, faces_t,
            )
            all_metrics.append(m)
            per_regime_metrics.setdefault(item["regime"], []).append(m)

        record_case(
            "hard_limits",
            "scored_cohort_physical_limits",
            len(scored_hard_failures) == 0,
            {
                "n_checked": n_scored,
                "n_failed": len(scored_hard_failures),
                "sample_failures": scored_hard_failures[:10],
            },
        )

        # 6. Evaluate 5 boundary/calibration examinations (hard limits only)
        for item, (z_hat, clk_hat) in zip(boundary, boundary_preds):
            c = item["case"]
            ok_h, h_errs, h_stats = scoring.check_hard_limits(
                c["ed"], c["fields"], c["bank"], z_hat, clk_hat, faces
            )
            record_case("boundary", item["name"], ok_h, {"errors": h_errs, "stats": h_stats})

        # 7. Evaluate 6 out-of-order repeated cohort examinations
        max_z_diff = 0.0
        max_c_diff = 0.0
        repeat_hard_ok = True
        for ridx, (z_rep, c_rep) in zip(repeat_indices, repeat_preds):
            z_orig, c_orig = scored_preds[ridx]
            max_z_diff = max(max_z_diff, float(np.abs(z_rep - z_orig).max()))
            max_c_diff = max(max_c_diff, float(np.abs(c_rep - c_orig).max()))
            c = scored[ridx]["case"]
            ok_h, _, _ = scoring.check_hard_limits(
                c["ed"], c["fields"], c["bank"], z_rep, c_rep, faces
            )
            if not ok_h:
                repeat_hard_ok = False
        repeat_ok = (max_z_diff < REPEAT_TOL) and (max_c_diff < REPEAT_TOL) and repeat_hard_ok
        record_case("determinism", "out_of_order_repeats", repeat_ok, {
            "max_z_diff": max_z_diff,
            "max_clocks_diff": max_c_diff,
            "limit": REPEAT_TOL,
            "hard_limits_ok": repeat_hard_ok,
        })

        # 8. Pooled accuracy limits (all 960 subjects)
        pooled_means = {
            k: float(np.mean([m[k] for m in all_metrics]))
            for k in scoring.METRIC_KEYS
        }
        for k in scoring.METRIC_KEYS:
            lim = scoring.POOLED_LIMITS[k]
            val = pooled_means[k]
            record_case("pooled_sla", f"pooled_{k}", val <= lim, {
                "value": round(val, 6),
                "limit": lim,
                "headroom_pct": round(100.0 * (lim - val) / lim, 2),
            })

        # 9. Within-regime accuracy limits (every one of the 12 regimes)
        regime_summary: dict[str, dict[str, float]] = {}
        for regime_name, _ in dataset.REGIME_SPECS:
            ms = per_regime_metrics[regime_name]
            means = {k: float(np.mean([m[k] for m in ms])) for k in scoring.METRIC_KEYS}
            regime_summary[regime_name] = {k: round(v, 6) for k, v in means.items()}
            passed_regime = all(means[k] <= scoring.REGIME_LIMITS[k] for k in scoring.METRIC_KEYS)
            detail = {
                k: {
                    "value": round(means[k], 6),
                    "limit": scoring.REGIME_LIMITS[k],
                    "passed": means[k] <= scoring.REGIME_LIMITS[k],
                    "headroom_pct": round(100.0 * (scoring.REGIME_LIMITS[k] - means[k]) / scoring.REGIME_LIMITS[k], 2),
                }
                for k in scoring.METRIC_KEYS
            }
            record_case(f"regime_{regime_name}", f"regime_{regime_name}_all_metrics", passed_regime, detail)

        n_total = len(cases_report)
        n_pass = sum(1 for c in cases_report if c["passed"])
        n_fail = n_total - n_pass
        reward = 1.0 if n_fail == 0 else 0.0

        results = {
            "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "pooled_means": {k: round(v, 6) for k, v in pooled_means.items()},
            "pooled_limits": scoring.POOLED_LIMITS,
            "regime_means": regime_summary,
            "regime_limits": scoring.REGIME_LIMITS,
            "peak_rss_mib": round(peak_rss_mib, 2),
            "gen_sec": round(gen_sec, 3),
            "sub_sec": round(sub_sec, 3),
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "cases": cases_report,
        }
        _write_outputs(results, reward)
        return 0
    finally:
        # Make isolated_src writable again before rmtree
        src_p = tmp_root / "isolated_src"
        if src_p.exists():
            try:
                os.chmod(src_p, 0o755)
                for f in src_p.iterdir():
                    try:
                        os.chmod(f, 0o644)
                    except OSError:
                        pass
            except OSError:
                pass
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
