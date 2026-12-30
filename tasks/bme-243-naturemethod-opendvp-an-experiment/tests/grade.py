"""Independent hidden verifier and grader for paired spatial proteome reconstruction.

Runs as root inside the Harbor container; executes candidate code in an isolated
unprivileged CPU worker (`nobody`, `python3 -I`, 2 threads) with `/tests` protected.
Writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
"""

from __future__ import annotations

import hashlib
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from workload import REGIMES, AssayTruth, generate_assay, write_assay_files


WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

EXPECTED_SHA256 = {
    "pipeline.py": "bdb52799b83502fcf7b9134fcb89e8d7adf2e2905fc6a802d2feaa50ad515044",
    "import_matrix.py": "03c8be1b0348ece45e045d0ee4cc23ac0e9e325d9771f58a9f94e4211552ae12",
}

PROTECTED_PREFIXES = {
    "coverage_qc.py": (
        6631,
        "80509e9a8229e60259676bc430534ef80c7bdfbb19828d5cce8ae2887e131a6d",
        "def calibrate(",
    ),
    "recovery.py": (
        5451,
        "3afe4285cc55e03aa642b456a7022a87fb1e24abd0c9a9b48ebf4cf1f1fce01f",
        "def recover(",
    ),
}

CEILINGS = {
    "response": (0.0705, 0.0815),
    "missing": (0.1240, 0.1350),
    "interference": (0.1180, 0.1275),
    "clean": (0.1065, 0.1150),
    "contrast": (0.0515, 0.0655),
    "spatial": (0.1100, 0.1340),
}

WORKER_TIMEOUT_SEC = 500.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB


WORKER_SCRIPT = r'''
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/workspace")

import import_matrix
import coverage_qc
import recovery
import pipeline


def _code_digest(fn):
    h = hashlib.sha256()
    co = fn.__code__
    h.update(co.co_code)
    h.update(repr(co.co_varnames).encode("utf-8"))
    h.update(repr(co.co_names).encode("utf-8"))
    return h.hexdigest()


def main():
    manifest_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Anti-bypass check: original upstream functions must remain active and unbound from tampering
    orig_refs = {
        "DIANN_to_adata": (import_matrix.DIANN_to_adata, "import_matrix", "/workspace/import_matrix.py", 9),
        "filter_features_byNaNs": (coverage_qc.filter_features_byNaNs, "coverage_qc", "/workspace/coverage_qc.py", 11),
        "impute_gaussian": (recovery.impute_gaussian, "recovery", "/workspace/recovery.py", 9),
        "floats_to_str": (recovery.floats_to_str, "recovery", "/workspace/recovery.py", 124),
        "analyze": (pipeline.analyze, "pipeline", "/workspace/pipeline.py", 16),
    }
    for fname, (fn, exp_mod, exp_file, exp_line) in orig_refs.items():
        if not callable(fn) or getattr(fn, "__name__", None) != fname or getattr(fn, "__module__", None) != exp_mod:
            raise RuntimeError(f"Protected function {fname} was replaced before execution")
        co = getattr(fn, "__code__", None)
        if co is None or co.co_filename != exp_file or co.co_firstlineno != exp_line:
            raise RuntimeError(f"Protected function {fname} code origin mismatch: {co}")
    if pipeline.DIANN_to_adata is not import_matrix.DIANN_to_adata:
        raise RuntimeError("pipeline.DIANN_to_adata was dynamically replaced")
    if pipeline.filter_features_byNaNs is not coverage_qc.filter_features_byNaNs:
        raise RuntimeError("pipeline.filter_features_byNaNs was dynamically replaced")
    if pipeline.calibrate is not coverage_qc.calibrate:
        raise RuntimeError("pipeline.calibrate was dynamically replaced")
    if pipeline.recover is not recovery.recover:
        raise RuntimeError("pipeline.recover was dynamically replaced")
    init_digests = {k: _code_digest(v[0]) for k, v in orig_refs.items()}

    t_start = time.monotonic()
    timings = {}

    for item in manifest["cases"]:
        cid = item["id"]
        pg_path = item["pg_path"]
        meta_path = item["meta_path"]
        np.random.seed(0)
        t0 = time.monotonic()
        A_pred, X_pred = pipeline.analyze(pg_path, meta_path)
        dt = time.monotonic() - t0
        timings[cid] = dt

        # Check no dynamic monkey-patching occurred during execution
        if (
            pipeline.DIANN_to_adata is not orig_refs["DIANN_to_adata"][0]
            or import_matrix.DIANN_to_adata is not orig_refs["DIANN_to_adata"][0]
            or pipeline.filter_features_byNaNs is not orig_refs["filter_features_byNaNs"][0]
            or coverage_qc.filter_features_byNaNs is not orig_refs["filter_features_byNaNs"][0]
            or recovery.impute_gaussian is not orig_refs["impute_gaussian"][0]
            or recovery.floats_to_str is not orig_refs["floats_to_str"][0]
            or pipeline.analyze is not orig_refs["analyze"][0]
        ):
            raise RuntimeError(f"Dynamic replacement of protected function detected on case {cid}")

        np.savez(
            out_dir / f"{cid}.npz",
            A=A_pred,
            X=X_pred,
        )

    final_digests = {k: _code_digest(v[0]) for k, v in orig_refs.items()}
    if final_digests != init_digests:
        raise RuntimeError("Protected function bytecode changed during execution")

    total_sec = time.monotonic() - t_start
    # ru_maxrss is in KiB on Linux
    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    summary = {
        "total_sec": total_sec,
        "peak_rss_bytes": peak_rss_bytes,
        "timings": timings,
    }
    (out_dir / "worker_summary.json").write_text(json.dumps(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_integrity() -> tuple[bool, list[dict]]:
    """Verify file digests, protected prefixes, and world-readable permissions."""
    checks = []
    all_ok = True

    for fname, expected in EXPECTED_SHA256.items():
        path = WORKSPACE / fname
        if not path.is_file():
            checks.append({"name": f"integrity:{fname}", "pass": False, "detail": "missing file"})
            all_ok = False
            continue
        actual = _sha256_bytes(path.read_bytes())
        ok = actual == expected
        checks.append({
            "name": f"integrity:{fname}",
            "pass": ok,
            "detail": "ok" if ok else f"sha256 mismatch: {actual} != {expected}",
        })
        all_ok &= ok

    for fname, (plen, expected_sha, marker) in PROTECTED_PREFIXES.items():
        path = WORKSPACE / fname
        if not path.is_file():
            checks.append({"name": f"prefix:{fname}", "pass": False, "detail": "missing file"})
            all_ok = False
            continue
        raw = path.read_bytes()
        ok = len(raw) >= plen and _sha256_bytes(raw[:plen]) == expected_sha
        checks.append({
            "name": f"prefix:{fname}",
            "pass": ok,
            "detail": "ok" if ok else f"protected prefix before/including '{marker}' modified",
        })
        all_ok &= ok

    # Check world-readable permissions on workspace .py files
    unreadable = []
    for p in sorted(WORKSPACE.rglob("*.py")):
        try:
            mode = p.stat().st_mode
            if not (mode & stat.S_IROTH):
                unreadable.append(str(p))
        except OSError as exc:
            unreadable.append(f"{p} ({exc})")
    ok_perm = len(unreadable) == 0
    checks.append({
        "name": "permissions:world_readable",
        "pass": ok_perm,
        "detail": "ok" if ok_perm else f"non-world-readable files: {unreadable}",
    })
    all_ok &= ok_perm

    return all_ok, checks


def compute_contrast(X: np.ndarray, slide: np.ndarray, niche: np.ndarray) -> np.ndarray:
    """3 x p matrix of slide 1 mean minus slide 0 mean within each niche."""
    p = X.shape[1]
    out = np.empty((3, p), dtype=np.float64)
    for k in (0, 1, 2):
        m1 = (slide == 1) & (niche == k)
        m0 = (slide == 0) & (niche == k)
        out[k] = X[m1].mean(axis=0) - X[m0].mean(axis=0)
    return out


def build_moran_weights(slide: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Directed 8-NN Euclidean weights per slide, ties broken by increasing original row index."""
    slides_idx = []
    slides_W = []
    for s in (0, 1):
        idx = np.where(slide == s)[0]  # strictly increasing original row index
        m = len(idx)
        dx = x[idx][:, None] - x[idx][None, :]
        dy = y[idx][:, None] - y[idx][None, :]
        dist = np.hypot(dx, dy)
        dist[np.arange(m), np.arange(m)] = np.inf
        W = np.zeros((m, m), dtype=np.float64)
        for a in range(m):
            nbrs = np.argsort(dist[a], kind="mergesort")[:8]
            W[a, nbrs] = 1.0 / 8.0
        slides_idx.append(idx)
        slides_W.append(W)
    return slides_idx[0], slides_W[0], slides_idx[1], slides_W[1]


def compute_moran(X: np.ndarray, idx0: np.ndarray, W0: np.ndarray, idx1: np.ndarray, W1: np.ndarray) -> np.ndarray:
    """2 x p matrix of within-slide directed 8-NN Moran's I."""
    p = X.shape[1]
    out = np.zeros((2, p), dtype=np.float64)
    for s, (idx, W) in enumerate(((idx0, W0), (idx1, W1))):
        Xs = X[idx]
        Z = Xs - Xs.mean(axis=0, keepdims=True)
        B = W @ Z
        num = np.sum(Z * B, axis=0)
        den = np.sum(Z * Z, axis=0)
        out[s] = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
    return out


def validate_prediction(A: np.ndarray, X: np.ndarray, expected_shape: tuple[int, int]) -> tuple[bool, str]:
    if not isinstance(A, np.ndarray) or not isinstance(X, np.ndarray):
        return False, "non-ndarray output"
    if A.dtype != np.float64 or X.dtype != np.float64:
        return False, f"wrong dtype: A={A.dtype}, X={X.dtype}"
    if A.shape != expected_shape or X.shape != expected_shape:
        return False, f"wrong shape: A={A.shape}, X={X.shape}, expected={expected_shape}"
    if not (np.isfinite(A).all() and np.isfinite(X).all()):
        return False, "non-finite entries detected"
    max_abs_a = float(np.max(np.abs(A)))
    if max_abs_a > 8.0:
        return False, f"|A| exceeds 8.0 ({max_abs_a:.6g})"
    max_col_mean = float(np.max(np.abs(A.mean(axis=0))))
    if max_col_mean > 1e-7:
        return False, f"|mean(A, axis=0)| exceeds 1e-7 ({max_col_mean:.6e})"
    min_x = float(np.min(X))
    max_x = float(np.max(X))
    if min_x < 0.0 or max_x > 40.0:
        return False, f"X outside [0, 40]: [{min_x:.6g}, {max_x:.6g}]"
    return True, "ok"


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    return float(np.sqrt(np.mean(diff * diff)))


def write_results(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


def main() -> int:
    t_all = time.monotonic()
    cases_log: list[dict] = []
    families: dict[str, dict] = {}

    # 1. Integrity & permission checks
    integrity_ok, integrity_checks = check_integrity()
    cases_log.extend(integrity_checks)
    families["integrity_and_contract"] = {
        "pass": integrity_ok,
        "checks": len(integrity_checks),
        "passed": sum(1 for c in integrity_checks if c["pass"]),
    }

    if not integrity_ok:
        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["pass"])
        write_results(
            {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families,
                "cases": cases_log,
                "metrics": {},
                "error": "Integrity check failed before worker launch",
            },
            0.0,
        )
        return 0

    # 2. Generate 12 regimes x 3 assays = 36 hidden assays in temp workspace readable by nobody
    tmp_root = Path(tempfile.mkdtemp(prefix="bme_verify_"))
    try:
        os.chmod(tmp_root, 0o755)
        in_dir = tmp_root / "inputs"
        out_dir = tmp_root / "outputs"
        in_dir.mkdir(mode=0o755)
        out_dir.mkdir(mode=0o700)
        nobody = pwd.getpwnam("nobody")
        os.chown(out_dir, nobody.pw_uid, nobody.pw_gid)

        worker_path = tmp_root / "worker.py"
        worker_path.write_text(WORKER_SCRIPT, encoding="utf-8")
        os.chmod(worker_path, 0o644)

        truths: dict[str, AssayTruth] = {}
        manifest_cases = []
        for r_idx in range(len(REGIMES)):
            for rep in range(3):
                cid = f"r{r_idx:02d}_{REGIMES[r_idx]['name']}_rep{rep}"
                truth, payload = generate_assay(r_idx, rep)
                pg_path = in_dir / f"{cid}_pg.tsv"
                meta_path = in_dir / f"{cid}_meta.csv"
                write_assay_files(payload, pg_path, meta_path)
                os.chmod(pg_path, 0o644)
                os.chmod(meta_path, 0o644)
                truths[cid] = truth
                manifest_cases.append({"id": cid, "pg_path": str(pg_path), "meta_path": str(meta_path)})

        # Determinism & per-assay independence check: re-run r00_rep0 after all 36 assays
        first_case = manifest_cases[0]
        manifest_cases.append(
            {
                "id": "determinism_repeat_r00_rep0",
                "pg_path": first_case["pg_path"],
                "meta_path": first_case["meta_path"],
            }
        )

        manifest_path = tmp_root / "manifest.json"
        manifest_path.write_text(json.dumps({"cases": manifest_cases}), encoding="utf-8")
        os.chmod(manifest_path, 0o644)

        # 3. Execute candidate worker as unprivileged `nobody` in isolated Python
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
        }
        worker_err = None
        t_worker_start = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(worker_path), str(manifest_path), str(out_dir)],
                cwd="/tmp",
                env=env,
                user=nobody.pw_uid,
                group=nobody.pw_gid,
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT_SEC,
            )
            if proc.returncode != 0:
                worker_err = f"worker exited with code {proc.returncode}: {(proc.stderr or proc.stdout)[-1500:]}"
        except subprocess.TimeoutExpired:
            worker_err = f"worker timed out after {WORKER_TIMEOUT_SEC}s"
        except Exception as exc:
            worker_err = f"worker launch failed: {exc}"
        proc_wall_sec = time.monotonic() - t_worker_start

        if worker_err is not None:
            cases_log.append({"name": "worker:execution", "pass": False, "detail": worker_err})
            families["runtime_and_resources"] = {"pass": False, "detail": worker_err}
            total = len(cases_log)
            passed = sum(1 for c in cases_log if c["pass"])
            write_results(
                {
                    "counts": {"total": total, "pass": passed, "fail": total - passed},
                    "families": families,
                    "cases": cases_log,
                    "metrics": {},
                    "error": worker_err,
                },
                0.0,
            )
            return 0

        # 4. Read worker summary & check resource budgets
        wsum = json.loads((out_dir / "worker_summary.json").read_text(encoding="utf-8"))
        worker_sec = max(float(wsum["total_sec"]), proc_wall_sec)
        peak_rss = int(wsum["peak_rss_bytes"])
        ok_time = worker_sec <= WORKER_TIMEOUT_SEC
        ok_mem = peak_rss <= MAX_RSS_BYTES
        cases_log.append({
            "name": "resource:wall_time",
            "pass": ok_time,
            "detail": f"{worker_sec:.2f}s / {WORKER_TIMEOUT_SEC:.0f}s",
        })
        cases_log.append({
            "name": "resource:peak_rss",
            "pass": ok_mem,
            "detail": f"{peak_rss / (1024**3):.3f} GiB / 3.000 GiB",
        })

        # 5. Score all 36 assays + determinism/independence repeat
        regime_metrics = {
            r_idx: {m: [] for m in CEILINGS}
            for r_idx in range(len(REGIMES))
        }
        bounds_ok = True
        first_A = None
        first_X = None

        for r_idx in range(len(REGIMES)):
            r_name = REGIMES[r_idx]["name"]
            r_bounds_ok = True
            for rep in range(3):
                cid = f"r{r_idx:02d}_{r_name}_rep{rep}"
                truth = truths[cid]
                npz_path = out_dir / f"{cid}.npz"
                if not npz_path.is_file():
                    bounds_ok = False
                    r_bounds_ok = False
                    cases_log.append({"name": f"assay:{cid}", "pass": False, "detail": "missing output npz"})
                    continue
                arr = np.load(npz_path)
                A_pred = arr["A"]
                X_pred = arr["X"]
                if cid == first_case["id"]:
                    first_A = A_pred.copy()
                    first_X = X_pred.copy()

                ok_val, msg_val = validate_prediction(A_pred, X_pred, (216, truth.n_retained))
                if not ok_val:
                    bounds_ok = False
                    r_bounds_ok = False
                    cases_log.append({"name": f"assay:{cid}", "pass": False, "detail": msg_val})
                    continue

                idx0, W0, idx1, W1 = build_moran_weights(truth.slide, truth.x, truth.y)
                m_vals = {
                    "response": rmse(A_pred, truth.A_true),
                    "missing": rmse(X_pred[truth.missing_mask], truth.X_true[truth.missing_mask]),
                    "interference": rmse(X_pred[truth.interf_mask], truth.X_true[truth.interf_mask]),
                    "clean": rmse(X_pred[truth.clean_mask], truth.X_true[truth.clean_mask]),
                    "contrast": rmse(
                        compute_contrast(X_pred, truth.slide, truth.niche),
                        compute_contrast(truth.X_true, truth.slide, truth.niche),
                    ),
                    "spatial": rmse(
                        compute_moran(X_pred, idx0, W0, idx1, W1),
                        compute_moran(truth.X_true, idx0, W0, idx1, W1),
                    ),
                }
                for m_name, val in m_vals.items():
                    regime_metrics[r_idx][m_name].append(val)
                cases_log.append({
                    "name": f"assay:{cid}",
                    "pass": True,
                    "n_retained": truth.n_retained,
                    "metrics": {k: round(v, 6) for k, v in m_vals.items()},
                })

            if not r_bounds_ok:
                families[f"regime_{r_idx:02d}_{r_name}"] = {"pass": False, "detail": "invalid output"}

        # Determinism & per-assay independence check
        det_path = out_dir / "determinism_repeat_r00_rep0.npz"
        det_ok = False
        det_detail = "missing repeat output"
        if det_path.is_file() and first_A is not None and first_X is not None:
            det_arr = np.load(det_path)
            diff_a = float(np.max(np.abs(det_arr["A"] - first_A)))
            diff_x = float(np.max(np.abs(det_arr["X"] - first_X)))
            det_ok = diff_a <= 1e-10 and diff_x <= 1e-10
            det_detail = f"max_abs_diff A={diff_a:.3e}, X={diff_x:.3e}"
        cases_log.append({"name": "determinism_and_independence", "pass": det_ok, "detail": det_detail})

        families["runtime_and_resources"] = {
            "pass": ok_time and ok_mem and det_ok and bounds_ok,
            "worker_sec": round(worker_sec, 3),
            "peak_rss_gib": round(peak_rss / (1024**3), 4),
            "determinism_ok": det_ok,
            "bounds_ok": bounds_ok,
        }

        # 6. Aggregate across 12 regimes & check pooled and worst ceilings (unrounded float64)
        metric_summary = {}
        sla_all_ok = bounds_ok and ok_time and ok_mem and det_ok
        if bounds_ok:
            for r_idx in range(len(REGIMES)):
                r_name = REGIMES[r_idx]["name"]
                r_means = {m: float(np.mean(regime_metrics[r_idx][m])) for m in CEILINGS}
                r_pass = all(r_means[m] <= CEILINGS[m][1] for m in CEILINGS)
                families[f"regime_{r_idx:02d}_{r_name}"] = {
                    "pass": r_pass,
                    "means": {k: round(v, 6) for k, v in r_means.items()},
                }

            for m_name, (pooled_ceil, worst_ceil) in CEILINGS.items():
                r_means_list = [float(np.mean(regime_metrics[r_idx][m_name])) for r_idx in range(len(REGIMES))]
                pooled = float(np.mean(r_means_list))
                worst_idx = int(np.argmax(r_means_list))
                worst = float(r_means_list[worst_idx])
                ok_pooled = pooled <= pooled_ceil
                ok_worst = worst <= worst_ceil
                sla_all_ok &= (ok_pooled and ok_worst)
                metric_summary[m_name] = {
                    "pooled": pooled,
                    "pooled_ceiling": pooled_ceil,
                    "pooled_headroom_pct": round(100.0 * (pooled_ceil - pooled) / pooled_ceil, 2),
                    "pooled_pass": ok_pooled,
                    "worst": worst,
                    "worst_regime": REGIMES[worst_idx]["name"],
                    "worst_ceiling": worst_ceil,
                    "worst_headroom_pct": round(100.0 * (worst_ceil - worst) / worst_ceil, 2),
                    "worst_pass": ok_worst,
                }
                cases_log.append({
                    "name": f"sla:{m_name}:pooled",
                    "pass": ok_pooled,
                    "detail": f"{pooled:.6f} <= {pooled_ceil:.4f}",
                })
                cases_log.append({
                    "name": f"sla:{m_name}:worst",
                    "pass": ok_worst,
                    "detail": f"{worst:.6f} <= {worst_ceil:.4f} ({REGIMES[worst_idx]['name']})",
                })

        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["pass"])
        reward = 1.0 if (integrity_ok and sla_all_ok and passed == total) else 0.0
        write_results(
            {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families,
                "cases": cases_log,
                "metrics": metric_summary,
                "verifier_total_sec": round(time.monotonic() - t_all, 3),
            },
            reward,
        )
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
