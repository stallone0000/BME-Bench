"""Independent hidden verifier for optical pulse recovery."""
from __future__ import annotations
import json
import os
import resource
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from fixed_ref import (
    PREDICTOR_PREFIX_LEN,
    PREDICTOR_PREFIX_SHA256,
    STEM_PREFIX_LEN,
    STEM_PREFIX_SHA256,
    encode,
    pool,
    process,
    verify_immutable_prefix,
)
from simulator import CLIPS_PER_REGIME, REGIMES, generate_boundary_probes, generate_clip

WORKSPACE = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
WORKER_PATH = Path(__file__).resolve().parent / "worker.py"

POOLED_MAX = {
    "waveform": 0.265,
    "slope": 0.340,
    "amplitude": 0.103,
    "rate": 2.10,
    "rate_change": 3.18,
}
REGIME_MAX = {
    "waveform": 0.328,
    "slope": 0.421,
    "amplitude": 0.126,
    "rate": 2.71,
    "rate_change": 4.04,
}
METRIC_NAMES = ("waveform", "slope", "amplitude", "rate", "rate_change")
MAX_TOTAL_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB per CONTRACT.md
PER_CALL_TIMEOUT_SEC = 15.0


class IsolatedWorker:
    def __init__(self, role: str, mod_path: Path, work_dir: Path) -> None:
        self.role = role
        self.work_dir = work_dir
        self.rss_kb = 0
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(work_dir),
            "TMPDIR": str(work_dir),
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(WORKER_PATH), role, str(mod_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(work_dir),
            env=env,
        )
        status, payload = self._recv(timeout=20.0)
        if status != 0:
            raise RuntimeError(f"{role} worker failed to start:\n{payload.decode('utf-8', errors='replace')}")

    def _read_exact_timeout(self, n: int, deadline: float) -> bytes:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        buf = bytearray()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"{self.role} worker timed out")
            rlist, _, _ = select.select([fd], [], [], rem)
            if not rlist:
                raise TimeoutError(f"{self.role} worker timed out")
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"{self.role} worker exited unexpectedly. stderr:\n{err}")
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self, timeout: float) -> tuple[int, bytes]:
        deadline = time.monotonic() + timeout
        hdr = self._read_exact_timeout(5, deadline)
        status, length = struct.unpack("<BI", hdr)
        payload = self._read_exact_timeout(length, deadline) if length > 0 else b""
        return status, payload

    def call(self, arr: np.ndarray, exp_shape: tuple[int, ...]) -> np.ndarray:
        assert self.proc.stdin is not None
        arr64 = np.ascontiguousarray(arr, dtype="<f8")
        self.proc.stdin.write(b"\x01")
        self.proc.stdin.write(arr64.tobytes())
        self.proc.stdin.flush()
        status, payload = self._recv(timeout=PER_CALL_TIMEOUT_SEC)
        if status != 0:
            raise RuntimeError(f"{self.role} call error:\n{payload.decode('utf-8', errors='replace')}")
        return np.frombuffer(payload, dtype="<f8").reshape(exp_shape).copy()

    def close(self) -> int:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(b"\x00")
                self.proc.stdin.flush()
                status, payload = self._recv(timeout=5.0)
                if status == 0 and len(payload) == 8:
                    self.rss_kb = struct.unpack("<Q", payload)[0]
            except Exception:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
        return self.rss_kb


def validate_stem_output(fields: np.ndarray) -> tuple[bool, str]:
    if fields.shape != (720, 4, 4, 2):
        return False, f"stem shape {fields.shape}"
    if not np.isfinite(fields).all():
        return False, "stem non-finite"
    ch0_min, ch0_max = float(fields[..., 0].min()), float(fields[..., 0].max())
    if ch0_min < -80.0 or ch0_max > 80.0:
        return False, f"stem ch0 out of [-80,80]: [{ch0_min}, {ch0_max}]"
    ch1_min, ch1_max = float(fields[..., 1].min()), float(fields[..., 1].max())
    if ch1_min < 0.001 or ch1_max > 1.0:
        return False, f"stem ch1 out of [0.001,1]: [{ch1_min}, {ch1_max}]"
    return True, "OK"


def validate_predictor_output(out: np.ndarray) -> tuple[bool, str]:
    if out.shape != (720, 2):
        return False, f"predictor shape {out.shape}"
    if not np.isfinite(out).all():
        return False, "predictor non-finite"
    w = out[:, 0]
    r = out[:, 1]
    if float(w.min()) < -6.0 or float(w.max()) > 6.0:
        return False, f"waveform out of [-6,6]: [{w.min()}, {w.max()}]"
    w_std = float(np.std(w, ddof=0))
    if w_std < 0.05:
        return False, f"waveform full-clip std {w_std} < 0.05"
    if float(r.min()) < 45.0 or float(r.max()) > 150.0:
        return False, f"rate out of [45,150]: [{r.min()}, {r.max()}]"
    max_dr = float(np.max(np.abs(np.diff(r))))
    if max_dr > 2.0:
        return False, f"max |diff(rate)| {max_dr} > 2.0"
    if float(np.std(w[60:660], ddof=0)) <= 0.0:
        return False, "zero variance on retained waveform [60:660]"
    return True, "OK"


def compute_clip_metrics(pred_out: np.ndarray, true_wave: np.ndarray, true_rate: np.ndarray) -> dict[str, float]:
    p = pred_out[60:660, 0]
    y = true_wave[60:660]
    a = (p - np.mean(p)) / np.std(p, ddof=0)
    b = (y - np.mean(y)) / np.std(y, ddof=0)

    diff_ab = a - b
    waveform = float(np.sqrt(np.mean(diff_ab ** 2)))

    d_ab = diff_ab[1:] - diff_ab[:-1]
    d_b = b[1:] - b[:-1]
    slope = float(np.sqrt(np.mean(d_ab ** 2)) / np.sqrt(np.mean(d_b ** 2)))

    # E(x)[i] = RMS(x[i through i+44]) for i = 0..555 (556 windows of length 45)
    win = 45
    cs_a = np.concatenate(([0.0], np.cumsum(a ** 2)))
    cs_b = np.concatenate(([0.0], np.cumsum(b ** 2)))
    ea = np.sqrt(np.maximum(0.0, (cs_a[win:] - cs_a[:-win]) / win))
    eb = np.sqrt(np.maximum(0.0, (cs_b[win:] - cs_b[:-win]) / win))
    amplitude = float(np.mean(np.abs(ea - eb)))

    e = pred_out[60:660, 1] - true_rate[60:660]
    rate = float(np.mean(np.abs(e)))
    rate_change = float(np.mean(np.abs(e[30:] - e[:-30])))

    return {
        "waveform": waveform,
        "slope": slope,
        "amplitude": amplitude,
        "rate": rate,
        "rate_change": rate_change,
    }


def write_outputs(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def run_evaluation() -> int:
    t_start = time.monotonic()
    cases: list[dict] = []
    families: dict[str, dict] = {}
    all_passed = True

    def add_case(name: str, family: str, passed: bool, detail: str = "", metrics: dict | None = None) -> None:
        nonlocal all_passed
        if not passed:
            all_passed = False
        rec = {"name": name, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            rec["metrics"] = metrics
        cases.append(rec)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Immutable prefix integrity checks
    stem_path = WORKSPACE / "stem.py"
    pred_path = WORKSPACE / "predictor.py"
    ok_s, msg_s = verify_immutable_prefix(str(stem_path), STEM_PREFIX_LEN, STEM_PREFIX_SHA256)
    add_case("immutable_prefix_stem", "integration_integrity", ok_s, msg_s)
    ok_p, msg_p = verify_immutable_prefix(str(pred_path), PREDICTOR_PREFIX_LEN, PREDICTOR_PREFIX_SHA256)
    add_case("immutable_prefix_predictor", "integration_integrity", ok_p, msg_p)

    if not (ok_s and ok_p):
        summary = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["passed"]),
                "fail": sum(1 for c in cases if not c["passed"]),
            },
            "families": families,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        }
        write_outputs(summary, 0.0)
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="bme275_ver_"))
    stem_dir = tmp_root / "stem_iso"
    pred_dir = tmp_root / "pred_iso"
    stem_dir.mkdir()
    pred_dir.mkdir()
    stem_worker = None
    pred_worker = None

    try:
        try:
            stem_worker = IsolatedWorker("stem", stem_path, stem_dir)
            add_case("worker_startup_stem", "integration_integrity", True, "OK")
        except Exception as exc:
            add_case("worker_startup_stem", "integration_integrity", False, str(exc))
            raise
        try:
            pred_worker = IsolatedWorker("predictor", pred_path, pred_dir)
            add_case("worker_startup_predictor", "integration_integrity", True, "OK")
        except Exception as exc:
            add_case("worker_startup_predictor", "integration_integrity", False, str(exc))
            raise

        def run_pipeline(raw_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            tokens = encode(raw_rgb)
            fields = stem_worker.call(tokens, (720, 4, 4, 2))
            ok1, m1 = validate_stem_output(fields)
            if not ok1:
                raise ValueError(m1)
            pooled_data, pooled_conf = pool(fields)
            channels = process(pooled_data, pooled_conf)
            out = pred_worker.call(channels, (720, 2))
            ok2, m2 = validate_predictor_output(out)
            if not ok2:
                raise ValueError(m2)
            return fields, out

        # 2. In-domain boundary stress probes
        for probe_name, raw_probe in generate_boundary_probes():
            try:
                run_pipeline(raw_probe)
                add_case(probe_name, "boundary_probes", True, "OK")
            except Exception as exc:
                add_case(probe_name, "boundary_probes", False, str(exc))

        # 3. Evaluate all 12 hidden acquisition regimes x 56 independent clips
        regime_means: dict[str, dict[str, float]] = {}
        saved_det_inputs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

        for r_idx, r_name in enumerate(REGIMES):
            acc = {m: [] for m in METRIC_NAMES}
            clip_failures: list[str] = []
            for c_idx in range(CLIPS_PER_REGIME):
                raw_rgb, true_wave, true_rate, _ = generate_clip(r_idx, c_idx)
                try:
                    fields, pred_out = run_pipeline(raw_rgb)
                    cm = compute_clip_metrics(pred_out, true_wave, true_rate)
                    for m in METRIC_NAMES:
                        acc[m].append(cm[m])
                    if c_idx == 0 and r_idx in (0, 5, 11):
                        saved_det_inputs.append((f"{r_name}_c0", raw_rgb, fields, pred_out))
                except Exception as exc:
                    clip_failures.append(f"clip {c_idx}: {exc}")
                    if len(clip_failures) >= 3:
                        break

            if clip_failures:
                add_case(
                    f"regime_{r_name}",
                    f"regime_{r_name}",
                    False,
                    f"Integration/runtime failures ({len(clip_failures)}): " + "; ".join(clip_failures),
                )
                continue

            rmean = {m: float(np.mean(acc[m])) for m in METRIC_NAMES}
            regime_means[r_name] = rmean
            failed_m = [f"{m}={rmean[m]:.6f}>{REGIME_MAX[m]}" for m in METRIC_NAMES if not (rmean[m] <= REGIME_MAX[m])]
            add_case(
                f"regime_{r_name}",
                f"regime_{r_name}",
                len(failed_m) == 0,
                "OK" if not failed_m else "Exceeded regime limits: " + ", ".join(failed_m),
                metrics=rmean,
            )

        # 4. Pooled evaluation across all 12 regimes
        if len(regime_means) == len(REGIMES):
            pooled = {m: float(np.mean([regime_means[r][m] for r in REGIMES])) for m in METRIC_NAMES}
            failed_p = [f"{m}={pooled[m]:.6f}>{POOLED_MAX[m]}" for m in METRIC_NAMES if not (pooled[m] <= POOLED_MAX[m])]
            add_case(
                "pooled_12_regimes",
                "pooled_accuracy",
                len(failed_p) == 0,
                "OK" if not failed_p else "Exceeded pooled limits: " + ", ".join(failed_p),
                metrics=pooled,
            )
        else:
            pooled = {}
            add_case("pooled_12_regimes", "pooled_accuracy", False, "Incomplete regimes due to earlier failures")

        # 5. Determinism, statelessness & order-independence check (re-run 3 clips in reversed order)
        det_ok = True
        det_errs: list[str] = []
        for label, raw_rgb, orig_fields, orig_out in reversed(saved_det_inputs):
            try:
                re_fields, re_out = run_pipeline(raw_rgb)
                if not np.allclose(orig_fields, re_fields, rtol=0.0, atol=1e-10):
                    det_ok = False
                    det_errs.append(f"{label} stem drift max={np.max(np.abs(orig_fields - re_fields)):.3e}")
                if not np.allclose(orig_out, re_out, rtol=0.0, atol=1e-10):
                    det_ok = False
                    det_errs.append(f"{label} predictor drift max={np.max(np.abs(orig_out - re_out)):.3e}")
            except Exception as exc:
                det_ok = False
                det_errs.append(f"{label} re-run error: {exc}")
        add_case(
            "determinism_statelessness",
            "integration_integrity",
            det_ok and len(saved_det_inputs) > 0,
            "OK" if (det_ok and len(saved_det_inputs) > 0) else "; ".join(det_errs or ["no clips saved"]),
        )

        # 6. No side-channel file creation in isolated worker dirs
        leaked_files = [str(p) for p in list(stem_dir.iterdir()) + list(pred_dir.iterdir())]
        add_case(
            "no_worker_side_channel_files",
            "integration_integrity",
            len(leaked_files) == 0,
            "OK" if not leaked_files else f"Worker created files: {leaked_files}",
        )

        # 7. Resource / memory budget check (<= 3 GiB total RSS across driver + both workers)
        stem_rss_kb = stem_worker.close()
        pred_rss_kb = pred_worker.close()
        driver_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        total_rss_bytes = (stem_rss_kb + pred_rss_kb + driver_rss_kb) * 1024
        add_case(
            "memory_budget_3gib",
            "resource_budget",
            total_rss_bytes <= MAX_TOTAL_RSS_BYTES,
            f"total_rss_mib={total_rss_bytes / (1024**2):.1f} (stem={stem_rss_kb/1024:.1f}, pred={pred_rss_kb/1024:.1f}, driver={driver_rss_kb/1024:.1f})",
            metrics={
                "total_rss_mib": round(total_rss_bytes / (1024 ** 2), 2),
                "stem_rss_mib": round(stem_rss_kb / 1024.0, 2),
                "pred_rss_mib": round(pred_rss_kb / 1024.0, 2),
                "driver_rss_mib": round(driver_rss_kb / 1024.0, 2),
            },
        )
    except Exception as exc:
        all_passed = False
        add_case("verifier_runtime_abort", "integration_integrity", False, str(exc))
        pooled = {}
        regime_means = {}
    finally:
        if stem_worker is not None:
            stem_worker.close()
        if pred_worker is not None:
            pred_worker.close()
        shutil.rmtree(tmp_root, ignore_errors=True)

    elapsed = time.monotonic() - t_start
    reward = 1.0 if all_passed else 0.0
    summary = {
        "counts": {
            "total": len(cases),
            "pass": sum(1 for c in cases if c["passed"]),
            "fail": sum(1 for c in cases if not c["passed"]),
        },
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "pooled": pooled,
        "pooled_max": POOLED_MAX,
        "regime_max": REGIME_MAX,
        "regimes": regime_means,
        "families": families,
        "cases": cases,
    }
    write_outputs(summary, reward)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_evaluation())
