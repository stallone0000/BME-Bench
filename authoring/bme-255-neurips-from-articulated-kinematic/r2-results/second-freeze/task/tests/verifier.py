"""Offline verifier for needle-driver tracking (CONTRACT.md)."""
import argparse
import json
import os
import select
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ref_ops import (
    METRIC_NAMES,
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    check_physical_bounds,
    score_clip,
    verify_workspace_prefix,
)
from suite_gen import (
    CLIPS_PER_REGIME,
    REGIME_NAMES,
    REPEAT_CLIP_INDEX,
    generate_boundary_clips,
    generate_scored_clip,
    generate_sensor_probes,
)

WALL_BUDGET_SEC = 480.0
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
REPEAT_TOL = 1e-12
OPTICAL_PROBE_MIN_MM = 1.5
ENCODER_PROBE_MIN_MM = 2.0

WORKER_DRIVER_CODE = r'''
import json
import os
import resource
import struct
import sys
import tempfile
import traceback
import numpy as np

def read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

def write_all(fd, data):
    mv = memoryview(data)
    total = 0
    while total < len(mv):
        n = os.write(fd, mv[total:])
        if n <= 0:
            raise BrokenPipeError("Pipe write returned 0")
        total += n

def send_msg(fd, header_dict, payload=b""):
    hdr = json.dumps(header_dict).encode("utf-8")
    write_all(fd, struct.pack("<QQ", len(hdr), len(payload)))
    write_all(fd, hdr)
    if payload:
        write_all(fd, payload)

def recv_msg(fd):
    meta = read_exact(fd, 16)
    if meta is None:
        return None, b""
    hlen, plen = struct.unpack("<QQ", meta)
    hdr = json.loads(read_exact(fd, hlen).decode("utf-8"))
    payload = read_exact(fd, plen) if plen > 0 else b""
    return hdr, payload

def main():
    in_fd = int(sys.argv[1])
    out_fd = int(sys.argv[2])
    sys.path.insert(0, "/workspace")

    # Capture both Python and OS-level stdout/stderr during import
    tmp_out = tempfile.TemporaryFile()
    tmp_err = tempfile.TemporaryFile()
    saved_1 = os.dup(1)
    saved_2 = os.dup(2)
    import_err = None
    has_reconstruct = False
    mod = None
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(tmp_out.fileno(), 1)
        os.dup2(tmp_err.fileno(), 2)
        try:
            import action_utils as mod
            has_reconstruct = callable(getattr(mod, "reconstruct", None))
        except Exception:
            import_err = traceback.format_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
    finally:
        os.dup2(saved_1, 1)
        os.dup2(saved_2, 2)
        os.close(saved_1)
        os.close(saved_2)

    tmp_out.seek(0)
    tmp_err.seek(0)
    out_bytes = tmp_out.read()
    err_bytes = tmp_err.read()
    tmp_out.close()
    tmp_err.close()

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if import_err is not None:
        send_msg(out_fd, {
            "ok": False,
            "error": import_err,
            "import_stdout_len": len(out_bytes),
            "import_stderr_len": len(err_bytes),
            "rss_kib": rss_kib,
        })
        return

    send_msg(out_fd, {
        "ok": True,
        "has_reconstruct": has_reconstruct,
        "import_stdout_len": len(out_bytes),
        "import_stderr_len": len(err_bytes),
        "import_stdout_preview": out_bytes[:200].decode("utf-8", errors="replace"),
        "import_stderr_preview": err_bytes[:200].decode("utf-8", errors="replace"),
        "rss_kib": rss_kib,
    })

    if not has_reconstruct:
        return

    reconstruct = mod.reconstruct
    while True:
        hdr, payload = recv_msg(in_fd)
        if hdr is None or hdr.get("cmd") == "quit":
            break
        if hdr.get("cmd") == "call":
            T = int(hdr["T"])
            f = float(hdr["f"])
            baseline = float(hdr["baseline"])
            sigma = float(hdr["sigma"])
            pix_nbytes = T * 2 * 9 * 2 * 8
            pixels = np.frombuffer(payload[:pix_nbytes], dtype=np.float64).reshape(T, 2, 9, 2).copy()
            enc = np.frombuffer(payload[pix_nbytes:], dtype=np.float64).reshape(T + 6, 9).copy()
            try:
                res = reconstruct(pixels, enc, f, baseline, sigma)
                rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                if not isinstance(res, np.ndarray):
                    send_msg(out_fd, {
                        "ok": False,
                        "error": f"Return type is {type(res).__name__}, expected numpy.ndarray",
                        "rss_kib": rss_kib,
                    })
                elif res.dtype != np.float64:
                    send_msg(out_fd, {
                        "ok": False,
                        "error": f"Return dtype is {res.dtype}, expected float64",
                        "rss_kib": rss_kib,
                    })
                elif res.shape != (T, 9):
                    send_msg(out_fd, {
                        "ok": False,
                        "error": f"Return shape is {res.shape}, expected ({T}, 9)",
                        "rss_kib": rss_kib,
                    })
                else:
                    arr = np.ascontiguousarray(res, dtype=np.float64)
                    send_msg(out_fd, {"ok": True, "rss_kib": rss_kib}, arr.tobytes())
            except Exception as exc:
                rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                send_msg(out_fd, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1000:],
                    "rss_kib": rss_kib,
                })

if __name__ == "__main__":
    main()
'''


def _read_exact_deadline(fd: int, n: int, deadline: float) -> Optional[bytes]:
    chunks = []
    rem = n
    while rem > 0:
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Wall budget exceeded while waiting for worker reply")
        r, _, _ = select.select([fd], [], [], min(timeout, 2.0))
        if not r:
            continue
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _write_all_deadline(fd: int, data: bytes, deadline: float) -> None:
    mv = memoryview(data)
    total = 0
    while total < len(mv):
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Wall budget exceeded while writing to worker")
        _, w, _ = select.select([], [fd], [], min(timeout, 2.0))
        if not w:
            continue
        n = os.write(fd, mv[total:])
        if n <= 0:
            raise BrokenPipeError("Worker pipe closed")
        total += n


def _send_msg(fd: int, header: Dict[str, Any], payload: bytes, deadline: float) -> None:
    hdr = json.dumps(header).encode("utf-8")
    _write_all_deadline(fd, struct.pack("<QQ", len(hdr), len(payload)), deadline)
    _write_all_deadline(fd, hdr, deadline)
    if payload:
        _write_all_deadline(fd, payload, deadline)


def _recv_msg(fd: int, deadline: float) -> Tuple[Optional[Dict[str, Any]], bytes]:
    meta = _read_exact_deadline(fd, 16, deadline)
    if meta is None:
        return None, b""
    hlen, plen = struct.unpack("<QQ", meta)
    hdr_bytes = _read_exact_deadline(fd, hlen, deadline)
    if hdr_bytes is None:
        return None, b""
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    payload = _read_exact_deadline(fd, plen, deadline) if plen > 0 else b""
    if plen > 0 and payload is None:
        return None, b""
    return hdr, payload


def _read_proc_vmhwm_kib(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


class WorkerClient:
    def __init__(self, work_dir: str, deadline: float):
        self.work_dir = work_dir
        self.deadline = deadline
        self.proc: Optional[subprocess.Popen] = None
        self.w_fd: Optional[int] = None
        self.r_fd: Optional[int] = None
        self.stdout_f = None
        self.stderr_f = None
        self.peak_rss_kib = 0

    def start(self) -> Dict[str, Any]:
        driver_path = os.path.join(self.work_dir, "worker_driver.py")
        with open(driver_path, "w", encoding="utf-8") as f:
            f.write(WORKER_DRIVER_CODE)
        os.chmod(driver_path, 0o644)

        home_dir = os.path.join(self.work_dir, "home")
        tmp_dir = os.path.join(self.work_dir, "tmp")
        os.makedirs(home_dir, exist_ok=True)
        os.makedirs(tmp_dir, exist_ok=True)
        os.chmod(self.work_dir, 0o755)
        os.chown(home_dir, 65534, 65534)
        os.chown(tmp_dir, 65534, 65534)

        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        self.stdout_f = open(os.path.join(self.work_dir, "worker_stdout.log"), "wb")
        self.stderr_f = open(os.path.join(self.work_dir, "worker_stderr.log"), "wb")

        env = os.environ.copy()
        env.update(
            {
                "HOME": home_dir,
                "TMPDIR": tmp_dir,
                "PYTHONDONTWRITEBYTECODE": "1",
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "NUMEXPR_NUM_THREADS": "2",
            }
        )

        self.proc = subprocess.Popen(
            [sys.executable, driver_path, str(p2c_r), str(c2p_w)],
            cwd="/workspace",
            env=env,
            user=65534,
            group=65534,
            pass_fds=(p2c_r, c2p_w),
            stdin=subprocess.DEVNULL,
            stdout=self.stdout_f,
            stderr=self.stderr_f,
        )
        os.close(p2c_r)
        os.close(c2p_w)
        self.w_fd = p2c_w
        self.r_fd = c2p_r

        hdr, _ = _recv_msg(self.r_fd, self.deadline)
        if hdr is None:
            raise RuntimeError("Worker exited before completing import handshake")
        self._update_rss(hdr.get("rss_kib", 0))
        return hdr

    def _update_rss(self, reported_kib: int) -> None:
        proc_kib = _read_proc_vmhwm_kib(self.proc.pid) if self.proc else 0
        self.peak_rss_kib = max(self.peak_rss_kib, int(reported_kib), int(proc_kib))

    def call(
        self, pixels: np.ndarray, enc: np.ndarray, f: float, baseline: float, sigma: float
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        T = int(pixels.shape[0])
        payload = np.ascontiguousarray(pixels, dtype=np.float64).tobytes() + np.ascontiguousarray(
            enc, dtype=np.float64
        ).tobytes()
        _send_msg(
            self.w_fd,
            {"cmd": "call", "T": T, "f": float(f), "baseline": float(baseline), "sigma": float(sigma)},
            payload,
            self.deadline,
        )
        hdr, out_bytes = _recv_msg(self.r_fd, self.deadline)
        if hdr is None:
            return None, "Worker crashed or closed pipe unexpectedly"
        self._update_rss(hdr.get("rss_kib", 0))
        if not hdr.get("ok", False):
            return None, str(hdr.get("error", "Unknown worker error"))
        arr = np.frombuffer(out_bytes, dtype=np.float64).reshape(T, 9).copy()
        ok, msg = check_physical_bounds(arr, T)
        if not ok:
            return None, msg
        return arr, None

    def close(self) -> None:
        try:
            if self.w_fd is not None and self.proc and self.proc.poll() is None:
                try:
                    _send_msg(self.w_fd, {"cmd": "quit"}, b"", time.monotonic() + 2.0)
                except Exception:
                    pass
        finally:
            for fd in (self.w_fd, self.r_fd):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self.w_fd = None
            self.r_fd = None
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3.0)
                self.proc = None
            for fh in (self.stdout_f, self.stderr_f):
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass


def run_verification(out_dir: str, work_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}
    metrics_report: Dict[str, Any] = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", extra: Optional[Dict] = None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "passed": True})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Immutable prefix check
    pref_ok, pref_msg = verify_workspace_prefix("/workspace/action_utils.py")
    record_case("prefix_and_import", "immutable_prefix_byte_exact", pref_ok, pref_msg)

    t_start = time.monotonic()
    deadline = t_start + WALL_BUDGET_SEC
    worker = WorkerClient(work_dir, deadline)
    fatal_error: Optional[str] = None

    try:
        if not pref_ok:
            fatal_error = f"Prefix check failed: {pref_msg}"
        else:
            init_hdr = worker.start()
            imp_ok = bool(init_hdr.get("ok", False))
            record_case(
                "prefix_and_import",
                "module_import",
                imp_ok,
                "ok" if imp_ok else str(init_hdr.get("error", "import failed"))[-500:],
            )
            silent_ok = (
                int(init_hdr.get("import_stdout_len", 1)) == 0
                and int(init_hdr.get("import_stderr_len", 1)) == 0
            )
            record_case(
                "prefix_and_import",
                "silent_import",
                silent_ok,
                f"stdout={init_hdr.get('import_stdout_len', -1)}B stderr={init_hdr.get('import_stderr_len', -1)}B",
            )
            has_rec = bool(init_hdr.get("has_reconstruct", False))
            record_case(
                "prefix_and_import",
                "reconstruct_callable",
                has_rec,
                "ok" if has_rec else "action_utils.reconstruct missing or not callable",
            )

            if not (imp_ok and has_rec):
                fatal_error = "Candidate failed import or missing reconstruct()"
            else:
                # 2. Boundary clips (3 unscored)
                for bclip in generate_boundary_clips():
                    out, err = worker.call(
                        bclip["pixels"], bclip["enc"], bclip["f"], bclip["baseline"], bclip["sigma"]
                    )
                    record_case(
                        "boundary_clips",
                        bclip["name"],
                        err is None,
                        "ok" if err is None else err,
                    )

                # 3. Paired sensor-response probes (T=40 each)
                probes = generate_sensor_probes()
                opt = probes["optical"]
                x_base, err_b = worker.call(
                    opt["pixels_base"], opt["enc"], opt["f"], opt["baseline"], opt["sigma"]
                )
                x_plus, err_p = worker.call(
                    opt["pixels_plus"], opt["enc"], opt["f"], opt["baseline"], opt["sigma"]
                )
                if err_b is not None or err_p is not None:
                    record_case(
                        "sensor_probes",
                        "optical_displacement_response",
                        False,
                        f"base_err={err_b}, plus_err={err_p}",
                    )
                else:
                    delta_opt = float(np.mean(x_plus[:, 0]) - np.mean(x_base[:, 0]))
                    record_case(
                        "sensor_probes",
                        "optical_displacement_response",
                        delta_opt >= OPTICAL_PROBE_MIN_MM,
                        f"delta_X={delta_opt:.4f} mm (min {OPTICAL_PROBE_MIN_MM:.1f} mm)",
                        {"value": delta_opt, "threshold": OPTICAL_PROBE_MIN_MM},
                    )

                encp = probes["encoder"]
                x_pos, err_pos = worker.call(
                    encp["pixels"], encp["enc_pos"], encp["f"], encp["baseline"], encp["sigma"]
                )
                x_neg, err_neg = worker.call(
                    encp["pixels"], encp["enc_neg"], encp["f"], encp["baseline"], encp["sigma"]
                )
                if err_pos is not None or err_neg is not None:
                    record_case(
                        "sensor_probes",
                        "encoder_occlusion_response",
                        False,
                        f"pos_err={err_pos}, neg_err={err_neg}",
                    )
                else:
                    delta_enc = float(np.mean(x_pos[16:24, 0]) - np.mean(x_neg[16:24, 0]))
                    record_case(
                        "sensor_probes",
                        "encoder_occlusion_response",
                        delta_enc >= ENCODER_PROBE_MIN_MM,
                        f"delta_X_16_23={delta_enc:.4f} mm (min {ENCODER_PROBE_MIN_MM:.1f} mm)",
                        {"value": delta_enc, "threshold": ENCODER_PROBE_MIN_MM},
                    )

                # 4. Scored suite: four operating regimes
                regime_means = np.full((len(REGIME_NAMES), 5), np.nan, dtype=np.float64)
                saved_repeats: Dict[int, Tuple[Dict, np.ndarray]] = {}
                all_scored_valid = True

                for reg in range(len(REGIME_NAMES)):
                    fam_name = f"regime_{reg}_{REGIME_NAMES[reg]}"
                    clip_scores = []
                    invalid_clips = []
                    for ci in range(CLIPS_PER_REGIME):
                        clip = generate_scored_clip(reg, ci)
                        X, err = worker.call(
                            clip["pixels"], clip["enc"], clip["f"], clip["baseline"], clip["sigma"]
                        )
                        if err is not None:
                            invalid_clips.append(f"clip {ci}: {err}")
                            all_scored_valid = False
                            if len(invalid_clips) >= 3:
                                # Fail fast within broken regime (e.g. NotImplementedError)
                                break
                            continue
                        if ci == REPEAT_CLIP_INDEX:
                            saved_repeats[reg] = (clip, X.copy())
                        sc = score_clip(clip["Q"], X, clip["f"])
                        clip_scores.append(sc)

                    valid_ok = len(invalid_clips) == 0 and len(clip_scores) == CLIPS_PER_REGIME
                    record_case(
                        fam_name,
                        "all_clips_valid",
                        valid_ok,
                        "ok" if valid_ok else "; ".join(invalid_clips[:3]),
                    )
                    if valid_ok:
                        rmean = np.mean(np.stack(clip_scores, axis=0), axis=0)
                        regime_means[reg] = rmean
                        metrics_report[REGIME_NAMES[reg]] = {
                            METRIC_NAMES[m]: float(rmean[m]) for m in range(5)
                        }
                        for m in range(5):
                            val = float(rmean[m])
                            ceil = float(REGIME_CEILINGS[reg,m])
                            hr = (ceil - val) / ceil * 100.0
                            record_case(
                                fam_name,
                                f"ceiling_{METRIC_NAMES[m]}",
                                val <= ceil,
                                f"{val:.6f} <= {ceil:.6f} (headroom {hr:+.2f}%)",
                                {"value": val, "ceiling": ceil, "headroom_pct": round(hr, 3)},
                            )
                    else:
                        for m in range(5):
                            record_case(
                                fam_name,
                                f"ceiling_{METRIC_NAMES[m]}",
                                False,
                                "Skipped due to invalid clip outputs",
                            )
                        if len(invalid_clips) >= 3 and reg == 0:
                            # Fast exit if candidate fails immediately on first clips (e.g. nop)
                            for rem_reg in range(1, len(REGIME_NAMES)):
                                rfam = f"regime_{rem_reg}_{REGIME_NAMES[rem_reg]}"
                                record_case(rfam, "all_clips_valid", False, "Aborted after early failure")
                                for m in range(5):
                                    record_case(rfam, f"ceiling_{METRIC_NAMES[m]}", False, "Aborted")
                            break

                # 5. Pooled suite ceilings
                if all_scored_valid and np.isfinite(regime_means).all():
                    pooled = np.mean(regime_means, axis=0)
                    metrics_report["pooled"] = {
                        METRIC_NAMES[m]: float(pooled[m]) for m in range(5)
                    }
                    for m in range(5):
                        val = float(pooled[m])
                        ceil = float(POOLED_CEILINGS[m])
                        hr = (ceil - val) / ceil * 100.0
                        record_case(
                            "pooled_suite",
                            f"pooled_{METRIC_NAMES[m]}",
                            val <= ceil,
                            f"{val:.6f} <= {ceil:.6f} (headroom {hr:+.2f}%)",
                            {"value": val, "ceiling": ceil, "headroom_pct": round(hr, 3)},
                        )
                else:
                    for m in range(5):
                        record_case("pooled_suite", f"pooled_{METRIC_NAMES[m]}", False, "Incomplete suite")

                # 6. Determinism repeat check in reverse regime order (last to first)
                if len(saved_repeats) == len(REGIME_NAMES):
                    for reg in reversed(range(len(REGIME_NAMES))):
                        clip, x_orig = saved_repeats[reg]
                        x_rep, err = worker.call(
                            clip["pixels"], clip["enc"], clip["f"], clip["baseline"], clip["sigma"]
                        )
                        if err is not None:
                            record_case(
                                "determinism_repeat",
                                f"repeat_regime_{reg}",
                                False,
                                f"Repeat call failed: {err}",
                            )
                        else:
                            max_diff = float(np.max(np.abs(x_rep - x_orig)))
                            record_case(
                                "determinism_repeat",
                                f"repeat_regime_{reg}",
                                max_diff <= REPEAT_TOL,
                                f"max_abs_diff={max_diff:.3e} <= {REPEAT_TOL:.1e}",
                                {"value": max_diff, "threshold": REPEAT_TOL},
                            )
                else:
                    record_case(
                        "determinism_repeat",
                        "repeat_reverse_order",
                        False,
                        "Skipped because not all regimes completed",
                    )

    except TimeoutError as exc:
        fatal_error = str(exc)
        record_case("resource_and_budget", "wall_budget_480s", False, fatal_error)
    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        record_case("runtime_error", "verifier_exception", False, fatal_error)
    finally:
        worker.close()

    elapsed_sec = time.monotonic() - t_start
    wall_ok = elapsed_sec <= WALL_BUDGET_SEC and (fatal_error is None or "Wall budget" not in fatal_error)
    if not any(c["name"] == "wall_budget_480s" for c in cases):
        record_case(
            "resource_and_budget",
            "wall_budget_480s",
            wall_ok,
            f"elapsed={elapsed_sec:.2f}s <= {WALL_BUDGET_SEC:.1f}s",
            {"value": round(elapsed_sec, 3), "threshold": WALL_BUDGET_SEC},
        )
    rss_ok = worker.peak_rss_kib <= MAX_RSS_KIB
    record_case(
        "resource_and_budget",
        "peak_rss_3gib",
        rss_ok,
        f"peak_rss={worker.peak_rss_kib / (1024.0 * 1024.0):.3f} GiB <= 3.000 GiB",
        {"value_kib": worker.peak_rss_kib, "threshold_kib": MAX_RSS_KIB},
    )

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0 and fatal_error is None) else 0.0

    results = {
        "reward": reward,
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "metrics": metrics_report,
        "runtime": {
            "elapsed_sec": round(elapsed_sec, 3),
            "wall_budget_sec": WALL_BUDGET_SEC,
            "peak_rss_kib": worker.peak_rss_kib,
            "max_rss_kib": MAX_RSS_KIB,
            "fatal_error": fatal_error,
        },
        "cases": cases,
    }

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"Verification complete: reward={reward:.1f} pass={n_pass}/{n_total} "
        f"elapsed={elapsed_sec:.2f}s peak_rss={worker.peak_rss_kib / 1024.0:.1f}MiB"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/logs/verifier")
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()
    sys.exit(run_verification(args.out_dir, args.work_dir))
