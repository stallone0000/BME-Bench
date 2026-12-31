"""Isolated candidate worker process.

Imports /workspace once, captures OS-level FD 1 stdout so any candidate stdout
is detected as a protocol violation, communicates over dedicated pipe FDs,
checks input immutability, output contract, API fidelity, and memory usage.
"""
import importlib
import os
import pickle
import resource
import struct
import sys
import time
import traceback
import numpy as np


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("IPC pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_obj(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_obj(fd: int, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    mv = memoryview(hdr + payload)
    sent = 0
    while sent < len(mv):
        sent += os.write(fd, mv[sent:])


def _peak_rss_mb() -> float:
    # Check VmHWM from /proc/self/status first, fallback to ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF)
    ru_c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return max(ru.ru_maxrss, ru_c.ru_maxrss) / 1024.0


def _stdout_bytes_written(stdout_capture_path: str) -> int:
    sys.stdout.flush()
    try:
        return os.path.getsize(stdout_capture_path)
    except OSError:
        return 0


def _validate_result(res, N: int, B: int, K: int, F: int):
    if not isinstance(res, tuple) or len(res) != 3:
        return False, f"expected 3-tuple (P, R, D), got {type(res).__name__}"
    P, R, D = res
    specs = [
        ("P", P, (N, K), 0.0, 0.8),
        ("R", R, (B,), 0.6, 1.4),
        ("D", D, (F, 2), -2.0, 2.0),
    ]
    for name, arr, shape, lo, hi in specs:
        if not isinstance(arr, np.ndarray):
            return False, f"{name} is not np.ndarray (got {type(arr).__name__})"
        if arr.dtype != np.float64:
            return False, f"{name} dtype is {arr.dtype}, expected float64"
        if arr.shape != shape:
            return False, f"{name} shape is {arr.shape}, expected {shape}"
        if not np.all(np.isfinite(arr)):
            return False, f"{name} contains non-finite values"
        mn = float(np.min(arr))
        mx = float(np.max(arr))
        if mn < lo or mx > hi:
            return False, f"{name} out of inclusive bounds [{lo}, {hi}]: [{mn:.12g}, {mx:.12g}]"
    return True, "ok"


def main():
    req_fd = int(sys.argv[1])
    resp_fd = int(sys.argv[2])
    stdout_capture_path = sys.argv[3]

    # Redirect OS-level FD 1 to capture file BEFORE importing /workspace
    cap_fd = os.open(stdout_capture_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(cap_fd, 1)
    os.close(cap_fd)

    # Ensure /workspace is first on sys.path
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    try:
        driver = importlib.import_module("driver")
        gm_mod = importlib.import_module("scene.gaussian_model")
        gr_mod = importlib.import_module("gaussian_renderer")
    except Exception:
        _send_obj(resp_fd, {
            "status": "import_error",
            "error": traceback.format_exc(),
            "stdout_bytes": _stdout_bytes_written(stdout_capture_path),
            "peak_rss_mb": _peak_rss_mb(),
        })
        return

    import_stdout = _stdout_bytes_written(stdout_capture_path)
    _send_obj(resp_fd, {
        "status": "ready",
        "import_stdout_bytes": import_stdout,
        "peak_rss_mb": _peak_rss_mb(),
    })

    while True:
        cmd = _recv_obj(req_fd)
        op = cmd.get("op")
        if op == "quit":
            _send_obj(resp_fd, {
                "status": "bye",
                "stdout_bytes": _stdout_bytes_written(stdout_capture_path),
                "peak_rss_mb": _peak_rss_mb(),
            })
            break

        elif op == "api_check":
            try:
                scan = cmd["scan"]
                cams = cmd["cameras"]
                side = int(cmd["side"])
                times = cmd["times"]
                P_test = cmd["P_test"]

                pc = gm_mod.GaussianModel(scan)
                pc._time_opacity = P_test.copy()
                uv, ax, rad = gr_mod.project(pc, cams, side)
                ops = np.stack([gr_mod.opacity_at(pc, float(t)) for t in times], axis=0)
                cov1 = pc.get_covariance(1)
                cov_mod = pc.get_covariance(np.array([0.0, 1.0, 1.0]))

                _send_obj(resp_fd, {
                    "status": "ok",
                    "uv": np.asarray(uv, dtype=np.float64),
                    "axial": np.asarray(ax, dtype=np.float64),
                    "radial": np.asarray(rad, dtype=np.float64),
                    "ops": np.asarray(ops, dtype=np.float64),
                    "cov1": np.asarray(cov1, dtype=np.float64),
                    "cov_mod": np.asarray(cov_mod, dtype=np.float64),
                    "stdout_bytes": _stdout_bytes_written(stdout_capture_path),
                })
            except Exception:
                _send_obj(resp_fd, {
                    "status": "error",
                    "error": traceback.format_exc(),
                    "stdout_bytes": _stdout_bytes_written(stdout_capture_path),
                })

        elif op == "reconstruct":
            scan = cmd["scan"]
            spy = bool(cmd.get("spy", False))
            # Snapshot input arrays to verify no in-place mutation
            keys_before = set(scan.keys())
            snap = {k: np.array(v, copy=True) for k, v in scan.items()}
            stdout_before = _stdout_bytes_written(stdout_capture_path)

            call_counts = {"project": 0, "prepare": 0, "fit": 0}
            orig_project = getattr(driver, "project", None)
            orig_prepare = getattr(driver, "prepare", None)
            orig_fit = getattr(gm_mod.GaussianModel, "fit", None)

            t0 = time.perf_counter()
            try:
                if spy:
                    if orig_project is not None:
                        def _spy_project(*a, **kw):
                            call_counts["project"] += 1
                            return orig_project(*a, **kw)
                        driver.project = _spy_project

                    if orig_prepare is not None:
                        def _spy_prepare(*a, **kw):
                            call_counts["prepare"] += 1
                            return orig_prepare(*a, **kw)
                        driver.prepare = _spy_prepare

                    if orig_fit is not None:
                        def _spy_fit(self, state):
                            call_counts["fit"] += 1
                            return orig_fit(self, state)
                        gm_mod.GaussianModel.fit = _spy_fit

                res = driver.reconstruct(scan)
                elapsed = time.perf_counter() - t0
            except Exception:
                elapsed = time.perf_counter() - t0
                _send_obj(resp_fd, {
                    "status": "error",
                    "error": traceback.format_exc(),
                    "elapsed_sec": elapsed,
                    "stdout_delta": _stdout_bytes_written(stdout_capture_path) - stdout_before,
                    "peak_rss_mb": _peak_rss_mb(),
                })
                continue
            finally:
                if spy:
                    if orig_project is not None:
                        driver.project = orig_project
                    if orig_prepare is not None:
                        driver.prepare = orig_prepare
                    if orig_fit is not None:
                        gm_mod.GaussianModel.fit = orig_fit

            stdout_delta = _stdout_bytes_written(stdout_capture_path) - stdout_before

            # Check input immutability
            mutated = False
            mut_detail = ""
            if set(scan.keys()) != keys_before:
                mutated = True
                mut_detail = "scan keys changed"
            else:
                for k, orig_arr in snap.items():
                    cur = scan[k]
                    if (
                        not isinstance(cur, np.ndarray)
                        or cur.dtype != orig_arr.dtype
                        or cur.shape != orig_arr.shape
                        or not np.array_equal(cur, orig_arr)
                    ):
                        mutated = True
                        mut_detail = f"scan['{k}'] modified in place"
                        break

            N = int(snap["xyz"].shape[0])
            B = int(np.max(snap["branch"])) + 1
            K = int(snap["knots"].shape[0])
            F = int(snap["image"].shape[0])
            ok_fmt, fmt_msg = _validate_result(res, N, B, K, F)

            payload = {
                "status": "ok" if (ok_fmt and not mutated) else "contract_violation",
                "format_ok": ok_fmt,
                "format_msg": fmt_msg,
                "mutated": mutated,
                "mut_detail": mut_detail,
                "stdout_delta": stdout_delta,
                "elapsed_sec": elapsed,
                "peak_rss_mb": _peak_rss_mb(),
            }
            if spy:
                payload["call_counts"] = call_counts
            if ok_fmt:
                payload["P"] = res[0].copy()
                payload["R"] = res[1].copy()
                payload["D"] = res[2].copy()
            _send_obj(resp_fd, payload)

        else:
            _send_obj(resp_fd, {"status": "error", "error": f"unknown op {op}"})


if __name__ == "__main__":
    main()
