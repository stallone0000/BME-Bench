"""Isolated persistent worker for evaluating /workspace/model.py."""
from __future__ import annotations

import json
import os
import resource
import sys
import tempfile
import traceback
from typing import Any, Tuple

import numpy as np
import torch


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _capture_fd1_start(capture_path: str) -> Tuple[int, int]:
    """Redirect OS fd 1 (stdout) to capture_path; return (saved_fd1, cap_fd)."""
    sys.stdout.flush()
    saved_fd1 = os.dup(1)
    cap_fd = os.open(capture_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
    os.dup2(cap_fd, 1)
    return saved_fd1, cap_fd


def _capture_fd1_end(saved_fd1: int, cap_fd: int, capture_path: str) -> int:
    """Restore OS fd 1 and return number of stdout bytes emitted."""
    sys.stdout.flush()
    os.dup2(saved_fd1, 1)
    os.close(saved_fd1)
    os.close(cap_fd)
    try:
        sz = os.path.getsize(capture_path)
    except OSError:
        sz = 0
    try:
        os.unlink(capture_path)
    except OSError:
        pass
    return sz


def _to_float32_array(obj: Any, name: str) -> np.ndarray:
    if isinstance(obj, torch.Tensor):
        if obj.device.type != "cpu":
            raise TypeError(f"{name} tensor must be on CPU, got {obj.device}")
        if not obj.is_floating_point():
            raise TypeError(f"{name} tensor must be real floating point, got {obj.dtype}")
        arr = obj.detach().to(dtype=torch.float32).numpy()
    elif isinstance(obj, np.ndarray):
        if not np.issubdtype(obj.dtype, np.floating):
            raise TypeError(f"{name} ndarray must be real floating point, got {obj.dtype}")
        arr = np.asarray(obj, dtype=np.float32)
    else:
        raise TypeError(f"{name} must be real floating ndarray or CPU torch.Tensor, got {type(obj).__name__}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: isolated_worker.py <capture_dir>")
    cap_dir = sys.argv[1]

    # Separate protocol stream from stdout fd 1 before doing anything else
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")

    def send(msg: dict) -> None:
        proto_out.write(json.dumps(msg) + "\n")
        proto_out.flush()

    # Scrub /tests from sys.path so submission cannot access verifier code
    sys.path[:] = ["/workspace"] + [p for p in sys.path if p and not p.startswith("/tests") and p != "/workspace"]
    os.chdir("/workspace")

    cap_file = os.path.join(cap_dir, f"stdout_import_{os.getpid()}.txt")
    saved, cfd = _capture_fd1_start(cap_file)
    try:
        from model import GaussianBranchDisentangler  # type: ignore
        if not hasattr(GaussianBranchDisentangler, "prepare"):
            raise AttributeError("GaussianBranchDisentangler.prepare missing")
    except Exception as exc:
        out_bytes = _capture_fd1_end(saved, cfd, cap_file)
        send({
            "ok": False,
            "stage": "import",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "stdout_bytes": out_bytes,
            "peak_rss_mib": _peak_rss_mib(),
        })
        return
    out_bytes = _capture_fd1_end(saved, cfd, cap_file)
    send({
        "ok": True,
        "stage": "import",
        "stdout_bytes": out_bytes,
        "peak_rss_mib": _peak_rss_mib(),
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "exit":
            send({"ok": True, "stage": "exit", "peak_rss_mib": _peak_rss_mib()})
            break
        if cmd != "prepare":
            send({"ok": False, "stage": "protocol", "error": f"Unknown cmd {cmd!r}"})
            break

        in_path = req["in_path"]
        out_path = req["out_path"]
        expected_b = int(req["expected_b"])

        try:
            with np.load(in_path, allow_pickle=False) as z:
                q_eeg = np.ascontiguousarray(z["q_eeg"], dtype=np.float32)
                q_maps = np.ascontiguousarray(z["q_maps"], dtype=np.float32)
                cal_eeg = np.ascontiguousarray(z["cal_eeg"], dtype=np.float32)
                cal_maps = np.ascontiguousarray(z["cal_maps"], dtype=np.float32)
                cal_C = np.ascontiguousarray(z["cal_C"], dtype=np.float32)
                cal_S = np.ascontiguousarray(z["cal_S"], dtype=np.float32)

            for arr in (q_eeg, q_maps, cal_eeg, cal_maps, cal_C, cal_S):
                arr.flags.writeable = False

            cal_tuple = (cal_eeg, cal_maps, cal_C, cal_S)
            cap_file = os.path.join(cap_dir, f"stdout_call_{os.getpid()}.txt")
            saved, cfd = _capture_fd1_start(cap_file)
            try:
                with torch.no_grad():
                    res = GaussianBranchDisentangler.prepare(q_eeg, q_maps, cal_tuple)
            finally:
                out_bytes = _capture_fd1_end(saved, cfd, cap_file)

            if not isinstance(res, tuple) or len(res) != 3:
                raise TypeError(
                    f"prepare must return a 3-tuple (grid, prior, logp), got {type(res).__name__}"
                    + (f" of length {len(res)}" if hasattr(res, "__len__") else "")
                )

            grid = _to_float32_array(res[0], "grid")
            prior = _to_float32_array(res[1], "prior")
            logp = _to_float32_array(res[2], "logp")

            if grid.shape != (expected_b, 1, 16, 6):
                raise ValueError(f"grid shape mismatch: expected {(expected_b, 1, 16, 6)}, got {grid.shape}")
            if prior.shape != (expected_b, 6):
                raise ValueError(f"prior shape mismatch: expected {(expected_b, 6)}, got {prior.shape}")
            if logp.shape != (expected_b, 16, 6):
                raise ValueError(f"logp shape mismatch: expected {(expected_b, 16, 6)}, got {logp.shape}")

            if not (np.isfinite(grid).all() and np.isfinite(prior).all() and np.isfinite(logp).all()):
                raise ValueError("Non-finite values in returned (grid, prior, logp)")

            g_min, g_max = float(grid.min()), float(grid.max())
            p_min, p_max = float(prior.min()), float(prior.max())
            l_min, l_max = float(logp.min()), float(logp.max())
            if g_min < -5.0 or g_max > 5.0:
                raise ValueError(f"grid out of [-5, 5]: [{g_min}, {g_max}]")
            if p_min < -2.0 or p_max > 2.0:
                raise ValueError(f"prior out of [-2, 2]: [{p_min}, {p_max}]")
            if l_min < -7.0 or l_max > 7.0:
                raise ValueError(f"logp out of [-7, 7]: [{l_min}, {l_max}]")

            np.savez(out_path, grid=grid, prior=prior, logp=logp)
            send({
                "ok": True,
                "stage": "prepare",
                "stdout_bytes": out_bytes,
                "peak_rss_mib": _peak_rss_mib(),
                "ranges": {
                    "grid": [g_min, g_max],
                    "prior": [p_min, p_max],
                    "logp": [l_min, l_max],
                },
            })
        except Exception as exc:
            send({
                "ok": False,
                "stage": "prepare",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "stdout_bytes": out_bytes if "out_bytes" in locals() else 0,
                "peak_rss_mib": _peak_rss_mib(),
            })


if __name__ == "__main__":
    main()
