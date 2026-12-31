"""Process A: Isolated candidate worker that imports GaussianBranchDisentangler once
from /workspace/model.py and executes prepare(eeg, maps, calibration) under torch.no_grad().

Uses a dedicated IPC response FIFO/file passed via sys.argv[1] so real fd 1 (stdout)
remains strictly monitored for zero candidate prints (per CONTRACT.md).
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def _load_readonly_array(path: str) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.setflags(write=False)
    return arr


def _write_resp(resp_fd: int, payload: dict) -> None:
    data = (json.dumps(payload) + "\n").encode("utf-8")
    os.write(resp_fd, data)


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: worker_b.py <resp_fd>")
    resp_fd = int(sys.argv[1])

    sys.path.insert(0, "/workspace")
    try:
        import model as candidate_model
        cls = getattr(candidate_model, "GaussianBranchDisentangler", None)
        if cls is None or not hasattr(cls, "prepare"):
            raise AttributeError("GaussianBranchDisentangler.prepare not found in /workspace/model.py")
    except Exception as exc:
        _write_resp(resp_fd, {
            "ok": False,
            "error": f"Import failed: {type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return 0

    _write_resp(resp_fd, {"ok": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        if req.get("cmd") != "run":
            continue

        in_dir = Path(req["in_dir"])
        out_dir = Path(req["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        eeg = _load_readonly_array(str(in_dir / "eeg.npy"))
        maps = _load_readonly_array(str(in_dir / "maps.npy"))
        cal_eeg = _load_readonly_array(str(in_dir / "cal_eeg.npy"))
        cal_maps = _load_readonly_array(str(in_dir / "cal_maps.npy"))
        cal_C = _load_readonly_array(str(in_dir / "cal_C.npy"))
        cal_S = _load_readonly_array(str(in_dir / "cal_S.npy"))
        calibration = (cal_eeg, cal_maps, cal_C, cal_S)

        B = int(eeg.shape[0])
        W = int(eeg.shape[1])

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = cls.prepare(eeg, maps, calibration)
            elapsed = time.perf_counter() - t0

            if not isinstance(out, tuple) or len(out) != 3:
                raise TypeError(f"Expected 3-tuple (grid, prior, logp), got {type(out).__name__}")

            expected_shapes = [(B, 1, W, 6), (B, 6), (B, W, 6)]
            ranges = [(-5.0, 5.0), (-2.0, 2.0), (-7.0, 7.0)]
            names = ["grid", "prior", "logp"]
            arrays = []

            for val, exp_shape, (lo, hi), name in zip(out, expected_shapes, ranges, names):
                if isinstance(val, torch.Tensor):
                    if val.is_cuda or val.device.type != "cpu":
                        raise ValueError(f"{name} must be a CPU tensor, got device {val.device}")
                    if not val.is_floating_point():
                        raise TypeError(f"{name} tensor must be floating point, got {val.dtype}")
                    arr = val.detach().to(dtype=torch.float32).contiguous().numpy()
                elif isinstance(val, np.ndarray):
                    if not np.issubdtype(val.dtype, np.floating):
                        raise TypeError(f"{name} array must be real floating point, got {val.dtype}")
                    arr = np.ascontiguousarray(val, dtype=np.float32)
                else:
                    raise TypeError(f"{name} must be a floating NumPy array or CPU torch.Tensor, got {type(val).__name__}")

                if tuple(arr.shape) != exp_shape:
                    raise ValueError(f"{name} shape mismatch: expected {exp_shape}, got {tuple(arr.shape)}")
                if not np.isfinite(arr).all():
                    raise ValueError(f"{name} contains non-finite values")
                min_v = float(arr.min())
                max_v = float(arr.max())
                if min_v < lo or max_v > hi:
                    raise ValueError(f"{name} out of range [{lo}, {hi}]: got [{min_v:.6g}, {max_v:.6g}]")
                arrays.append(arr)

            np.save(out_dir / "grid.npy", arrays[0])
            np.save(out_dir / "prior.npy", arrays[1])
            np.save(out_dir / "logp.npy", arrays[2])

            peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _write_resp(resp_fd, {
                "ok": True,
                "elapsed_sec": round(elapsed, 4),
                "peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
            })
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _write_resp(resp_fd, {
                "ok": False,
                "elapsed_sec": round(elapsed, 4),
                "peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
