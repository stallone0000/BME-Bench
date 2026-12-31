"""Isolated worker process that imports /workspace/model.py once and serves prepare() calls."""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
import torch


def _send_msg(fd: int, payload: dict) -> None:
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    view = memoryview(raw)
    sent = 0
    while sent < len(raw):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Control output pipe closed")
        sent += n


def _stdout_size() -> int:
    sys.stdout.flush()
    try:
        return int(os.fstat(1).st_size)
    except OSError:
        return 0


def _to_float32_ndarray(val, name: str) -> np.ndarray:
    if isinstance(val, np.ndarray):
        if not np.issubdtype(val.dtype, np.floating):
            raise TypeError(f"{name}: expected real floating NumPy array, got dtype={val.dtype}")
        return np.ascontiguousarray(val, dtype=np.float32)
    if isinstance(val, torch.Tensor):
        if val.device.type != "cpu":
            raise TypeError(f"{name}: expected CPU tensor, got device={val.device}")
        if not val.is_floating_point():
            raise TypeError(f"{name}: expected real floating tensor, got dtype={val.dtype}")
        return np.ascontiguousarray(val.detach().to(dtype=torch.float32).numpy(), dtype=np.float32)
    raise TypeError(f"{name}: expected NumPy array or CPU torch.Tensor, got {type(val).__name__}")


def _load_readonly(path: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.load(path), dtype=np.float32)
    arr.flags.writeable = False
    return arr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--res-fd", type=int, required=True)
    args = parser.parse_args()

    cmd_file = os.fdopen(args.cmd_fd, "r", encoding="utf-8", buffering=1)
    res_fd = args.res_fd

    # Put /workspace first and set cwd to /workspace.
    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    t0 = time.perf_counter()
    out_before = _stdout_size()
    try:
        import model as user_model  # type: ignore

        cls = getattr(user_model, "GaussianBranchDisentangler", None)
        if cls is None:
            raise AttributeError("GaussianBranchDisentangler not found in /workspace/model.py")
        prepare_fn = getattr(cls, "prepare", None)
        if not callable(prepare_fn):
            raise AttributeError("GaussianBranchDisentangler.prepare is not callable")
        import_sec = time.perf_counter() - t0
        out_after = _stdout_size()
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        _send_msg(
            res_fd,
            {
                "event": "ready",
                "ok": True,
                "import_sec": import_sec,
                "stdout_bytes": out_after - out_before,
                "ru_maxrss_kib": rss_kib,
            },
        )
    except Exception as exc:
        import_sec = time.perf_counter() - t0
        out_after = _stdout_size()
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        _send_msg(
            res_fd,
            {
                "event": "ready",
                "ok": False,
                "import_sec": import_sec,
                "stdout_bytes": out_after - out_before,
                "ru_maxrss_kib": rss_kib,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=8),
            },
        )
        return 1

    # Serve cohort requests until EOF or quit command.
    for line in cmd_file:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        in_dir = req["in_dir"]
        out_dir = req["out_dir"]
        t_start = time.perf_counter()
        out_before = _stdout_size()
        try:
            eeg = _load_readonly(os.path.join(in_dir, "eeg.npy"))
            maps = _load_readonly(os.path.join(in_dir, "maps.npy"))
            cal_eeg = _load_readonly(os.path.join(in_dir, "cal_eeg.npy"))
            cal_maps = _load_readonly(os.path.join(in_dir, "cal_maps.npy"))
            cal_C = _load_readonly(os.path.join(in_dir, "cal_C.npy"))
            cal_S = _load_readonly(os.path.join(in_dir, "cal_S.npy"))
            calibration = (cal_eeg, cal_maps, cal_C, cal_S)

            with torch.no_grad():
                result = cls.prepare(eeg, maps, calibration)

            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if not isinstance(result, tuple) or len(result) != 3:
                raise TypeError(
                    f"prepare() must return a 3-tuple (grid, prior, logp), got {type(result).__name__}"
                    + (f" of length {len(result)}" if hasattr(result, "__len__") else "")
                )

            grid = _to_float32_ndarray(result[0], "grid")
            prior = _to_float32_ndarray(result[1], "prior")
            logp = _to_float32_ndarray(result[2], "logp")

            np.save(os.path.join(out_dir, "grid.npy"), grid)
            np.save(os.path.join(out_dir, "prior.npy"), prior)
            np.save(os.path.join(out_dir, "logp.npy"), logp)

            elapsed_sec = time.perf_counter() - t_start
            out_after = _stdout_size()
            rss_kib = max(rss_kib, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

            del eeg, maps, cal_eeg, cal_maps, cal_C, cal_S, calibration, result, grid, prior, logp
            gc.collect()

            _send_msg(
                res_fd,
                {
                    "event": "result",
                    "ok": True,
                    "elapsed_sec": elapsed_sec,
                    "stdout_bytes": out_after - out_before,
                    "ru_maxrss_kib": rss_kib,
                },
            )
        except Exception as exc:
            elapsed_sec = time.perf_counter() - t_start
            out_after = _stdout_size()
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _send_msg(
                res_fd,
                {
                    "event": "result",
                    "ok": False,
                    "elapsed_sec": elapsed_sec,
                    "stdout_bytes": out_after - out_before,
                    "ru_maxrss_kib": rss_kib,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                },
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
