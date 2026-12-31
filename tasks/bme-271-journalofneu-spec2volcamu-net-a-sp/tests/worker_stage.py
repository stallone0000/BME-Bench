"""Isolated persistent worker process for either SpectrogramEncoder.restore or VolumeDecoder.calibrate."""
import argparse
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    if hdr is None:
        return None
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, length)
    if payload is None:
        return None
    return pickle.loads(payload)


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        sent += os.write(fd, view[sent:])


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["restore", "calibrate"], required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    sys.path.insert(0, "/workspace")
    try:
        import torch
        torch.set_num_threads(1)
        from model import SpectrogramEncoder, VolumeDecoder
        instance = SpectrogramEncoder() if args.stage == "restore" else VolumeDecoder()
    except Exception:
        _send_obj(args.out_fd, {"ok": False, "error": f"import_or_init_failed: {traceback.format_exc()}"})
        return

    _send_obj(args.out_fd, {"ok": True, "ready": True})

    while True:
        req = _recv_obj(args.in_fd)
        if req is None or req.get("cmd") == "quit":
            break
        try:
            arrays = []
            for arr in req["args"]:
                a = np.array(arr, copy=True)
                a.flags.writeable = False
                arrays.append(a)
            if args.stage == "restore":
                out = instance.restore(*arrays)
                expected_shape = (arrays[0].shape[0], 6, 10)
                bound = 2.0
            else:
                out = instance.calibrate(*arrays)
                expected_shape = (arrays[0].shape[0] - arrays[2].shape[0], 6)
                bound = 4.0

            if any(a.flags.writeable or not np.array_equal(a, original, equal_nan=True)
                   for a, original in zip(arrays, req["args"])):
                raise ValueError("Inputs must remain read-only and unchanged")
            if not isinstance(out, np.ndarray):
                raise ValueError(f"Expected numpy.ndarray, got {type(out).__name__}")
            if out.dtype not in (np.float32, np.float64):
                raise ValueError(f"Expected float32 or float64, got {out.dtype}")
            if tuple(out.shape) != expected_shape:
                raise ValueError(f"Expected shape {expected_shape}, got {tuple(out.shape)}")
            out64 = np.asarray(out, dtype=np.float64)
            if not np.all(np.isfinite(out64)):
                raise ValueError("Output contains NaN or Inf")
            max_abs = float(np.max(np.abs(out64))) if out64.size > 0 else 0.0
            if max_abs > bound:
                raise ValueError(f"Output magnitude {max_abs:.6g} exceeds bound {bound}")

            _send_obj(args.out_fd, {"ok": True, "result": out64, "peak_rss_mib": _peak_rss_mib()})
        except Exception as exc:
            _send_obj(
                args.out_fd,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                },
            )


if __name__ == "__main__":
    main()
