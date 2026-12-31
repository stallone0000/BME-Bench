"""Persistent isolated worker for a single stage (restore or calibrate).

Communicates strictly over dedicated inherited file descriptors (--in-fd, --out-fd)
so that stdout (fd 1) remains untouched and any diagnostic output printed by candidate
code is immediately detected by the parent verifier.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import traceback

import numpy as np
import torch


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        data = os.read(fd, remaining)
        if not data:
            raise EOFError("Pipe closed while reading.")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    total = len(view)
    sent = 0
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise OSError("Short write on pipe.")
        sent += n


def _send_msg(fd: int, meta: dict, payload: bytes = b"") -> None:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header = struct.pack("<QQ", len(meta_bytes), len(payload))
    _write_all(fd, header)
    _write_all(fd, meta_bytes)
    if payload:
        _write_all(fd, payload)


def _recv_msg(fd: int) -> tuple[dict, bytes]:
    header = _read_exact(fd, 16)
    meta_len, payload_len = struct.unpack("<QQ", header)
    meta = json.loads(_read_exact(fd, meta_len).decode("utf-8"))
    payload = _read_exact(fd, payload_len) if payload_len > 0 else b""
    return meta, payload


def _read_vmhwm_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
    except OSError:
        pass
    return 0


def _unpack_arrays(meta_arrays: list[dict], payload: bytes) -> list[np.ndarray]:
    arrays = []
    offset = 0
    for spec in meta_arrays:
        nbytes = int(spec["nbytes"])
        buf = payload[offset : offset + nbytes]
        offset += nbytes
        arr = np.frombuffer(buf, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"])).copy()
        arr.setflags(write=False)
        arrays.append(arr)
    return arrays


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("restore", "calibrate"), required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    sys.path.insert(0, args.workspace)
    os.chdir(args.workspace)

    try:
        import model  # noqa: E402

        if args.stage == "restore":
            module = model.SpectrogramEncoder()
            fn = module.restore
        else:
            module = model.VolumeDecoder()
            fn = module.calibrate
    except Exception as exc:
        _send_msg(
            args.out_fd,
            {
                "status": "init_error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "vmhwm_kib": _read_vmhwm_kib(),
            },
        )
        return 1

    _send_msg(args.out_fd, {"status": "ready", "vmhwm_kib": _read_vmhwm_kib()})

    while True:
        try:
            meta, payload = _recv_msg(args.in_fd)
        except EOFError:
            return 0

        cmd = meta.get("cmd")
        if cmd == "shutdown":
            _send_msg(args.out_fd, {"status": "bye", "vmhwm_kib": _read_vmhwm_kib()})
            return 0
        if cmd == "stats":
            _send_msg(args.out_fd, {"status": "ok", "vmhwm_kib": _read_vmhwm_kib()})
            continue
        if cmd != "call":
            _send_msg(args.out_fd, {"status": "error", "error": f"Unknown cmd: {cmd}"})
            continue

        try:
            arrays = _unpack_arrays(meta["arrays"], payload)
            out = fn(*arrays)
            if not isinstance(out, np.ndarray):
                raise TypeError(f"Expected numpy.ndarray, got {type(out).__name__}")
            if out.dtype not in (np.float32, np.float64):
                raise TypeError(f"Expected float32 or float64 output, got {out.dtype}")
            out_c = np.ascontiguousarray(out)
            out_bytes = out_c.tobytes()
            _send_msg(
                args.out_fd,
                {
                    "status": "ok",
                    "dtype": out_c.dtype.str,
                    "shape": list(out_c.shape),
                    "nbytes": len(out_bytes),
                    "vmhwm_kib": _read_vmhwm_kib(),
                },
                out_bytes,
            )
        except Exception as exc:
            _send_msg(
                args.out_fd,
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "vmhwm_kib": _read_vmhwm_kib(),
                },
            )


if __name__ == "__main__":
    raise SystemExit(main())
