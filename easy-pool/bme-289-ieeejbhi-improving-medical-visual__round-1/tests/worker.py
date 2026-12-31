"""Isolated candidate worker process communicating over a dedicated binary socket."""

from __future__ import annotations

import os
import pickle
import socket
import struct
import sys
import traceback

import numpy as np
import torch


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC channel closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket):
    header = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def _send_msg(sock: socket.socket, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _to_real_f32(arr, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        if arr.device.type != "cpu":
            raise ValueError(f"{name}: tensor must be on CPU, got {arr.device}")
        if arr.is_complex():
            raise ValueError(f"{name}: complex tensor not allowed")
        arr = arr.detach().to(dtype=torch.float32).contiguous().numpy()
    elif isinstance(arr, np.ndarray):
        if np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{name}: expected real numeric ndarray, got {arr.dtype}")
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise ValueError(f"{name}: expected real NumPy ndarray or CPU Tensor, got {type(arr).__name__}")
    return arr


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


def main() -> None:
    fd = int(sys.argv[1])
    sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(fd)

    # Ensure /workspace is the working directory and first on sys.path
    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    try:
        import alignment  # noqa: E402
        import encoder  # noqa: E402
        forecast_fn = getattr(alignment, "forecast")
        propose_fn = getattr(encoder, "propose")
        _send_msg(sock, {"ok": True})
    except Exception as exc:
        _send_msg(sock, {"ok": False, "error": f"import failed: {exc}", "tb": traceback.format_exc()})
        sock.close()
        return

    try:
        while True:
            req = _recv_msg(sock)
            cmd = req["cmd"]
            if cmd == "shutdown":
                _send_msg(sock, {"ok": True, "vmhwm_kib": _read_vmhwm_kib()})
                break
            elif cmd == "forecast":
                try:
                    cal_images = np.ascontiguousarray(req["cal_images"], dtype=np.float32).copy()
                    cal_reports = np.ascontiguousarray(req["cal_reports"], dtype=np.float32).copy()
                    reports = np.ascontiguousarray(req["reports"], dtype=np.float32).copy()
                    out = forecast_fn(cal_images, cal_reports, reports)
                    proxy = _to_real_f32(out, "forecast")
                    _send_msg(sock, {"ok": True, "proxy": proxy, "vmhwm_kib": _read_vmhwm_kib()})
                except Exception as exc:
                    _send_msg(sock, {"ok": False, "error": f"forecast error: {exc}", "tb": traceback.format_exc()})
            elif cmd == "propose":
                try:
                    cal_images = np.ascontiguousarray(req["cal_images"], dtype=np.float32).copy()
                    cal_reports = np.ascontiguousarray(req["cal_reports"], dtype=np.float32).copy()
                    images = np.ascontiguousarray(req["images"], dtype=np.float32).copy()
                    reports = np.ascontiguousarray(req["reports"], dtype=np.float32).copy()
                    out = propose_fn(cal_images, cal_reports, images, reports)
                    if not isinstance(out, (tuple, list)) or len(out) != 5:
                        raise ValueError("propose must return a 5-tuple (queries, keys, mass, words, visual)")
                    names = ("queries", "keys", "mass", "words", "visual")
                    arrays = tuple(_to_real_f32(arr, nm) for arr, nm in zip(out, names))
                    _send_msg(sock, {"ok": True, "arrays": arrays, "vmhwm_kib": _read_vmhwm_kib()})
                except Exception as exc:
                    _send_msg(sock, {"ok": False, "error": f"propose error: {exc}", "tb": traceback.format_exc()})
            else:
                _send_msg(sock, {"ok": False, "error": f"unknown command: {cmd}"})
    finally:
        sock.close()


if __name__ == "__main__":
    main()
