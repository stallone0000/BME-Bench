"""Isolated candidate worker process communicating over a Unix domain socket."""

import os
import pickle
import socket
import struct
import sys
import traceback
import numpy as np


def _read_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _recv_exact(conn, nbytes):
    buf = bytearray(nbytes)
    view = memoryview(buf)
    got = 0
    while got < nbytes:
        chunk = conn.recv(nbytes - got)
        if not chunk:
            raise EOFError("socket closed unexpectedly")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _recv_msg(conn):
    hdr = _recv_exact(conn, 8)
    (size,) = struct.unpack("!Q", hdr)
    payload = _recv_exact(conn, size)
    return pickle.loads(payload)


def _send_msg(conn, obj):
    payload = pickle.dumps(obj, protocol=5)
    conn.sendall(struct.pack("!Q", len(payload)))
    conn.sendall(payload)


def _to_f32_array(obj, name):
    # Accept real NumPy arrays or CPU PyTorch tensors per CONTRACT.md
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            if obj.device.type != "cpu":
                raise TypeError(f"{name}: expected CPU tensor, got device {obj.device}")
            if obj.is_complex():
                raise TypeError(f"{name}: complex tensor not allowed")
            arr = obj.detach().to(dtype=torch.float32).contiguous().numpy()
            return np.ascontiguousarray(arr, dtype=np.float32)
    except ImportError:
        pass

    arr = np.asarray(obj)
    if np.iscomplexobj(arr):
        raise TypeError(f"{name}: complex array not allowed")
    if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name}: non-numeric dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def main():
    if len(sys.argv) != 2:
        sys.exit(2)
    sock_path = sys.argv[1]
    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(sock_path)

    try:
        import alignment
        import encoder
    except Exception:
        _send_msg(conn, {"ok": False, "error": f"import failed:\n{traceback.format_exc()}"})
        conn.close()
        return

    _send_msg(conn, {"ok": True, "vmhwm_kib": _read_vmhwm_kib()})

    while True:
        try:
            req = _recv_msg(conn)
        except EOFError:
            break
        cmd = req.get("cmd")
        if cmd == "quit":
            _send_msg(conn, {"ok": True, "vmhwm_kib": _read_vmhwm_kib()})
            break
        if cmd == "vmhwm":
            _send_msg(conn, {"ok": True, "vmhwm_kib": _read_vmhwm_kib()})
            continue

        try:
            if cmd == "forecast":
                cal_images = np.ascontiguousarray(req["cal_images"], dtype=np.float32)
                cal_reports = np.ascontiguousarray(req["cal_reports"], dtype=np.float32)
                reports = np.ascontiguousarray(req["reports"], dtype=np.float32)
                out = alignment.forecast(cal_images, cal_reports, reports)
                arr = _to_f32_array(out, "forecast")
                _send_msg(conn, {"ok": True, "proxy": arr, "vmhwm_kib": _read_vmhwm_kib()})
            elif cmd == "propose":
                cal_images = np.ascontiguousarray(req["cal_images"], dtype=np.float32)
                cal_reports = np.ascontiguousarray(req["cal_reports"], dtype=np.float32)
                images = np.ascontiguousarray(req["images"], dtype=np.float32)
                reports = np.ascontiguousarray(req["reports"], dtype=np.float32)
                out = encoder.propose(cal_images, cal_reports, images, reports)
                if not isinstance(out, (tuple, list)) or len(out) != 5:
                    raise ValueError(f"propose must return 5-tuple, got {type(out).__name__}")
                names = ("queries", "keys", "mass", "words", "visual")
                arrs = tuple(_to_f32_array(x, nm) for x, nm in zip(out, names))
                _send_msg(conn, {"ok": True, "outputs": arrs, "vmhwm_kib": _read_vmhwm_kib()})
            else:
                _send_msg(conn, {"ok": False, "error": f"unknown command: {cmd}"})
        except Exception:
            _send_msg(
                conn,
                {
                    "ok": False,
                    "error": traceback.format_exc(),
                    "vmhwm_kib": _read_vmhwm_kib(),
                },
            )

    conn.close()


if __name__ == "__main__":
    main()
