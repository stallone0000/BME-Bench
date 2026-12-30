"""Isolated unprivileged worker that invokes src.pipeline.calibrate via length-prefixed IPC."""
import os
import pickle
import random
import struct
import sys
import traceback

import cv2
import numpy as np
import torch


def _read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    header = struct.pack(">I", len(payload))
    view = memoryview(header + payload)
    total = 0
    while total < len(view):
        written = os.write(fd, view[total:])
        if written <= 0:
            raise RuntimeError("IPC write failed")
        total += written


def main():
    # Dedicate fd 3 for binary IPC so candidate print() on stdout cannot corrupt protocol
    ipc_fd = os.dup(1)
    os.dup2(2, 1)

    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    try:
        from src.pipeline import calibrate
    except Exception:
        _send_obj(ipc_fd, {"ok": False, "error": "import_failed", "trace": traceback.format_exc()})
        return 1

    _send_obj(ipc_fd, {"ok": True, "ready": True})

    in_stream = sys.stdin.buffer
    while True:
        hdr = _read_exact(in_stream, 4)
        if hdr is None:
            break
        (length,) = struct.unpack(">I", hdr)
        if length == 0:
            break
        raw = _read_exact(in_stream, length)
        if raw is None:
            break
        req = pickle.loads(raw)
        if req.get("cmd") == "quit":
            break

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        cv2.setNumThreads(1)
        torch.set_num_threads(1)

        try:
            images = np.ascontiguousarray(req["images"], dtype=np.float32)
            teacher = np.ascontiguousarray(req["teacher"], dtype=np.float32)
            flipped = np.ascontiguousarray(req["flipped"], dtype=np.float32)
            features = np.ascontiguousarray(req["features"], dtype=np.float32)

            flow, soft = calibrate(images, teacher, flipped, features)
            _send_obj(ipc_fd, {"ok": True, "flow": flow, "soft": soft})
        except Exception:
            _send_obj(ipc_fd, {"ok": False, "error": "calibrate_exception", "trace": traceback.format_exc()})

    os.close(ipc_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
