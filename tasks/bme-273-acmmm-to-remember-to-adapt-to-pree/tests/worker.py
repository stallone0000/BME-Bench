"""Isolated worker subprocess that imports candidate hooks once and runs them.

Communicates with the parent evaluator via binary framed messages on stdin/stdout.
Never receives ground-truth latent factors, measurement data, or scores.
"""

from __future__ import annotations

import os
import resource
import struct
import sys
import traceback

import numpy as np


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF on worker stdin")
        buf.extend(chunk)
    return bytes(buf)


def _send_error(out, message: str) -> None:
    data = message.encode("utf-8", errors="replace")
    out.write(b"E" + struct.pack("<I", len(data)) + data)
    out.flush()


def main() -> int:
    # Reserve raw stdin/stdout binary channels for protocol I/O.
    in_buf = sys.stdin.buffer
    out_buf = sys.stdout.buffer

    workspace = os.environ.get("BME_WORKSPACE", "/workspace")
    if workspace not in sys.path:
        sys.path.insert(0, workspace)

    try:
        from utils.util import observations
        from trainer import propose
    except Exception:
        _send_error(out_buf, "Import failed:\n" + traceback.format_exc())
        return 1

    # Ready handshake
    out_buf.write(b"R")
    out_buf.flush()

    memory = {}
    video_bytes = 300 * 10 * 3 * 8
    head_bytes = 10 * 3 * 8

    while True:
        cmd = in_buf.read(1)
        if not cmd:
            break

        if cmd == b"R":
            memory = {}
            out_buf.write(b"K")
            out_buf.flush()
        elif cmd == b"S":
            try:
                raw_video = _read_exact(in_buf, video_bytes)
                raw_student = _read_exact(in_buf, head_bytes)
                raw_teacher = _read_exact(in_buf, head_bytes)
                video = np.frombuffer(raw_video, dtype=np.float64).reshape(300, 10, 3).copy()
                student = np.frombuffer(raw_student, dtype=np.float64).reshape(10, 3).copy()
                teacher = np.frombuffer(raw_teacher, dtype=np.float64).reshape(10, 3).copy()

                evidence = observations(video, memory)
                prop = propose(evidence, student, teacher, memory)

                arr = np.asarray(prop, dtype=np.float64)
                if arr.shape != (10, 3):
                    _send_error(out_buf, f"Invalid proposal shape: {arr.shape}")
                    continue
                if not np.isfinite(arr).all():
                    _send_error(out_buf, "Non-finite proposal entries")
                    continue
                norm = float(np.linalg.norm(arr))
                if norm > 2.0:
                    _send_error(out_buf, f"Proposal Frobenius norm {norm:.6f} exceeds 2.0")
                    continue
                arr = np.ascontiguousarray(arr, dtype=np.float64)
                rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                out_buf.write(b"O" + arr.tobytes() + struct.pack("<q", rss_kb))
                out_buf.flush()
            except Exception:
                _send_error(out_buf, "Hook execution failed:\n" + traceback.format_exc())
        elif cmd == b"Q":
            rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            out_buf.write(b"Q" + struct.pack("<q", rss_kb))
            out_buf.flush()
            break
        else:
            _send_error(out_buf, f"Unknown command byte: {cmd!r}")
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
