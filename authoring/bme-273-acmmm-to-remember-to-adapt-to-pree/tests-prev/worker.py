"""Isolated candidate worker communicating over binary-framed stdin/stdout."""

import math
import os
import struct
import sys
import traceback
import numpy as np

# Ensure /workspace is first on sys.path and NEVER expose /tests to candidate code
WORKSPACE = os.environ.get("BME_WORKSPACE", "/workspace")
sys.path = [WORKSPACE] + [p for p in sys.path if os.path.abspath(p) != os.path.abspath(os.path.dirname(__file__))]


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


def _send_msg(out, tag, payload=b""):
    out.write(struct.pack("<BI", tag, len(payload)))
    if payload:
        out.write(payload)
    out.flush()


def main():
    # Reserve raw binary stdin/stdout for IPC; redirect Python sys.stdout to stderr
    # so accidental print() from libraries or candidate code does not corrupt framing,
    # Wait: CONTRACT says "Standard input and output are reserved for the worker. Send optional diagnostics to standard error."
    raw_in = sys.stdin.buffer
    raw_out = sys.stdout.buffer
    sys.stdout = sys.stderr

    try:
        os.chdir(WORKSPACE)
        from utils.util import observations
        from trainer import propose
    except Exception as exc:
        err = f"IMPORT_ERROR: {exc}\n{traceback.format_exc()}".encode("utf-8")
        _send_msg(raw_out, 2, err)
        return 1

    memory = {}
    _send_msg(raw_out, 0, b"READY")

    while True:
        hdr = _read_exact(raw_in, 5)
        if hdr is None:
            break
        cmd, length = struct.unpack("<BI", hdr)
        payload = _read_exact(raw_in, length) if length > 0 else b""
        if payload is None:
            break

        if cmd == 0:
            # QUIT
            break
        elif cmd == 1:
            # RESET STREAM
            memory = {}
            _send_msg(raw_out, 0, b"OK")
        elif cmd == 2:
            # STEP: video (300*10*3 float64) + student (10*3 float64) + teacher (10*3 float64)
            expected = (300 * 10 * 3 + 10 * 3 + 10 * 3) * 8
            if len(payload) != expected:
                _send_msg(raw_out, 2, b"BAD_PAYLOAD_LEN")
                continue
            buf = np.frombuffer(payload, dtype=np.float64)
            video = buf[:9000].reshape(300, 10, 3).copy()
            student = buf[9000:9030].reshape(10, 3).copy()
            teacher = buf[9030:9060].reshape(10, 3).copy()
            try:
                ev = observations(video, memory)
                prop = propose(ev, student, teacher, memory)
                raw_arr = np.asarray(prop)
                if np.iscomplexobj(raw_arr):
                    _send_msg(raw_out, 2, f"COMPLEX_DTYPE:{raw_arr.dtype}".encode("utf-8"))
                    continue
                arr = np.asarray(raw_arr, dtype=np.float64)
                if arr.shape != (10, 3):
                    _send_msg(raw_out, 2, f"BAD_SHAPE:{arr.shape}".encode("utf-8"))
                    continue
                if not np.all(np.isfinite(arr)):
                    _send_msg(raw_out, 2, b"NON_FINITE")
                    continue
                nrm = float(np.linalg.norm(arr))
                if not math.isfinite(nrm) or nrm > 2.0:
                    _send_msg(raw_out, 2, f"NORM_EXCEEDED:{nrm:.8f}".encode("utf-8"))
                    continue
                _send_msg(raw_out, 1, np.ascontiguousarray(arr, dtype=np.float64).tobytes())
            except Exception as exc:
                err = f"STEP_ERROR: {exc}\n{traceback.format_exc()}".encode("utf-8")
                _send_msg(raw_out, 2, err)
        elif cmd == 3:
            # REPORT PEAK RSS (KiB)
            rss_kb = 0
            try:
                with open("/proc/self/status", "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("VmHWM:"):
                            rss_kb = int(line.split()[1])
                            break
            except Exception:
                pass
            _send_msg(raw_out, 3, struct.pack("<Q", rss_kb))
        else:
            _send_msg(raw_out, 2, f"UNKNOWN_CMD:{cmd}".encode("utf-8"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
