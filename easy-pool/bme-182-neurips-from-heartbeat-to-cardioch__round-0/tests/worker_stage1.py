"""Isolated Stage-1 persistent worker process for acquisition.measure."""
import io
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def _read_exact(fd, n):
    chunks = []
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("IPC pipe closed")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    (size,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, size)
    return pickle.loads(payload)


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        sent += os.write(fd, view[sent:])


def _mem_kib():
    """Return Proportional Set Size (Pss) in KiB, avoiding shared .so double-counting."""
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except Exception:
        pass
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def main():
    in_fd = int(sys.argv[1])
    out_fd = int(sys.argv[2])
    workspace = sys.argv[3]

    if workspace not in sys.path:
        sys.path.insert(0, workspace)

    # Capture stdout strictly (CONTRACT.md: stdout is reserved for the harness)
    real_stdout = sys.stdout
    cap_buf = io.StringIO()
    sys.stdout = cap_buf
    try:
        import acquisition  # noqa: E402
        measure_fn = acquisition.measure
        import_stdout = cap_buf.getvalue()
        cap_buf.truncate(0)
        cap_buf.seek(0)
        _send_obj(out_fd, {"ok": True, "stdout": import_stdout, "rss_kib": _mem_kib()})
    except Exception:
        _send_obj(out_fd, {"ok": False, "error": traceback.format_exc(), "rss_kib": _mem_kib()})
        return

    while True:
        try:
            msg = _recv_obj(in_fd)
        except EOFError:
            break
        if msg is None or msg.get("cmd") == "quit":
            break

        try:
            trace = np.array(msg["trace"], dtype=np.float64, copy=True)
            trace.setflags(write=False)
            cal = {}
            for k, v in msg["calibration"].items():
                arr = np.array(v, dtype=np.float64, copy=True)
                arr.setflags(write=False)
                cal[k] = arr

            cap_buf.truncate(0)
            cap_buf.seek(0)
            out = measure_fn(trace, cal)
            call_stdout = cap_buf.getvalue()

            if not (isinstance(out, (tuple, list)) and len(out) == 2):
                raise TypeError("measure must return a 2-tuple (location, uncertainty)")
            loc, unc = out
            if not (isinstance(loc, np.ndarray) and isinstance(unc, np.ndarray)):
                raise TypeError("location and uncertainty must be NumPy ndarrays")
            if not (np.issubdtype(loc.dtype, np.floating) and np.issubdtype(unc.dtype, np.floating)):
                raise TypeError(f"expected real floating dtypes, got {loc.dtype}, {unc.dtype}")
            exp_shape = (trace.shape[0], 12, 4)
            if loc.shape != exp_shape or unc.shape != exp_shape:
                raise ValueError(f"expected shape {exp_shape}, got {loc.shape}, {unc.shape}")
            loc64 = np.ascontiguousarray(loc, dtype=np.float64)
            unc64 = np.ascontiguousarray(unc, dtype=np.float64)
            if not (np.all(np.isfinite(loc64)) and np.all(np.isfinite(unc64))):
                raise ValueError("non-finite values in measure output")
            if not np.all(unc64 > 0.0):
                raise ValueError("uncertainty must be strictly positive everywhere")

            _send_obj(out_fd, {
                "ok": True,
                "location": loc64,
                "uncertainty": unc64,
                "stdout": call_stdout,
                "rss_kib": _mem_kib(),
            })
        except Exception:
            _send_obj(out_fd, {
                "ok": False,
                "error": traceback.format_exc(),
                "stdout": cap_buf.getvalue(),
                "rss_kib": _mem_kib(),
            })

    sys.stdout = real_stdout


if __name__ == "__main__":
    main()
