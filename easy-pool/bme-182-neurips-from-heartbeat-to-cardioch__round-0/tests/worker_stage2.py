"""Isolated Stage-2 persistent worker process for Encoder.recover."""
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

    real_stdout = sys.stdout
    cap_buf = io.StringIO()
    sys.stdout = cap_buf
    try:
        import ecg_mesh_model  # noqa: E402
        enc = ecg_mesh_model.Encoder()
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
            loc = np.array(msg["location"], dtype=np.float64, copy=True)
            unc = np.array(msg["uncertainty"], dtype=np.float64, copy=True)
            loc.setflags(write=False)
            unc.setflags(write=False)

            study = {}
            for k, v in msg["study"].items():
                dtype = np.int64 if k in ("vertex", "frame") else np.float64
                arr = np.array(v, dtype=dtype, copy=True)
                arr.setflags(write=False)
                study[k] = arr

            cap_buf.truncate(0)
            cap_buf.seek(0)
            x = enc.recover(loc, unc, study)
            call_stdout = cap_buf.getvalue()

            if not isinstance(x, np.ndarray):
                raise TypeError("recover must return a NumPy ndarray")
            if not np.issubdtype(x.dtype, np.floating):
                raise TypeError(f"recover must return real floating dtype, got {x.dtype}")
            exp_shape = (loc.shape[0], 5, 5)
            if x.shape != exp_shape:
                raise ValueError(f"expected shape {exp_shape}, got {x.shape}")
            x64 = np.ascontiguousarray(x, dtype=np.float64)
            if not np.all(np.isfinite(x64)):
                raise ValueError("non-finite values in recover output")

            _send_obj(out_fd, {
                "ok": True,
                "x": x64,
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
