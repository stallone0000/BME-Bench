"""Isolated worker process for evaluating /workspace/predict_save.py:recover."""

import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np

# CONTRACT.md: isolated mode with /workspace appended to search path.
sys.path.append("/workspace")


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on IPC stream")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(stream):
    hdr = stream.read(8)
    if not hdr:
        return None
    if len(hdr) < 8:
        raise EOFError("truncated header")
    (length,) = struct.unpack("<Q", hdr)
    return pickle.loads(_read_exact(stream, length))


def _send_msg(fd: int, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    data = struct.pack("<Q", len(payload)) + payload
    mv = memoryview(data)
    sent = 0
    while sent < len(data):
        n = os.write(fd, mv[sent:])
        if n <= 0:
            raise BrokenPipeError("short write on response fd")
        sent += n


def _validate_output(out):
    if type(out) is not np.ndarray:
        return f"invalid return type: {type(out).__name__} (expected plain np.ndarray)"
    if out.shape != (9, 12, 16):
        return f"invalid shape: {out.shape} (expected (9, 12, 16))"
    if out.dtype not in (np.dtype("float32"), np.dtype("float64")):
        return f"invalid dtype: {out.dtype} (expected native float32 or float64)"
    if out.dtype.byteorder not in ("=", "|"):
        return f"non-native byteorder: {out.dtype}"
    if not np.isfinite(out).all():
        return "non-finite values in output"
    vmin = float(out.min())
    vmax = float(out.max())
    if vmin < 0.0 or vmax > 4.0:
        return f"output out of [0, 4] bounds: min={vmin}, max={vmax}"
    return None


def main():
    out_fd = int(sys.argv[1])
    stdin_buf = sys.stdin.buffer

    try:
        import predict_save

        mod_path = os.path.realpath(getattr(predict_save, "__file__", ""))
        if mod_path != os.path.realpath("/workspace/predict_save.py"):
            _send_msg(
                out_fd,
                {
                    "status": "import_error",
                    "error": f"predict_save loaded from unexpected path: {mod_path}",
                },
            )
            return
        recover_fn = getattr(predict_save, "recover", None)
        if not callable(recover_fn):
            _send_msg(
                out_fd,
                {"status": "import_error", "error": "recover is not callable"},
            )
            return
        _send_msg(out_fd, {"status": "ready", "module_path": mod_path})
    except Exception:
        _send_msg(
            out_fd,
            {"status": "import_error", "error": traceback.format_exc()},
        )
        return

    while True:
        try:
            req = _recv_msg(stdin_buf)
        except Exception:
            break
        if req is None or req.get("cmd") == "stop":
            break
        inp = req["inputs"]
        try:
            out = recover_fn(
                inp["A"],
                inp["dose"],
                inp["valid"],
                inp["ptv"],
                inp["organ"],
                inp["angles"],
                inp["nominal"],
                inp["drafts"],
                inp["aperture"],
            )
            err = _validate_output(out)
            rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if err is not None:
                _send_msg(
                    out_fd,
                    {"status": "contract_error", "error": err, "rss_kb": rss_kb},
                )
            else:
                _send_msg(
                    out_fd,
                    {
                        "status": "ok",
                        "X": np.asarray(out, dtype=np.float64),
                        "rss_kb": rss_kb,
                    },
                )
        except Exception:
            rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _send_msg(
                out_fd,
                {
                    "status": "exception",
                    "error": traceback.format_exc(),
                    "rss_kb": rss_kb,
                },
            )


if __name__ == "__main__":
    main()
