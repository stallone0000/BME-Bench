"""Isolated-mode persistent worker for executing stem.calibrate or predictor.predict."""
import importlib.util
import resource
import struct
import sys
import traceback
import numpy as np


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(stream, status: int, payload: bytes) -> None:
    stream.write(struct.pack("<BI", status, len(payload)))
    if payload:
        stream.write(payload)
    stream.flush()


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: worker.py <stem|predictor> <module_path>\n")
        return 2
    role = sys.argv[1]
    mod_path = sys.argv[2]

    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer

    try:
        spec = importlib.util.spec_from_file_location(f"candidate_{role}", mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load spec for {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn_name = "calibrate" if role == "stem" else "predict"
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            raise RuntimeError(f"{mod_path} does not expose callable {fn_name}")
        _send_msg(out_stream, 0, b"READY")
    except Exception:
        tb = traceback.format_exc().encode("utf-8", errors="replace")
        _send_msg(out_stream, 1, tb)
        return 1

    in_shape = (720, 6, 4, 3) if role == "stem" else (720, 4)
    in_nbytes = int(np.prod(in_shape)) * 8
    exp_shape = (720, 4, 4, 2) if role == "stem" else (720, 2)

    while True:
        hdr = in_stream.read(1)
        if not hdr:
            break
        cmd = hdr[0]
        if cmd == 0:
            # Shutdown & report peak RSS in KiB
            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _send_msg(out_stream, 0, struct.pack("<Q", int(rss_kb)))
            break
        if cmd != 1:
            _send_msg(out_stream, 1, f"Unknown cmd {cmd}".encode())
            break
        try:
            raw = _read_exact(in_stream, in_nbytes)
            arr = np.frombuffer(raw, dtype="<f8").reshape(in_shape).copy()
            res = fn(arr)
            if not isinstance(res, np.ndarray):
                raise TypeError(f"{fn_name} returned {type(res).__name__}, expected numpy.ndarray")
            if not np.issubdtype(res.dtype, np.floating):
                raise TypeError(f"{fn_name} returned dtype {res.dtype}, expected real floating")
            if res.shape != exp_shape:
                raise ValueError(f"{fn_name} returned shape {res.shape}, expected {exp_shape}")
            out = np.ascontiguousarray(res, dtype="<f8")
            if not np.isfinite(out).all():
                raise ValueError(f"{fn_name} returned non-finite values")
            _send_msg(out_stream, 0, out.tobytes())
        except Exception:
            tb = traceback.format_exc().encode("utf-8", errors="replace")
            _send_msg(out_stream, 1, tb)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
