"""Isolated single-interpreter candidate worker running in fresh $WORK directory.
Reads pickled scan inputs from fd_in and writes pickled results to fd_out so candidate stdout/stderr
cannot corrupt IPC and ground truth is never present in this process."""
import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np


def _read_exact(fp, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = fp.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fp):
    hdr = _read_exact(fp, 8)
    if hdr is None:
        return None
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fp, length)
    if payload is None:
        return None
    return pickle.loads(payload)


def _send_msg(fp, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    fp.write(struct.pack("<Q", len(data)))
    fp.write(data)
    fp.flush()


def main():
    fd_in = int(sys.argv[1])
    fd_out = int(sys.argv[2])
    in_fp = os.fdopen(fd_in, "rb", buffering=0)
    out_fp = os.fdopen(fd_out, "wb", buffering=0)

    # Import Dicoms_to_vtk from cwd ($WORK) only
    sys.path.insert(0, os.getcwd())
    try:
        import Dicoms_to_vtk
        import background
        import utils_registered
        # Verify entry point exists
        if not callable(getattr(utils_registered, "reconstruct", None)):
            raise AttributeError("utils_registered.reconstruct is missing or not callable")
        _send_msg(out_fp, {"status": "ready"})
    except Exception as exc:
        _send_msg(out_fp, {"status": "import_error", "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()})
        return 1

    while True:
        req = _recv_msg(in_fp)
        if req is None or req.get("cmd") == "quit":
            ru = resource.getrusage(resource.RUSAGE_SELF)
            _send_msg(out_fp, {"status": "bye", "ru_maxrss_kib": int(ru.ru_maxrss)})
            break
        if req.get("cmd") == "run":
            try:
                out = Dicoms_to_vtk.process(
                    req["raw"],
                    req["magnitude"],
                    req["venc"],
                    req["spacing"],
                    req["dt"],
                    req["radius"],
                    req["sigma"],
                )
                ru = resource.getrusage(resource.RUSAGE_SELF)
                # Send metadata about exact type so grader catches ndarray subclasses too
                is_exact_ndarray = type(out) is np.ndarray
                _send_msg(
                    out_fp,
                    {
                        "status": "ok",
                        "is_exact_ndarray": is_exact_ndarray,
                        "type_name": type(out).__name__,
                        "result": np.asarray(out) if not is_exact_ndarray else out,
                        "ru_maxrss_kib": int(ru.ru_maxrss),
                    },
                )
            except Exception as exc:
                ru = resource.getrusage(resource.RUSAGE_SELF)
                _send_msg(
                    out_fp,
                    {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "tb": traceback.format_exc(),
                        "ru_maxrss_kib": int(ru.ru_maxrss),
                    },
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
