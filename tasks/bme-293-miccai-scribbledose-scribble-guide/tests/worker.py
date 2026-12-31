import os
import pickle
import struct
import sys
import traceback

import numpy as np
import torch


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
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC write failed")
        sent += n


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return 0.0


def _check_array(a, expected_shape, high, low=None, name="output"):
    if type(a) is not np.ndarray:
        raise ValueError(f"{name}: expected plain numpy.ndarray, got {type(a).__name__}")
    if a.dtype != np.float32:
        raise ValueError(f"{name}: expected float32, got {a.dtype}")
    if a.shape != expected_shape:
        raise ValueError(f"{name}: expected shape {expected_shape}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: contains non-finite values")
    lo = -high if low is None else low
    if float(a.max()) > high or float(a.min()) < lo:
        raise ValueError(
            f"{name}: values [{float(a.min()):.6g}, {float(a.max()):.6g}] outside [{lo}, {high}]"
        )
    return np.ascontiguousarray(a.copy(), dtype=np.float32)


def main():
    in_fd = int(sys.argv[1])
    out_fd = int(sys.argv[2])

    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    try:
        import prototype
        import guidance
        encode_fn = prototype.encode
        refine_fn = prototype.refine
        decode_fn = guidance.decode
        _send_obj(out_fd, {"status": "ready"})
    except Exception as exc:
        _send_obj(
            out_fd,
            {
                "status": "import_error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        return

    while True:
        try:
            req = _recv_obj(in_fd)
        except EOFError:
            break

        cmd = req.get("cmd")
        if cmd == "shutdown":
            _send_obj(out_fd, {"status": "ok", "peak_rss_mib": _peak_rss_mib()})
            break

        try:
            with torch.no_grad():
                if cmd == "encode":
                    torch.manual_seed(0)
                    np.random.seed(0)
                    ct = req["ct"].copy()
                    marks = req["marks"].copy()
                    spacing = tuple(float(v) for v in req["spacing"])
                    boundary = req["boundary"].copy()
                    out = encode_fn(ct, marks, spacing, boundary)
                    if type(out) is not np.ndarray or out.ndim != 4:
                        raise ValueError(
                            f"encode: expected 4D numpy.ndarray (C,*S), got {type(out).__name__} "
                            f"shape={getattr(out, 'shape', None)}"
                        )
                    c = int(out.shape[0])
                    if not (2 <= c <= 32):
                        raise ValueError(f"encode: channel count {c} outside [2, 32]")
                    arr = _check_array(out, (c, *ct.shape), 100.0, -100.0, name="encode")
                    _send_obj(out_fd, {"status": "ok", "data": arr, "peak_rss_mib": _peak_rss_mib()})

                elif cmd == "refine":
                    ct = req["ct"].copy()
                    marks = req["marks"].copy()
                    spacing = tuple(float(v) for v in req["spacing"])
                    boundary = req["boundary"].copy()
                    logits = req["logits"].copy()
                    edge = req["edge"].copy()
                    out = refine_fn(ct, marks, spacing, boundary, logits, edge)
                    arr = _check_array(out, (3, *ct.shape), 4.0, -4.0, name="refine")
                    _send_obj(out_fd, {"status": "ok", "data": arr, "peak_rss_mib": _peak_rss_mib()})

                elif cmd == "decode":
                    ct = req["ct"].copy()
                    marks = req["marks"].copy()
                    spacing = tuple(float(v) for v in req["spacing"])
                    probs = req["probs"].copy()
                    out = decode_fn(ct, marks, spacing, probs)
                    if not (isinstance(out, (tuple, list)) and len(out) == 2):
                        raise ValueError("decode: expected a pair (fine, wide)")
                    fine, wide = out
                    small = tuple(n // 2 for n in ct.shape)
                    fine_arr = _check_array(fine, ct.shape, 1.0, 0.0, name="decode.fine")
                    wide_arr = _check_array(wide, small, 1.0, 0.0, name="decode.wide")
                    _send_obj(
                        out_fd,
                        {
                            "status": "ok",
                            "data": (fine_arr, wide_arr),
                            "peak_rss_mib": _peak_rss_mib(),
                        },
                    )
                else:
                    raise ValueError(f"Unknown command: {cmd}")
        except Exception as exc:
            _send_obj(
                out_fd,
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                },
            )


if __name__ == "__main__":
    main()
