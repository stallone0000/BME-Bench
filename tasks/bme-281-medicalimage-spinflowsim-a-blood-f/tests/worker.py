"""Unprivileged candidate execution worker communicating over dedicated pipes."""
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def _recv_msg(stream):
    hdr = stream.read(8)
    if not hdr:
        return None
    if len(hdr) < 8:
        raise EOFError("truncated message header")
    (nbytes,) = struct.unpack(">Q", hdr)
    chunks = []
    rem = nbytes
    while rem > 0:
        part = stream.read(rem)
        if not part:
            raise EOFError("truncated message payload")
        chunks.append(part)
        rem -= len(part)
    return pickle.loads(b"".join(chunks))


def _send_msg(stream, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack(">Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _vm_hwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return -1


def _set_readonly(arr):
    a = np.asarray(arr)
    a.setflags(write=False)
    return a


def main():
    in_fd = int(sys.argv[1])
    out_fd = int(sys.argv[2])
    in_stream = os.fdopen(in_fd, "rb", buffering=0)
    out_stream = os.fdopen(out_fd, "wb", buffering=0)

    sys.path.insert(0, "/workspace")
    try:
        import syn
        pipenet = syn.pipenet
    except Exception as exc:
        _send_msg(out_stream, {"ok": False, "error": f"import syn failed: {exc}", "tb": traceback.format_exc()})
        return 1

    _send_msg(out_stream, {"ok": True, "vm_hwm_kib": _vm_hwm_kib()})

    spectra_ro = None
    props_ro = None

    while True:
        req = _recv_msg(in_stream)
        if req is None or req.get("cmd") == "quit":
            _send_msg(out_stream, {"ok": True, "vm_hwm_kib": _vm_hwm_kib()})
            return 0
        cmd = req["cmd"]
        try:
            if cmd == "encode":
                walk = _set_readonly(req["walk"])
                grads = _set_readonly(req["gradients"])
                dt = float(req["dt"])
                out = pipenet.encode(walk, grads, dt)
                _send_msg(out_stream, {"ok": True, "result": out, "vm_hwm_kib": _vm_hwm_kib()})
            elif cmd == "set_bank":
                spectra_ro = _set_readonly(req["spectra"])
                props_ro = _set_readonly(req["properties"])
                _send_msg(out_stream, {"ok": True, "vm_hwm_kib": _vm_hwm_kib()})
            elif cmd == "reconstruct":
                y = _set_readonly(req["y"])
                b = _set_readonly(req["b"])
                x = _set_readonly(req["x"])
                sigma = float(req["sigma"])
                out = pipenet.reconstruct(y, b, x, sigma, spectra_ro, props_ro)
                _send_msg(out_stream, {"ok": True, "result": out, "vm_hwm_kib": _vm_hwm_kib()})
            else:
                _send_msg(out_stream, {"ok": False, "error": f"unknown cmd: {cmd}"})
        except Exception as exc:
            _send_msg(
                out_stream,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "tb": traceback.format_exc(),
                    "vm_hwm_kib": _vm_hwm_kib(),
                },
            )


if __name__ == "__main__":
    raise SystemExit(main())
