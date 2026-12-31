"""Isolated persistent worker process that imports and executes workspace extensions.

Communicates exclusively via length-prefixed binary frames on stdin/stdout so
candidate print() calls cannot corrupt IPC and paired test images are never sent
until forecast() has returned.
"""

import json
import os
import struct
import sys
import traceback
import numpy as np


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _read_exact(stream, nbytes):
    chunks = []
    rem = nbytes
    while rem > 0:
        part = stream.read(rem)
        if not part:
            return None
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def _recv_msg(stream):
    hdr_len_bytes = _read_exact(stream, 8)
    if hdr_len_bytes is None:
        return None
    (payload_len,) = struct.unpack("<Q", hdr_len_bytes)
    payload = _read_exact(stream, payload_len)
    if payload is None:
        return None
    (meta_len,) = struct.unpack("<I", payload[:4])
    meta = json.loads(payload[4 : 4 + meta_len].decode("utf-8"))
    offset = 4 + meta_len
    arrays = {}
    for name, spec in meta.get("arrays", {}).items():
        shape = tuple(spec["shape"])
        nbytes = int(spec["nbytes"])
        arr = np.frombuffer(payload, dtype=np.float32, count=nbytes // 4, offset=offset)
        arrays[name] = np.array(arr.reshape(shape), dtype=np.float32, copy=True, order="C")
        offset += nbytes
    return meta, arrays


def _send_msg(stream, meta, arrays=None):
    arrays = arrays or {}
    meta = dict(meta)
    arr_specs = {}
    raw_chunks = []
    for name, arr in arrays.items():
        c_arr = np.ascontiguousarray(arr, dtype=np.float32)
        raw = c_arr.tobytes(order="C")
        arr_specs[name] = {"shape": list(c_arr.shape), "nbytes": len(raw)}
        raw_chunks.append(raw)
    meta["arrays"] = arr_specs
    meta["worker_peak_mib"] = _peak_rss_mib()
    meta_bytes = json.dumps(meta).encode("utf-8")
    payload = struct.pack("<I", len(meta_bytes)) + meta_bytes + b"".join(raw_chunks)
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _to_f32_numpy(obj):
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        obj = obj.detach().cpu().numpy()
    arr = np.asarray(obj)
    if np.iscomplexobj(arr):
        raise ValueError("complex output is not permitted")
    return np.ascontiguousarray(arr, dtype=np.float32)


def main():
    real_in = sys.stdin.buffer
    real_out = sys.stdout.buffer
    # Redirect candidate stdout to stderr to protect binary IPC framing
    sys.stdout = sys.stderr

    workspace = os.environ.get("BME_WORKSPACE", "/workspace")
    os.chdir(workspace)
    # Remove script directory so worker cannot accidentally import /tests modules
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p) != script_dir]
    if workspace not in sys.path:
        sys.path.insert(0, workspace)

    try:
        import alignment
        import encoder
    except Exception:
        _send_msg(real_out, {"status": "import_error", "error": traceback.format_exc()})
        return

    _send_msg(real_out, {"status": "ready"})

    while True:
        msg = _recv_msg(real_in)
        if msg is None:
            break
        meta, arrays = msg
        cmd = meta.get("cmd")
        if cmd == "quit":
            _send_msg(real_out, {"status": "bye"})
            break
        elif cmd == "forecast":
            try:
                out = alignment.forecast(
                    arrays["cal_images"],
                    arrays["cal_reports"],
                    arrays["reports"],
                )
                proxy = _to_f32_numpy(out)
                _send_msg(real_out, {"status": "ok"}, {"proxy": proxy})
            except Exception:
                _send_msg(real_out, {"status": "error", "error": traceback.format_exc()})
        elif cmd == "propose":
            try:
                res = encoder.propose(
                    arrays["cal_images"],
                    arrays["cal_reports"],
                    arrays["images"],
                    arrays["reports"],
                )
                if not isinstance(res, (tuple, list)) or len(res) != 5:
                    raise ValueError(
                        f"propose must return 5 arrays, received {type(res).__name__}"
                    )
                names = ["queries", "keys", "mass", "words", "visual"]
                out_arrays = {k: _to_f32_numpy(v) for k, v in zip(names, res)}
                _send_msg(real_out, {"status": "ok"}, out_arrays)
            except Exception:
                _send_msg(real_out, {"status": "error", "error": traceback.format_exc()})
        else:
            _send_msg(real_out, {"status": "error", "error": f"unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()
