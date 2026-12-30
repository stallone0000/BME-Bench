"""Isolated worker subprocess that imports candidate code from /workspace."""

import hashlib
import os
import pickle
import resource
import struct
import sys
import traceback
import warnings

import numpy as np


def _read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF on verifier pipe")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(in_bin):
    hdr = _read_exact(in_bin, 8)
    (length,) = struct.unpack(">Q", hdr)
    payload = _read_exact(in_bin, length)
    return pickle.loads(payload)


def _send_msg(out_bin, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    out_bin.write(struct.pack(">Q", len(payload)))
    out_bin.write(payload)
    out_bin.flush()


def _hash_tree(obj, h):
    if isinstance(obj, np.ndarray):
        h.update(str(obj.shape).encode())
        h.update(str(obj.dtype).encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, dict):
        for k in sorted(obj.keys()):
            h.update(str(k).encode())
            _hash_tree(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _hash_tree(item, h)


def _digest(obj):
    h = hashlib.sha256()
    _hash_tree(obj, h)
    return h.hexdigest()


def _set_readonly(obj, skip_keys=()):
    if isinstance(obj, np.ndarray):
        obj.flags.writeable = False
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip_keys:
                continue
            _set_readonly(v, skip_keys=skip_keys)
    elif isinstance(obj, list):
        for item in obj:
            _set_readonly(item, skip_keys=skip_keys)


def _peak_rss_mib():
    # Read VmHWM from /proc/self/status if present, fallback to ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main():
    # Keep stdout clean for binary protocol; route any candidate print() to stderr
    in_bin = os.fdopen(os.dup(0), "rb", buffering=0)
    out_bin = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    try:
        import brain_moe_encoder
    except Exception:
        _send_msg(out_bin, {"ok": False, "error": f"Import failed:\n{traceback.format_exc()}"})
        return

    _send_msg(out_bin, {"ok": True})

    while True:
        try:
            req = _recv_msg(in_bin)
        except EOFError:
            break
        cmd = req.get("cmd")
        if cmd == "shutdown":
            _send_msg(out_bin, {"ok": True, "rss_mib": _peak_rss_mib()})
            break

        try:
            if cmd == "check_meta":
                m = brain_moe_encoder.instrument()
                sd = {}
                for k, v in m.state_dict().items():
                    arr = v.detach().cpu().numpy()
                    sd[k] = (arr.shape, str(arr.dtype), hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest())
                resp = {
                    "ok": True,
                    "training": bool(m.training),
                    "state_hashes": sd,
                    "rss_mib": _peak_rss_mib(),
                }
            elif cmd == "run_full":
                loc = req["localizer"]
                scn = req["scan"]
                pre_hash = _digest((loc, scn))
                if req.get("readonly", False):
                    # Keep context writeable only if needed? Actually torch.from_numpy works with warning;
                    # suppress harmless PyTorch read-only numpy warning so all inputs are strictly read-only.
                    _set_readonly(loc)
                    _set_readonly(scn)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*not writable.*")
                    m = brain_moe_encoder.instrument()
                    out = m(loc, scn)
                post_hash = _digest((loc, scn))
                if not isinstance(out, tuple) or len(out) != 5:
                    raise TypeError(f"Expected 5-tuple output, got {type(out)} len={len(out) if hasattr(out, '__len__') else 'N/A'}")
                resp = {
                    "ok": True,
                    "result": out,
                    "mutated": (pre_hash != post_hash),
                    "rss_mib": _peak_rss_mib(),
                }
            elif cmd == "run_components":
                loc = req["localizer"]
                scn = req["scan"]
                W_probe = req["W_probe"]
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*not writable.*")
                    m = brain_moe_encoder.instrument()
                    W_cal = m.calibrate(loc)
                    M_probe = m.router_0.subject_maps(scn, W_probe)
                    O_pos, X_pos = m.recover(scn, M_probe)
                    O_neg, X_neg = m.recover(scn, -M_probe)
                resp = {
                    "ok": True,
                    "W_cal": W_cal,
                    "M_probe": M_probe,
                    "O_pos": O_pos,
                    "X_pos": X_pos,
                    "O_neg": O_neg,
                    "X_neg": X_neg,
                    "rss_mib": _peak_rss_mib(),
                }
            else:
                resp = {"ok": False, "error": f"Unknown command: {cmd}"}
        except Exception:
            resp = {"ok": False, "error": traceback.format_exc(), "rss_mib": _peak_rss_mib()}

        _send_msg(out_bin, resp)


if __name__ == "__main__":
    main()
