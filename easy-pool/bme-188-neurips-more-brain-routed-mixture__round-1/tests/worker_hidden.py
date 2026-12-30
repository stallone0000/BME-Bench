"""Isolated persistent worker executing candidate adapter in /workspace."""
import argparse
import hashlib
import os
import pickle
import resource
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
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC pipe closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(rx_fd):
    hdr = _read_exact(rx_fd, 8)
    (size,) = struct.unpack("!Q", hdr)
    payload = _read_exact(rx_fd, size)
    return pickle.loads(payload)


def _send_msg(tx_fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(tx_fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC pipe write failed")
        sent += n


def _set_readonly(obj):
    if isinstance(obj, np.ndarray):
        obj.flags.writeable = False
    elif isinstance(obj, dict):
        for v in obj.values():
            _set_readonly(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _set_readonly(v)


def _array_meta(arr):
    is_native = type(arr) is np.ndarray
    if isinstance(arr, np.ndarray):
        return {
            "is_native_ndarray": is_native,
            "type_name": f"{type(arr).__module__}.{type(arr).__qualname__}",
            "dtype": str(arr.dtype),
            "shape": tuple(int(d) for d in arr.shape),
            "c_contiguous": bool(arr.flags.c_contiguous),
            "all_finite": bool(np.isfinite(arr).all()),
        }
    return {
        "is_native_ndarray": False,
        "type_name": f"{type(arr).__module__}.{type(arr).__qualname__}",
        "dtype": None,
        "shape": None,
        "c_contiguous": False,
        "all_finite": False,
    }


def _probe_snapshot(model, modules):
    all_eval = all(not m.training for m in model.modules())
    params = {}
    for name, p in model.named_parameters():
        arr = np.ascontiguousarray(p.detach().cpu().numpy())
        params[name] = {
            "shape": tuple(int(d) for d in arr.shape),
            "dtype": str(arr.dtype),
            "requires_grad": bool(p.requires_grad),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
    buffers = {}
    for name, b in model.named_buffers():
        arr = np.ascontiguousarray(b.detach().cpu().numpy())
        buffers[name] = {
            "shape": tuple(int(d) for d in arr.shape),
            "dtype": str(arr.dtype),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
    mod_files = {k: os.path.realpath(getattr(mod, "__file__", "") or "") for k, mod in modules.items()}
    return {
        "all_eval": all_eval,
        "params": params,
        "buffers": buffers,
        "mod_files": mod_files,
        "peak_rss_mib": _peak_rss_mib(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rx-fd", type=int, required=True)
    ap.add_argument("--tx-fd", type=int, required=True)
    ap.add_argument("--workspace", type=str, default="/workspace")
    args = ap.parse_args()

    rx_fd = args.rx_fd
    tx_fd = args.tx_fd

    try:
        sys.path.insert(0, args.workspace)
        import base_encoders
        import brain_moe_encoder
        import prf
        import routers

        modules = {
            "base_encoders": base_encoders,
            "brain_moe_encoder": brain_moe_encoder,
            "prf": prf,
            "routers": routers,
        }
        model = brain_moe_encoder.instrument()
        _send_msg(tx_fd, {"ok": True, "event": "ready", "peak_rss_mib": _peak_rss_mib()})
    except Exception as exc:
        _send_msg(tx_fd, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        return 1

    while True:
        try:
            req = _recv_msg(rx_fd)
        except EOFError:
            return 0

        cmd = req.get("cmd")
        if cmd == "shutdown":
            _send_msg(tx_fd, {"ok": True, "peak_rss_mib": _peak_rss_mib()})
            return 0

        try:
            if cmd == "probe_meta":
                snap = _probe_snapshot(model, modules)
                _send_msg(tx_fd, {"ok": True, "snap": snap})

            elif cmd == "run_full":
                localizer = req["localizer"]
                scan = req["scan"]
                _set_readonly(localizer)
                _set_readonly(scan)
                out = model(localizer, scan)
                if not isinstance(out, tuple) or len(out) != 5:
                    raise TypeError(f"Expected 5-tuple from model(localizer, scan), got {type(out).__name__}")
                metas = [_array_meta(a) for a in out]
                arrays = [np.array(a, copy=True) if isinstance(a, np.ndarray) else None for a in out]
                _send_msg(tx_fd, {
                    "ok": True,
                    "metas": metas,
                    "arrays": arrays,
                    "peak_rss_mib": _peak_rss_mib(),
                })

            elif cmd == "run_component":
                localizer = req["localizer"]
                scan = req["scan"]
                W_arb = req["W_arb"]
                _set_readonly(localizer)
                _set_readonly(scan)
                _set_readonly(W_arb)

                W_cal = model.calibrate(localizer)
                W_cal_meta = _array_meta(W_cal)

                M_pos = model.router_0.subject_maps(scan, W_arb)
                M_pos_meta = _array_meta(M_pos)
                if not isinstance(M_pos, np.ndarray):
                    raise TypeError(f"subject_maps returned {type(M_pos).__name__}")

                M_pos_ro = np.array(M_pos, copy=True)
                M_pos_ro.flags.writeable = False
                M_neg_ro = np.array(-M_pos, copy=True)
                M_neg_ro.flags.writeable = False

                rec_pos = model.recover(scan, M_pos_ro)
                rec_neg = model.recover(scan, M_neg_ro)
                if not (isinstance(rec_pos, tuple) and len(rec_pos) == 2):
                    raise TypeError(f"recover(M+) expected 2-tuple, got {type(rec_pos).__name__}")
                if not (isinstance(rec_neg, tuple) and len(rec_neg) == 2):
                    raise TypeError(f"recover(-M+) expected 2-tuple, got {type(rec_neg).__name__}")

                O_pos, X_pos = rec_pos
                O_neg, X_neg = rec_neg
                _send_msg(tx_fd, {
                    "ok": True,
                    "W_cal_meta": W_cal_meta,
                    "M_pos_meta": M_pos_meta,
                    "M_pos": np.array(M_pos, copy=True),
                    "O_pos_meta": _array_meta(O_pos),
                    "X_pos_meta": _array_meta(X_pos),
                    "O_neg_meta": _array_meta(O_neg),
                    "X_neg_meta": _array_meta(X_neg),
                    "O_pos": np.array(O_pos, copy=True) if isinstance(O_pos, np.ndarray) else None,
                    "X_pos": np.array(X_pos, copy=True) if isinstance(X_pos, np.ndarray) else None,
                    "O_neg": np.array(O_neg, copy=True) if isinstance(O_neg, np.ndarray) else None,
                    "X_neg": np.array(X_neg, copy=True) if isinstance(X_neg, np.ndarray) else None,
                    "peak_rss_mib": _peak_rss_mib(),
                })
            else:
                _send_msg(tx_fd, {"ok": False, "error": f"Unknown command: {cmd}"})
        except Exception as exc:
            _send_msg(tx_fd, {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "peak_rss_mib": _peak_rss_mib(),
            })


if __name__ == "__main__":
    raise SystemExit(main())
