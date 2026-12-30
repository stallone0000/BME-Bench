"""Unprivileged worker executing candidate compilation, native checks, and motion.fit."""
import argparse
import hashlib
import os
import pickle
import resource
import struct
import sys
import time
import traceback
import numpy as np


def _recv_msg(fd):
    hdr = b""
    while len(hdr) < 4:
        chunk = os.read(fd, 4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (length,) = struct.unpack("!I", hdr)
    buf = bytearray()
    while len(buf) < length:
        chunk = os.read(fd, min(65536, length - len(buf)))
        if not chunk:
            raise EOFError("Truncated IPC message")
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


def _send_msg(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!I", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        sent += n


def _hash_array(arr):
    if not isinstance(arr, np.ndarray):
        return ("not_ndarray", type(arr).__name__, None)
    return (str(arr.dtype), arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=16).digest())


def _snapshot_case(case):
    return [(k, _hash_array(v)) for k, v in case.items()]


def _make_tracked_lib(raw_lib):
    """Wrap ctypes.CDLL monitoring attribute and item access to public native symbols
    without exposing raw handle attributes."""
    state = {"calls": 0, "symbols": {}, "called_names": set()}

    class _TrackedFunc:
        __slots__ = ("_fn", "_name")

        def __init__(self, fn, name):
            object.__setattr__(self, "_fn", fn)
            object.__setattr__(self, "_name", name)

        def __call__(self, *args, **kwargs):
            state["calls"] += 1
            state["called_names"].add(object.__getattribute__(self, "_name"))
            return object.__getattribute__(self, "_fn")(*args, **kwargs)

        def __getattr__(self, attr):
            if attr.startswith("_"):
                raise AttributeError(attr)
            return getattr(object.__getattribute__(self, "_fn"), attr)

        def __setattr__(self, attr, value):
            if attr.startswith("_"):
                raise AttributeError(attr)
            setattr(object.__getattribute__(self, "_fn"), attr, value)

    def _get_symbol(name):
        if not isinstance(name, str) or not name or name.startswith("_"):
            raise AttributeError(name)
        sym = state["symbols"].get(name)
        if sym is None:
            raw_fn = getattr(raw_lib, name)
            if not callable(raw_fn):
                raise AttributeError(name)
            sym = _TrackedFunc(raw_fn, name)
            state["symbols"][name] = sym
        return sym

    class _TrackedLib:
        __slots__ = ()

        def __getattr__(self, name):
            return _get_symbol(name)

        def __getitem__(self, name):
            try:
                return _get_symbol(name)
            except AttributeError as exc:
                raise KeyError(name) from exc

    def _reset_calls():
        state["calls"] = 0
        state["called_names"].clear()

    def _get_calls():
        return state["calls"], sorted(state["called_names"])

    return _TrackedLib(), _reset_calls, _get_calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    parser.add_argument("--workdir", type=str, required=True)
    args = parser.parse_args()

    os.chdir(args.workdir)
    sys.path.insert(0, args.workdir)

    try:
        t0 = time.monotonic()
        import native
        raw_lib = native.compile_grid()
        so_path = os.path.join(args.workdir, "grid.so")
        # Keep mapped shared object open in process; remove path so candidate cannot dlopen bypass
        if os.path.exists(so_path):
            os.unlink(so_path)
        import motion
        if not hasattr(motion, "fit") or not callable(motion.fit):
            raise RuntimeError("motion.fit is missing or not callable")
        tracked_lib, reset_calls, get_calls = _make_tracked_lib(raw_lib)
        baseline_files = sorted(os.listdir(args.workdir))
        _send_msg(
            args.out_fd,
            {
                "ok": True,
                "cmd": "init",
                "compile_sec": time.monotonic() - t0,
                "baseline_files": baseline_files,
            },
        )
    except Exception as exc:
        _send_msg(
            args.out_fd,
            {
                "ok": False,
                "cmd": "init",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        return

    while True:
        msg = _recv_msg(args.in_fd)
        if msg is None:
            break
        cmd = msg.get("cmd")
        try:
            if cmd == "shutdown":
                rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                _send_msg(args.out_fd, {"ok": True, "cmd": "shutdown", "rss_kib": int(rss_kib)})
                break

            elif cmd == "native_check":
                shape = tuple(msg["shape"])
                spacing = np.array(msg["spacing"], dtype=np.float64, copy=True)
                records = np.array(msg["records"], dtype=np.float64, copy=True)
                cotangent = np.array(msg["cotangent"], dtype=np.float64, copy=True)

                h_sp = _hash_array(spacing)
                h_rec = _hash_array(records)
                h_cot = _hash_array(cotangent)

                vol = native.render(raw_lib, shape, spacing, records)
                grad = native.backward(raw_lib, spacing, records, cotangent)

                unchanged = (
                    _hash_array(spacing) == h_sp
                    and _hash_array(records) == h_rec
                    and _hash_array(cotangent) == h_cot
                )
                _send_msg(
                    args.out_fd,
                    {
                        "ok": True,
                        "cmd": "native_check",
                        "vol": vol,
                        "grad": grad,
                        "inputs_unchanged": unchanged,
                    },
                )

            elif cmd == "fit":
                case = msg["case"]
                snap_before = _snapshot_case(case)
                reset_calls()
                t0 = time.monotonic()
                result = motion.fit(case, tracked_lib)
                elapsed = time.monotonic() - t0
                calls, called_names = get_calls()
                snap_after = _snapshot_case(case)
                inputs_unchanged = snap_before == snap_after
                cur_files = sorted(os.listdir(args.workdir))
                stray_files = [f for f in cur_files if f not in baseline_files]

                is_tuple3 = isinstance(result, tuple) and len(result) == 3
                if is_tuple3:
                    d, s, a = result
                    out_payload = {"d": d, "s": s, "a": a}
                else:
                    out_payload = {"raw_type": type(result).__name__}

                _send_msg(
                    args.out_fd,
                    {
                        "ok": True,
                        "cmd": "fit",
                        "is_tuple3": is_tuple3,
                        "out": out_payload,
                        "native_calls": int(calls),
                        "called_names": called_names,
                        "inputs_unchanged": inputs_unchanged,
                        "stray_files": stray_files,
                        "elapsed_sec": elapsed,
                        "rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    },
                )

            else:
                _send_msg(args.out_fd, {"ok": False, "cmd": cmd, "error": f"Unknown cmd {cmd}"})
        except Exception as exc:
            _send_msg(
                args.out_fd,
                {
                    "ok": False,
                    "cmd": cmd,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )


if __name__ == "__main__":
    main()
