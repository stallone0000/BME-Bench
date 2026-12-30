"""Unprivileged single-threaded worker for evaluating candidate fit() and predict()."""
import copy
import os
import pickle
import resource
import struct
import sys
import time
import traceback
import numpy as np


def _recv_obj(stream):
    hdr = stream.read(4)
    if not hdr:
        return None
    if len(hdr) < 4:
        raise EOFError("truncated header")
    (length,) = struct.unpack("!I", hdr)
    buf = bytearray()
    while len(buf) < length:
        chunk = stream.read(length - len(buf))
        if not chunk:
            raise EOFError("truncated payload")
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


def _send_obj(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def _snapshot_case(case):
    return {
        "base": dict(case["base"]),
        "init": case["init"].copy(),
        "load": dict(case["load"]),
        "time": case["time"].copy(),
        "value": case["value"].copy(),
        "sigma": case["sigma"].copy(),
        "modes": case["modes"].copy(),
        "motion": case["motion"].copy(),
    }


def _case_unmodified(snap, case):
    if set(snap.keys()) != set(case.keys()):
        return False
    if snap["base"] != case["base"] or snap["load"] != case["load"]:
        return False
    for k in ("init", "time", "value", "sigma", "modes", "motion"):
        a = snap[k]
        b = case[k]
        if not isinstance(b, np.ndarray) or a.shape != b.shape or a.dtype != b.dtype:
            return False
        if not np.array_equal(a, b, equal_nan=True):
            return False
    return True


def _peak_rss_mb():
    # On Linux, ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    build_dir = sys.argv[1]
    os.chdir(build_dir)
    sys.path.insert(0, build_dir)

    # Enforce 64 MiB individual temporary file limit per CONTRACT.md
    fsize = 64 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))

    # Keep protocol binary streams separate from candidate stdout/stderr prints
    in_stream = sys.stdin.buffer
    out_stream = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, sys.stdout.fileno())
    os.close(devnull_fd)

    try:
        import engine
        real_calls = engine.lib.calls
        real_opt_params = engine.optParams
        real_simulate = engine.simulate
        real_predict = engine.predict
    except Exception as exc:
        _send_obj(out_stream, {"ok": False, "error": f"engine import failed: {exc}"})
        return

    # Import candidate evaluateModel only on demand for fit tasks
    eval_mod = None

    while True:
        req = _recv_obj(in_stream)
        if req is None or req.get("cmd") == "quit":
            break

        cmd = req["cmd"]
        if cmd == "dae_test":
            try:
                p = req["base"]
                init = np.asarray(req["init"], dtype=np.float64)
                init_copy = init.copy()
                load = req["load"]
                case_stub = {"base": p, "init": init, "load": load}
                z = np.asarray(req["z"], dtype=np.float64)
                s, y = real_predict(case_stub, z)
                init_intact = np.array_equal(init, init_copy, equal_nan=True)
                _send_obj(out_stream, {
                    "ok": True,
                    "states": s,
                    "obs": y,
                    "init_intact": init_intact,
                    "rss_mb": _peak_rss_mb(),
                })
            except Exception as exc:
                _send_obj(out_stream, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "rss_mb": _peak_rss_mb(),
                })
            continue

        if cmd == "dae_bad_input":
            try:
                p = req["base"]
                init = np.asarray(req["init"], dtype=np.float64)
                real_simulate(p, init, n=1)
                _send_obj(out_stream, {"ok": True, "raised_value_error": False})
            except ValueError:
                _send_obj(out_stream, {"ok": True, "raised_value_error": True})
            except Exception as exc:
                _send_obj(out_stream, {
                    "ok": False,
                    "raised_value_error": False,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            continue

        if cmd == "fit_case":
            case_id = req["case_id"]
            if eval_mod is None:
                try:
                    import evaluateModel as eval_mod  # noqa: N813
                except Exception as exc:
                    _send_obj(out_stream, {
                        "case_id": case_id,
                        "ok": False,
                        "error": f"evaluateModel import failed: {exc}",
                        "rss_mb": _peak_rss_mb(),
                    })
                    continue

            case = req["case"]
            snap = _snapshot_case(case)
            t0 = time.perf_counter()
            try:
                calls_before = int(real_calls())
                z_raw = eval_mod.fit(case)
                calls_after = int(real_calls())
                fit_sec = time.perf_counter() - t0

                unmodified = _case_unmodified(snap, case)
                calls_delta = calls_after - calls_before

                z_arr = np.asarray(z_raw, dtype=np.float64)
                if z_arr.shape != (11,):
                    raise ValueError(f"invalid z shape {z_arr.shape}, expected (11,)")
                if not np.all(np.isfinite(z_arr)):
                    raise ValueError("non-finite values in z")
                if np.any(z_arr < -0.30) or np.any(z_arr > 0.30):
                    raise ValueError(f"z out of [-0.30, 0.30]: min={z_arr.min()}, max={z_arr.max()}")
                # Validate admissibility via immutable optParams
                real_opt_params(snap["base"], z_arr)

                # Separate prediction call using clean snapshot
                states, obs = real_predict(snap, z_arr)
                _send_obj(out_stream, {
                    "case_id": case_id,
                    "ok": True,
                    "z": z_arr,
                    "states": states,
                    "obs": obs,
                    "calls_delta": calls_delta,
                    "unmodified": unmodified,
                    "fit_sec": fit_sec,
                    "rss_mb": _peak_rss_mb(),
                })
            except Exception as exc:
                _send_obj(out_stream, {
                    "case_id": case_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                    "fit_sec": time.perf_counter() - t0,
                    "rss_mb": _peak_rss_mb(),
                })
            continue

        _send_obj(out_stream, {"ok": False, "error": f"unknown cmd: {cmd}"})


if __name__ == "__main__":
    main()
