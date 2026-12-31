"""Isolated persistent candidate worker process.

Receives only (leads, field, triggers) over a dedicated Unix domain socket,
runs pipeline.restore inside an isolated staging workspace, verifies method
invocation / no-stdout / no-mutation / thread & subprocess hygiene, and
returns (baseline, heart) plus worker telemetry.
"""
import contextlib
import io
import os
import resource
import socket
import struct
import subprocess
import sys
import traceback
import numpy as np


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock):
    hdr = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    return _recv_exact(sock, length)


def _send_msg(sock, payload: bytes):
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _check_arr(x, name):
    if not isinstance(x, np.ndarray):
        raise ValueError(f"{name}: expected ndarray, got {type(x).__name__}")
    if x.dtype != np.float64:
        raise ValueError(f"{name}: expected float64, got {x.dtype}")
    if x.shape != (1000, 3):
        raise ValueError(f"{name}: expected shape (1000, 3), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: contains non-finite values")
    if float(np.max(np.abs(x))) > 8.0:
        raise ValueError(f"{name}: magnitude exceeds 8.0 mV")


def main():
    if len(sys.argv) != 3:
        sys.exit(2)
    stage_dir = sys.argv[1]
    sock_path = sys.argv[2]

    os.chdir(stage_dir)
    sys.path = [stage_dir] + [p for p in sys.path if p not in ("", "/workspace", "/tests")]

    # Guard against candidate spawning subprocesses
    subprocess_calls = [0]
    _orig_popen = subprocess.Popen

    def _blocked_popen(*args, **kwargs):
        subprocess_calls[0] += 1
        raise RuntimeError("Subprocess creation is forbidden by CONTRACT.md")

    subprocess.Popen = _blocked_popen

    # Import candidate pipeline and attach non-intrusive anti-bypass instrumentation
    import pipeline
    from clinical_ts.data.time_series_dataset_transforms import VectorTransform
    from clinical_ts.data.time_series_dataset import TimeSeriesDataset

    state = {
        "est_calls": 0,
        "rec_calls": 0,
        "est_ids": set(),
        "rec_ids": set(),
        "mutation_err": None,
    }

    orig_estimate = VectorTransform.estimate
    orig_reconstruct = TimeSeriesDataset.reconstruct

    def wrapped_estimate(self, leads):
        state["est_calls"] += 1
        state["est_ids"].add(id(self))
        out = orig_estimate(self, leads)
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            raise ValueError("VectorTransform.estimate must return a 2-tuple (apparent, baseline)")
        _check_arr(out[0], "apparent")
        _check_arr(out[1], "baseline")
        return out

    def wrapped_reconstruct(self, apparent, baseline, field, triggers, leads):
        state["rec_calls"] += 1
        state["rec_ids"].add(id(self))
        app_snap = apparent.copy()
        base_snap = baseline.copy()
        heart = orig_reconstruct(self, apparent, baseline, field, triggers, leads)
        if not np.array_equal(apparent, app_snap):
            state["mutation_err"] = "reconstruct modified apparent argument"
        if not np.array_equal(baseline, base_snap):
            state["mutation_err"] = "reconstruct modified baseline argument"
        _check_arr(heart, "heart")
        return heart

    VectorTransform.estimate = wrapped_estimate
    TimeSeriesDataset.reconstruct = wrapped_reconstruct

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(sock_path)

    total_records = 0
    stdout_bytes = 0
    max_torch_threads = 0

    try:
        while True:
            msg = _recv_msg(sock)
            cmd = msg[:4]
            if cmd == b"QUIT":
                rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
                child_cpu = float(child_ru.ru_utime + child_ru.ru_stime)
                summary = struct.pack(
                    "!IIIIQd",
                    total_records,
                    stdout_bytes,
                    max_torch_threads,
                    subprocess_calls[0],
                    int(rss_kb),
                    child_cpu,
                )
                _send_msg(sock, b"BYE!" + summary)
                break
            if cmd != b"EVAL":
                raise RuntimeError(f"Unknown command: {cmd!r}")

            (n_trig,) = struct.unpack("!I", msg[4:8])
            off = 8
            leads_bytes = 1000 * 12 * 8
            field_bytes = 12 * 3 * 8
            trig_bytes = n_trig * 8

            leads = np.frombuffer(msg[off : off + leads_bytes], dtype=np.float64).reshape(1000, 12).copy()
            off += leads_bytes
            field = np.frombuffer(msg[off : off + field_bytes], dtype=np.float64).reshape(12, 3).copy()
            off += field_bytes
            triggers = np.frombuffer(msg[off : off + trig_bytes], dtype=np.int64).copy()

            leads.setflags(write=False)
            field.setflags(write=False)
            triggers.setflags(write=False)

            state["est_calls"] = 0
            state["rec_calls"] = 0
            state["mutation_err"] = None

            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    baseline, heart = pipeline.restore(leads, field, triggers)
            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
                _send_msg(sock, b"ERR!" + err_txt.encode("utf-8", errors="replace"))
                continue

            printed = buf.getvalue()
            if printed:
                stdout_bytes += len(printed.encode("utf-8", errors="replace"))
                _send_msg(sock, b"ERR!" + b"Candidate wrote to stdout during pipeline.restore")
                continue

            if state["est_calls"] != 1 or state["rec_calls"] != 1:
                _send_msg(
                    sock,
                    b"ERR!"
                    + f"Expected 1 estimate + 1 reconstruct call, got {state['est_calls']}/{state['rec_calls']}".encode(),
                )
                continue

            if state["mutation_err"] is not None:
                _send_msg(sock, b"ERR!" + state["mutation_err"].encode())
                continue

            try:
                _check_arr(baseline, "baseline")
                _check_arr(heart, "heart")
            except Exception as exc:
                _send_msg(sock, b"ERR!" + str(exc).encode())
                continue

            if "torch" in sys.modules:
                try:
                    t_thr = int(sys.modules["torch"].get_num_threads())
                    if t_thr > max_torch_threads:
                        max_torch_threads = t_thr
                except Exception:
                    pass

            total_records += 1
            payload = (
                b"OK!!"
                + np.ascontiguousarray(baseline, dtype=np.float64).tobytes()
                + np.ascontiguousarray(heart, dtype=np.float64).tobytes()
            )
            _send_msg(sock, payload)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
