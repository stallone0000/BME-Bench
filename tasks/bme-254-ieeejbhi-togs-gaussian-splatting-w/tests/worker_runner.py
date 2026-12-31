"""Isolated candidate worker process.

Communicates exclusively via dedicated binary IPC file descriptors so that
stdout (fd 1) remains strictly monitored for zero output from candidate code.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np


def _recv_msg(stream):
    hdr = stream.read(8)
    if not hdr or len(hdr) < 8:
        return None
    (nbytes,) = struct.unpack("<Q", hdr)
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Truncated IPC message from parent")
        chunks.append(chunk)
        remaining -= len(chunk)
    return pickle.loads(b"".join(chunks))


def _send_msg(stream, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _fingerprint_scan(scan: dict):
    fp = {}
    for k, v in scan.items():
        if isinstance(v, np.ndarray):
            h = hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()
            fp[k] = (v.shape, str(v.dtype), h)
        else:
            fp[k] = repr(v)
    return fp


def _get_rss_mib():
    s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(s, c) / 1024.0, s / 1024.0, c / 1024.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    in_stream = os.fdopen(args.in_fd, "rb", buffering=0)
    out_stream = os.fdopen(args.out_fd, "wb", buffering=0)

    # Ensure /workspace is on sys.path and cwd is /workspace
    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    try:
        import driver
        import gaussian_renderer
        from scene.gaussian_model import GaussianModel
    except Exception as exc:
        _send_msg(out_stream, {
            "ok": False,
            "stage": "import",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "rss": _get_rss_mib(),
        })
        return

    _send_msg(out_stream, {"ok": True, "stage": "import", "rss": _get_rss_mib()})

    # Call-chain instrumentation state (installed only after api_probe completes)
    hooks_installed = False
    call_trace = []
    expected_state_box = []

    def install_hooks():
        nonlocal hooks_installed
        if hooks_installed:
            return
        orig_project = driver.project
        orig_prepare = driver.prepare
        orig_fit = GaussianModel.fit
        reconstruct_code = driver.reconstruct.__code__

        def wrapped_project(*p_args, **p_kwargs):
            if sys._getframe(1).f_code is reconstruct_code:
                call_trace.append("project")
            return orig_project(*p_args, **p_kwargs)

        def wrapped_prepare(*p_args, **p_kwargs):
            is_top = (sys._getframe(1).f_code is reconstruct_code)
            if is_top:
                call_trace.append("prepare")
            res = orig_prepare(*p_args, **p_kwargs)
            if is_top:
                expected_state_box.clear()
                expected_state_box.append(res)
            return res

        def wrapped_fit(self, state):
            is_top = (sys._getframe(1).f_code is reconstruct_code)
            if is_top:
                matched = bool(expected_state_box and (state is expected_state_box[0]))
                call_trace.append("fit" if matched else "fit_state_mismatch")
            return orig_fit(self, state)

        driver.project = wrapped_project
        driver.prepare = wrapped_prepare
        GaussianModel.fit = wrapped_fit
        hooks_installed = True

    while True:
        msg = _recv_msg(in_stream)
        if msg is None:
            break
        if msg.get("cmd") == "shutdown":
            _send_msg(out_stream, {"ok": True, "stage": "shutdown", "rss": _get_rss_mib()})
            break

        cmd = msg["cmd"]
        if cmd == "api_probe":
            try:
                scan = msg["scan"]
                offset_table = msg["offset_table"]
                probe_times = msg["probe_times"]
                probe_cams = msg["probe_cams"]
                side = msg["side"]
                pc = GaussianModel(scan)
                pc._time_opacity = offset_table.copy()
                cov1 = pc.get_covariance(1)
                cov_mod = pc.get_covariance(np.array([0, 1, 1]))
                uv, ax, rad = gaussian_renderer.project(pc, probe_cams, side)
                ops = [gaussian_renderer.opacity_at(pc, float(t)) for t in probe_times]
                _send_msg(out_stream, {
                    "ok": True,
                    "cov1": cov1,
                    "cov_mod": cov_mod,
                    "uv": uv,
                    "axial": ax,
                    "radial": rad,
                    "ops": ops,
                    "rss": _get_rss_mib(),
                })
            except Exception as exc:
                _send_msg(out_stream, {
                    "ok": False,
                    "stage": "api_probe",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "rss": _get_rss_mib(),
                })
            continue

        if cmd == "reconstruct":
            scan = msg["scan"]
            fp_before = _fingerprint_scan(scan)
            call_trace.clear()
            expected_state_box.clear()
            try:
                install_hooks()
                result = driver.reconstruct(scan)
                fp_after = _fingerprint_scan(scan)
                immutable = (fp_before == fp_after)
                trace_copy = list(call_trace)
                expected_state_box.clear()
                _send_msg(out_stream, {
                    "ok": True,
                    "result": result,
                    "trace": trace_copy,
                    "immutable": immutable,
                    "rss": _get_rss_mib(),
                })
            except Exception as exc:
                expected_state_box.clear()
                _send_msg(out_stream, {
                    "ok": False,
                    "stage": "reconstruct",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "trace": list(call_trace),
                    "rss": _get_rss_mib(),
                })
            continue

        _send_msg(out_stream, {"ok": False, "error": f"Unknown command: {cmd}", "rss": _get_rss_mib()})


if __name__ == "__main__":
    main()
