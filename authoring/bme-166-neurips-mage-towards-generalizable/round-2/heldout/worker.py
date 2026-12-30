"""Isolated single receiver subprocess for strict causal verification and resource tracking."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import struct
import sys
import time
import traceback


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("IPC pipe closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_obj(fd: int):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack(">Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_obj(fd: int, obj) -> None:
    # Only the trusted parent sends Python objects. The reply contains JSON
    # metadata and an optional plain C-order float buffer.
    raw = b""
    if "y" in obj:
        import numpy as np
        y = obj.pop("y")
        if isinstance(y, np.ndarray) and y.shape == (1,19,800) and y.dtype == np.float32:
            raw = np.asarray(y).tobytes()
        else:
            obj.update(ok=False, error="expected a float32 ndarray [1,19,800]")
    payload = json.dumps(obj).encode() + b"\n" + raw
    hdr = struct.pack(">Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC write failed")
        sent += n


def _peak_rss_mib() -> float:
    # Combine ru_maxrss (KiB on Linux) and /proc/self/status VmHWM (KiB)
    rss_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kib = max(rss_kib, float(parts[1]))
                    break
    except OSError:
        pass
    return rss_kib / 1024.0


def _digest_array(arr) -> str:
    return arr.shape, arr.dtype.str, hashlib.sha256(arr.tobytes()).hexdigest()


def _snapshot_inputs(received, indices, side, sigma) -> dict:
    return {
        "received": _digest_array(received),
        "indices": tuple(_digest_array(a) for a in indices),
        "side": tuple(_digest_array(a) for a in side),
        "sigma": tuple(_digest_array(a) for a in sigma),
    }


def _snapshot_instrument(device, backbone_mod, instrument_mod, np_mod, torch_mod) -> dict:
    param_digests = {}
    for name, p in device.named_parameters():
        param_digests[name] = (
            hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest(),
            bool(p.requires_grad),
            str(p.device),
            str(p.dtype),
        )
    buf_digests = {}
    for name, b in device.named_buffers():
        buf_digests[name] = (
            hashlib.sha256(b.detach().cpu().numpy().tobytes()).hexdigest(),
            str(b.device),
            str(b.dtype),
        )
    training_flags = {name: bool(m.training) for name, m in device.named_modules()}
    fn_refs = (
        id(backbone_mod.MultiScalePatchEmbedding.forward),
        id(backbone_mod.PatchEmbedding.forward),
        id(backbone_mod.ChannelTimeSignalEncoder.forward),
        id(backbone_mod.SignalAggregator.forward),
        id(instrument_mod.Instrument.forward),
        id(np_mod.fft.rfft),
        id(np_mod.fft.irfft),
        id(torch_mod.fft.rfft),
    )
    return {
        "params": param_digests,
        "buffers": buf_digests,
        "training": training_flags,
        "fn_refs": fn_refs,
    }


def main():
    # Dedicate fds 3 (read from parent) and 4 (write to parent); keep stdout routed to stderr
    cmd_fd = int(os.environ["VERIFIER_CMD_FD"])
    resp_fd = int(os.environ["VERIFIER_RESP_FD"])
    os.dup2(2, 1)

    # Ensure /workspace is first on sys.path and /tests is never exposed
    sys.path = [p for p in sys.path if not p.startswith("/tests")]
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    try:
        import numpy as np
        import torch
        import backbone
        import instrument
        from instrument import Instrument
    except Exception:
        _send_obj(resp_fd, {"ok": False, "error": "import_failed", "traceback": traceback.format_exc()})
        return

    # Ensure deterministic CPU execution
    torch.set_num_threads(1)
    device = None
    baseline_snap = None
    _send_obj(resp_fd, {"ok": True, "ready": True, "peak_rss_mib": _peak_rss_mib()})

    while True:
        try:
            msg = _recv_obj(cmd_fd)
        except EOFError:
            break

        op = msg.get("op")
        if op == "SHUTDOWN":
            _send_obj(resp_fd, {"ok": True, "peak_rss_mib": _peak_rss_mib()})
            break

        if op == "NEW_INSTRUMENT":
            try:
                device = Instrument(800)
                baseline_snap = _snapshot_instrument(device, backbone, instrument, np, torch)
                # Confirm eval mode and frozen params initially
                issues = []
                if any(baseline_snap["training"].values()):
                    issues.append("instrument not in eval mode")
                if any(v[1] for v in baseline_snap["params"].values()):
                    issues.append("frozen parameter has requires_grad=True")
                _send_obj(resp_fd, {
                    "ok": len(issues) == 0,
                    "issues": issues,
                    "peak_rss_mib": _peak_rss_mib(),
                })
            except Exception:
                _send_obj(resp_fd, {
                    "ok": False,
                    "error": "new_instrument_failed",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                })
            continue

        if op == "RECOVER":
            if device is None:
                _send_obj(resp_fd, {"ok": False, "error": "no_instrument"})
                continue
            received = msg["received"]
            indices = msg["indices"]
            side = msg["side"]
            sigma = msg["sigma"]
            in_before = _snapshot_inputs(received, indices, side, sigma)
            t0 = time.monotonic()
            try:
                y = device.patch_embed.recover(received, indices, side, sigma)
                elapsed = time.monotonic() - t0
            except Exception:
                elapsed = time.monotonic() - t0
                _send_obj(resp_fd, {
                    "ok": False,
                    "error": "recover_exception",
                    "elapsed_sec": elapsed,
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                })
                continue

            integrity_issues = []
            in_after = _snapshot_inputs(received, indices, side, sigma)
            if in_after != in_before:
                integrity_issues.append("input_mutated")

            snap_after = _snapshot_instrument(device, backbone, instrument, np, torch)
            if snap_after["params"] != baseline_snap["params"]:
                integrity_issues.append("frozen_params_mutated")
            if snap_after["buffers"] != baseline_snap["buffers"]:
                integrity_issues.append("frozen_buffers_mutated")
            if snap_after["training"] != baseline_snap["training"]:
                integrity_issues.append("eval_mode_changed")
            if snap_after["fn_refs"] != baseline_snap["fn_refs"]:
                integrity_issues.append("library_or_forward_monkeypatched")

            # Copy output so subsequent calls cannot mutate previously returned arrays
            y_copy = y.copy() if isinstance(y, np.ndarray) else y
            _send_obj(resp_fd, {
                "ok": True,
                "y": y_copy,
                "elapsed_sec": elapsed,
                "integrity_issues": integrity_issues,
                "peak_rss_mib": _peak_rss_mib(),
            })
            continue

        _send_obj(resp_fd, {"ok": False, "error": f"unknown_op:{op}"})


if __name__ == "__main__":
    main()
