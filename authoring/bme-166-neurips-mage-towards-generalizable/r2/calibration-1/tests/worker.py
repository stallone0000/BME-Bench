"""Isolated single-process receiver worker communicating over a private Unix socket."""
from __future__ import annotations

import hashlib
import os
import pickle
import resource
import socket
import struct
import sys
import time
import traceback
from typing import Any, Dict, Tuple

import numpy as np
import torch


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(conn: socket.socket) -> Any:
    header = _recv_exact(conn, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _recv_exact(conn, length)
    return pickle.loads(payload)


def _send_msg(conn: socket.socket, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!Q", len(payload)))
    conn.sendall(payload)


def _peak_rss_mib() -> float:
    # Check both Linux VmHWM (kB) and ru_maxrss (kB on Linux)
    max_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        max_kb = max(max_kb, float(parts[1]))
                    break
    except OSError:
        pass
    return max_kb / 1024.0


def _hash_model_state(device: torch.nn.Module) -> Tuple[str, bool]:
    h = hashlib.sha256()
    all_eval = True
    for name, mod in device.named_modules():
        if mod.training:
            all_eval = False
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
    for name, param in device.named_parameters():
        h.update(b"P:")
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    for name, buf in device.named_buffers():
        h.update(b"B:")
        h.update(name.encode("utf-8"))
        h.update(buf.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest(), all_eval


def _hash_patch_probe(device: torch.nn.Module, probe: torch.Tensor) -> str:
    h = hashlib.sha256()
    with torch.no_grad():
        outs = device.patch_embed(probe)
    for t in outs:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _hash_full_probe(device: torch.nn.Module, probe: torch.Tensor) -> str:
    h = hashlib.sha256()
    with torch.no_grad():
        codes, weights = device(probe)
    for t in codes:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    h.update(weights.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: worker.py <workspace_dir> <socket_path>")
    workspace = sys.argv[1]
    sock_path = sys.argv[2]

    # Ensure single-threaded CPU execution and remove /tests from sys.path
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != script_dir]
    sys.path.insert(0, workspace)
    os.chdir(workspace)

    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(sock_path)

    # Deterministic secret probe tensor for runtime forward-integrity checks
    probe_rng = np.random.default_rng(918273645)
    probe = torch.from_numpy(probe_rng.standard_normal((1, 19, 800)).astype(np.float32))

    try:
        import instrument as inst_mod  # type: ignore
        Instrument = inst_mod.Instrument
    except Exception as exc:
        _send_msg(conn, {
            "ok": False,
            "error": f"Failed to import Instrument: {type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "peak_rss_mib": _peak_rss_mib(),
        })
        conn.close()
        return

    _send_msg(conn, {"ok": True, "ready": True, "peak_rss_mib": _peak_rss_mib()})

    device = None
    expected_state_hash = None
    expected_patch_hash = None
    expected_full_hash = None

    while True:
        try:
            cmd = _recv_msg(conn)
        except EOFError:
            break

        op = cmd.get("op")
        if op == "SHUTDOWN":
            _send_msg(conn, {"ok": True, "peak_rss_mib": _peak_rss_mib()})
            break

        if op == "NEW_INSTRUMENT":
            try:
                device = Instrument(800)
                device.eval()
                expected_state_hash, all_eval = _hash_model_state(device)
                expected_patch_hash = _hash_patch_probe(device, probe)
                expected_full_hash = _hash_full_probe(device, probe)
                _send_msg(conn, {
                    "ok": True,
                    "all_eval": all_eval,
                    "peak_rss_mib": _peak_rss_mib(),
                })
            except Exception as exc:
                _send_msg(conn, {
                    "ok": False,
                    "error": f"NEW_INSTRUMENT failed: {type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                })
            continue

        if op == "CHECK_FULL_MODEL":
            try:
                assert device is not None
                state_hash, all_eval = _hash_model_state(device)
                full_hash = _hash_full_probe(device, probe)
                _send_msg(conn, {
                    "ok": True,
                    "state_intact": (state_hash == expected_state_hash),
                    "all_eval": all_eval,
                    "full_forward_intact": (full_hash == expected_full_hash),
                    "cuda_initialized": bool(torch.cuda.is_initialized()),
                    "peak_rss_mib": _peak_rss_mib(),
                })
            except Exception as exc:
                _send_msg(conn, {
                    "ok": False,
                    "error": f"CHECK_FULL_MODEL failed: {type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                })
            continue

        if op == "RECOVER":
            try:
                assert device is not None
                received = cmd["received"]
                indices = cmd["indices"]
                side = cmd["side"]
                sigma = cmd["sigma"]

                # Snapshot copies to verify candidate does not mutate inputs
                rec_snap = received.copy()
                idx_snap = tuple(a.copy() for a in indices)
                side_snap = tuple(a.copy() for a in side)
                sig_snap = tuple(a.copy() for a in sigma)

                t0 = time.perf_counter()
                y = device.patch_embed.recover(received, indices, side, sigma)
                elapsed = time.perf_counter() - t0

                # Input immutability checks
                inputs_unmutated = (
                    np.array_equal(received, rec_snap, equal_nan=True)
                    and all(np.array_equal(a, b) for a, b in zip(indices, idx_snap))
                    and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(side, side_snap))
                    and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(sigma, sig_snap))
                )

                # Model integrity checks
                state_hash, all_eval = _hash_model_state(device)
                patch_hash = _hash_patch_probe(device, probe)
                cuda_init = bool(torch.cuda.is_initialized())

                # Output type/shape/dtype check (copy immediately)
                valid_type = isinstance(y, np.ndarray)
                y_dtype = str(y.dtype) if valid_type else type(y).__name__
                y_shape = list(y.shape) if valid_type else None
                y_copy = None
                if valid_type and y.dtype == np.float32 and y.shape == (1, 19, 800):
                    y_copy = np.ascontiguousarray(y.copy())

                _send_msg(conn, {
                    "ok": True,
                    "elapsed_sec": elapsed,
                    "valid_type": valid_type,
                    "dtype": y_dtype,
                    "shape": y_shape,
                    "y": y_copy,
                    "inputs_unmutated": bool(inputs_unmutated),
                    "state_intact": (state_hash == expected_state_hash),
                    "all_eval": bool(all_eval),
                    "patch_forward_intact": (patch_hash == expected_patch_hash),
                    "cuda_initialized": cuda_init,
                    "peak_rss_mib": _peak_rss_mib(),
                })
            except Exception as exc:
                _send_msg(conn, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "peak_rss_mib": _peak_rss_mib(),
                })
            continue

        _send_msg(conn, {"ok": False, "error": f"Unknown op: {op}", "peak_rss_mib": _peak_rss_mib()})

    conn.close()


if __name__ == "__main__":
    main()
