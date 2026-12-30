"""Isolated single receiver subprocess communicating over dedicated binary pipes.

Enforces single-threaded startup, captures candidate stdout to stderr so IPC
stays clean, checks instrument/model integrity and input non-mutation on every
epoch, and reports peak RSS.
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
from typing import Any, Dict, Tuple

# Enforce single-threaded startup before importing numpy/torch
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("IPC pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(fd: int) -> Any:
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC write failed")
        sent += n


def _peak_rss_mib() -> float:
    # Check both /proc/self/status VmHWM (kB) and ru_maxrss (kB on Linux)
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    hwm_kb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
                    break
    except OSError:
        pass
    return max(ru_kb, hwm_kb) / 1024.0


def _state_digest(model: torch.nn.Module, expected_keys: list[str]) -> Tuple[bool, str]:
    sd = model.state_dict()
    for k in expected_keys:
        if k not in sd:
            return False, f"missing_state_key:{k}"
    h = hashlib.sha256()
    for k in expected_keys:
        t = sd[k]
        if t.device.type != "cpu":
            return False, f"non_cpu_tensor:{k}"
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.detach().contiguous().numpy().tobytes())
    return True, h.hexdigest()


def _check_eval_and_frozen(model: torch.nn.Module, n_params: int, n_buffers: int) -> Tuple[bool, str]:
    if model.training:
        return False, "instrument_not_eval"
    for name, mod in model.named_modules():
        if mod.training:
            return False, f"submodule_not_eval:{name}"
    params = list(model.parameters())
    buffers = list(model.buffers())
    if len(params) != n_params:
        return False, f"param_count_changed:{len(params)}!={n_params}"
    if len(buffers) != n_buffers:
        return False, f"buffer_count_changed:{len(buffers)}!={n_buffers}"
    for p in params:
        if p.requires_grad:
            return False, "param_requires_grad"
    return True, "ok"


def _probe_forward_hash(patch_embed: torch.nn.Module, probe_x: torch.Tensor) -> str:
    with torch.no_grad():
        outs = patch_embed(probe_x)
    h = hashlib.sha256()
    for out in outs:
        h.update(str(tuple(out.shape)).encode("utf-8"))
        h.update(out.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _snapshot_inputs(received, indices, side, sigma) -> Dict[str, Any]:
    return {
        "received": (received.shape, received.dtype, received.tobytes()),
        "indices": tuple((a.shape, a.dtype, a.tobytes()) for a in indices),
        "side": tuple((a.shape, a.dtype, a.tobytes()) for a in side),
        "sigma": tuple((a.shape, a.dtype, a.tobytes()) for a in sigma),
    }


def _verify_inputs_unmutated(snap: Dict[str, Any], received, indices, side, sigma) -> Tuple[bool, str]:
    if (received.shape, received.dtype, received.tobytes()) != snap["received"]:
        return False, "received_mutated"
    if len(indices) != 3 or any(
        (a.shape, a.dtype, a.tobytes()) != s for a, s in zip(indices, snap["indices"])
    ):
        return False, "indices_mutated"
    if len(side) != 3 or any(
        (a.shape, a.dtype, a.tobytes()) != s for a, s in zip(side, snap["side"])
    ):
        return False, "side_mutated"
    if len(sigma) != 3 or any(
        (a.shape, a.dtype, a.tobytes()) != s for a, s in zip(sigma, snap["sigma"])
    ):
        return False, "sigma_mutated"
    return True, "ok"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    # Redirect stdout to stderr so candidate prints never interfere with anything
    sys.stdout = sys.stderr

    # Add workspace to sys.path and chdir to workspace (matching public smoke behavior)
    os.chdir(args.workspace)
    if args.workspace not in sys.path:
        sys.path.insert(0, args.workspace)

    try:
        import backbone
        from instrument import Instrument
    except Exception as exc:
        _send_msg(args.out_fd, {
            "status": "import_error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return 1

    orig_forward_func = backbone.MultiScalePatchEmbedding.forward
    _send_msg(args.out_fd, {"status": "ready", "rss_mib": _peak_rss_mib()})

    device = None
    expected_keys = None
    expected_state_hash = None
    expected_probe_hash = None
    expected_n_params = 0
    expected_n_buffers = 0
    probe_tensor = None

    while True:
        try:
            msg = _recv_msg(args.in_fd)
        except EOFError:
            return 0

        cmd = msg.get("cmd")
        if cmd == "shutdown":
            _send_msg(args.out_fd, {"status": "bye", "rss_mib": _peak_rss_mib()})
            return 0

        elif cmd == "new_instrument":
            try:
                expected_keys = msg["expected_keys"]
                expected_state_hash = msg["expected_state_hash"]
                expected_probe_hash = msg["expected_probe_hash"]
                expected_n_params = msg["expected_n_params"]
                expected_n_buffers = msg["expected_n_buffers"]
                probe_tensor = torch.from_numpy(msg["probe_x"].copy())

                device = Instrument(800)

                if type(device.patch_embed) is not backbone.MultiScalePatchEmbedding:
                    raise RuntimeError(f"Unexpected patch_embed type: {type(device.patch_embed)}")
                if backbone.MultiScalePatchEmbedding.forward is not orig_forward_func:
                    raise RuntimeError("MultiScalePatchEmbedding.forward was monkey-patched")
                if "forward" in device.patch_embed.__dict__:
                    raise RuntimeError("Instance forward override detected on patch_embed")

                ok_eval, reason_eval = _check_eval_and_frozen(device, expected_n_params, expected_n_buffers)
                if not ok_eval:
                    raise RuntimeError(f"Model state invalid on init: {reason_eval}")

                ok_sd, sd_hash = _state_digest(device, expected_keys)
                if not ok_sd or sd_hash != expected_state_hash:
                    raise RuntimeError(f"Frozen state_dict mismatch on init: {sd_hash}")

                p_hash = _probe_forward_hash(device.patch_embed, probe_tensor)
                if p_hash != expected_probe_hash:
                    raise RuntimeError("patch_embed.forward output mismatch on init probe")

                _send_msg(args.out_fd, {"status": "ok", "rss_mib": _peak_rss_mib()})
            except Exception as exc:
                _send_msg(args.out_fd, {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "rss_mib": _peak_rss_mib(),
                })

        elif cmd == "recover":
            try:
                if device is None:
                    raise RuntimeError("Instrument not initialized")
                received = msg["received"]
                indices = msg["indices"]
                side = msg["side"]
                sigma = msg["sigma"]
                do_probe = bool(msg.get("do_probe", False))

                snap = _snapshot_inputs(received, indices, side, sigma)
                y = device.patch_embed.recover(received, indices, side, sigma)

                ok_mut, reason_mut = _verify_inputs_unmutated(snap, received, indices, side, sigma)
                ok_eval, reason_eval = _check_eval_and_frozen(device, expected_n_params, expected_n_buffers)
                ok_sd, sd_hash = _state_digest(device, expected_keys)
                sd_match = ok_sd and (sd_hash == expected_state_hash)
                fwd_intact = (
                    backbone.MultiScalePatchEmbedding.forward is orig_forward_func
                    and "forward" not in device.patch_embed.__dict__
                )
                probe_ok = True
                if do_probe and probe_tensor is not None:
                    probe_ok = (_probe_forward_hash(device.patch_embed, probe_tensor) == expected_probe_hash)

                integrity = {
                    "inputs_unmutated": ok_mut,
                    "inputs_reason": reason_mut,
                    "eval_and_frozen": ok_eval,
                    "eval_reason": reason_eval,
                    "state_dict_intact": sd_match,
                    "forward_intact": fwd_intact,
                    "probe_intact": probe_ok,
                }

                # Basic type serialization check
                is_ndarray = isinstance(y, np.ndarray)
                y_out = y if is_ndarray else None
                _send_msg(args.out_fd, {
                    "status": "ok",
                    "is_ndarray": is_ndarray,
                    "y_type": type(y).__name__,
                    "y": y_out,
                    "integrity": integrity,
                    "rss_mib": _peak_rss_mib(),
                })
            except Exception as exc:
                _send_msg(args.out_fd, {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "rss_mib": _peak_rss_mib(),
                })
        else:
            _send_msg(args.out_fd, {"status": "error", "error": f"Unknown command: {cmd}"})


if __name__ == "__main__":
    raise SystemExit(main())
