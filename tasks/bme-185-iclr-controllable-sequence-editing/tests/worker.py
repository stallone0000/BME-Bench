"""Isolated candidate worker process. Receives only released prefix data over binary pipes."""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import resource
import struct
import sys
import traceback
from typing import Any

import numpy as np
import torch

FROZEN_METHOD_HASHES = {
    "__init__": "e111015dbe3db47b235302dc1204130af2dec2c6a6e16b7391cebdf3af5c5110",
    "extract_pad_mask": "1773379563fcabfac005735ce41b01d2b6e5a38ed5cd59674dca436112388239",
    "extract_date_by_index": "b45d0293d3ef4bf69b1fefe3947756d20f1e54a335b0d6fa215116cb904ae6c3",
    "calc_time_delta": "be3c8da4c7e20eb50c544fcad36a58d307b6a4bb39e7484dc3da23fd48931f32",
    "encode_inputs": "3c81d5f728c7f6e60f3f5ef3715458bc5be388e37d2a2eaa8771733a0684169b",
    "inference_edit": "8976670723e82df756bf278c8c8ed2df76ea13c75a6b63c719bb92d64073e020",
}


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on worker pipe")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(stream) -> Any:
    hdr = _read_exact(stream, 8)
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(stream, length)
    return pickle.loads(payload)


def _send_msg(stream, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _hash_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    return h.hexdigest()


def _snapshot_batch(batch: dict[str, np.ndarray]) -> dict[str, str]:
    return {k: _hash_array(v) for k, v in batch.items()}


def _snapshot_state_dict(net: torch.nn.Module) -> dict[str, str]:
    out = {}
    for k, v in net.state_dict().items():
        if v.device.type != "cpu" or v.dtype != torch.float64:
            raise RuntimeError(f"parameter/buffer {k} has invalid device={v.device} dtype={v.dtype}")
        out[k] = hashlib.sha256(v.detach().contiguous().numpy().view(np.uint8).tobytes()).hexdigest()
    return out


def _check_frozen_model(net: torch.nn.Module, model_mod: Any, expected_sd: dict[str, str]) -> None:
    if type(net) is not model_mod.LabModel:
        raise RuntimeError(f"LabModel type mismatch: {type(net)}")
    for name, expected_h in FROZEN_METHOD_HASHES.items():
        cls_fn = getattr(model_mod.LabModel, name, None)
        if cls_fn is None or not hasattr(cls_fn, "__code__"):
            raise RuntimeError(f"frozen method {name} missing or replaced")
        co = cls_fn.__code__
        h = hashlib.sha256(
            co.co_code + repr(co.co_varnames).encode() + repr(co.co_names).encode()
        ).hexdigest()
        if h != expected_h:
            raise RuntimeError(f"frozen method LabModel.{name} was modified or shadowed")
        inst_attr = getattr(net, name)
        if getattr(inst_attr, "__func__", None) is not cls_fn:
            raise RuntimeError(f"instance method {name} was shadowed")
    for m_name, mod in net.named_modules():
        if mod.training:
            raise RuntimeError(f"module {m_name!r} left in training mode")
    for p_name, p in net.named_parameters():
        if p.requires_grad:
            raise RuntimeError(f"parameter {p_name!r} has requires_grad=True")
        if p.device.type != "cpu" or p.dtype != torch.float64:
            raise RuntimeError(f"parameter {p_name!r} changed device/dtype")
    cur_sd = _snapshot_state_dict(net)
    if cur_sd != expected_sd:
        raise RuntimeError("model weights/state_dict mutated")


def _max_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--fd-in", type=int, required=True)
    parser.add_argument("--fd-out", type=int, required=True)
    args = parser.parse_args()

    # Redirect stdout to stderr so candidate prints cannot corrupt IPC.
    sys.stdout = sys.stderr

    in_stream = os.fdopen(args.fd_in, "rb", buffering=0)
    out_stream = os.fdopen(args.fd_out, "wb", buffering=0)

    try:
        sys.path.insert(0, args.workspace)
        os.chdir(args.workspace)
        import model as model_mod  # noqa: E402

        net = model_mod.load_model()
        expected_sd = _snapshot_state_dict(net)
        _check_frozen_model(net, model_mod, expected_sd)

        hook_state = {"rows": 0, "error": None}

        def _concept_act_hook(mod, inp, out):
            if mod.training:
                hook_state["error"] = "concept_act invoked in training mode"
                return
            if not isinstance(out, torch.Tensor):
                hook_state["error"] = f"concept_act output not tensor: {type(out)}"
                return
            if out.device.type != "cpu" or out.dtype != torch.float64:
                hook_state["error"] = f"concept_act output device={out.device} dtype={out.dtype}"
                return
            if out.ndim >= 1:
                hook_state["rows"] += int(out.shape[0])

        handle = net.concept_act.register_forward_hook(_concept_act_hook)
        hook_id = handle.id
        _send_msg(out_stream, {"ok": True, "rss_kb": _max_rss_kb()})
    except Exception as exc:
        _send_msg(
            out_stream,
            {"ok": False, "error": f"worker init failed: {exc}", "tb": traceback.format_exc()},
        )
        return 1

    while True:
        try:
            cmd = _recv_msg(in_stream)
        except EOFError:
            return 0
        op = cmd.get("op")
        if op == "shutdown":
            _send_msg(out_stream, {"ok": True, "rss_kb": _max_rss_kb()})
            return 0

        try:
            batch = cmd["batch"]
            batch_snap = _snapshot_batch(batch)
            n_pat = int(batch["history"].shape[0])
            n_vis = int(batch["condition"].shape[1])
            k_cols = int(batch["bias"].shape[2])

            hook_state["rows"] = 0
            hook_state["error"] = None

            if op == "reconstruct":
                res = net.reconstruct(batch)
                if hook_id not in net.concept_act._forward_hooks:
                    raise RuntimeError("concept_act forward hook was removed")
                if hook_state["error"] is not None:
                    raise RuntimeError(hook_state["error"])
                _check_frozen_model(net, model_mod, expected_sd)
                if _snapshot_batch(batch) != batch_snap:
                    raise RuntimeError("reconstruct mutated input batch")
                if type(res) is not tuple or len(res) != 2:
                    raise RuntimeError(f"reconstruct must return exact 2-tuple, got {type(res)}")
                u, s = res
                if type(u) is not np.ndarray or u.dtype != np.float64:
                    raise RuntimeError(f"edits must be float64 ndarray, got {type(u)} {getattr(u, 'dtype', None)}")
                if type(s) is not np.ndarray or s.dtype != np.float64:
                    raise RuntimeError(f"states must be float64 ndarray, got {type(s)} {getattr(s, 'dtype', None)}")
                if u.shape != (n_pat, n_vis, 3):
                    raise RuntimeError(f"edits shape {u.shape} != {(n_pat, n_vis, 3)}")
                if s.shape != (n_pat, k_cols):
                    raise RuntimeError(f"states shape {s.shape} != {(n_pat, k_cols)}")
                if not (np.isfinite(u).all() and np.isfinite(s).all()):
                    raise RuntimeError("non-finite values in reconstruct output")
                if np.min(u) < -0.55 or np.max(u) > 0.55:
                    raise RuntimeError(f"edits out of [-0.55, 0.55]: [{np.min(u)}, {np.max(u)}]")
                if np.min(s) < -1.0 - 1e-10 or np.max(s) > 1.0 + 1e-10:
                    raise RuntimeError(f"states out of [-1, 1]±1e-10: [{np.min(s)}, {np.max(s)}]")
                _send_msg(
                    out_stream,
                    {
                        "ok": True,
                        "u": np.ascontiguousarray(u, dtype=np.float64),
                        "s": np.ascontiguousarray(s, dtype=np.float64),
                        "hook_rows": hook_state["rows"],
                        "rss_kb": _max_rss_kb(),
                    },
                )
            elif op == "simulate":
                edits = cmd["edits"]
                edits_snap = _hash_array(edits)
                y = net.simulate(batch, edits)
                if hook_id not in net.concept_act._forward_hooks:
                    raise RuntimeError("concept_act forward hook was removed")
                if hook_state["error"] is not None:
                    raise RuntimeError(hook_state["error"])
                _check_frozen_model(net, model_mod, expected_sd)
                if _snapshot_batch(batch) != batch_snap:
                    raise RuntimeError("simulate mutated input batch")
                if _hash_array(edits) != edits_snap:
                    raise RuntimeError("simulate mutated edits array")
                if type(y) is not np.ndarray or y.dtype != np.float64:
                    raise RuntimeError(f"simulate output must be float64 ndarray, got {type(y)} {getattr(y, 'dtype', None)}")
                if y.shape != (n_pat, n_vis, 8):
                    raise RuntimeError(f"simulate shape {y.shape} != {(n_pat, n_vis, 8)}")
                if not np.isfinite(y).all():
                    raise RuntimeError("non-finite values in simulate output")
                if np.min(y) < 0.20 or np.max(y) > 4.00:
                    raise RuntimeError(f"simulate values out of [0.20, 4.00]: [{np.min(y)}, {np.max(y)}]")
                if hook_state["rows"] < n_pat * n_vis:
                    raise RuntimeError(
                        f"concept_act observed {hook_state['rows']} rows < required N*T={n_pat * n_vis}"
                    )
                _send_msg(
                    out_stream,
                    {
                        "ok": True,
                        "y": np.ascontiguousarray(y, dtype=np.float64),
                        "hook_rows": hook_state["rows"],
                        "rss_kb": _max_rss_kb(),
                    },
                )
            else:
                raise RuntimeError(f"unknown op: {op}")
        except Exception as exc:
            _send_msg(
                out_stream,
                {
                    "ok": False,
                    "error": f"{op} failed: {exc}",
                    "tb": traceback.format_exc(),
                    "rss_kb": _max_rss_kb(),
                },
            )


if __name__ == "__main__":
    raise SystemExit(main())
