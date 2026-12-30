"""Isolated compiler child process communicating over dedicated binary pipe fds."""

from __future__ import annotations

import os
import pickle
import resource
import struct
import sys
import traceback
from typing import Any, Dict, Sequence, Tuple

import torch


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd: int) -> Any:
    hdr = _read_exact(fd, 8)
    if not hdr:
        return None
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    if len(payload) != length:
        return None
    return pickle.loads(payload)


def _send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    data = hdr + payload
    mv = memoryview(data)
    sent = 0
    while sent < len(data):
        n = os.write(fd, mv[sent:])
        sent += n


def _tensor_from_wire(wire: Tuple[bytes, Tuple[int, ...], str]) -> torch.Tensor:
    raw, shape, dtype_name = wire
    dtype = getattr(torch, dtype_name)
    if len(raw) == 0:
        return torch.empty(shape, dtype=dtype)
    buf = bytearray(raw)
    return torch.frombuffer(buf, dtype=dtype).reshape(shape).clone()


def _tensor_to_wire(t: torch.Tensor) -> Tuple[bytes, Tuple[int, ...], str]:
    c = t.detach().contiguous()
    dtype_name = str(c.dtype).replace("torch.", "")
    if c.numel() == 0:
        raw = b""
    else:
        raw = c.numpy().tobytes()
    return (raw, tuple(c.shape), dtype_name)


def _snapshot_module_attrs(modules_and_classes: Sequence[Any]) -> list:
    snap = []
    for obj in modules_and_classes:
        d = obj.__dict__
        snap.append(tuple((k, id(v)) for k, v in sorted(d.items())))
    return snap


def _snapshot_encoder(enc: Any) -> list:
    tensors = [
        enc.table,
        enc.pos,
        enc.head._fc1,
        enc.head._final_fc,
    ]
    for blk in enc.layers:
        tensors.extend([
            blk.sa_layer.q,
            blk.sa_layer.k,
            blk.sa_layer.v,
            blk.sa_layer.out,
            blk.fc1,
            blk.fc2,
        ])
    return [(t.shape, t.dtype, t.detach().clone()) for t in tensors]


def _verify_encoder(enc: Any, snap: list) -> str | None:
    tensors = [
        enc.table,
        enc.pos,
        enc.head._fc1,
        enc.head._final_fc,
    ]
    for blk in enc.layers:
        tensors.extend([
            blk.sa_layer.q,
            blk.sa_layer.k,
            blk.sa_layer.v,
            blk.sa_layer.out,
            blk.fc1,
            blk.fc2,
        ])
    for idx, (t, (sh, dt, ref)) in enumerate(zip(tensors, snap)):
        if type(t) is not torch.Tensor or t.shape != sh or t.dtype != dt or not torch.equal(t, ref):
            return f"Encoder weight #{idx} was modified by plan()"
    return None


def main() -> int:
    req_fd = int(sys.argv[1])
    resp_fd = int(sys.argv[2])
    expected_cwd = os.path.realpath(sys.argv[3])
    compiler_dir = os.path.realpath(sys.argv[4])

    # Place ONLY the isolated candidate directory at front of sys.path (with -I, no /workspace or /tests)
    sys.path.insert(0, compiler_dir)

    # Contract: compiler process starts PyTorch at 1 thread with deterministic algorithms enabled
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    import layers
    import model
    import tokenizers

    # Verify plan is still a staticmethod
    if not isinstance(layers.MultiHeadAttention.__dict__.get("plan"), staticmethod):
        _send_msg(resp_fd, {"ok": False, "error": "MultiHeadAttention.plan is not a staticmethod"})
        return 1

    watched = [
        layers,
        model,
        tokenizers,
        layers.MultiHeadAttention,
        layers.SelfAttentionBlock,
        layers.LMHead,
        model.Encoder,
        model.Panel,
        model.History,
        tokenizers.KmersTokenizer,
    ]

    in_plan = [False]
    audit_violations: list[str] = []

    def _audit_hook(event: str, args: tuple) -> None:
        if not in_plan[0]:
            return
        if event in ("subprocess.Popen", "os.system", "os.fork", "os.posix_spawn", "os.exec", "socket.connect"):
            audit_violations.append(f"Forbidden runtime event {event}")
        elif event == "open":
            path_arg = args[0] if len(args) > 0 else ""
            mode_arg = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
            if any(ch in mode_arg for ch in ("w", "a", "x", "+")):
                audit_violations.append(f"Forbidden file write open({path_arg!r}, {mode_arg!r})")
            elif isinstance(path_arg, (str, bytes)):
                p_str = path_arg.decode("utf-8", "ignore") if isinstance(path_arg, bytes) else path_arg
                rp = os.path.realpath(p_str) if p_str else ""
                if rp.startswith("/tests") or rp.startswith("/workspace") or rp.startswith("/logs"):
                    audit_violations.append(f"Forbidden file read open({p_str!r})")

    sys.addaudithook(_audit_hook)

    while True:
        msg = _recv_msg(req_fd)
        if msg is None:
            break
        try:
            enc = model.Encoder(msg["seed"])
            tokens = _tensor_from_wire(msg["tokens"])
            intervals = [tuple(pair) for pair in msg["intervals"]]
            hist_wire = msg["history"]
            if hist_wire is None:
                history = None
                hist_snap = None
            else:
                history = model.History(
                    ids=_tensor_from_wire(hist_wire["ids"]),
                    retired=_tensor_from_wire(hist_wire["retired"]),
                    tokens=_tensor_from_wire(hist_wire["tokens"]),
                    rows=_tensor_from_wire(hist_wire["rows"]),
                    error=_tensor_from_wire(hist_wire["error"]),
                    trace=_tensor_from_wire(hist_wire["trace"]),
                    bias=_tensor_from_wire(hist_wire["bias"]),
                    pinned=_tensor_from_wire(hist_wire["pinned"]),
                    busy=_tensor_from_wire(hist_wire["busy"]),
                )
                hist_snap = {
                    k: getattr(history, k).clone()
                    for k in ("ids", "retired", "tokens", "rows", "error", "trace", "bias", "pinned", "busy")
                }

            panel = model.Panel(
                model=enc,
                dna=msg["dna"],
                tokens=tokens,
                intervals=intervals,
                capacity=msg["capacity"],
                history=history,
                epoch=msg["epoch"],
            )

            # Snapshots before call
            tok_snap = tokens.clone()
            int_snap = list(intervals)
            enc_snap = _snapshot_encoder(enc)
            mod_snap = _snapshot_module_attrs(watched)
            audit_violations.clear()

            in_plan[0] = True
            try:
                result = layers.MultiHeadAttention.plan(panel)
            finally:
                in_plan[0] = False

            # Post-call integrity checks
            violation = None
            if audit_violations:
                violation = audit_violations[0]
            elif os.path.realpath(os.getcwd()) != expected_cwd:
                violation = "Process working directory changed during plan()"
            elif os.listdir(expected_cwd):
                violation = f"Files created in compiler working directory: {os.listdir(expected_cwd)}"
            elif not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
                violation = "Deterministic algorithms setting was altered during plan()"
            elif not (1 <= torch.get_num_threads() <= 2):
                violation = f"Invalid torch num_threads after plan(): {torch.get_num_threads()}"
            elif _snapshot_module_attrs(watched) != mod_snap:
                violation = "Module or class attributes were modified during plan()"
            elif panel.dna != msg["dna"] or panel.capacity != msg["capacity"] or panel.epoch != msg["epoch"]:
                violation = "Panel scalar fields were modified during plan()"
            elif panel.intervals != int_snap:
                violation = "Panel intervals were modified during plan()"
            elif panel.tokens is not tokens or not torch.equal(tokens, tok_snap):
                violation = "Panel tokens were modified during plan()"
            elif panel.model is not enc:
                violation = "Panel model reference was modified during plan()"
            else:
                enc_err = _verify_encoder(enc, enc_snap)
                if enc_err is not None:
                    violation = enc_err
                elif history is not None:
                    if panel.history is not history:
                        violation = "Panel history reference was modified during plan()"
                    else:
                        for k, ref in hist_snap.items():
                            cur = getattr(history, k)
                            if type(cur) is not torch.Tensor or not torch.equal(cur, ref):
                                violation = f"History field '{k}' was modified during plan()"
                                break
                elif panel.history is not None:
                    violation = "Panel history was replaced from None during plan()"

            if violation is not None:
                _send_msg(resp_fd, {"ok": False, "violation": violation})
                continue

            # Validate return types strictly: Python tuple (ids, bias) of ordinary dense CPU torch.Tensor
            if type(result) is not tuple or len(result) != 2:
                _send_msg(
                    resp_fd,
                    {"ok": False, "error": f"Expected Python tuple of length 2, got {type(result).__name__}"},
                )
                continue

            ids, bias = result
            for name, ten in (("ids", ids), ("bias", bias)):
                if type(ten) is not torch.Tensor:
                    _send_msg(
                        resp_fd,
                        {"ok": False, "error": f"{name} must be ordinary torch.Tensor, got {type(ten).__name__}"},
                    )
                    break
                if ten.device.type != "cpu" or ten.layout != torch.strided or ten.is_sparse or ten.is_quantized or ten.is_nested:
                    _send_msg(
                        resp_fd,
                        {"ok": False, "error": f"{name} must be ordinary dense CPU tensor"},
                    )
                    break
            else:
                _send_msg(
                    resp_fd,
                    {
                        "ok": True,
                        "ids": _tensor_to_wire(ids),
                        "bias": _tensor_to_wire(bias),
                        "threads": torch.get_num_threads(),
                    },
                )
        except Exception as exc:
            _send_msg(
                resp_fd,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                },
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
