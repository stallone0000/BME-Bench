"""Binary length-prefixed IPC framing over dedicated OS pipe file descriptors."""
from __future__ import annotations

import json
import os
import struct
from typing import Any

import numpy as np
import torch

_HDR_FMT = "!II"  # (header_len, payload_len)
_HDR_SIZE = struct.calcsize(_HDR_FMT)

_DTYPE_TO_STR = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.bool: "bool",
    torch.int64: "int64",
}
_STR_TO_NP = {
    "float64": np.float64,
    "float32": np.float32,
    "bool": np.bool_,
    "int64": np.int64,
}


def _write_exact(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    total = len(view)
    sent = 0
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC pipe closed during write")
        sent += n


def _read_exact(fd: int, n: int) -> bytes:
    if n == 0:
        return b""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("IPC pipe closed during read")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(fd: int, meta: dict[str, Any], tensors: dict[str, torch.Tensor] | None = None) -> None:
    """Send JSON metadata + contiguous raw tensor bytes."""
    t_specs: dict[str, dict[str, Any]] = {}
    payload_parts: list[bytes] = []
    offset = 0
    if tensors:
        for key, tensor in tensors.items():
            t_cpu = tensor.detach().contiguous().cpu()
            dtype_str = _DTYPE_TO_STR[t_cpu.dtype]
            raw = t_cpu.numpy().tobytes(order="C")
            t_specs[key] = {
                "shape": list(t_cpu.shape),
                "dtype": dtype_str,
                "offset": offset,
                "nbytes": len(raw),
            }
            payload_parts.append(raw)
            offset += len(raw)

    envelope = {"meta": meta, "tensors": t_specs}
    hdr_bytes = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
    payload = b"".join(payload_parts)
    _write_exact(fd, struct.pack(_HDR_FMT, len(hdr_bytes), len(payload)))
    _write_exact(fd, hdr_bytes)
    if payload:
        _write_exact(fd, payload)


def recv_message(fd: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Receive JSON metadata + reconstructed CPU torch tensors."""
    prefix = _read_exact(fd, _HDR_SIZE)
    hdr_len, payload_len = struct.unpack(_HDR_FMT, prefix)
    hdr_bytes = _read_exact(fd, hdr_len)
    envelope = json.loads(hdr_bytes.decode("utf-8"))
    payload = _read_exact(fd, payload_len)

    tensors: dict[str, torch.Tensor] = {}
    for key, spec in envelope.get("tensors", {}).items():
        np_dtype = _STR_TO_NP[spec["dtype"]]
        start = int(spec["offset"])
        end = start + int(spec["nbytes"])
        arr = np.frombuffer(payload[start:end], dtype=np_dtype).reshape(tuple(spec["shape"])).copy()
        tensors[key] = torch.from_numpy(arr)
    return envelope["meta"], tensors
