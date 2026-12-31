"""Isolated candidate worker process.

Communicates exclusively via fixed-size binary frames on the saved stdout wire
descriptor while redirecting fd 1 / sys.stdout to a temporary capture file so
any candidate write to stdout is cleanly detected without corrupting the wire.
"""
from __future__ import annotations

import os
import resource
import struct
import sys
import tempfile

# Redirect fd 1 BEFORE importing candidate modules so any import-time or runtime
# print/write to stdout is captured cleanly and flagged as stdout pollution.
_WIRE_OUT_FD = os.dup(1)
_WIRE_OUT = os.fdopen(_WIRE_OUT_FD, "wb", buffering=0)
_CAP_FILE = tempfile.TemporaryFile(mode="w+b")
os.dup2(_CAP_FILE.fileno(), 1)
sys.stdout = os.fdopen(1, "w", buffering=1)

# Add /workspace to module search path (isolated python -I omits cwd)
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

import numpy as np
import torch

torch.set_num_threads(1)

_WIRE_IN = sys.stdin.buffer

# Protocol opcodes
OP_INIT_STATE = 1
OP_NEW_REC = 2
OP_BEAT = 3
OP_STATS = 4

# Status codes
ST_OK = 0
ST_ERR = 1


def _read_exact(n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = _WIRE_IN.read(n - got)
        if not chunk:
            raise EOFError("Unexpected EOF on worker stdin")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _send_ok(payload: bytes = b"") -> None:
    _WIRE_OUT.write(struct.pack("<BI", ST_OK, len(payload)))
    if payload:
        _WIRE_OUT.write(payload)


def _send_err(msg: str) -> None:
    data = msg.encode("utf-8", errors="replace")[:4096]
    _WIRE_OUT.write(struct.pack("<BI", ST_ERR, len(data)))
    _WIRE_OUT.write(data)


def _check_stdout_clean() -> bool:
    try:
        sys.stdout.flush()
    except Exception:
        pass
    return os.fstat(_CAP_FILE.fileno()).st_size == 0


def main() -> int:
    try:
        from network.model import ChannelWiseLinear, DenseHead
    except Exception as exc:
        _send_err(f"ImportError loading network.model.DenseHead: {exc!r}")
        return 1

    if not issubclass(DenseHead, ChannelWiseLinear):
        _send_err("DenseHead must inherit from ChannelWiseLinear")
        return 1

    state_weight = None
    state_bias = None
    head = None
    rec_ids = None
    rec_ids_ref = None
    rec_cal = None
    rec_cal_ref = None

    while True:
        hdr = _WIRE_IN.read(1)
        if not hdr:
            break
        op = hdr[0]

        if op == OP_INIT_STATE:
            w_bytes = _read_exact(13 * 48 * 25 * 4)
            b_bytes = _read_exact(13 * 25 * 4)
            state_weight = torch.from_numpy(
                np.frombuffer(w_bytes, dtype=np.float32).reshape(13, 48, 25).copy()
            )
            state_bias = torch.from_numpy(
                np.frombuffer(b_bytes, dtype=np.float32).reshape(13, 25).copy()
            )
            if not _check_stdout_clean():
                _send_err("Candidate wrote to stdout during module import")
                return 1
            _send_ok()

        elif op == OP_NEW_REC:
            zero_readout = _read_exact(1)[0]
            ids_bytes = _read_exact(3 * 8)
            cal_bytes = _read_exact(2 * 9 * 13 * 200 * 8)

            try:
                head = DenseHead()
                if zero_readout:
                    st = {
                        "weight": torch.zeros_like(state_weight),
                        "bias": torch.zeros_like(state_bias),
                    }
                else:
                    st = {
                        "weight": state_weight.clone(),
                        "bias": state_bias.clone(),
                    }
                head.load_state_dict(st, strict=True)
                head.eval()
            except Exception as exc:
                _send_err(f"DenseHead init/load_state_dict(strict=True) failed: {exc!r}")
                return 1

            rec_ids_np = np.frombuffer(ids_bytes, dtype=np.int64).reshape(3).copy()
            rec_cal_np = np.frombuffer(cal_bytes, dtype=np.float64).reshape(2, 9, 13, 200).copy()
            rec_ids = torch.from_numpy(rec_ids_np)
            rec_ids_ref = rec_ids_np.copy()
            rec_cal = torch.from_numpy(rec_cal_np)
            rec_cal_ref = rec_cal_np.copy()

            if not _check_stdout_clean():
                _send_err("Candidate wrote to stdout during DenseHead initialization")
                return 1
            _send_ok()

        elif op == OP_BEAT:
            check_immut = _read_exact(1)[0]
            tok_bytes = _read_exact(1 * 3 * 8 * 48 * 4)
            lost_bytes = _read_exact(1 * 3 * 8)

            tok_np = np.frombuffer(tok_bytes, dtype=np.float32).reshape(1, 3, 8, 48).copy()
            lost_np = np.frombuffer(lost_bytes, dtype=np.bool_).reshape(1, 3, 8).copy()
            tok_t = torch.from_numpy(tok_np)
            lost_t = torch.from_numpy(lost_np)
            if check_immut:
                tok_ref = tok_np.copy()
                lost_ref = lost_np.copy()

            try:
                with torch.no_grad():
                    out = head(tok_t, rec_ids, lost_t, rec_cal)
            except Exception as exc:
                _send_err(f"DenseHead.forward raised {exc!r}")
                return 1

            if not _check_stdout_clean():
                _send_err("Candidate wrote to stdout during DenseHead.forward")
                return 1

            if not isinstance(out, torch.Tensor):
                _send_err(f"Output is not a torch.Tensor: {type(out).__name__}")
                return 1
            if out.device.type != "cpu":
                _send_err(f"Output tensor is not on CPU: {out.device}")
                return 1
            if out.dtype not in (torch.float32, torch.float64):
                _send_err(f"Output dtype must be float32 or float64, got {out.dtype}")
                return 1
            if tuple(out.shape) != (1, 12, 200):
                _send_err(f"Output shape must be (1, 12, 200), got {tuple(out.shape)}")
                return 1
            if not bool(torch.isfinite(out).all().item()):
                _send_err("Output contains non-finite values (NaN or Inf)")
                return 1

            if check_immut:
                if not np.array_equal(tok_t.numpy(), tok_ref):
                    _send_err("Candidate mutated input tensor `tokens`")
                    return 1
                if not np.array_equal(lost_t.numpy(), lost_ref):
                    _send_err("Candidate mutated input tensor `lost`")
                    return 1
                if not np.array_equal(rec_ids.numpy(), rec_ids_ref):
                    _send_err("Candidate mutated input tensor `ids`")
                    return 1
                if not np.array_equal(rec_cal.numpy(), rec_cal_ref):
                    _send_err("Candidate mutated input tensor `calibration`")
                    return 1

            out_f64 = np.ascontiguousarray(out.detach().to(torch.float64).numpy()[0])
            _send_ok(out_f64.tobytes())

        elif op == OP_STATS:
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            stdout_dirty = 0 if _check_stdout_clean() else 1
            _send_ok(struct.pack("<QB", rss_kib, stdout_dirty))
            break

        else:
            _send_err(f"Unknown opcode {op}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
