"""Isolated candidate worker running DenseHead strictly beat-by-beat over binary stdio."""

from __future__ import annotations

import os
import resource
import struct
import sys

# Isolated mode (-I) omits /workspace; add explicitly
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from network.backbone import load_receiver
from network.model import DenseHead

REQ_MAGIC = b"B180REQ!"
RSP_MAGIC = b"B180RSP!"

CMD_START_REC = 1
CMD_BEAT = 2
CMD_STATS = 3
CMD_QUIT = 4

STATUS_OK = 0
STATUS_ERR = 1


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF on worker stdin")
        buf.extend(chunk)
    return bytes(buf)


def _send_reply(stream, status: int, payload: bytes) -> None:
    header = RSP_MAGIC + struct.pack("<BI", status, len(payload))
    stream.write(header)
    if payload:
        stream.write(payload)
    stream.flush()


def _send_error(stream, msg: str) -> None:
    _send_reply(stream, STATUS_ERR, msg.encode("utf-8", errors="replace"))


def main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    _, trained_state = load_receiver()
    zero_state = {
        "weight": torch.zeros_like(trained_state["weight"]),
        "bias": torch.zeros_like(trained_state["bias"]),
    }

    head = None
    ids_t = None
    cal_t = None
    ids_ref = None
    cal_ref = None

    while True:
        try:
            hdr = _read_exact(stdin, len(REQ_MAGIC) + 5)
        except EOFError:
            break
        magic = hdr[: len(REQ_MAGIC)]
        if magic != REQ_MAGIC:
            _send_error(stdout, "Protocol error: bad request magic")
            return 2
        cmd, plen = struct.unpack("<BI", hdr[len(REQ_MAGIC) :])
        payload = _read_exact(stdin, plen) if plen > 0 else b""

        if cmd == CMD_QUIT:
            _send_reply(stdout, STATUS_OK, b"")
            return 0

        if cmd == CMD_STATS:
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _send_reply(stdout, STATUS_OK, struct.pack("<Q", rss_kib))
            continue

        if cmd == CMD_START_REC:
            try:
                # payload: uint8 zero_readout + int64[3] ids + float64[2,9,13,200] cal
                zero_readout = payload[0]
                ids_arr = np.frombuffer(payload, dtype="<i8", count=3, offset=1).copy()
                cal_arr = np.frombuffer(payload, dtype="<f8", count=2 * 9 * 13 * 200, offset=25).reshape(2, 9, 13, 200).copy()

                head = DenseHead()
                state = zero_state if zero_readout else trained_state
                head.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)
                head.eval()

                ids_t = torch.from_numpy(ids_arr)
                cal_t = torch.from_numpy(cal_arr)
                ids_ref = ids_arr.tobytes()
                cal_ref = cal_arr.tobytes()
                _send_reply(stdout, STATUS_OK, b"")
            except Exception as exc:
                _send_error(stdout, f"START_REC failed: {type(exc).__name__}: {exc}")
            continue

        if cmd == CMD_BEAT:
            try:
                if head is None or ids_t is None or cal_t is None:
                    raise RuntimeError("BEAT received before START_REC")
                # payload: float32[1,3,8,48] tokens + uint8[1,3,8] lost
                tok_n = 1 * 3 * 8 * 48
                tok_arr = np.frombuffer(payload, dtype="<f4", count=tok_n, offset=0).reshape(1, 3, 8, 48).copy()
                lost_arr = np.frombuffer(payload, dtype=np.bool_, count=24, offset=tok_n * 4).reshape(1, 3, 8).copy()

                tok_ref = tok_arr.tobytes()
                lost_ref = lost_arr.tobytes()

                tok_t = torch.from_numpy(tok_arr)
                lost_t = torch.from_numpy(lost_arr)

                with torch.no_grad():
                    out = head(tok_t, ids_t, lost_t, cal_t)

                # Verify input immutability
                if tok_t.numpy().tobytes() != tok_ref:
                    raise ValueError("Candidate mutated tokens input in-place")
                if lost_t.numpy().tobytes() != lost_ref:
                    raise ValueError("Candidate mutated lost input in-place")
                if ids_t.numpy().tobytes() != ids_ref:
                    raise ValueError("Candidate mutated ids input in-place")
                if cal_t.numpy().tobytes() != cal_ref:
                    raise ValueError("Candidate mutated calibration input in-place")

                # Verify output interface
                if not isinstance(out, torch.Tensor):
                    raise TypeError(f"Expected torch.Tensor, got {type(out).__name__}")
                if out.device.type != "cpu":
                    raise ValueError(f"Expected CPU tensor, got device {out.device}")
                if out.dtype not in (torch.float32, torch.float64):
                    raise TypeError(f"Expected float32 or float64, got {out.dtype}")
                if tuple(out.shape) != (1, 12, 200):
                    raise ValueError(f"Expected shape (1, 12, 200), got {tuple(out.shape)}")
                if not bool(torch.isfinite(out).all().item()):
                    raise ValueError("Output contains non-finite values (NaN or Inf)")

                arr = np.ascontiguousarray(out.detach().to(torch.float64).numpy()[0], dtype="<f8")
                _send_reply(stdout, STATUS_OK, arr.tobytes())
            except Exception as exc:
                _send_error(stdout, f"BEAT failed: {type(exc).__name__}: {exc}")
            continue

        _send_error(stdout, f"Unknown command: {cmd}")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
