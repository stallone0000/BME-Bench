#!/usr/bin/env python3
"""Isolated per-stage candidate worker process communicating over dedicated binary pipes."""

import argparse
import gc
import json
import os
import resource
import struct
import sys
import traceback

import numpy as np
import torch


def read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("Pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def write_all(fd: int, data: bytes) -> None:
    mv = memoryview(data)
    total = 0
    while total < len(mv):
        written = os.write(fd, mv[total:])
        if written <= 0:
            raise BrokenPipeError("Pipe write failed")
        total += written


def recv_msg(fd: int):
    hdr_len = struct.unpack("<I", read_exact(fd, 4))[0]
    meta = json.loads(read_exact(fd, hdr_len).decode("utf-8"))
    arrays = []
    for spec in meta.get("arrays", []):
        raw = read_exact(fd, spec["nbytes"])
        arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
        arrays.append(arr)
    return meta, arrays


def send_msg(fd: int, meta: dict, arrays=None) -> None:
    arrays = arrays or []
    specs = []
    payloads = []
    for a in arrays:
        a_c = np.ascontiguousarray(a)
        raw = a_c.tobytes()
        specs.append({
            "dtype": str(a_c.dtype),
            "shape": list(a_c.shape),
            "nbytes": len(raw),
        })
        payloads.append(raw)
    meta_out = dict(meta)
    meta_out["arrays"] = specs
    hdr = json.dumps(meta_out).encode("utf-8")
    write_all(fd, struct.pack("<I", len(hdr)))
    write_all(fd, hdr)
    for p in payloads:
        if p:
            write_all(fd, p)


def peak_rss_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["recovery", "readout"], required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    parser.add_argument("--workspace", default="/workspace")
    args = parser.parse_args()

    torch.set_num_threads(2)
    if args.workspace not in sys.path:
        sys.path.insert(0, args.workspace)

    try:
        if args.stage == "recovery":
            from core.encoder import Recovery as StageCls
        else:
            from core.probe import Readout as StageCls
        send_msg(args.out_fd, {"ok": True, "event": "ready", "rss_kib": peak_rss_kib()})
    except Exception as exc:
        send_msg(args.out_fd, {
            "ok": False,
            "event": "import_error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return 1

    inst = None
    while True:
        try:
            meta, arrays = recv_msg(args.in_fd)
        except EOFError:
            break

        cmd = meta.get("cmd")
        if cmd == "quit":
            send_msg(args.out_fd, {"ok": True, "rss_kib": peak_rss_kib()})
            break
        elif cmd == "rss":
            send_msg(args.out_fd, {"ok": True, "rss_kib": peak_rss_kib()})
        elif cmd == "init":
            try:
                inst = None
                gc.collect()
                batch = int(meta["batch"])
                if args.stage == "recovery":
                    inst = StageCls(arrays[0], batch)
                else:
                    inst = StageCls(arrays[0], arrays[1], batch)
                send_msg(args.out_fd, {"ok": True, "rss_kib": peak_rss_kib()})
            except Exception as exc:
                send_msg(args.out_fd, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        elif cmd == "step":
            try:
                out = inst.step(arrays[0])
                if not isinstance(out, np.ndarray):
                    send_msg(args.out_fd, {
                        "ok": False,
                        "error": f"Expected numpy.ndarray, got {type(out).__name__}",
                    })
                    continue
                if not np.issubdtype(out.dtype, np.floating):
                    send_msg(args.out_fd, {
                        "ok": False,
                        "error": f"Expected real floating dtype, got {out.dtype}",
                    })
                    continue
                out_f64 = np.ascontiguousarray(out, dtype=np.float64)
                send_msg(args.out_fd, {"ok": True, "orig_dtype": str(out.dtype)}, [out_f64])
            except Exception as exc:
                send_msg(args.out_fd, {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        else:
            send_msg(args.out_fd, {"ok": False, "error": f"Unknown command: {cmd}"})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
