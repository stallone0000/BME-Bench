"""Isolated receiver subprocess communicating packet-by-packet over dedicated pipes."""

import argparse
import copy
import os
import pickle
import struct
import sys
import traceback

import numpy as np
import torch


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC pipe closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_msg(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC write failed")
        sent += n


def _validate_pair(out):
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise TypeError(f"Expected tuple/list of length 2, got {type(out).__name__}")
    P, A = out[0], out[1]
    if not isinstance(P, np.ndarray) or not isinstance(A, np.ndarray):
        raise TypeError(f"Expected ndarray pair, got ({type(P).__name__}, {type(A).__name__})")
    if P.dtype != np.float64 or A.dtype != np.float64:
        raise TypeError(f"Expected float64 arrays, got ({P.dtype}, {A.dtype})")
    if P.shape != (142, 5) or A.shape != (90, 3):
        raise ValueError(f"Unexpected shapes: P={P.shape}, A={A.shape}")
    if not (P.flags.writeable and A.flags.writeable):
        raise ValueError("Returned arrays must be writable")
    if not (np.isfinite(P).all() and np.isfinite(A).all()):
        raise ValueError("Returned arrays contain non-finite values")
    return P, A


def _mutate_frame_inplace(fr):
    for k, v in fr.items():
        if isinstance(v, np.ndarray) and v.flags.writeable:
            v.fill(-12345.0)
        elif isinstance(v, list):
            v.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    parser.add_argument("--workspace", type=str, default="/workspace")
    args = parser.parse_args()

    sys.path.insert(0, args.workspace)
    os.chdir(args.workspace)

    try:
        from model.norm_ms_quantizer import NormMSVectorQuantizer
    except Exception as exc:
        _send_msg(args.out_fd, ("fatal", f"Import failed: {exc}\n{traceback.format_exc()}"))
        return 1

    if not (isinstance(NormMSVectorQuantizer, type) and issubclass(NormMSVectorQuantizer, torch.nn.Module)):
        _send_msg(args.out_fd, ("fatal", "NormMSVectorQuantizer is not a torch.nn.Module subclass"))
        return 1

    instances = {}
    _send_msg(args.out_fd, ("ready", None))

    while True:
        try:
            cmd, payload = _recv_msg(args.in_fd)
        except EOFError:
            break

        try:
            if cmd == "quit":
                _send_msg(args.out_fd, ("bye", None))
                break

            elif cmd == "init":
                inst_id = payload
                inst = NormMSVectorQuantizer()
                if not isinstance(inst, torch.nn.Module):
                    raise TypeError("Instance is not a torch.nn.Module")
                instances[inst_id] = inst
                _send_msg(args.out_fd, ("ok", None))

            elif cmd == "del":
                inst_id = payload
                instances.pop(inst_id, None)
                _send_msg(args.out_fd, ("ok", None))

            elif cmd == "step":
                inst_id, frame = payload
                inst = instances[inst_id]
                out = inst(frame)
                P, A = _validate_pair(out)
                _send_msg(args.out_fd, ("res", (P.copy(), A.copy())))

            elif cmd == "probe_snapshot":
                frame0, frame1 = payload
                # 1. Check sequential call does not overwrite previously returned snapshot
                m1 = NormMSVectorQuantizer()
                P0, A0 = _validate_pair(m1(copy.deepcopy(frame0)))
                P0_snap, A0_snap = P0.copy(), A0.copy()
                P1, A1 = _validate_pair(m1(copy.deepcopy(frame1)))
                alias_p = float(np.max(np.abs(P0 - P0_snap)))
                alias_a = float(np.max(np.abs(A0 - A0_snap)))

                # 2. Check mutating returned outputs and input frame after return does not affect next step
                m2 = NormMSVectorQuantizer()
                fr0_mut = copy.deepcopy(frame0)
                P0m, A0m = _validate_pair(m2(fr0_mut))
                P0m.fill(-999.0)
                A0m.fill(-999.0)
                _mutate_frame_inplace(fr0_mut)
                P1m, A1m = _validate_pair(m2(copy.deepcopy(frame1)))
                mut_p = float(np.max(np.abs(P1m - P1)))
                mut_a = float(np.max(np.abs(A1m - A1)))

                _send_msg(args.out_fd, ("snapshot_res", {
                    "alias_p": alias_p,
                    "alias_a": alias_a,
                    "mut_p": mut_p,
                    "mut_a": mut_a,
                    "P0": P0_snap,
                    "A0": A0_snap,
                    "P1": P1.copy(),
                    "A1": A1.copy(),
                }))

            else:
                _send_msg(args.out_fd, ("err", f"Unknown command: {cmd}"))
        except Exception as exc:
            _send_msg(args.out_fd, ("err", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
