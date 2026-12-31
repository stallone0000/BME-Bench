"""Isolated persistent worker process for evaluating lib.model.Encoder."""
import argparse
import os
import struct
import sys
import traceback
import numpy as np


def read_exact(stream, nbytes):
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Unexpected EOF on worker stdin")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream):
    hdr = stream.read(4)
    if not hdr:
        return None
    if len(hdr) < 4:
        raise EOFError("Truncated frame header")
    (length,) = struct.unpack("<I", hdr)
    return read_exact(stream, length)


def write_frame(fd, payload):
    data = struct.pack("<I", len(payload)) + payload
    view = memoryview(data)
    sent = 0
    while sent < len(data):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Failed writing to parent IPC fd")
        sent += n


def get_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        return 0
    return 0


def unpack_array(buf, offset):
    (ndim, dtype_len) = struct.unpack_from("<II", buf, offset)
    offset += 8
    dtype_str = buf[offset:offset + dtype_len].decode("ascii")
    offset += dtype_len
    shape = struct.unpack_from(f"<{ndim}Q", buf, offset)
    offset += 8 * ndim
    (nbytes,) = struct.unpack_from("<Q", buf, offset)
    offset += 8
    arr = np.frombuffer(buf, dtype=np.dtype(dtype_str), count=int(np.prod(shape)), offset=offset).reshape(shape).copy()
    offset += nbytes
    return arr, offset


def pack_array(arr):
    dtype_b = str(arr.dtype).encode("ascii")
    shape = arr.shape
    raw = np.ascontiguousarray(arr).tobytes()
    header = struct.pack("<II", len(shape), len(dtype_b)) + dtype_b
    header += struct.pack(f"<{len(shape)}Q", *shape)
    header += struct.pack("<Q", len(raw))
    return header + raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    # Reserve stdout for diagnostic logs (redirect to stderr) so IPC fd stays clean.
    sys.stdout = sys.stderr

    if args.workspace not in sys.path:
        sys.path.insert(0, args.workspace)
    os.chdir(args.workspace)

    import torch
    torch.set_num_threads(2)

    out_fd = args.out_fd
    in_stream = sys.stdin.buffer

    try:
        from lib.model import Dynamics, Encoder
    except Exception as exc:
        msg = f"IMPORT_ERROR: {exc}\n{traceback.format_exc()}".encode("utf-8")
        write_frame(out_fd, b"E" + msg)
        return 1

    # Signal ready
    write_frame(out_fd, b"R")

    while True:
        try:
            frame = read_frame(in_stream)
        except EOFError:
            break
        if frame is None:
            break
        cmd = frame[:1]
        body = frame[1:]

        if cmd == b"Q":
            break
        elif cmd == b"C":
            ok_sub = isinstance(Encoder, type) and issubclass(Encoder, Dynamics)
            ok_call = callable(getattr(Encoder, "encode", None))
            hwm = get_vmhwm_kib()
            payload = struct.pack("<BBQ", int(ok_sub), int(ok_call), hwm)
            write_frame(out_fd, b"O" + payload)
        elif cmd == b"P":
            try:
                off = 0
                age, off = unpack_array(body, off)
                days, off = unpack_array(body, off)
                batch, off = unpack_array(body, off)
                cells, off = unpack_array(body, off)
                query, off = unpack_array(body, off)

                enc = Encoder()
                out = enc.encode(age, days, batch, cells, query)
                if not isinstance(out, np.ndarray):
                    raise TypeError(f"Expected numpy.ndarray, got {type(out).__name__}")
                hwm = get_vmhwm_kib()
                payload = struct.pack("<Q", hwm) + pack_array(out)
                write_frame(out_fd, b"O" + payload)
            except Exception as exc:
                msg = f"RUNTIME_ERROR: {exc}\n{traceback.format_exc()}".encode("utf-8")
                write_frame(out_fd, b"E" + msg)
        else:
            write_frame(out_fd, b"EUnknown worker command")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
